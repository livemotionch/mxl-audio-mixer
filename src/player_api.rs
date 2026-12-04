//! The audio player API (Livemotion fork, D333–D338): the pool
//! (`/api/v1/pool`), the players (`/api/v1/players`) and the cart pages
//! (`/api/v1/carts`). The contract with the stack's audio-mixer UI service is
//! lm-mxl-stack `docs/audio-player.md` §4 and its API contract file.
//!
//! The handlers are generic over [`Host`], so the API is tested without MXL
//! (`tests` below); the mixer's host is [`crate::ops::App`].

use std::future::Future;

use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::mix::player::{
    player_id, CartPage, LoadMode, PlayerConfig, MAX_CROSSFADE_MS, MAX_PLAYERS,
};
use crate::mix::Mix;
use crate::player::pool::{prepare, ClipPatch, Pool};
use crate::player::{decode, Error, Players, Sink};

/// What a handler works on, under the host's lock.
pub struct Ctx<'a> {
    pub players: &'a mut Players,
    pub mix: &'a Mix,
    pub sink: &'a mut dyn Sink,
}

pub type ApiResult<T> = Result<T, Box<Response>>;

/// The mixer around the players: its lock, its show and its DSP thread.
pub trait Host: Clone + Send + Sync + 'static {
    /// Run `f` under the lock; afterwards the loaded clips are written into
    /// the show (saved, not a new show version).
    fn with<T>(&self, f: impl FnOnce(Ctx<'_>) -> T) -> T;
    /// Change the show like every API change (validated, saved, pushed);
    /// then the players follow it.
    fn change(
        &self,
        f: impl FnOnce(&mut Mix) -> ApiResult<()> + Send + 'static,
    ) -> impl Future<Output = ApiResult<()>> + Send;
    /// Wait until the DSP thread has run the commands sent (a block or two),
    /// so an answer shows their effect.
    fn settle(&self) -> impl Future<Output = ()> + Send;
}

pub fn error(e: Error) -> Box<Response> {
    let status = StatusCode::from_u16(e.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    Box::new(crate::ops::error(status, e.message()))
}

fn bad(message: impl Into<String>) -> Box<Response> {
    error(Error::Invalid(message.into()))
}

fn body<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> ApiResult<T> {
    // No body, or `null`: an empty object.
    let text = std::str::from_utf8(bytes).unwrap_or("").trim();
    if text.is_empty() || text == "null" {
        return serde_json::from_slice(b"{}").map_err(|e| bad(e.to_string()));
    }
    serde_json::from_slice(bytes).map_err(|e| bad(e.to_string()))
}

fn done(r: ApiResult<Response>) -> Response {
    r.unwrap_or_else(|e| *e)
}

/// The routes; uploads may be as large as the pool (`pool_limit` bytes).
pub fn routes<H: Host>(pool_limit: u64) -> Router<H> {
    let limit = usize::try_from(pool_limit).unwrap_or(usize::MAX);
    Router::new()
        .route("/api/v1/pool", get(pool::<H>))
        .route(
            "/api/v1/pool/clips",
            post(upload::<H>).layer(DefaultBodyLimit::max(limit)),
        )
        .route(
            "/api/v1/pool/clips/{id}",
            get(clip::<H>)
                .patch(patch_clip::<H>)
                .delete(delete_clip::<H>),
        )
        .route("/api/v1/pool/clips/{id}/normalise", post(normalise::<H>))
        .route("/api/v1/pool/clips/{id}/waveform", get(waveform::<H>))
        .route("/api/v1/players", get(players::<H>).put(put_players::<H>))
        .route(
            "/api/v1/players/{id}",
            get(player::<H>).patch(patch_player::<H>),
        )
        .route("/api/v1/players/{id}/{action}", post(transport::<H>))
        .route("/api/v1/carts", get(carts::<H>).put(put_carts::<H>))
        .route(
            "/api/v1/carts/{page}/keys/{index}/play",
            post(play_key::<H>),
        )
}

/// `GET /api/v1/carts`.
pub fn carts_json(mix: &Mix) -> Value {
    json!({"pages": mix.carts})
}

async fn pool<H: Host>(State(h): State<H>) -> Json<Value> {
    Json(h.with(|c| c.players.pool.json()))
}

#[derive(Deserialize)]
struct UploadQuery {
    name: Option<String>,
    filename: Option<String>,
}

/// The upload's file name: `?filename=`, else `Content-Disposition`'s, else
/// `X-Filename`, else "upload".
fn filename(q: &UploadQuery, headers: &HeaderMap) -> String {
    let from_disposition = headers
        .get("content-disposition")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.split(';').find_map(|part| {
                let part = part.trim();
                part.strip_prefix("filename=")
                    .map(|f| f.trim_matches('"').to_string())
            })
        });
    let header = headers
        .get("x-filename")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let name = q
        .filename
        .clone()
        .or(from_disposition)
        .or(header)
        .unwrap_or_else(|| "upload".into());
    // No directories.
    name.rsplit(['/', '\\'])
        .next()
        .unwrap_or("upload")
        .to_string()
}

async fn upload<H: Host>(
    State(h): State<H>,
    Query(q): Query<UploadQuery>,
    headers: HeaderMap,
    bytes: axum::body::Bytes,
) -> Response {
    done(
        async {
            if bytes.is_empty() {
                return Err(error(Error::Invalid("the upload is empty".into())));
            }
            let file = filename(&q, &headers);
            let name = q.name.clone();
            let f = file.clone();
            let prepared = tokio::task::spawn_blocking(move || {
                decode::decode(bytes.to_vec(), Some(&f)).map(|d| prepare(d, &f, name))
            })
            .await
            .map_err(|e| error(Error::Internal(e.to_string())))?
            .map_err(|e| match e {
                decode::DecodeError::Empty => error(Error::Invalid(e.to_string())),
                _ => error(Error::Unsupported(e.to_string())),
            })?;
            let mut prepared = prepared;
            let bytes = prepared.clip.bytes;
            let (id, dir) = h
                .with(|c| {
                    let id = c.players.pool.reserve(bytes)?;
                    Ok::<_, crate::player::pool::PoolError>((
                        id,
                        c.players.pool.dir().to_path_buf(),
                    ))
                })
                .map_err(|e| error(e.into()))?;
            prepared.clip.id = id;
            let written = tokio::task::spawn_blocking(move || {
                Pool::write_files(&dir, &prepared).map(|()| prepared.clip)
            })
            .await
            .map_err(|e| error(Error::Internal(e.to_string())));
            let clip = match written {
                Ok(Ok(clip)) => clip,
                Ok(Err(e)) => {
                    h.with(|c| c.players.pool.release(bytes));
                    return Err(error(e.into()));
                }
                Err(e) => {
                    h.with(|c| c.players.pool.release(bytes));
                    return Err(e);
                }
            };
            h.with(|c| c.players.clip_added(clip.clone()));
            Ok((StatusCode::CREATED, Json(json!(clip))).into_response())
        }
        .await,
    )
}

async fn clip<H: Host>(State(h): State<H>, Path(id): Path<String>) -> Response {
    done(h.with(|c| {
        c.players
            .pool
            .get(&id)
            .map(|clip| Json(json!(clip)).into_response())
            .ok_or_else(|| error(Error::NotFound(format!("clip {id} does not exist"))))
    }))
}

async fn patch_clip<H: Host>(
    State(h): State<H>,
    Path(id): Path<String>,
    bytes: axum::body::Bytes,
) -> Response {
    done((|| {
        let patch: ClipPatch = body(&bytes)?;
        h.with(|c| {
            let clip = c
                .players
                .pool
                .patch(&id, patch)
                .map_err(|e| error(e.into()))?;
            c.players.clip_changed(c.sink, &id);
            Ok(Json(json!(clip)).into_response())
        })
    })())
}

async fn delete_clip<H: Host>(State(h): State<H>, Path(id): Path<String>) -> Response {
    done(
        async {
            let on_keys = h.with(|c| {
                c.players.remove_clip(c.mix, c.sink, &id).map_err(error)?;
                Ok::<_, Box<Response>>(
                    c.mix
                        .carts
                        .iter()
                        .any(|p| p.keys.iter().flatten().any(|k| k.clip == id)),
                )
            })?;
            if on_keys {
                let gone = id.clone();
                h.change(move |m| {
                    for page in &mut m.carts {
                        for key in &mut page.keys {
                            if key.as_ref().is_some_and(|k| k.clip == gone) {
                                *key = None;
                            }
                        }
                    }
                    Ok(())
                })
                .await?;
            }
            Ok(StatusCode::NO_CONTENT.into_response())
        }
        .await,
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NormaliseBody {
    target_lufs: f64,
}

async fn normalise<H: Host>(
    State(h): State<H>,
    Path(id): Path<String>,
    bytes: axum::body::Bytes,
) -> Response {
    done((|| {
        let b: NormaliseBody = body(&bytes)?;
        h.with(|c| {
            let clip = c
                .players
                .pool
                .normalise(&id, b.target_lufs)
                .map_err(|e| error(e.into()))?;
            c.players.clip_changed(c.sink, &id);
            Ok(Json(json!(clip)).into_response())
        })
    })())
}

async fn waveform<H: Host>(State(h): State<H>, Path(id): Path<String>) -> Response {
    done(h.with(|c| {
        c.players
            .pool
            .waveform(&id)
            .map(|w| Json(w).into_response())
            .map_err(|e| error(e.into()))
    }))
}

async fn players<H: Host>(State(h): State<H>) -> Json<Value> {
    Json(h.with(|c| c.players.list(c.mix, c.sink).1))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CountBody {
    count: usize,
}

async fn put_players<H: Host>(State(h): State<H>, bytes: axum::body::Bytes) -> Response {
    done(
        async {
            let b: CountBody = body(&bytes)?;
            if b.count > MAX_PLAYERS {
                return Err(bad(format!("count must be 0 to {MAX_PLAYERS}")));
            }
            h.with(|c| {
                let patched = Players::patched(c.mix);
                for slot in b.count..c.mix.players.len() {
                    let id = player_id(slot + 1);
                    if patched.contains(&id) {
                        return Err(error(Error::Conflict(format!(
                            "player {id} is patched to a strip"
                        ))));
                    }
                    if c.players.playing(slot, c.sink) {
                        return Err(error(Error::Conflict(format!("player {id} plays"))));
                    }
                }
                Ok(())
            })?;
            let count = b.count;
            h.change(move |m| {
                m.players.truncate(count);
                while m.players.len() < count {
                    let k = m.players.len() + 1;
                    m.players.push(PlayerConfig::new(k));
                }
                let known = |p: &Option<String>| {
                    p.as_deref()
                        .and_then(crate::mix::player::player_slot)
                        .is_some_and(|s| s < count)
                };
                for page in &mut m.carts {
                    if !known(&page.player) {
                        page.player = None;
                    }
                    for key in page.keys.iter_mut().flatten() {
                        if !known(&key.player) {
                            key.player = None;
                        }
                    }
                }
                Ok(())
            })
            .await?;
            Ok(Json(h.with(|c| {
                c.players.sync(c.mix, c.sink);
                c.players.list(c.mix, c.sink).1
            }))
            .into_response())
        }
        .await,
    )
}

async fn player<H: Host>(State(h): State<H>, Path(id): Path<String>) -> Response {
    done(h.with(|c| {
        c.players
            .player(c.mix, c.sink, &id)
            .map(|p| Json(p).into_response())
            .map_err(error)
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlayerBody {
    name: Option<String>,
    load_mode: Option<LoadMode>,
    crossfade_ms: Option<f64>,
}

async fn patch_player<H: Host>(
    State(h): State<H>,
    Path(id): Path<String>,
    bytes: axum::body::Bytes,
) -> Response {
    done(
        async {
            let b: PlayerBody = body(&bytes)?;
            h.with(|c| {
                c.players
                    .player(c.mix, c.sink, &id)
                    .map(|_| ())
                    .map_err(error)
            })?;
            if let Some(ms) = b.crossfade_ms {
                if !ms.is_finite() || !(0.0..=MAX_CROSSFADE_MS).contains(&ms) {
                    return Err(bad(format!("crossfade_ms must be 0 to {MAX_CROSSFADE_MS}")));
                }
            }
            let pid = id.clone();
            h.change(move |m| {
                let Some(p) = m.players.iter_mut().find(|p| p.id == pid) else {
                    return Err(error(Error::NotFound(format!(
                        "player {pid} does not exist"
                    ))));
                };
                if let Some(n) = b.name {
                    p.name = n;
                }
                if let Some(l) = b.load_mode {
                    p.load_mode = l;
                }
                if let Some(ms) = b.crossfade_ms {
                    p.crossfade_ms = ms;
                }
                Ok(())
            })
            .await?;
            h.with(|c| c.players.player(c.mix, c.sink, &id))
                .map(|p| Json(p).into_response())
                .map_err(error)
        }
        .await,
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LoadBody {
    clip: String,
    #[serde(default)]
    play: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CueBody {
    position_samples: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FadeBody {
    ms: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LoopBody {
    on: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}

async fn transport<H: Host>(
    State(h): State<H>,
    Path((id, action)): Path<(String, String)>,
    bytes: axum::body::Bytes,
) -> Response {
    done(
        async {
            let run = |f: &dyn Fn(Ctx<'_>) -> crate::player::Result<()>| h.with(f).map_err(error);
            match action.as_str() {
                "load" => {
                    let b: LoadBody = body(&bytes)?;
                    run(&|c| c.players.load(c.mix, c.sink, &id, &b.clip, b.play))?;
                }
                "play" => {
                    let _: Empty = body(&bytes)?;
                    run(&|c| c.players.play(c.mix, c.sink, &id))?;
                }
                "pause" => {
                    let _: Empty = body(&bytes)?;
                    run(&|c| c.players.pause(c.mix, c.sink, &id))?;
                }
                "stop" => {
                    let _: Empty = body(&bytes)?;
                    run(&|c| c.players.stop(c.mix, c.sink, &id))?;
                }
                "cue" => {
                    let b: CueBody = body(&bytes)?;
                    run(&|c| c.players.cue(c.mix, c.sink, &id, b.position_samples))?;
                }
                "fade" => {
                    let b: FadeBody = body(&bytes)?;
                    run(&|c| c.players.fade(c.mix, c.sink, &id, b.ms))?;
                }
                "loop" => {
                    let b: LoopBody = body(&bytes)?;
                    run(&|c| c.players.set_loop(c.mix, c.sink, &id, b.on))?;
                }
                "unload" => {
                    let _: Empty = body(&bytes)?;
                    run(&|c| c.players.unload(c.mix, c.sink, &id))?;
                }
                other => {
                    return Err(error(Error::NotFound(format!("no player action {other}"))));
                }
            }
            h.settle().await;
            h.with(|c| c.players.player(c.mix, c.sink, &id))
                .map(|p| Json(p).into_response())
                .map_err(error)
        }
        .await,
    )
}

async fn carts<H: Host>(State(h): State<H>) -> Json<Value> {
    Json(h.with(|c| carts_json(c.mix)))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CartsBody {
    pages: Vec<CartPage>,
}

async fn put_carts<H: Host>(State(h): State<H>, bytes: axum::body::Bytes) -> Response {
    done(
        async {
            let b: CartsBody = body(&bytes)?;
            h.with(|c| {
                for page in &b.pages {
                    for key in page.keys.iter().flatten() {
                        if c.players.pool.get(&key.clip).is_none() {
                            return Err(bad(format!(
                                "cart page {}: clip {} does not exist",
                                page.id, key.clip
                            )));
                        }
                    }
                }
                Ok(())
            })?;
            h.change(move |m| {
                m.carts = b.pages;
                Ok(())
            })
            .await?;
            Ok(Json(h.with(|c| {
                c.players.carts_changed(c.mix);
                carts_json(c.mix)
            }))
            .into_response())
        }
        .await,
    )
}

async fn play_key<H: Host>(
    State(h): State<H>,
    Path((page, index)): Path<(String, usize)>,
) -> Response {
    done(
        async {
            let player = h
                .with(|c| c.players.play_key(c.mix, c.sink, &page, index))
                .map_err(error)?;
            h.settle().await;
            h.with(|c| c.players.player(c.mix, c.sink, &player))
                .map(|p| Json(p).into_response())
                .map_err(error)
        }
        .await,
    )
}

/// The mixer's host: the control lock, `api::apply` and the engine.
impl Host for crate::ops::App {
    fn with<T>(&self, f: impl FnOnce(Ctx<'_>) -> T) -> T {
        self.control().with_players(f)
    }

    fn change(
        &self,
        f: impl FnOnce(&mut Mix) -> ApiResult<()> + Send + 'static,
    ) -> impl Future<Output = ApiResult<()>> + Send {
        let app = self.clone();
        async move {
            crate::api::apply(&app, 0, f).await?;
            app.with(|c| c.players.sync(c.mix, c.sink));
            Ok(())
        }
    }

    fn settle(&self) -> impl Future<Output = ()> + Send {
        let app = self.clone();
        async move {
            let block = u64::from(app.config.block_samples);
            let start = app
                .control()
                .engine
                .counters
                .players
                .index
                .load(std::sync::atomic::Ordering::Relaxed);
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
            while std::time::Instant::now() < deadline {
                let now = app
                    .control()
                    .engine
                    .counters
                    .players
                    .index
                    .load(std::sync::atomic::Ordering::Relaxed);
                if now >= start + 2 * block {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
        }
    }
}

#[cfg(test)]
mod tests;
