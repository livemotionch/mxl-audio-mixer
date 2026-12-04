//! Live updates (§7, §12): the WebSocket `/api/v1/events`.
//!
//! The server sends JSON messages:
//! - `{"type": "status", "status": …}` five times a second (as `GET /api/v1/status`);
//! - `{"type": "mix", "revision": n, "mix": …, "latency_ms": {signal: ms}}` on connect
//!   and within 40 ms of every change of the mix, from any client;
//! - `{"type": "meters", "meters": …, "loudness": …, "vad": {signal: {"active",
//!   "probability"}}, "auto_db": {signal: dB}, "autolevels": {signal: state},
//!   "ducks": {id: control}}` at the meter rate (25 Hz, as `GET /api/v1/meters`
//!   and `GET /api/v1/loudness`; `vad`, `auto_db`, `autolevels` and `ducks` are
//!   the analysed signals, the auto nodes' gains (the deepest channel's), the
//!   auto-levels' and the ratio ducks' states, §8).
//!
//! - `{"type": "logic", "graph", "block", "action", "dry_run", "t_ms"}` for every
//!   logic action and dry-run action (§11.2), with `"log": text` from a `log`
//!   block;
//! - `{"type": "selection", "signal": id | null}` on connect and at every change
//!   of the shared selection (D4, `PUT /api/v1/selection`);
//! - `{"type": "analysis", …}` with the meters, for clients that subscribed to it
//!   (as `values` of `GET /api/v1/analysis`).
//!
//! - `{"type": "players", "index": n, "players": […]}` (Livemotion fork, D338)
//!   on connect, at every change and 10 times a second while a player plays or
//!   fades: `GET /api/v1/players`, with the mixer sample clock it applies at;
//! - `{"type": "pool", "pool": …}` on connect and at every change of the pool
//!   (`GET /api/v1/pool`);
//! - `{"type": "carts", "carts": …}` on connect and at every change of the cart
//!   pages (`GET /api/v1/carts`).
//!
//! A client may send `{"type": "subscribe", "meters": ["vox", …] | null,
//! "meter_hz": 25, "analysis": false}`: only those signals' meters (null: all), at
//! most that often, and the analyser or not. Changes go through the REST API.

use std::time::Duration;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::meters::METER_TICK;
use crate::ops::{status_json, App};

const STATUS_PERIOD: Duration = Duration::from_millis(200);
/// The players' push while one plays (10 Hz).
const PLAYERS_PERIOD: Duration = Duration::from_millis(100);

/// The players message and whether one plays.
fn players_json(app: &App) -> (Value, bool) {
    let control = app.control();
    let (index, mut v) = control.players.list(&control.mix, &control.engine);
    let playing = control.players.any_playing(&control.mix, &control.engine);
    v["type"] = json!("players");
    v["index"] = json!(index);
    (v, playing)
}

fn pool_json(app: &App) -> Value {
    json!({"type": "pool", "pool": app.control().players.pool.json()})
}

fn carts_json(app: &App) -> Value {
    json!({"type": "carts", "carts": crate::player_api::carts_json(&app.control().mix)})
}

pub async fn events(ws: WebSocketUpgrade, State(app): State<App>) -> Response {
    ws.on_upgrade(move |socket| run(socket, app))
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
enum ClientMessage {
    Subscribe {
        #[serde(default)]
        meters: Option<Vec<String>>,
        #[serde(default)]
        meter_hz: Option<f64>,
        #[serde(default)]
        analysis: bool,
    },
}

fn mix_json(app: &App) -> (u64, Value) {
    let control = app.control();
    let latency: serde_json::Map<String, Value> = control
        .latency
        .iter()
        .map(|(s, l)| (s.clone(), json!(*l as f64 / 48.0)))
        .collect();
    (
        control.revision,
        json!({"type": "mix", "revision": control.revision, "mix": control.mix, "latency_ms": latency}),
    )
}

fn meters_json(app: &App, only: Option<&[String]>) -> Value {
    let control = app.control();
    let mut meters = control.meters.values();
    let mut loudness = control.loudness.values(&control.mix.settings);
    let mut vad: serde_json::Map<String, Value> = control
        .auto
        .vads
        .iter()
        .map(|(s, v)| {
            let p = (v.state.speech_probability * 100.0).round() / 100.0;
            (
                s.clone(),
                json!({"active": v.state.speech_active, "probability": p}),
            )
        })
        .collect();
    let mut auto_db = control.auto.gains_db();
    let mut autolevels: serde_json::Map<String, Value> = control
        .mix
        .autolevels
        .iter()
        .filter_map(|l| {
            let s = control.auto.autolevel_status(&l.signal)?;
            Some((l.signal.clone(), json!(s)))
        })
        .collect();
    if let Some(only) = only {
        meters.retain(|s, _| only.contains(s));
        loudness.retain(|s, _| only.contains(s));
        vad.retain(|s, _| only.contains(s));
        auto_db.retain(|s, _| only.contains(s));
        autolevels.retain(|s, _| only.contains(s));
    }
    let ducks: serde_json::Map<String, Value> = control
        .mix
        .ducks
        .iter()
        .filter_map(|d| {
            let r = control.auto.duck_status(&d.id).ratio?;
            let wanted =
                only.is_none_or(|o| d.targets.iter().chain(&d.keys).any(|s| o.contains(s)));
            wanted.then(|| (d.id.clone(), json!(r)))
        })
        .collect();
    json!({"type": "meters", "meters": meters, "loudness": loudness, "vad": vad, "auto_db": auto_db, "autolevels": autolevels, "ducks": ducks})
}

async fn send(socket: &mut WebSocket, value: &Value) -> bool {
    socket
        .send(Message::Text(value.to_string().into()))
        .await
        .is_ok()
}

async fn run(mut socket: WebSocket, app: App) {
    let mut status = tokio::time::interval(STATUS_PERIOD);
    let mut meter = tokio::time::interval(METER_TICK);
    let mut revision = None;
    let mut only: Option<Vec<String>> = None;
    let mut every = 1u64;
    let mut ticks = 0u64;
    let mut analysis = false;
    let mut logic = app.control().logic_events.subscribe();
    let selected = app.control().selection_event();
    if !send(&mut socket, &selected).await {
        return;
    }
    let mut players_tick = tokio::time::interval(PLAYERS_PERIOD);
    let (mut player_changes, mut pool_changes) = {
        let c = app.control();
        (
            c.players.revision.subscribe(),
            c.players.pool_revision.subscribe(),
        )
    };
    let (players, _) = players_json(&app);
    let pool = pool_json(&app);
    let mut carts = carts_json(&app);
    let mut last_players = players.clone();
    for m in [&players, &pool, &carts] {
        if !send(&mut socket, m).await {
            return;
        }
    }
    player_changes.mark_unchanged();
    pool_changes.mark_unchanged();
    loop {
        tokio::select! {
            changed = player_changes.changed() => {
                if changed.is_err() {
                    break;
                }
                // Like a transport answer: after the DSP thread ran the
                // command (two blocks, at most 50 ms), so the push shows the
                // state it leads to (D338, D343).
                crate::player_api::Host::settle(&app).await;
                player_changes.mark_unchanged();
                let (p, _) = players_json(&app);
                last_players = p.clone();
                if !send(&mut socket, &p).await {
                    break;
                }
            }
            changed = pool_changes.changed() => {
                if changed.is_err() {
                    break;
                }
                pool_changes.mark_unchanged();
                if !send(&mut socket, &pool_json(&app)).await {
                    break;
                }
            }
            _ = players_tick.tick() => {
                // While one plays, or when the state moved by itself (an end).
                let (p, playing) = players_json(&app);
                let mut moved = p.clone();
                moved["index"] = last_players["index"].clone();
                if playing || moved != last_players {
                    last_players = p.clone();
                    if !send(&mut socket, &p).await {
                        break;
                    }
                }
            }
            event = logic.recv() => match event {
                Ok(text) => {
                    if socket.send(Message::Text(text.into())).await.is_err() {
                        break;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                    logic = app.control().logic_events.subscribe();
                }
            },
            _ = status.tick() => {
                let s = json!({"type": "status", "status": status_json(&app)});
                if !send(&mut socket, &s).await {
                    break;
                }
            }
            _ = meter.tick() => {
                // A changed mix goes out within one meter tick.
                if revision != Some(app.control().revision) {
                    let (rev, mix) = mix_json(&app);
                    revision = Some(rev);
                    if !send(&mut socket, &mix).await {
                        break;
                    }
                    // The cart pages are part of the show.
                    let c = carts_json(&app);
                    if c != carts {
                        carts = c;
                        if !send(&mut socket, &carts).await {
                            break;
                        }
                    }
                }
                ticks += 1;
                if ticks.is_multiple_of(every) {
                    let m = meters_json(&app, only.as_deref());
                    if !send(&mut socket, &m).await {
                        break;
                    }
                    if analysis {
                        let a = app.control().analyser.values().map(|v| {
                            let mut a = json!(v);
                            a["type"] = json!("analysis");
                            a
                        });
                        if let Some(a) = a {
                            if !send(&mut socket, &a).await {
                                break;
                            }
                        }
                    }
                }
            }
            message = socket.recv() => match message {
                Some(Ok(Message::Text(text))) => {
                    if let Ok(ClientMessage::Subscribe { meters, meter_hz, analysis: a }) = serde_json::from_str(&text) {
                        only = meters;
                        analysis = a;
                        let base = 1000.0 / METER_TICK.as_millis() as f64;
                        every = meter_hz
                            .filter(|hz| *hz > 0.0)
                            .map_or(1, |hz| (base / hz).round().max(1.0) as u64);
                    }
                }
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                _ => {}
            },
        }
    }
}
