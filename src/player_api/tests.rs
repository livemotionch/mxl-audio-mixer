//! The player API over HTTP with a test host: the players' DSP side runs
//! in the test (a [`PlayerBank`] advanced block by block), the show is a plain
//! mix validated like the mixer's.

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt as _;

use super::*;
use crate::engine::player::{BankCounters, PlayerBank, PlayerCommand, PlayerSample, MAX_PLAYERS};
use crate::player::decode::tests::{sine, wav16};

const BLOCK: usize = 96;

struct BankSink {
    bank: PlayerBank,
    counters: BankCounters,
    end: u64,
}

impl BankSink {
    fn run(&mut self, blocks: usize) {
        for _ in 0..blocks {
            self.end += BLOCK as u64;
            self.bank.process(self.end, &self.counters, &mut drop);
        }
    }
}

impl Sink for BankSink {
    fn send(&mut self, c: PlayerCommand) {
        self.bank.command(c, &mut drop);
    }
    fn sample(&self) -> (u64, [PlayerSample; MAX_PLAYERS]) {
        self.counters.read()
    }
}

struct TestState {
    players: Players,
    mix: Mix,
    sink: BankSink,
    _dir: tempfile::TempDir,
}

#[derive(Clone)]
struct TestHost(Arc<Mutex<TestState>>);

impl TestHost {
    fn new(limit: u64) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let players = Players::new(&dir.path().join("pool"), limit);
        Self(Arc::new(Mutex::new(TestState {
            players,
            mix: Mix::fresh(),
            sink: BankSink {
                bank: PlayerBank::new(BLOCK),
                counters: BankCounters::default(),
                end: 0,
            },
            _dir: dir,
        })))
    }

    fn run(&self, blocks: usize) {
        let mut s = self.0.lock().unwrap();
        s.sink.run(blocks);
        let s = &mut *s;
        s.players.tick(&s.mix, &mut s.sink);
        // What the tick sent is applied in the next block.
        s.sink.run(1);
    }

    fn mix(&self) -> Mix {
        self.0.lock().unwrap().mix.clone()
    }
}

impl Host for TestHost {
    fn with<T>(&self, f: impl FnOnce(Ctx<'_>) -> T) -> T {
        let mut s = self.0.lock().unwrap();
        let s = &mut *s;
        let out = f(Ctx {
            players: &mut s.players,
            mix: &s.mix,
            sink: &mut s.sink,
        });
        s.players.store_loaded(&mut s.mix);
        out
    }

    fn change(
        &self,
        f: impl FnOnce(&mut Mix) -> ApiResult<()> + Send + 'static,
    ) -> impl Future<Output = ApiResult<()>> + Send {
        let h = self.clone();
        async move {
            let mut s = h.0.lock().unwrap();
            let mut next = s.mix.clone();
            f(&mut next)?;
            next.validate(4, 96).map_err(bad)?;
            s.mix = next;
            let s = &mut *s;
            s.players.sync(&s.mix, &mut s.sink);
            Ok(())
        }
    }

    fn settle(&self) -> impl Future<Output = ()> + Send {
        let h = self.clone();
        async move {
            let mut s = h.0.lock().unwrap();
            let s = &mut *s;
            s.sink.run(1);
            s.players.tick(&s.mix, &mut s.sink);
            s.sink.run(1);
        }
    }
}

async fn call(h: &TestHost, method: &str, uri: &str, body: Body) -> (StatusCode, Value) {
    let app =
        routes::<TestHost>(h.0.lock().unwrap().players.pool.limit_bytes()).with_state(h.clone());
    let resp = app
        .oneshot(
            Request::builder()
                .method(method)
                .uri(uri)
                .body(body)
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

async fn json_call(h: &TestHost, method: &str, uri: &str, body: Value) -> (StatusCode, Value) {
    call(h, method, uri, Body::from(body.to_string())).await
}

/// A stereo WAV of `secs` seconds at 44.1 kHz.
fn wav(secs: f64) -> Vec<u8> {
    let frames = (44_100.0 * secs) as usize;
    let s = sine(44_100, 440.0, frames, 0.25);
    let inter: Vec<f32> = s.iter().flat_map(|x| [*x, *x]).collect();
    wav16(44_100, 2, &inter)
}

async fn upload(h: &TestHost, bytes: Vec<u8>, query: &str) -> (StatusCode, Value) {
    call(
        h,
        "POST",
        &format!("/api/v1/pool/clips{query}"),
        Body::from(bytes),
    )
    .await
}

#[tokio::test]
async fn pool_endpoints() {
    let h = TestHost::new(64 << 20);
    // Upload: 201 with the clip.
    let (st, c) = upload(&h, wav(1.0), "?filename=opener.wav").await;
    assert_eq!(st, StatusCode::CREATED, "{c}");
    assert_eq!(c["id"], "c-1");
    assert_eq!(c["name"], "opener");
    assert_eq!(c["channels"], 2);
    assert_eq!(c["length_samples"], 48_000);
    assert_eq!(c["out_samples"], 48_000);
    assert_eq!(c["loop_samples"], 0);
    assert_eq!(
        c["source"],
        json!({"filename": "opener.wav", "format": "wav", "rate": 44_100, "channels": 2})
    );
    assert_eq!(c["fade_curve"], "linear");
    assert_eq!(c["loop"], false);
    assert_eq!(c["end_action"], "stop");
    assert_eq!(c["colour"], Value::Null);
    assert_eq!(c["bytes"], 384_000);
    assert!(c["loudness"]["integrated_lufs"].as_f64().unwrap() < -10.0);
    // A name given; larger than axum's default body limit (2 MB).
    let (st, c2) = upload(&h, wav(13.0), "?name=Bed").await;
    assert_eq!(st, StatusCode::CREATED);
    assert_eq!(
        (c2["id"].as_str(), c2["name"].as_str()),
        (Some("c-2"), Some("Bed"))
    );
    // Refusals.
    assert_eq!(upload(&h, Vec::new(), "").await.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        upload(&h, b"definitely not audio".to_vec(), "").await.0,
        StatusCode::UNSUPPORTED_MEDIA_TYPE
    );
    let three = wav16(48_000, 3, &[0.1; 3 * 4800]);
    let (st, e) = upload(&h, three, "").await;
    assert_eq!(st, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert!(e["error"].as_str().unwrap().contains("3 channels"));
    // GET.
    let (st, p) = call(&h, "GET", "/api/v1/pool", Body::empty()).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(p["clips"].as_array().unwrap().len(), 2);
    assert_eq!(p["limit_bytes"], 64 << 20);
    assert_eq!(p["used_bytes"], 384_000 + 13 * 384_000);
    assert_eq!(
        call(&h, "GET", "/api/v1/pool/clips/c-1", Body::empty())
            .await
            .0,
        StatusCode::OK
    );
    assert_eq!(
        call(&h, "GET", "/api/v1/pool/clips/c-9", Body::empty())
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    // PATCH.
    let (st, c) = json_call(
        &h,
        "PATCH",
        "/api/v1/pool/clips/c-1",
        json!({"in_samples": 480, "out_samples": 40_000, "fade_curve": "s-curve", "loop": true, "colour": "#00ff00", "tags": ["jingle"]}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{c}");
    assert_eq!(
        (c["in_samples"].as_u64(), c["loop_samples"].as_u64()),
        (Some(480), Some(480))
    );
    for bad in [
        json!({"in_samples": 40_000}),
        json!({"out_samples": 48_001}),
        json!({"loop_samples": 40_000}),
        json!({"fade_curve": "cubic"}),
        json!({"unknown": 1}),
    ] {
        assert_eq!(
            json_call(&h, "PATCH", "/api/v1/pool/clips/c-1", bad.clone())
                .await
                .0,
            StatusCode::BAD_REQUEST,
            "{bad}"
        );
    }
    assert_eq!(
        json_call(&h, "PATCH", "/api/v1/pool/clips/c-7", json!({"name": "x"}))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    // Normalise.
    let (st, c) = json_call(
        &h,
        "POST",
        "/api/v1/pool/clips/c-1/normalise",
        json!({"target_lufs": -23}),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let i = c["loudness"]["integrated_lufs"].as_f64().unwrap();
    assert!((c["gain_db"].as_f64().unwrap() - (-23.0 - i)).abs() < 0.051);
    let silent = wav16(48_000, 1, &[0.0; 4800]);
    let (_, s) = upload(&h, silent, "").await;
    assert_eq!(s["loudness"]["integrated_lufs"], Value::Null);
    assert_eq!(s["name"], "upload");
    let (st, _) = json_call(
        &h,
        "POST",
        "/api/v1/pool/clips/c-3/normalise",
        json!({"target_lufs": -23}),
    )
    .await;
    assert_eq!(st, StatusCode::CONFLICT);
    // Waveform.
    let (st, w) = call(&h, "GET", "/api/v1/pool/clips/c-1/waveform", Body::empty()).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(w["step_samples"], 480);
    assert_eq!(w["channels"], 2);
    assert_eq!(w["peaks"][0].as_array().unwrap().len(), 100);
    assert!((w["peaks"][0][50].as_f64().unwrap() - 0.25).abs() < 0.01);
    // Delete.
    assert_eq!(
        call(&h, "DELETE", "/api/v1/pool/clips/c-3", Body::empty())
            .await
            .0,
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        call(&h, "DELETE", "/api/v1/pool/clips/c-3", Body::empty())
            .await
            .0,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn the_pool_limit_answers_413() {
    let h = TestHost::new(1 << 20);
    assert_eq!(upload(&h, wav(1.0), "").await.0, StatusCode::CREATED);
    assert_eq!(
        upload(&h, wav(2.0), "").await.0,
        StatusCode::PAYLOAD_TOO_LARGE
    );
    // A body over the pool limit is refused before it is decoded.
    assert_eq!(
        upload(&h, wav(15.0), "").await.0,
        StatusCode::PAYLOAD_TOO_LARGE
    );
}

#[tokio::test]
async fn players_and_transport() {
    let h = TestHost::new(64 << 20);
    upload(&h, wav(1.0), "?filename=a.wav").await;
    // A new show has four players.
    let (st, p) = call(&h, "GET", "/api/v1/players", Body::empty()).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(p["players"].as_array().unwrap().len(), 4);
    assert_eq!(
        p["players"][0],
        json!({"id": "pl-1", "name": "Player 1", "clip": null, "state": "empty", "position_samples": 0,
               "remaining_samples": null, "loop": false, "load_mode": "cut", "crossfade_ms": 500.0, "underruns": 0})
    );
    // Count.
    assert_eq!(
        json_call(&h, "PUT", "/api/v1/players", json!({"count": 17}))
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    let (st, p) = json_call(&h, "PUT", "/api/v1/players", json!({"count": 6})).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(p["players"][5]["id"], "pl-6");
    assert_eq!(p["players"][5]["name"], "Player 6");
    // PATCH.
    let (st, p) = json_call(
        &h,
        "PATCH",
        "/api/v1/players/pl-2",
        json!({"name": "Bed", "load_mode": "crossfade", "crossfade_ms": 2000}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{p}");
    assert_eq!(
        (p["name"].as_str(), p["load_mode"].as_str()),
        (Some("Bed"), Some("crossfade"))
    );
    assert_eq!(
        json_call(&h, "PATCH", "/api/v1/players/pl-9", json!({"name": "x"}))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        json_call(
            &h,
            "PATCH",
            "/api/v1/players/pl-2",
            json!({"crossfade_ms": -1})
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );
    // Transport before a load: 409; unknown player or clip: 404.
    let post = |uri: &'static str, b: Value| {
        let h = h.clone();
        async move { json_call(&h, "POST", uri, b).await }
    };
    assert_eq!(
        post("/api/v1/players/pl-1/play", json!({})).await.0,
        StatusCode::CONFLICT
    );
    assert_eq!(
        post("/api/v1/players/pl-1/fade", json!({})).await.0,
        StatusCode::CONFLICT
    );
    assert_eq!(
        post("/api/v1/players/pl-1/cue", json!({"position_samples": 4}))
            .await
            .0,
        StatusCode::CONFLICT
    );
    assert_eq!(
        post("/api/v1/players/pl-9/play", json!({})).await.0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        post("/api/v1/players/pl-1/load", json!({"clip": "c-9"}))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        post("/api/v1/players/pl-1/jump", json!({})).await.0,
        StatusCode::NOT_FOUND
    );
    // Load: stopped at the in point.
    let (st, p) = post("/api/v1/players/pl-1/load", json!({"clip": "c-1"})).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        (p["state"].as_str(), p["clip"].as_str()),
        (Some("stopped"), Some("c-1"))
    );
    assert_eq!(
        (
            p["position_samples"].as_u64(),
            p["remaining_samples"].as_u64()
        ),
        (Some(0), Some(48_000))
    );
    assert_eq!(
        h.mix().players[0].clip.as_deref(),
        Some("c-1"),
        "the loaded clip is in the show"
    );
    // Play: two blocks after the command.
    let (_, p) = post("/api/v1/players/pl-1/play", Value::Null).await;
    assert_eq!(p["state"], "playing");
    assert_eq!(p["position_samples"], 2 * BLOCK);
    assert_eq!(p["remaining_samples"], 48_000 - 2 * BLOCK);
    // Pause (10 ms fade), resume, cue, stop.
    let (_, p) = post("/api/v1/players/pl-1/pause", json!({})).await;
    assert_eq!(p["state"], "paused", "the 10 ms fade is internal (D343)");
    h.run(5);
    let (_, p) = call(&h, "GET", "/api/v1/players/pl-1", Body::empty()).await;
    assert_eq!(p["state"], "paused");
    let paused_at = p["position_samples"].as_u64().unwrap();
    assert_eq!(paused_at, 2 * BLOCK as u64 + 480);
    let (_, p) = post(
        "/api/v1/players/pl-1/cue",
        json!({"position_samples": 24_000}),
    )
    .await;
    assert_eq!(
        (p["state"].as_str(), p["position_samples"].as_u64()),
        (Some("paused"), Some(24_000))
    );
    assert_eq!(
        post(
            "/api/v1/players/pl-1/cue",
            json!({"position_samples": 48_000})
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );
    let (_, p) = post("/api/v1/players/pl-1/play", json!({})).await;
    assert_eq!(
        (p["state"].as_str(), p["position_samples"].as_u64()),
        (Some("playing"), Some(24_000 + 2 * BLOCK as u64))
    );
    let (_, p) = post("/api/v1/players/pl-1/stop", json!({})).await;
    assert_eq!(
        (p["state"].as_str(), p["position_samples"].as_u64()),
        (Some("stopped"), Some(0))
    );
    // Loop, then the natural end without it.
    let (_, p) = post("/api/v1/players/pl-1/loop", json!({"on": true})).await;
    assert_eq!(p["loop"], true);
    post("/api/v1/players/pl-1/play", json!({})).await;
    h.run(1000);
    let (_, p) = call(&h, "GET", "/api/v1/players/pl-1", Body::empty()).await;
    assert_eq!(p["state"], "playing", "loops");
    post("/api/v1/players/pl-1/loop", json!({"on": false})).await;
    h.run(1000);
    let (_, p) = call(&h, "GET", "/api/v1/players/pl-1", Body::empty()).await;
    assert_eq!(
        (
            p["state"].as_str(),
            p["position_samples"].as_u64(),
            p["remaining_samples"].as_u64()
        ),
        (Some("stopped"), Some(48_000), Some(0))
    );
    // Play at the out point: from the in point.
    let (_, p) = post("/api/v1/players/pl-1/play", json!({})).await;
    assert_eq!(
        (p["state"].as_str(), p["position_samples"].as_u64()),
        (Some("playing"), Some(2 * BLOCK as u64))
    );
    // Fade: then stopped at the in point.
    let (_, p) = post("/api/v1/players/pl-1/fade", json!({"ms": 50})).await;
    assert_eq!(p["state"], "fading");
    h.run(40);
    h.run(2);
    let (_, p) = call(&h, "GET", "/api/v1/players/pl-1", Body::empty()).await;
    assert_eq!(
        (p["state"].as_str(), p["position_samples"].as_u64()),
        (Some("stopped"), Some(0))
    );
    // Removing players: one that plays or is patched → 409.
    post(
        "/api/v1/players/pl-6/load",
        json!({"clip": "c-1", "play": true}),
    )
    .await;
    assert_eq!(
        json_call(&h, "PUT", "/api/v1/players", json!({"count": 5}))
            .await
            .0,
        StatusCode::CONFLICT
    );
    post("/api/v1/players/pl-6/stop", json!({})).await;
    let (st, p) = json_call(&h, "PUT", "/api/v1/players", json!({"count": 5})).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(p["players"].as_array().unwrap().len(), 5);
    {
        let mut s = h.0.lock().unwrap();
        let mut strip = crate::mix::model::Strip::new("jingles", crate::mix::Format::Stereo);
        strip.patch = vec![
            Some(crate::mix::model::Patch::Player(
                crate::mix::model::PlayerPoint {
                    player: "pl-5".into(),
                    channel: 1,
                },
            )),
            Some(crate::mix::model::Patch::Player(
                crate::mix::model::PlayerPoint {
                    player: "pl-5".into(),
                    channel: 2,
                },
            )),
        ];
        s.mix.strips.push(strip);
        assert_eq!(s.mix.validate(4, 96), Ok(()));
    }
    assert_eq!(
        json_call(&h, "PUT", "/api/v1/players", json!({"count": 4}))
            .await
            .0,
        StatusCode::CONFLICT
    );
    // Unload.
    let (_, p) = post("/api/v1/players/pl-1/unload", json!({})).await;
    assert_eq!(
        (p["state"].as_str(), p["clip"].clone()),
        (Some("empty"), Value::Null)
    );
    assert_eq!(h.mix().players[0].clip, None);
}

#[tokio::test]
async fn delete_and_carts() {
    let h = TestHost::new(64 << 20);
    upload(&h, wav(1.0), "").await;
    upload(&h, wav(1.0), "").await;
    upload(&h, wav(1.0), "").await;
    // Carts: unknown clip or player → 400.
    let page = |keys: Value| json!({"pages": [{"id": "p-1", "name": "Jingles", "player": "pl-1", "keys": keys}]});
    assert_eq!(
        json_call(
            &h,
            "PUT",
            "/api/v1/carts",
            page(json!([{"clip": "c-9", "player": null}]))
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        json_call(
            &h,
            "PUT",
            "/api/v1/carts",
            page(json!([{"clip": "c-1", "player": "pl-9"}]))
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );
    let (st, c) = json_call(
        &h,
        "PUT",
        "/api/v1/carts",
        page(json!([{"clip": "c-1", "player": null}, null, {"clip": "c-2", "player": "pl-2"}, {"clip": "c-3", "player": null}])),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{c}");
    assert_eq!(c["pages"][0]["keys"][1], Value::Null);
    let (_, got) = call(&h, "GET", "/api/v1/carts", Body::empty()).await;
    assert_eq!(got, c);
    // Play a key: on the page's player.
    let (st, p) = json_call(&h, "POST", "/api/v1/carts/p-1/keys/0/play", Value::Null).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        (p["id"].as_str(), p["clip"].as_str(), p["state"].as_str()),
        (Some("pl-1"), Some("c-1"), Some("playing"))
    );
    // Its own player.
    let (_, p) = json_call(&h, "POST", "/api/v1/carts/p-1/keys/2/play", Value::Null).await;
    assert_eq!(
        (p["id"].as_str(), p["state"].as_str()),
        (Some("pl-2"), Some("playing"))
    );
    // Again while it plays that very clip: stop.
    let (_, p) = json_call(&h, "POST", "/api/v1/carts/p-1/keys/0/play", Value::Null).await;
    assert_eq!(
        (p["id"].as_str(), p["state"].as_str()),
        (Some("pl-1"), Some("stopped"))
    );
    assert_eq!(
        json_call(&h, "POST", "/api/v1/carts/p-1/keys/1/play", Value::Null)
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        json_call(&h, "POST", "/api/v1/carts/p-9/keys/0/play", Value::Null)
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    // A clip that plays cannot be removed; loaded only, it is unloaded; its
    // cart keys become null.
    assert_eq!(
        call(&h, "DELETE", "/api/v1/pool/clips/c-2", Body::empty())
            .await
            .0,
        StatusCode::CONFLICT
    );
    assert_eq!(
        call(&h, "DELETE", "/api/v1/pool/clips/c-1", Body::empty())
            .await
            .0,
        StatusCode::NO_CONTENT
    );
    let (_, p) = call(&h, "GET", "/api/v1/players/pl-1", Body::empty()).await;
    assert_eq!(p["state"], "empty");
    let (_, c) = call(&h, "GET", "/api/v1/carts", Body::empty()).await;
    assert_eq!(c["pages"][0]["keys"][0], Value::Null);
    // End action next: key 3 (c-3) follows key 2 (c-2) on the page player.
    json_call(
        &h,
        "PATCH",
        "/api/v1/pool/clips/c-2",
        json!({"end_action": "next"}),
    )
    .await;
    json_call(&h, "POST", "/api/v1/players/pl-2/stop", json!({})).await;
    json_call(&h, "POST", "/api/v1/carts/p-1/keys/2/play", Value::Null).await;
    h.run(600);
    let (_, p) = call(&h, "GET", "/api/v1/players/pl-1", Body::empty()).await;
    assert_eq!(
        (p["clip"].as_str(), p["state"].as_str()),
        (Some("c-3"), Some("playing"))
    );
    let (_, p) = call(&h, "GET", "/api/v1/players/pl-2", Body::empty()).await;
    assert_eq!(p["state"], "stopped");
}

#[tokio::test]
async fn crossfade_load_while_playing() {
    let h = TestHost::new(64 << 20);
    upload(&h, wav(1.0), "").await;
    upload(&h, wav(1.0), "").await;
    json_call(
        &h,
        "PATCH",
        "/api/v1/players/pl-1",
        json!({"load_mode": "crossfade", "crossfade_ms": 100}),
    )
    .await;
    json_call(
        &h,
        "POST",
        "/api/v1/players/pl-1/load",
        json!({"clip": "c-1", "play": true}),
    )
    .await;
    h.run(10);
    let (_, p) = json_call(
        &h,
        "POST",
        "/api/v1/players/pl-1/load",
        json!({"clip": "c-2"}),
    )
    .await;
    // The new clip plays at once (the loop and play of a crossfade follow the
    // old one's playing).
    assert_eq!(
        (p["clip"].as_str(), p["state"].as_str()),
        (Some("c-2"), Some("playing"))
    );
}

/// Transport answers show the state the command leads to (D343): `pause`
/// reads paused during its 10 ms fade; a cue keeps a player stopped, paused
/// or playing, wherever it goes.
#[tokio::test]
async fn answers_show_the_state_a_command_leads_to() {
    let h = TestHost::new(64 << 20);
    upload(&h, wav(1.0), "?filename=a.wav").await;
    let post = |uri: &'static str, b: Value| {
        let h = h.clone();
        async move { json_call(&h, "POST", uri, b).await }
    };
    let state = |p: &Value| {
        (
            p["state"].as_str().map(str::to_owned),
            p["position_samples"].as_u64(),
        )
    };
    let s = |st: &str, pos: u64| (Some(st.to_owned()), Some(pos));
    post("/api/v1/players/pl-1/load", json!({"clip": "c-1"})).await;
    // Cue on a stopped player: stopped there (not paused), at the in point
    // and elsewhere.
    let (st, p) = post(
        "/api/v1/players/pl-1/cue",
        json!({"position_samples": 12_000}),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(state(&p), s("stopped", 12_000));
    let (_, p) = post("/api/v1/players/pl-1/cue", json!({"position_samples": 0})).await;
    assert_eq!(state(&p), s("stopped", 0));
    // Play from a cued position, then pause: paused at once, the position
    // settles where the fade ends (10 ms on) and reads paused all along.
    post(
        "/api/v1/players/pl-1/cue",
        json!({"position_samples": 6_000}),
    )
    .await;
    let (_, p) = post("/api/v1/players/pl-1/play", json!({})).await;
    assert_eq!(state(&p), s("playing", 6_000 + 2 * BLOCK as u64));
    // After the resume's 10 ms fade in (a pause during it turns back from
    // where it is).
    h.run(3);
    let (_, p) = post("/api/v1/players/pl-1/pause", json!({})).await;
    assert_eq!(p["state"], "paused");
    for _ in 0..6 {
        h.run(1);
        let (_, p) = call(&h, "GET", "/api/v1/players/pl-1", Body::empty()).await;
        assert_eq!(p["state"], "paused");
    }
    let (_, p) = call(&h, "GET", "/api/v1/players/pl-1", Body::empty()).await;
    let paused_at = 6_000 + 6 * BLOCK as u64 + 480;
    assert_eq!(state(&p), s("paused", paused_at));
    // Cue on a paused player: paused there, the in point too.
    let (_, p) = post("/api/v1/players/pl-1/cue", json!({"position_samples": 0})).await;
    assert_eq!(state(&p), s("paused", 0));
    let (_, p) = post(
        "/api/v1/players/pl-1/cue",
        json!({"position_samples": 30_000}),
    )
    .await;
    assert_eq!(state(&p), s("paused", 30_000));
    // Play during the pause's fade: playing on (the fade turns back).
    let (_, p) = post("/api/v1/players/pl-1/play", json!({})).await;
    assert_eq!(p["state"], "playing");
    let (_, p) = post("/api/v1/players/pl-1/pause", json!({})).await;
    assert_eq!(p["state"], "paused");
    let (_, p) = post("/api/v1/players/pl-1/play", json!({})).await;
    assert_eq!(p["state"], "playing");
    // Cue on a playing player: playing on from there.
    let (_, p) = post(
        "/api/v1/players/pl-1/cue",
        json!({"position_samples": 1_000}),
    )
    .await;
    assert_eq!(state(&p), s("playing", 1_000 + 2 * BLOCK as u64));
    // Stop, then a cue: stopped.
    post("/api/v1/players/pl-1/stop", json!({})).await;
    let (_, p) = post(
        "/api/v1/players/pl-1/cue",
        json!({"position_samples": 2_000}),
    )
    .await;
    assert_eq!(state(&p), s("stopped", 2_000));
    // Play from a stopped cue: from there.
    let (_, p) = post("/api/v1/players/pl-1/play", json!({})).await;
    assert_eq!(state(&p), s("playing", 2_000 + 2 * BLOCK as u64));
}
