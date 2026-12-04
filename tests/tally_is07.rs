//! Tally over IS-07 (Livemotion fork; lm-mxl-stack `docs/tally-is07.md` §7.1)
//! against the mixer's own NMOS node: an `nmos_events::EventSources` fake source,
//! the input's tally receiver activated over IS-05 as the stack does (§4.2.1),
//! the state arrives, AFV opens; the source goes away → link lost, the strip
//! holds; deactivated → off, back to TSL.

use std::collections::HashMap;
use std::time::Duration;

use mxl_audio_mixer::inputs::InputConfig;
use mxl_audio_mixer::mix::model::Strip;
use mxl_audio_mixer::nmos::{self, TallyKind};
use mxl_audio_mixer::tally::Tally;
use mxl_audio_mixer::tally_is07::{afv_gain, strip_tally, Is07Tally, LinkState, Path};
use mxl_nmos::ResourceType;
use nmos_events::{BooleanSource, ClientConfig, EventSources, EventsClient};
use serde_json::{json, Value};
use uuid::Uuid;

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// The fake source: Program of "Cam 1" on its own port, as the orchestrator
/// serves it (Events API and WebSocket).
struct FakeSource {
    sources: EventSources,
    id: Uuid,
    port: u16,
    task: tokio::task::JoinHandle<()>,
}

async fn fake_source(port: u16, value: bool) -> FakeSource {
    let sources = EventSources::new();
    let id = Uuid::parse_str("0c0ffee0-0000-4000-8000-000000000002").unwrap();
    sources.insert(BooleanSource::new(id, "Cam 1 Program").value(value));
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .unwrap();
    let router = sources.router();
    let task = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    FakeSource {
        sources,
        id,
        port,
        task,
    }
}

/// The orchestrator's PATCH of a tally receiver's `staged` (§4.2.1).
fn connect(source: &FakeSource) -> Value {
    let host = format!("127.0.0.1:{}", source.port);
    json!({
        "sender_id": Uuid::parse_str("5e0de5e0-0000-4000-8000-000000000001").unwrap().to_string(),
        "master_enable": true,
        "activation": {"mode": "activate_immediate"},
        "transport_params": [{
            "connection_uri": format!("ws://{host}/x-nmos/events/ws"),
            "connection_authorization": false,
            "ext_is_07_source_id": source.id.to_string(),
            "ext_is_07_rest_api_url": format!("http://{host}/x-nmos/events/v1.0/sources/{}/", source.id),
        }]
    })
}

fn disconnect() -> Value {
    json!({"sender_id": null, "master_enable": false, "activation": {"mode": "activate_immediate"}})
}

fn strip() -> Strip {
    serde_json::from_value(json!({
        "id": "vox", "name": "Vox", "format": "mono",
        "patch": [{"input": 2, "channel": 1}],
        "trim_db": 0.0, "polarity": [false], "fader_db": 0.0, "mute": false,
        "pan": 0.0, "width": 1.0, "tally_index": 7,
        "afv": {"enabled": true, "depth_db": "-inf", "fade_in_ms": 0, "fade_out_ms": 0}
    }))
    .unwrap()
}

/// Feed the client's changes into an [`Is07Tally`] until `pred` holds.
async fn until(
    changes: &mut tokio::sync::broadcast::Receiver<(String, nmos_events::SubscriptionState)>,
    tally: &mut Is07Tally,
    what: &str,
    secs: u64,
    pred: impl Fn(&Is07Tally) -> bool,
) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(secs);
    while !pred(tally) {
        match tokio::time::timeout_at(deadline, changes.recv()).await {
            Ok(Ok((key, state))) => {
                tally.update(&key, &state);
            }
            Ok(Err(e)) => panic!("changes: {e}"),
            Err(_) => panic!("timed out waiting for {what}: {:?}", tally.states()),
        }
    }
}

#[tokio::test]
async fn activate_over_is05_state_arrives_afv_opens_lost_holds() {
    let nmos_port = free_port();
    let env: HashMap<String, String> = [
        ("NMOS_PORT", nmos_port.to_string()),
        ("NMOS_HOST_ADDRESS", "192.0.2.10".to_string()),
        ("NMOS_SEED", "it-tally-is07".to_string()),
        ("MIXER_INPUT_FLOWS", "2".to_string()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let config = mxl_audio_mixer::config::load(&env).unwrap();
    let inputs: Vec<InputConfig> = (0..2).map(InputConfig::default_for).collect();
    let (routes, _routes_rx) = tokio::sync::mpsc::unbounded_channel();
    let dir = tempfile::tempdir().unwrap();
    // A short link timeout, so a lost source shows within the test.
    let client = EventsClient::with_config(ClientConfig {
        link_timeout: Duration::from_secs(2),
        backoff_min: Duration::from_millis(200),
        backoff_max: Duration::from_millis(500),
        connect_timeout: Duration::from_secs(1),
        ..ClientConfig::default()
    });
    let mut changes = client.changes();
    let node = nmos::build(
        &config,
        &inputs,
        routes,
        dir.path().join("connections.json"),
        std::sync::Arc::default(),
        client.clone(),
    )
    .unwrap();
    let server = node.bind(([127, 0, 0, 1], nmos_port).into()).await.unwrap();
    tokio::spawn(server.run());
    let base = format!("http://127.0.0.1:{nmos_port}");
    let http = reqwest::Client::new();

    // The receivers as registered.
    let program_id = node.resource_id(
        ResourceType::Receiver,
        &nmos::tally_key(1, TallyKind::Program),
    );
    let preview_id = node.resource_id(
        ResourceType::Receiver,
        &nmos::tally_key(1, TallyKind::Preview),
    );
    let doc: Value = http
        .get(format!("{base}/x-nmos/node/v1.3/receivers/{program_id}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(doc["label"], "Input 2 Tally Program");
    assert_eq!(doc["description"], "MXL audio input 2 Tally Program");
    assert_eq!(doc["transport"], "urn:x-nmos:transport:websocket");
    assert_eq!(doc["format"], "urn:x-nmos:format:data");
    assert_eq!(
        doc["caps"],
        json!({"media_types": ["application/json"], "event_types": ["boolean"]})
    );
    let doc: Value = http
        .get(format!("{base}/x-nmos/node/v1.3/receivers/{preview_id}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(doc["description"], "MXL audio input 2 Tally Preview");
    let constraints: Value = http
        .get(format!(
            "{base}/x-nmos/connection/v1.2/single/receivers/{program_id}/constraints"
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let mut keys: Vec<&String> = constraints[0].as_object().unwrap().keys().collect();
    keys.sort();
    assert_eq!(
        keys,
        [
            "connection_authorization",
            "connection_uri",
            "ext_is_07_rest_api_url",
            "ext_is_07_source_id"
        ]
    );

    let s = strip();
    let mut tsl = Tally::default();
    let tsl_config = mxl_audio_mixer::config::load(&HashMap::new()).unwrap();
    tsl.packet(
        &tsl_config,
        &mxl_audio_mixer::tally::encode(0, &[(7, 1, 0, "")]),
    );
    let mut tally = Is07Tally::default();
    // Before: TSL index 7 on air opens the strip.
    assert_eq!(strip_tally(&s, &tally, &tsl).path, Path::Tsl);
    assert_eq!(afv_gain(&s, strip_tally(&s, &tally, &tsl)), Some(1.0));

    // 1. Activate over IS-05: the state arrives (late join), IS-07 takes over.
    let source_port = free_port();
    let source = fake_source(source_port, false).await;
    let staged = format!("{base}/x-nmos/connection/v1.2/single/receivers/{program_id}/staged");
    let r = http
        .patch(&staged)
        .json(&connect(&source))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    until(&mut changes, &mut tally, "link ok", 10, |t| {
        t.state(2).is_some_and(|s| s.link == LinkState::Ok)
    })
    .await;
    let t = strip_tally(&s, &tally, &tsl);
    assert_eq!((t.program, t.path), (false, Path::Is07), "TSL is ignored");
    assert_eq!(afv_gain(&s, t), Some(0.0), "closed: Program off");

    // 2. Program on: AFV opens.
    source.sources.set(source.id, true).unwrap();
    until(&mut changes, &mut tally, "program", 5, |t| {
        t.state(2).is_some_and(|s| s.program)
    })
    .await;
    assert_eq!(afv_gain(&s, strip_tally(&s, &tally, &tsl)), Some(1.0));
    assert!(tally.latency.count >= 1, "latency observed");

    // 4. The source goes away: link lost, the strip holds (D58).
    source.sources.close_connections();
    source.task.abort();
    until(&mut changes, &mut tally, "link lost", 10, |t| {
        t.state(2).is_some_and(|s| s.link == LinkState::Lost)
    })
    .await;
    let t = strip_tally(&s, &tally, &tsl);
    assert!(t.program, "held");
    assert_eq!(afv_gain(&s, t), Some(1.0));
    // It comes back with Program off: the new state.
    let source = fake_source(source_port, false).await;
    until(&mut changes, &mut tally, "back", 10, |t| {
        t.state(2)
            .is_some_and(|s| s.link == LinkState::Ok && !s.program)
    })
    .await;

    // 5. Deactivate: off, link none, back to TSL.
    let r = http
        .patch(&staged)
        .json(&disconnect())
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    until(&mut changes, &mut tally, "deactivated", 5, |t| {
        t.state(2).is_none()
    })
    .await;
    assert_eq!(strip_tally(&s, &tally, &tsl).path, Path::Tsl);
    drop(source);
}
