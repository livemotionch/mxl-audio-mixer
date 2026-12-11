//! Updates without interruption: the audio mixer's side of mxl-handover (the
//! state machine, the routes and the control guard are the crate's;
//! lm-mxl-stack `docs/function-handover.md` is the contract).
//!
//! The grain is the DSP block: block n covers samples [n·B, (n+1)·B) of the
//! TAI clock (`MIXER_BLOCK_SAMPLES`, B), so the grain rate is 48 000 / B and
//! both mixers number the blocks alike. A mixer writes block n only while
//! `Handover::writes(n)` (`engine::dsp`); every output writes block n at the
//! same index in both, the block clock less its offset (read offset, its
//! inputs' delays, its path's look-ahead), which a standby must match before
//! it is ready. The one that hands over commits its last block's samples at
//! once, the other starts its commits with the next block: the two write an
//! output end to end, no sample twice, none left out.
//!
//! What is the mixer's: the snapshot a frozen mixer hands over (the show file
//! of `GET /api/v1/config/export`, with its IS-05 connections, and the state
//! beyond it: input delays, AFV positions, solos, TSL lamps, the players at a
//! sample clock), loading it into a standby (the audio pool read again from
//! disk), when something moves, registering.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::EngineCounters;
use crate::ops::App;

/// The running state beyond the show that a standby takes over.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Live {
    /// Each input's extra delay (samples): the outputs' index follows from it.
    pub delays: Vec<u32>,
    /// The inputs (from 0) the running mixer reads: the standby must too.
    #[serde(default)]
    pub running: Vec<usize>,
    /// Per published output, the block clock minus its index (samples).
    #[serde(default)]
    pub offsets: BTreeMap<String, u64>,
    /// The AFV positions (0 closed, 1 open) by strip.
    #[serde(default)]
    pub afv: BTreeMap<String, f32>,
    #[serde(default)]
    pub solo: BTreeMap<String, crate::mix::room::SoloKind>,
    #[serde(default)]
    pub listen_back: Option<crate::mix::room::Source>,
    /// The TSL lamps by tally index (the TSL port is the running mixer's).
    #[serde(default)]
    pub tsl: BTreeMap<u16, crate::tally::Lamps>,
    /// The sample clock (a block's start) the players' positions apply at.
    #[serde(default)]
    pub players_index: u64,
    #[serde(default)]
    pub players: Vec<crate::player::Live>,
}

/// What a frozen mixer hands to the standby.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    /// The running mixer's version, for the log.
    #[serde(default)]
    pub version: String,
    /// Its block size: the grain, so it must be the standby's.
    pub block_samples: u32,
    /// The show file (`GET /api/v1/config/export`): inputs, mix, connections.
    pub show: Value,
    pub live: Live,
}

/// The mixer as an mxl-handover function.
pub struct Mixer {
    app: App,
    counters: Arc<EngineCounters>,
}

impl Mixer {
    pub fn new(app: App) -> Self {
        let counters = app.control().engine.counters.clone();
        Self { app, counters }
    }
}

impl mxl_handover::Function for Mixer {
    fn version(&self) -> String {
        crate::ops::VERSION.to_string()
    }

    fn grain_index(&self) -> u64 {
        self.counters
            .block_index
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn grain_rate(&self) -> (u32, u32) {
        (crate::config::SAMPLE_RATE, self.app.config.block_samples)
    }

    fn busy(&self) -> bool {
        self.app.changes.try_lock().is_err() || self.app.control().handover_busy().is_some()
    }

    fn snapshot(&self, freeze: &dyn Fn()) -> Result<Value, mxl_handover::Busy> {
        // No change of the mix under way, none after the freeze: the change
        // lock is held from the check to the snapshot.
        let _changes = self
            .app
            .changes
            .try_lock()
            .map_err(|_| mxl_handover::Busy("a change of the mix is being applied".into()))?;
        let c = self.app.control();
        if let Some(why) = c.handover_busy() {
            return Err(mxl_handover::Busy(why));
        }
        // Frozen while the control lock is held: no command gets between the
        // state taken and the freeze.
        freeze();
        let s = Snapshot {
            version: crate::ops::VERSION.to_string(),
            block_samples: self.app.config.block_samples,
            show: crate::ops::show_json(&self.app.config, &c, &self.app.node),
            live: c.handover_live(),
        };
        drop(c);
        Ok(serde_json::to_value(s).unwrap_or(Value::Null))
    }

    async fn load(&self, snapshot: Value) -> Result<Vec<String>, String> {
        let app = &self.app;
        let s: Snapshot = serde_json::from_value(snapshot).map_err(|e| e.to_string())?;
        if s.block_samples != app.config.block_samples {
            return Err(format!(
                "the running mixer has {}-sample blocks, this one {} (MIXER_BLOCK_SAMPLES): the blocks are the grains, they must be the same",
                s.block_samples, app.config.block_samples
            ));
        }
        app.control().handover_prepare(&s.live);
        let answer = crate::ops::import_show(app, s.show)
            .await
            .map_err(|r| format!("the show was refused ({})", r.status()))?;
        let mut warnings = show_warnings(&answer);
        warnings.extend(app.control().handover_restore(&s.live));
        tracing::info!(
            "handover: the state of {} taken over",
            if s.version.is_empty() {
                "the running mixer"
            } else {
                &s.version
            }
        );
        Ok(warnings)
    }

    fn register(&self) {
        self.app.node.start_registration();
    }
}

/// The warnings in an import's answer (`ops::import_show`).
fn show_warnings(answer: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for c in answer["rejected_connections"]
        .as_array()
        .into_iter()
        .flatten()
    {
        out.push(format!(
            "connection of {}: {}",
            c["key"].as_str().unwrap_or("?"),
            c["reason"].as_str().unwrap_or("?")
        ));
    }
    for e in answer["output_errors"].as_array().into_iter().flatten() {
        out.push(e.as_str().unwrap_or_default().to_string());
    }
    out
}

/// The lock every running mixer holds (shared) on `running.lock` in its
/// state directory: a standby sees another mixer by it even when that one
/// publishes no output.
pub struct Presence(#[allow(dead_code)] std::fs::File);

impl Presence {
    /// Take the shared lock (kept until the process ends).
    pub fn take(state_dir: &Path) -> std::io::Result<Self> {
        use std::os::unix::io::AsRawFd;
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(state_dir.join(PRESENCE))?;
        // SAFETY: a lock on our own descriptor, given up when it closes.
        if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self(f))
    }
}

const PRESENCE: &str = "running.lock";

/// Another process holds the shared lock on `running.lock` in `state_dir`.
fn other_present(state_dir: &Path) -> bool {
    use std::os::unix::io::AsRawFd;
    let Ok(f) = std::fs::File::open(state_dir.join(PRESENCE)) else {
        return false;
    };
    // SAFETY: a lock on our own descriptor, given up when it closes.
    unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) != 0 }
}

/// An output flow of `domain` another process writes (libmxl writers hold a
/// shared lock on a flow's `data` file), if any.
fn other_writer(domain: &Path) -> Option<uuid::Uuid> {
    std::fs::read_dir(domain)
        .ok()?
        .flatten()
        .filter_map(|e| {
            e.file_name()
                .to_str()?
                .strip_suffix(".mxl-flow")?
                .parse::<uuid::Uuid>()
                .ok()
        })
        .find(|flow| mxl_handover::other_writer(domain, *flow))
}

/// What this mixer starts as, before it opens its output flows and takes
/// its presence lock: a standby when `LM_HANDOVER=standby` and another mixer
/// runs on the same output domain or state directory (it writes an output
/// flow, or holds the presence lock); else active (logged when standby was
/// asked: after a reboot, or when the other one is gone).
pub fn at_start(domain: &Path, state_dir: &Path) -> mxl_handover::Handover {
    let asked = std::env::var(mxl_handover::ENV).is_ok_and(|v| v == "standby");
    decide(asked, other_writer(domain), other_present(state_dir))
}

fn decide(asked: bool, writer: Option<uuid::Uuid>, present: bool) -> mxl_handover::Handover {
    if !asked {
        return mxl_handover::Handover::active();
    }
    match (writer, present) {
        (None, false) => {
            tracing::warn!(
                "{}=standby, but no other mixer runs on these flows: starting active",
                mxl_handover::ENV
            );
            mxl_handover::Handover::active()
        }
        (flow, _) => {
            tracing::info!(
                "standby: taking over from the mixer that runs here (flow {}) when told to",
                flow.map_or("none".to_string(), |f| f.to_string())
            );
            mxl_handover::Handover::standby()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standby_only_when_asked_and_another_mixer_runs() {
        let f = Some(uuid::Uuid::new_v4());
        assert!(!decide(false, f, true).is_standby());
        assert!(
            !decide(true, None, false).is_standby(),
            "nobody to take over from"
        );
        assert!(decide(true, f, false).is_standby(), "another writer");
        assert!(
            decide(true, None, true).is_standby(),
            "another mixer without outputs"
        );
    }

    #[test]
    fn the_presence_lock_is_seen_by_others_only() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!other_present(dir.path()), "no lock file");
        let held = Presence::take(dir.path()).unwrap();
        assert!(other_present(dir.path()));
        // A second mixer takes it too (shared).
        let second = Presence::take(dir.path()).unwrap();
        drop(held);
        assert!(other_present(dir.path()));
        drop(second);
        assert!(!other_present(dir.path()));
    }

    #[test]
    fn a_flow_with_another_writer_is_found() {
        use std::os::unix::io::AsRawFd;
        let dir = tempfile::tempdir().unwrap();
        let flow = uuid::Uuid::new_v4();
        let fdir = dir.path().join(format!("{flow}.mxl-flow"));
        std::fs::create_dir_all(&fdir).unwrap();
        std::fs::write(fdir.join("data"), b"x").unwrap();
        std::fs::write(dir.path().join("domain_def.json"), b"{}").unwrap();
        assert_eq!(other_writer(dir.path()), None);
        let f = std::fs::File::open(fdir.join("data")).unwrap();
        assert_eq!(
            unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) },
            0
        );
        assert_eq!(other_writer(dir.path()), Some(flow));
    }

    #[test]
    fn a_snapshot_round_trips() {
        let s = Snapshot {
            version: "1.7.3-lm.9".into(),
            block_samples: 96,
            show: serde_json::json!({"version": 1}),
            live: Live {
                delays: vec![0, 480],
                running: vec![0],
                offsets: [("main".to_string(), 576)].into(),
                afv: [("vox".to_string(), 1.0)].into(),
                players_index: 96_000,
                players: vec![crate::player::Live {
                    clip: Some("clip-1".into()),
                    state: crate::engine::player::PlayState::Playing,
                    position: 4800,
                    wrapped: true,
                    looping: true,
                    from_cart: Some(("page-1".into(), 2)),
                }],
                ..Live::default()
            },
        };
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["live"]["players"][0]["state"], "playing");
        assert_eq!(v["live"]["players"][0]["loop"], true);
        let back: Snapshot = serde_json::from_value(v).unwrap();
        assert_eq!(back.live.players, s.live.players);
        assert_eq!(back.live.offsets, s.live.offsets);
        // A snapshot without the optional parts (an older or leaner one).
        let lean: Snapshot = serde_json::from_value(serde_json::json!({
            "block_samples": 96, "show": {}, "live": {"delays": []}
        }))
        .unwrap();
        assert!(lean.live.players.is_empty() && lean.version.is_empty());
    }
}
