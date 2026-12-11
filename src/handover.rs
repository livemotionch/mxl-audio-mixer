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
//! beyond it: input delays, AFV positions, solos, the players at a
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

/// What this mixer starts as, and its presence (mxl-handover's lock on
/// `MIXER_STATE_DIR/.mxl-handover.lock`; keep it for the whole run). Call it
/// first thing, before any flow is opened: a standby when `LM_HANDOVER=standby`
/// and another mixer runs here (it holds the presence lock, or writes any
/// flow in the output domain), else active (logged when standby was asked:
/// after a reboot, or when the other one is gone).
pub fn start(
    domain: &Path,
    state_dir: &Path,
) -> (mxl_handover::Handover, Option<mxl_handover::Presence>) {
    let asked = std::env::var(mxl_handover::ENV).is_ok_and(|v| v == "standby");
    let (handover, presence) = match mxl_handover::Handover::start(state_dir, domain) {
        Ok((h, p)) => (h, Some(p)),
        Err(e) => {
            tracing::warn!(
                "MIXER_STATE_DIR: no presence lock ({e}); a standby may not see this mixer"
            );
            let h = mxl_handover::Handover::active();
            (
                standby_if(
                    asked,
                    mxl_handover::any_writer(domain),
                    h,
                    "writes these flows",
                ),
                None,
            )
        }
    };
    let lm9 = standby_if(
        asked,
        lm9_present(state_dir),
        handover,
        "holds running.lock (1.7.3-lm.9)",
    );
    (lm9, presence)
}

/// A standby after all when asked and another mixer was seen another way.
fn standby_if(
    asked: bool,
    other: bool,
    h: mxl_handover::Handover,
    how: &str,
) -> mxl_handover::Handover {
    if asked && other && !h.is_standby() {
        tracing::info!("standby: another mixer {how}; taking over from it when told to");
        return mxl_handover::Handover::standby();
    }
    h
}

/// A 1.7.3-lm.9 mixer runs here: it holds its own presence lock (shared, on
/// `running.lock`), not the crate's, and may write no output flow.
fn lm9_present(state_dir: &Path) -> bool {
    use std::os::unix::io::AsRawFd;
    let Ok(f) = std::fs::File::open(state_dir.join("running.lock")) else {
        return false;
    };
    // SAFETY: a lock on our own descriptor, given up when it closes.
    unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) != 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standby_only_when_asked_and_another_mixer_runs() {
        use mxl_handover::Handover;
        assert!(!standby_if(false, true, Handover::active(), "").is_standby());
        assert!(!standby_if(true, false, Handover::active(), "").is_standby());
        assert!(standby_if(true, true, Handover::active(), "").is_standby());
        assert!(standby_if(true, false, Handover::standby(), "").is_standby());
    }

    #[test]
    fn an_lm9_mixer_is_seen_by_its_running_lock() {
        use std::os::unix::io::AsRawFd;
        let dir = tempfile::tempdir().unwrap();
        assert!(!lm9_present(dir.path()), "no lock file");
        // The crate's presence lock is another file.
        let (_ours, _) = mxl_handover::Presence::claim(dir.path()).unwrap();
        assert!(!lm9_present(dir.path()));
        let f = std::fs::File::create(dir.path().join("running.lock")).unwrap();
        assert_eq!(
            unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) },
            0
        );
        assert!(lm9_present(dir.path()));
        drop(f);
        assert!(!lm9_present(dir.path()));
    }

    /// 1.7.3-lm.10 hands over its TSL lamps (`live.tsl`); this version has no
    /// TSL and ignores them.
    #[test]
    fn a_snapshot_of_lm10_with_tsl_lamps_loads() {
        let v = serde_json::json!({
            "version": "1.7.3-lm.10",
            "block_samples": 96,
            "show": {"version": 1},
            "live": {
                "delays": [0],
                "afv": {"vox": 1.0},
                "tsl": {"3": {"screen": 0, "display": 3, "lh": 1, "rh": 0, "text": 0,
                              "label": "Cam 3", "age_s": 0.4}},
            }
        });
        let s: Snapshot = serde_json::from_value(v).unwrap();
        assert_eq!(s.live.afv.get("vox"), Some(&1.0));
        assert!(serde_json::to_value(&s.live).unwrap().get("tsl").is_none());
    }

    #[test]
    fn a_snapshot_round_trips() {
        let s = Snapshot {
            version: "1.7.3-lm.10".into(),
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
