//! Tally over NMOS IS-07 (the Livemotion fork; lm-mxl-stack `docs/tally-is07.md`).
//!
//! Every input has two boolean IS-07 receivers, Program and Preview
//! ([`crate::nmos::tally_receiver`]). The stack connects them over IS-05 to the
//! IS-07 sources of the Source the input carries; [`nmos_events::EventsClient`]
//! subscribes and reports value and link per receiver key. This module keeps
//! what the mixer acts on:
//!
//! - **Program** (on air) opens a strip with audio-follows-video, **Preview**
//!   lights it green on the console.
//! - **Link lost** (no message for 12 s, or the WebSocket fails): the last state
//!   is held (D58, as for TSL) and shown as `link: "lost"`.
//! - **Deactivated** (IS-05 `master_enable: false`): off, `link: "none"`.
//! - **Re-activated to another source**: off until that source's state arrives
//!   (no stale value).
//!
//! A strip follows the tally of its input (the first input its active input set
//! reads) while one of that input's tally receivers is activated; its TSL
//! `tally_index` is then ignored ([`Path`]).

use std::collections::BTreeMap;
use std::time::SystemTime;

use nmos_events::{Link, SubscriptionState};
use serde::Serialize;
use uuid::Uuid;

use crate::mix::model::Strip;
use crate::nmos::{tally_of_key, TallyKind};
use crate::tally::Tally;

/// Where a strip's tally comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Path {
    /// The IS-07 receivers of the strip's input (activated).
    Is07,
    /// The TSL tally index of the strip (`tally_index`).
    Tsl,
    /// No tally.
    None,
}

/// The state of a tally link.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LinkState {
    Ok,
    Lost,
    None,
}

/// `tally_state` of a strip or input (`docs/tally-is07.md` §4.2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct TallyState {
    pub program: bool,
    pub preview: bool,
    pub link: LinkState,
    pub path: Path,
}

impl TallyState {
    pub const NONE: TallyState = TallyState {
        program: false,
        preview: false,
        link: LinkState::None,
        path: Path::None,
    };
}

/// One tally receiver: the value held, its link and source.
#[derive(Debug, Clone, Default, PartialEq)]
struct Held {
    link: Link,
    value: bool,
    source: Option<Uuid>,
    received: Option<SystemTime>,
}

impl Held {
    fn activated(&self) -> bool {
        self.link != Link::None
    }

    /// Apply a state of the client; true when value or link changed. The
    /// latency of a newly received state goes to `latency`.
    fn apply(&mut self, s: &SubscriptionState, latency: &mut Histogram) -> bool {
        let before = (self.link, self.value);
        if s.link == Link::None {
            *self = Held::default();
            return before != (self.link, self.value);
        }
        if s.source_id != self.source {
            // Another source (or the first activation): nothing of the old one.
            self.value = false;
            self.source = s.source_id;
            self.received = None;
        }
        if let Some(v) = s.value {
            self.value = v;
            if s.received.is_some() && s.received != self.received {
                self.received = s.received;
                if let Some(d) = s.latency() {
                    latency.observe(d.as_secs_f64());
                }
            }
        }
        // `value: None` with a link: no state yet (off) or the link was lost
        // (the last value is held, D58).
        self.link = s.link;
        before != (self.link, self.value)
    }
}

/// Upper bounds of the latency histogram's buckets, in seconds.
pub const LATENCY_BUCKETS_S: [f64; 12] = [
    0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56,
];

/// `tally_latency_seconds`: receipt − `creation_timestamp` of every state received.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Histogram {
    /// Per bucket of [`LATENCY_BUCKETS_S`], then +Inf; not cumulative.
    pub counts: [u64; LATENCY_BUCKETS_S.len() + 1],
    pub sum: f64,
    pub count: u64,
}

impl Histogram {
    pub fn observe(&mut self, seconds: f64) {
        let i = LATENCY_BUCKETS_S
            .iter()
            .position(|le| seconds <= *le)
            .unwrap_or(LATENCY_BUCKETS_S.len());
        self.counts[i] += 1;
        self.sum += seconds;
        self.count += 1;
    }

    /// Prometheus lines after the metric name: `_bucket{le="…"} n`, `_sum`, `_count`.
    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut cumulative = 0;
        for (i, le) in LATENCY_BUCKETS_S.iter().enumerate() {
            cumulative += self.counts[i];
            out.push(format!("_bucket{{le=\"{le}\"}} {cumulative}"));
        }
        cumulative += self.counts[LATENCY_BUCKETS_S.len()];
        out.push(format!("_bucket{{le=\"+Inf\"}} {cumulative}"));
        out.push(format!("_sum {}", self.sum));
        out.push(format!("_count {}", self.count));
        out
    }
}

/// The IS-07 tally of every input.
#[derive(Debug, Default)]
pub struct Is07Tally {
    /// By input number (from 1): Program, Preview.
    inputs: BTreeMap<usize, [Held; 2]>,
    pub latency: Histogram,
}

fn slot(kind: TallyKind) -> usize {
    match kind {
        TallyKind::Program => 0,
        TallyKind::Preview => 1,
    }
}

impl Is07Tally {
    /// A change of the receiver `key` (a key of [`crate::nmos::tally_key`]);
    /// true when an input's tally or link changed. Other keys are ignored.
    pub fn update(&mut self, key: &str, state: &SubscriptionState) -> bool {
        let Some((index, kind)) = tally_of_key(key) else {
            return false;
        };
        let input = index + 1;
        let held = self.inputs.entry(input).or_default();
        let changed = held[slot(kind)].apply(state, &mut self.latency);
        if held.iter().all(|h| *h == Held::default()) {
            self.inputs.remove(&input);
        }
        changed
    }

    /// True while one of `input`'s tally receivers is activated: the strips of
    /// the input follow it, not TSL.
    pub fn active(&self, input: usize) -> bool {
        self.inputs
            .get(&input)
            .is_some_and(|h| h.iter().any(Held::activated))
    }

    /// The tally of `input` (from 1), `None` while neither receiver is activated.
    /// The link is `lost` while an activated receiver's link is lost, else `ok`.
    pub fn state(&self, input: usize) -> Option<TallyState> {
        let h = self.inputs.get(&input).filter(|_| self.active(input))?;
        let lost = h.iter().any(|h| h.link == Link::Lost);
        Some(TallyState {
            program: h[0].value,
            preview: h[1].value,
            link: if lost { LinkState::Lost } else { LinkState::Ok },
            path: Path::Is07,
        })
    }

    /// Every input with an activated tally receiver.
    pub fn states(&self) -> BTreeMap<usize, TallyState> {
        self.inputs
            .keys()
            .filter_map(|i| Some((*i, self.state(*i)?)))
            .collect()
    }
}

/// The input (from 1) a strip's tally comes from: the first input its active
/// input set reads (B5); none for a strip of talkback mics or signals only.
pub fn strip_input(s: &Strip) -> Option<usize> {
    s.active_patch()
        .iter()
        .flatten()
        .find_map(|p| p.input())
        .map(|p| p.input)
}

/// The tally a strip follows and shows: its input's IS-07 tally while one of
/// that input's tally receivers is activated (TSL is then ignored), else its TSL
/// tally index, else none.
pub fn strip_tally(s: &Strip, is07: &Is07Tally, tsl: &Tally) -> TallyState {
    // A player strip has no tally (D333).
    if s.reads_player() {
        return TallyState::NONE;
    }
    if let Some(state) = strip_input(s).and_then(|i| is07.state(i)) {
        return state;
    }
    match s.tally_index {
        Some(i) => TallyState {
            program: tsl.on_air(i),
            preview: tsl.preview(i),
            link: if tsl.seen(i) {
                LinkState::Ok
            } else {
                LinkState::None
            },
            path: Path::Tsl,
        },
        None => TallyState::NONE,
    }
}

/// The AFV gain of a strip with AFV on: 1 while its tally is on air (Program),
/// its depth otherwise; `None` with AFV off. A lost IS-07 link keeps the held
/// Program (D58).
pub fn afv_gain(s: &Strip, tally: TallyState) -> Option<f32> {
    // AFV does not act on a player strip (D333).
    if s.reads_player() {
        return None;
    }
    let a = s.afv.filter(|a| a.enabled)?;
    Some(if tally.program {
        1.0
    } else {
        a.depth_db.gain() as f32
    })
}

/// The AFV target position of a strip with AFV on (D340): 1 while its tally
/// is on air (Program), the position of its depth otherwise; `None` with AFV
/// off. The gain is sin(p·π/2), so this is [`afv_gain`] as a position.
pub fn afv_position(s: &Strip, tally: TallyState) -> Option<f32> {
    // AFV does not act on a player strip (D333).
    if s.reads_player() {
        return None;
    }
    let a = s.afv.filter(|a| a.enabled)?;
    Some(if tally.program {
        1.0
    } else {
        a.closed_position()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmos_events::Timestamp;
    use std::time::Duration;

    fn source(n: u128) -> Option<Uuid> {
        Some(Uuid::from_u128(n))
    }

    fn st(link: Link, value: Option<bool>, src: Option<Uuid>) -> SubscriptionState {
        SubscriptionState {
            value,
            link,
            source_id: src,
            connection_uri: src.map(|_| "ws://192.0.2.1:7105/x-nmos/events/ws".into()),
            ..SubscriptionState::default()
        }
    }

    #[test]
    fn program_and_preview_map_to_the_input() {
        let mut t = Is07Tally::default();
        assert_eq!(t.state(3), None);
        assert!(!t.active(3));
        // Activated, no state yet: off, link ok, IS-07.
        assert!(t.update("in-3-tally-program", &st(Link::Ok, None, source(1))));
        assert!(t.active(3));
        let s = t.state(3).unwrap();
        assert_eq!(
            (s.program, s.preview, s.link, s.path),
            (false, false, LinkState::Ok, Path::Is07)
        );
        assert!(t.update("in-3-tally-program", &st(Link::Ok, Some(true), source(1))));
        assert!(t.update("in-3-tally-preview", &st(Link::Ok, Some(true), source(2))));
        let s = t.state(3).unwrap();
        assert!(s.program && s.preview);
        assert!(
            !t.update("in-3-tally-preview", &st(Link::Ok, Some(true), source(2))),
            "same state"
        );
        assert_eq!(t.states().keys().copied().collect::<Vec<_>>(), vec![3]);
        // Other keys are not tally.
        assert!(!t.update("in-3", &st(Link::Ok, Some(true), source(1))));
        assert!(!t.update("out-1", &st(Link::Ok, Some(true), source(1))));
    }

    #[test]
    fn a_lost_link_holds_the_last_state() {
        let mut t = Is07Tally::default();
        t.update("in-1-tally-program", &st(Link::Ok, Some(true), source(1)));
        // The client reports the value unknown while the link is lost.
        assert!(t.update("in-1-tally-program", &st(Link::Lost, None, source(1))));
        let s = t.state(1).unwrap();
        assert!(s.program, "held (D58)");
        assert_eq!(s.link, LinkState::Lost);
        // Back: the state the source sends again.
        t.update("in-1-tally-program", &st(Link::Ok, None, source(1)));
        assert!(
            t.state(1).unwrap().program,
            "still held until a state arrives"
        );
        t.update("in-1-tally-program", &st(Link::Ok, Some(false), source(1)));
        let s = t.state(1).unwrap();
        assert!(!s.program);
        assert_eq!(s.link, LinkState::Ok);
    }

    #[test]
    fn deactivation_is_off_and_another_source_starts_off() {
        let mut t = Is07Tally::default();
        t.update("in-2-tally-program", &st(Link::Ok, Some(true), source(1)));
        // Re-activated to another source: no stale value.
        t.update("in-2-tally-program", &st(Link::Ok, None, source(5)));
        assert!(!t.state(2).unwrap().program);
        t.update("in-2-tally-program", &st(Link::Ok, Some(true), source(5)));
        assert!(t.state(2).unwrap().program);
        // Deactivated: off, not IS-07 any more.
        assert!(t.update("in-2-tally-program", &SubscriptionState::default()));
        assert_eq!(t.state(2), None);
        assert!(!t.active(2));
        assert!(t.states().is_empty());
    }

    #[test]
    fn latency_per_received_state() {
        let mut t = Is07Tally::default();
        let now = SystemTime::now();
        let created = Timestamp::from_system_time(now - Duration::from_millis(3));
        let mut s = st(Link::Ok, Some(true), source(1));
        s.received = Some(now);
        s.creation_timestamp = Some(created);
        t.update("in-1-tally-program", &s);
        // The same state reported again (a link change) is not counted twice.
        t.update("in-1-tally-program", &s);
        assert_eq!(t.latency.count, 1);
        assert!((t.latency.sum - 0.003).abs() < 0.0005, "{}", t.latency.sum);
        let lines = t.latency.lines();
        assert!(lines.contains(&"_bucket{le=\"0.002\"} 0".to_string()));
        assert!(lines.contains(&"_bucket{le=\"0.005\"} 1".to_string()));
        assert!(lines.contains(&"_bucket{le=\"+Inf\"} 1".to_string()));
        assert!(lines.contains(&"_count 1".to_string()));
    }

    fn strip(input: usize) -> Strip {
        let mut s: Strip = serde_json::from_value(serde_json::json!({
            "id": "vox", "name": "Vox", "format": "mono",
            "patch": [{"input": input, "channel": 1}],
            "trim_db": 0.0, "polarity": [false], "fader_db": 0.0, "mute": false,
            "pan": 0.0, "width": 1.0
        }))
        .unwrap();
        s.tally_index = Some(7);
        s
    }

    fn tsl(lh: u8, rh: u8) -> Tally {
        let env = Default::default();
        let config = crate::config::load(&env).unwrap();
        let mut t = Tally::default();
        t.packet(&config, &crate::tally::encode(0, &[(7, lh, rh, "Cam 7")]));
        t
    }

    #[test]
    fn is07_takes_precedence_over_tsl_while_activated() {
        let s = strip(2);
        let mut is07 = Is07Tally::default();
        // No IS-07: the TSL index, on air.
        let t = strip_tally(&s, &is07, &tsl(1, 0));
        assert_eq!(
            (t.program, t.path, t.link),
            (true, Path::Tsl, LinkState::Ok)
        );
        assert_eq!(
            strip_tally(&s, &is07, &Tally::default()).link,
            LinkState::None
        );
        // Input 2's Program receiver activated, off: TSL on air is ignored.
        is07.update("in-2-tally-program", &st(Link::Ok, Some(false), source(1)));
        let t = strip_tally(&s, &is07, &tsl(1, 0));
        assert_eq!((t.program, t.path), (false, Path::Is07));
        // Preview only activated still makes IS-07 the path.
        let mut only_preview = Is07Tally::default();
        only_preview.update("in-2-tally-preview", &st(Link::Ok, Some(true), source(2)));
        let t = strip_tally(&s, &only_preview, &tsl(1, 0));
        assert_eq!((t.program, t.preview, t.path), (false, true, Path::Is07));
        // Another input's receivers do not touch this strip.
        let mut other = Is07Tally::default();
        other.update("in-3-tally-program", &st(Link::Ok, Some(true), source(1)));
        assert_eq!(strip_tally(&s, &other, &tsl(0, 2)).path, Path::Tsl);
        // Deactivated: back to TSL.
        is07.update("in-2-tally-program", &SubscriptionState::default());
        assert_eq!(strip_tally(&s, &is07, &tsl(1, 0)).path, Path::Tsl);
        // Neither: none.
        let mut bare = strip(2);
        bare.tally_index = None;
        assert_eq!(strip_tally(&bare, &is07, &tsl(1, 0)), TallyState::NONE);
    }

    #[test]
    fn a_strip_follows_its_active_input_set() {
        let mut s = strip(1);
        s.patch_b = vec![Some(crate::mix::model::Patch::Input(
            crate::mix::model::PatchPoint {
                input: 4,
                channel: 1,
            },
        ))];
        assert_eq!(strip_input(&s), Some(1));
        s.input_set = crate::mix::model::InputSet::B;
        assert_eq!(strip_input(&s), Some(4));
        s.patch_b = vec![None];
        assert_eq!(strip_input(&s), None);
    }

    #[test]
    fn a_lost_link_holds_the_strip_on_air() {
        let s = strip(1);
        let mut is07 = Is07Tally::default();
        is07.update("in-1-tally-program", &st(Link::Ok, Some(true), source(1)));
        is07.update("in-1-tally-program", &st(Link::Lost, None, source(1)));
        let t = strip_tally(&s, &is07, &tsl(0, 0));
        assert_eq!(
            (t.program, t.link, t.path),
            (true, LinkState::Lost, Path::Is07)
        );
    }
}
