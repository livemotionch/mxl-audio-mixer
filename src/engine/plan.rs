//! Execution plans (§2) and their executor.
//!
//! A plan is a list of steps over numbered block buffers, compiled on the control
//! side and swapped in at a block boundary. Its nodes hold the smoothed parameter
//! values (gains, panner matrices); a node that exists in the old and the new plan
//! with the same wiring keeps its current values (`carry`), a new node starts at
//! zero and ramps to its target, so a swap neither clicks nor disturbs unrelated
//! paths. Parameter messages address nodes by a stable [`NodeId`].

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

pub use super::proc::{NodeMeter, Processor, MAX_CH};

/// Values per node: the widest format's channels (12), a 2 × 2 panner, or a
/// surround panner's matrix (stereo into 7.1.4: 24, A10).
pub const MAX_NODE_VALUES: usize = 24;

/// Stable id of a node across plans (assigned by the compiler per node key).
pub type NodeId = u32;

/// A run of entries in `Plan::indices` or `Plan::coefficients`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub start: u32,
    pub len: u32,
}

impl Span {
    fn range(self) -> std::ops::Range<usize> {
        self.start as usize..(self.start + self.len) as usize
    }
}

/// Smoothed values of one node.
#[derive(Debug, Clone)]
pub struct Node {
    pub id: NodeId,
    len: usize,
    cur: [f32; MAX_NODE_VALUES],
    target: [f32; MAX_NODE_VALUES],
    step: [f32; MAX_NODE_VALUES],
    left: u32,
    /// An equal-power position node (audio-follows-video, D340): its value 0 is
    /// a position p in [0, 1] that ramps linearly; the gain it gives is
    /// [`equal_power`]`(p)`. A plan swap carries its whole state (a fade in
    /// progress goes on at its speed).
    pub curve: bool,
}

/// [`Step::SendCurve`] without a position node.
pub const NO_CURVE: u32 = u32::MAX;

/// The equal-power gain of position `p` (0 closed at −∞, 1 open): sin(p·π/2).
#[inline]
pub fn equal_power(p: f32) -> f32 {
    (p.clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2).sin()
}

/// The position of gain `g` (the inverse of [`equal_power`]): asin(g)/(π/2).
pub fn position_of_gain(g: f64) -> f64 {
    if g <= 0.0 {
        0.0
    } else {
        g.min(1.0).asin() / std::f64::consts::FRAC_PI_2
    }
}

impl Node {
    /// A node at zero, ramping to `values` over `ramp` samples.
    pub fn new(id: NodeId, values: &[f32], ramp: u32) -> Self {
        let mut node = Self {
            id,
            len: values.len().min(MAX_NODE_VALUES),
            cur: [0.0; MAX_NODE_VALUES],
            target: [0.0; MAX_NODE_VALUES],
            step: [0.0; MAX_NODE_VALUES],
            left: 0,
            curve: false,
        };
        node.set(values, ramp);
        node
    }

    /// Ramp to `values` at a speed: `full` samples for the whole way (a
    /// distance of 1 in value 0), so the ramp takes its share of it.
    pub fn set_speed(&mut self, values: &[f32], full: u32) {
        let distance = values
            .first()
            .map_or(0.0, |v| (v - self.cur[0]).abs().min(1.0));
        let ramp = (distance as f64 * full as f64).round() as u32;
        self.set(values, ramp);
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn target(&self) -> &[f32] {
        &self.target[..self.len]
    }

    pub fn current(&self) -> &[f32] {
        &self.cur[..self.len]
    }

    /// Ramp linearly to `values` over `ramp` samples (0: at once).
    pub fn set(&mut self, values: &[f32], ramp: u32) {
        let n = self.len.min(values.len());
        self.target[..n].copy_from_slice(&values[..n]);
        if ramp == 0 {
            self.cur = self.target;
            self.left = 0;
            return;
        }
        for i in 0..self.len {
            self.step[i] = (self.target[i] - self.cur[i]) / ramp as f32;
        }
        self.left = ramp;
    }

    /// Value `i` at sample `k` of the coming block.
    #[inline]
    fn at(&self, i: usize, k: usize) -> f32 {
        if (k as u32) < self.left {
            self.cur[i] + self.step[i] * (k + 1) as f32
        } else {
            self.target[i]
        }
    }

    fn ramping(&self) -> bool {
        self.left > 0
    }

    fn finish_block(&mut self, block: usize) {
        if self.left == 0 {
            return;
        }
        let n = (block as u32).min(self.left);
        self.left -= n;
        if self.left == 0 {
            self.cur = self.target;
        } else {
            for i in 0..self.len {
                self.cur[i] += self.step[i] * n as f32;
            }
        }
    }
}

/// One step of a plan. Buffer lists are spans of `Plan::indices`.
#[derive(Debug, Clone, Copy)]
pub enum Step {
    /// `dst` ← channel `channel` of input `input` (silence when it has none).
    Patch { input: u32, channel: u32, dst: u32 },
    /// `dst[c]` ← `src[c]` × node value `c`.
    Gain { node: u32, src: Span, dst: Span },
    /// `dst[d]` ← Σ `src[s]` × node value `d · src.len + s` (a panner).
    Matrix { node: u32, src: Span, dst: Span },
    /// `dst[d]` ← 0.
    Clear { dst: Span },
    /// `dst[d]` += node value 0 × Σ `src[s]` × coefficient `d · src.len + s`
    /// (a send with its width mapping).
    Send {
        node: u32,
        src: Span,
        dst: Span,
        coefficients: Span,
    },
    /// `dst[c]` ← `src[c]` × [`equal_power`] of position node `node`'s value 0
    /// (audio-follows-video). Leaves the node as it is: [`Step::Advance`]
    /// moves it on, once per block, after every step that reads it.
    CurveGain { node: u32, src: Span, dst: Span },
    /// [`Step::Send`] × [`equal_power`] of position node `curve`'s value 0 (a
    /// send that follows its strip's AFV), or × 1 with `curve` [`NO_CURVE`].
    /// Advances neither node: a [`Step::Advance`] of `node` follows the send's
    /// last step, so a send in several parts (a wide strip's surround columns)
    /// moves its ramp on once per block (D348).
    SendCurve {
        node: u32,
        curve: u32,
        src: Span,
        dst: Span,
        coefficients: Span,
    },
    /// Move node `node`'s ramp on by one block (a position node, read by
    /// [`Step::CurveGain`] and [`Step::SendCurve`]).
    Advance { node: u32 },
    /// `src` to the meters (peak, true peak, energy, PPM, correlation of meter
    /// channels `slot …`), measured on the meter thread (`engine::meter`).
    Meter { src: Span, slot: u32 },
    /// `src` to output slot `slot`.
    Output { src: Span, slot: u32 },
    /// `dst` ← processor `proc` applied to `src`, keyed by `key` (empty: none).
    Process {
        proc: u32,
        src: Span,
        dst: Span,
        key: Span,
    },
    /// `dst` ← the block processor `proc` (a hold) took last time.
    HoldOut { proc: u32, dst: Span },
    /// Processor `proc` (a hold) takes `src` for the next block.
    HoldIn { proc: u32, src: Span },
    /// `src` to loudness meter `slot`.
    Loudness { src: Span, slot: u32 },
    /// The first two channels of `src` to the analyser (spectrum, goniometer).
    Analyse { src: Span },
    /// A stereo `src` to stream slot `slot` (a monitor heard in the browser).
    Stream { src: Span, slot: u32 },
    /// `src`'s channels to VAD tap slot `slot` (§8.1).
    Vad { src: Span, slot: u32 },
}

impl Step {
    pub fn kind(&self) -> &'static str {
        match self {
            Step::Patch { .. } => "patch",
            Step::Gain { .. } => "gain",
            Step::Matrix { .. } => "pan",
            Step::Clear { .. } => "clear",
            Step::Send { .. } | Step::SendCurve { .. } => "send",
            Step::CurveGain { .. } => "gain",
            Step::Advance { .. } => "advance",
            Step::Meter { .. } => "meter",
            Step::Output { .. } => "output",
            Step::Process { .. } => "process",
            Step::HoldOut { .. } | Step::HoldIn { .. } => "hold",
            Step::Loudness { .. } => "loudness",
            Step::Analyse { .. } => "analyse",
            Step::Stream { .. } => "stream",
            Step::Vad { .. } => "vad",
        }
    }
}

/// One meter channel, written by the DSP thread only.
#[derive(Default)]
pub struct MeterChannel {
    /// Largest |sample| since the control side last took it (f32 bits).
    pub peak: AtomicU32,
    /// Running sum of squares (f64 bits) and its sample count.
    pub energy: AtomicU64,
    pub samples: AtomicU64,
    /// Largest true peak since the control side last took it (f32 bits).
    pub true_peak: AtomicU32,
    /// First channel of a signal with two or more: running sum of channel 1 ×
    /// channel 2 (f64 bits), for the phase correlation.
    pub cross: AtomicU64,
    /// PPM detectors (Type I, Type II): their level (f32 bits, the DSP thread's
    /// state) and the largest level since the control side last took it.
    pub ppm: [AtomicU32; 2],
    pub ppm_max: [AtomicU32; 2],
}

pub struct MeterBank {
    pub channels: Vec<MeterChannel>,
    pub ppm: [crate::dsp::ppm::Ballistics; 2],
    /// The inserts' round-trip probes (C4): pairs of meter slots.
    pub probes: Vec<super::roundtrip::Probe>,
}

impl MeterBank {
    pub fn new(channels: usize) -> Self {
        use crate::dsp::ppm::Ballistics;
        Self {
            channels: (0..channels).map(|_| MeterChannel::default()).collect(),
            ppm: [Ballistics::type_i(), Ballistics::type_ii()],
            probes: Vec::new(),
        }
    }
}

/// A compiled plan.
pub struct Plan {
    pub block: usize,
    /// Unique per plan: the meter thread finds its meter bank by it.
    pub generation: u32,
    buffers: Vec<f32>,
    /// One block of per-sample gains (position nodes' curves), so that the
    /// executor never allocates.
    scratch: Vec<f32>,
    indices: Vec<u32>,
    coefficients: Vec<f32>,
    pub steps: Vec<Step>,
    pub nodes: Vec<Node>,
    /// `(id, node index)` sorted by id.
    lookup: Vec<(NodeId, u32)>,
    /// `(new node, old node)`: values carried over from the previous plan.
    pub carry: Vec<(u32, u32)>,
    pub meters: Arc<MeterBank>,
    pub procs: Vec<Processor>,
    /// `(id, processor index)` sorted by id.
    proc_lookup: Vec<(NodeId, u32)>,
    /// `(new processor, old processor)`: state carried over from the previous plan.
    pub proc_carry: Vec<(u32, u32)>,
    pub node_meters: Arc<[NodeMeter]>,
    /// Per output slot: the engine inputs whose samples reach it (sorted). The
    /// DSP thread labels the slot's samples with the read time of the latest of
    /// them, so an output keeps its inputs' MXL timestamps (1.5.1).
    pub output_sources: Vec<Vec<u16>>,
    /// Per output slot: the processing latency (look-ahead) of its path in
    /// samples, taken off the output's index as well.
    pub output_latency: Vec<u32>,
}

/// Builds a plan on the control side.
pub struct PlanBuilder {
    plan: Plan,
    buffers: u32,
    meters: u32,
    node_meters: usize,
    probes: Vec<(u32, u32)>,
}

impl PlanBuilder {
    pub fn new(block: usize) -> Self {
        Self {
            plan: Plan {
                block,
                generation: 0,
                buffers: Vec::new(),
                scratch: Vec::new(),
                indices: Vec::new(),
                coefficients: Vec::new(),
                steps: Vec::new(),
                nodes: Vec::new(),
                lookup: Vec::new(),
                carry: Vec::new(),
                meters: Arc::new(MeterBank::new(0)),
                procs: Vec::new(),
                proc_lookup: Vec::new(),
                proc_carry: Vec::new(),
                node_meters: Arc::new([]),
                output_sources: Vec::new(),
                output_latency: Vec::new(),
            },
            buffers: 0,
            meters: 0,
            node_meters: 0,
            probes: Vec::new(),
        }
    }

    /// Add a processor; returns its index.
    pub fn processor(&mut self, p: Processor) -> u32 {
        self.plan.procs.push(p);
        (self.plan.procs.len() - 1) as u32
    }

    /// A node meter slot.
    pub fn node_meter(&mut self) -> usize {
        self.node_meters += 1;
        self.node_meters - 1
    }

    pub fn block(&self) -> usize {
        self.plan.block
    }

    /// `n` new buffers.
    pub fn buffers(&mut self, n: usize) -> Span {
        let start = self.plan.indices.len() as u32;
        for _ in 0..n {
            self.plan.indices.push(self.buffers);
            self.buffers += 1;
        }
        Span {
            start,
            len: n as u32,
        }
    }

    /// The first `n` buffers of `span`.
    pub fn first(&self, span: Span, n: usize) -> Span {
        Span {
            start: span.start,
            len: (n as u32).min(span.len),
        }
    }

    /// A buffer id of `span`.
    pub fn buffer(&self, span: Span, i: usize) -> u32 {
        self.plan.indices[span.start as usize + i]
    }

    pub fn coefficients(&mut self, values: &[f32]) -> Span {
        let start = self.plan.coefficients.len() as u32;
        self.plan.coefficients.extend_from_slice(values);
        Span {
            start,
            len: values.len() as u32,
        }
    }

    /// A node with `values`, starting at zero (the swap carries values over).
    pub fn node(&mut self, id: NodeId, values: &[f32], ramp: u32) -> u32 {
        // On the control side: a node wider than the fixed arrays is a bug in
        // the compiler, not something to cut silently.
        assert!(
            values.len() <= MAX_NODE_VALUES,
            "node {id} has {} values, at most {MAX_NODE_VALUES}",
            values.len()
        );
        self.plan.nodes.push(Node::new(id, values, ramp));
        (self.plan.nodes.len() - 1) as u32
    }

    /// A position node (audio-follows-video, [`Node::curve`]) at `p`, starting
    /// at 0 and ramping there over `ramp` samples unless a swap carries it.
    pub fn curve_node(&mut self, id: NodeId, p: f32, ramp: u32) -> u32 {
        let i = self.node(id, &[p], ramp);
        self.plan.nodes[i as usize].curve = true;
        i
    }

    /// A round-trip probe between the meters at `send` and `ret` (C4); its index.
    pub fn probe(&mut self, send: u32, ret: u32) -> usize {
        self.probes.push((send, ret));
        self.probes.len() - 1
    }

    /// `n` meter channels.
    pub fn meter(&mut self, n: usize) -> u32 {
        let slot = self.meters;
        self.meters += n as u32;
        slot
    }

    pub fn step(&mut self, step: Step) {
        self.plan.steps.push(step);
    }

    /// The processing latency (look-ahead) of output slot `slot`'s path, in samples.
    pub fn output_latency(&mut self, slot: usize, samples: usize) {
        if self.plan.output_latency.len() <= slot {
            self.plan.output_latency.resize(slot + 1, 0);
        }
        self.plan.output_latency[slot] = samples as u32;
    }

    /// Which inputs reach each output slot: the steps run on sets of inputs
    /// instead of samples. A send adds its source's inputs (also at gain 0, so a
    /// mute does not move an output's time); keys are left out (they shape the
    /// gain, they are not heard). Holds (block-delay feedback) carry their
    /// inputs to the next pass until nothing changes.
    fn output_sources(&self) -> Vec<Vec<u16>> {
        type Set = std::collections::BTreeSet<u16>;
        let plan = &self.plan;
        let mut bufs: Vec<Set> = vec![Set::new(); self.buffers as usize];
        let mut holds: Vec<Set> = vec![Set::new(); plan.procs.len()];
        let mut outs: Vec<Set> = Vec::new();
        // Holds only grow: a pass that adds nothing to them is the last one.
        let mut held = 0;
        let ids = |span: Span| plan.indices[span.range()].iter().map(|&b| b as usize);
        let union = |bufs: &[Set], span: Span| -> Set {
            ids(span).flat_map(|b| bufs[b].iter().copied()).collect()
        };
        for _ in 0..=plan.procs.len() {
            outs.clear();
            for step in &plan.steps {
                match *step {
                    Step::Patch { input, dst, .. } => {
                        bufs[dst as usize] = Set::from([input as u16]);
                    }
                    Step::Gain { src, dst, .. }
                    | Step::CurveGain { src, dst, .. }
                    | Step::Matrix { src, dst, .. }
                    | Step::Process { src, dst, .. } => {
                        let set = union(&bufs, src);
                        for d in ids(dst) {
                            bufs[d] = set.clone();
                        }
                    }
                    Step::Clear { dst } => {
                        for d in ids(dst) {
                            bufs[d].clear();
                        }
                    }
                    Step::Send { src, dst, .. } | Step::SendCurve { src, dst, .. } => {
                        let set = union(&bufs, src);
                        for d in ids(dst) {
                            bufs[d].extend(set.iter().copied());
                        }
                    }
                    Step::HoldOut { proc, dst } => {
                        for d in ids(dst) {
                            bufs[d] = holds[proc as usize].clone();
                        }
                    }
                    Step::HoldIn { proc, src } => {
                        let set = union(&bufs, src);
                        holds[proc as usize].extend(set);
                    }
                    Step::Output { src, slot } => {
                        let slot = slot as usize;
                        if outs.len() <= slot {
                            outs.resize(slot + 1, Set::new());
                        }
                        let set = union(&bufs, src);
                        outs[slot].extend(set);
                    }
                    Step::Meter { .. }
                    | Step::Advance { .. }
                    | Step::Loudness { .. }
                    | Step::Analyse { .. }
                    | Step::Stream { .. }
                    | Step::Vad { .. } => {}
                }
            }
            let now: usize = holds.iter().map(Set::len).sum();
            if now == held {
                break;
            }
            held = now;
        }
        outs.into_iter().map(|s| s.into_iter().collect()).collect()
    }

    pub fn finish(mut self) -> Plan {
        static GENERATIONS: AtomicU32 = AtomicU32::new(1);
        self.plan.generation = GENERATIONS.fetch_add(1, Ordering::Relaxed);
        self.plan.buffers = vec![0.0; self.buffers as usize * self.plan.block];
        self.plan.scratch = vec![0.0; self.plan.block];
        let mut bank = MeterBank::new(self.meters as usize);
        bank.probes = self
            .probes
            .iter()
            .map(|&(send, ret)| super::roundtrip::Probe::new(send, ret))
            .collect();
        self.plan.meters = Arc::new(bank);
        self.plan.lookup = self
            .plan
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id, i as u32))
            .collect();
        self.plan.lookup.sort_unstable();
        self.plan.proc_lookup = self
            .plan
            .procs
            .iter()
            .enumerate()
            .map(|(i, p)| (p.id, i as u32))
            .collect();
        self.plan.proc_lookup.sort_unstable();
        self.plan.node_meters = (0..self.node_meters)
            .map(|_| NodeMeter::default())
            .collect();
        self.plan.output_sources = self.output_sources();
        self.plan
    }
}

/// What the executor reads inputs from.
pub trait InputSource {
    /// Channel `channel` of input `input` for this block, if it has one.
    fn channel(&self, input: usize, channel: usize) -> Option<&[f32]>;
}

/// Where the executor writes outputs and loudness meters.
pub trait OutputSink {
    /// Channel `channel` of `channels` for output slot `slot`.
    fn write(&mut self, slot: usize, channel: usize, channels: usize, samples: &[f32]);

    /// Channel `channel` of the block starting at sample `start` for loudness
    /// meter `slot`.
    fn loudness(&mut self, slot: usize, start: u64, channel: usize, samples: &[f32]) {
        let _ = (slot, start, channel, samples);
    }

    /// Channel `channel` (0 or 1) of `channels` (1 or 2) for the analyser.
    fn analyse(&mut self, channel: usize, channels: usize, samples: &[f32]) {
        let _ = (channel, channels, samples);
    }

    /// Channel `channel` (0 or 1) of stream slot `slot`.
    fn stream(&mut self, slot: usize, channel: usize, samples: &[f32]) {
        let _ = (slot, channel, samples);
    }

    /// A block of VAD tap slot `slot`'s channels, of plan `generation`.
    fn vad(&mut self, generation: u32, slot: usize, chans: &[&[f32]]) {
        let _ = (generation, slot, chans);
    }

    /// A block of meter channels `slot …` of plan `generation`.
    fn meter(&mut self, generation: u32, slot: usize, chans: &[&[f32]]) {
        let _ = (generation, slot, chans);
    }
}

impl Plan {
    pub fn node_index(&self, id: NodeId) -> Option<usize> {
        self.lookup
            .binary_search_by_key(&id, |(i, _)| *i)
            .ok()
            .map(|k| self.lookup[k].1 as usize)
    }

    /// Apply a parameter message; `false` when this plan has no such node.
    pub fn set_param(&mut self, id: NodeId, values: &[f32], ramp: u32) -> bool {
        match self.node_index(id) {
            Some(i) => {
                self.nodes[i].set(values, ramp);
                true
            }
            None => false,
        }
    }

    /// Apply a speed parameter message ([`Node::set_speed`]); `false` when this
    /// plan has no such node.
    pub fn set_param_speed(&mut self, id: NodeId, values: &[f32], full: u32) -> bool {
        match self.node_index(id) {
            Some(i) => {
                self.nodes[i].set_speed(values, full);
                true
            }
            None => false,
        }
    }

    /// Apply a processor parameter message; `false` when there is no such node.
    pub fn set_proc_param(&mut self, id: NodeId, index: usize, value: f32, ramp: u32) -> bool {
        match self.proc_lookup.binary_search_by_key(&id, |(i, _)| *i) {
            Ok(k) => {
                let i = self.proc_lookup[k].1 as usize;
                self.procs[i].set_param(index, value, ramp);
                true
            }
            Err(_) => false,
        }
    }

    /// Take over the current values of the nodes listed in `carry` and the state
    /// of the processors in `proc_carry` from `old`; values then ramp to this
    /// plan's targets over `ramp` samples.
    pub fn adopt(&mut self, old: &mut Plan, ramp: u32) {
        for &(new, prev) in &self.proc_carry {
            if let (Some(n), Some(o)) = (
                self.procs.get_mut(new as usize),
                old.procs.get_mut(prev as usize),
            ) {
                n.adopt(o, ramp);
            }
        }
        for &(new, prev) in &self.carry {
            let (Some(n), Some(o)) = (
                self.nodes.get_mut(new as usize),
                old.nodes.get(prev as usize),
            ) else {
                continue;
            };
            if n.len != o.len {
                continue;
            }
            // A position node goes on as it was (its fade at its speed); the
            // control side sends a new target after the swap if it has one.
            if n.curve && o.curve {
                n.cur = o.cur;
                n.target = o.target;
                n.step = o.step;
                n.left = o.left;
                continue;
            }
            n.cur = o.cur;
            let target = n.target;
            n.set(&target[..n.len], ramp);
        }
    }

    /// The gain of position node `node` at every sample of the coming block,
    /// times `with` (another node's value 0, or 1) into `out`; `false` when it
    /// is 0 all through (nothing to add).
    fn curve_gains(&self, node: u32, with: Option<u32>, out: &mut [f32]) -> bool {
        let n = (node != NO_CURVE).then(|| &self.nodes[node as usize]);
        let w = with.map(|i| &self.nodes[i as usize]);
        let mut any = false;
        if n.is_none_or(|n| !n.ramping()) && w.is_none_or(|w| !w.ramping()) {
            let g = n.map_or(1.0, |n| equal_power(n.target[0])) * w.map_or(1.0, |w| w.target[0]);
            out.fill(g);
            return g != 0.0;
        }
        for (k, o) in out.iter_mut().enumerate() {
            let g = n.map_or(1.0, |n| equal_power(n.at(0, k))) * w.map_or(1.0, |w| w.at(0, k));
            any |= g != 0.0;
            *o = g;
        }
        any
    }

    fn buf(&self, id: u32) -> std::ops::Range<usize> {
        let b = self.block;
        id as usize * b..(id as usize + 1) * b
    }

    /// Two different buffers, one to read and one to write.
    fn pair(&mut self, src: u32, dst: u32) -> (&[f32], &mut [f32]) {
        debug_assert_ne!(src, dst);
        let b = self.block;
        let (s, d) = (src as usize * b, dst as usize * b);
        if s < d {
            let (lo, hi) = self.buffers.split_at_mut(d);
            (&lo[s..s + b], &mut hi[..b])
        } else {
            let (lo, hi) = self.buffers.split_at_mut(s);
            (&hi[..b], &mut lo[d..d + b])
        }
    }

    /// Run every step for one block. Never allocates.
    pub fn process(&mut self, start: u64, inputs: &dyn InputSource, outputs: &mut dyn OutputSink) {
        let block = self.block;
        for i in 0..self.steps.len() {
            match self.steps[i] {
                Step::Patch {
                    input,
                    channel,
                    dst,
                } => {
                    let range = self.buf(dst);
                    match inputs.channel(input as usize, channel as usize) {
                        Some(samples) if samples.len() >= block => {
                            self.buffers[range].copy_from_slice(&samples[..block])
                        }
                        _ => self.buffers[range].fill(0.0),
                    }
                }
                Step::Gain { node, src, dst } => {
                    for c in 0..dst.len.min(src.len) as usize {
                        let (s, d) = (
                            self.indices[src.start as usize + c],
                            self.indices[dst.start as usize + c],
                        );
                        // Only this channel's values: copying the whole node
                        // per channel cost more than the gain itself.
                        let n = &self.nodes[node as usize];
                        let (g, cur, step, left) = (n.target[c], n.cur[c], n.step[c], n.left);
                        let (s, d) = self.pair(s, d);
                        if left > 0 {
                            let r = (left as usize).min(block);
                            for k in 0..r {
                                d[k] = s[k] * (cur + step * (k + 1) as f32);
                            }
                            for k in r..block {
                                d[k] = s[k] * g;
                            }
                        } else {
                            for k in 0..block {
                                d[k] = s[k] * g;
                            }
                        }
                    }
                    self.nodes[node as usize].finish_block(block);
                }
                Step::Matrix { node, src, dst } => {
                    let columns = src.len as usize;
                    for d in 0..dst.len as usize {
                        let out = self.indices[dst.start as usize + d];
                        let range = self.buf(out);
                        self.buffers[range].fill(0.0);
                        for s in 0..columns {
                            let from = self.indices[src.start as usize + s];
                            let n = &self.nodes[node as usize];
                            let v = d * columns + s;
                            let ramping = n.ramping();
                            let g = n.target[v];
                            if !ramping && g == 0.0 {
                                continue;
                            }
                            // The ramp's part of the block, then the target: two
                            // plain loops the compiler vectorises.
                            let (cur, step, left) = (n.cur[v], n.step[v], n.left as usize);
                            let (x, y) = self.pair(from, out);
                            if ramping {
                                let r = left.min(block);
                                for k in 0..r {
                                    y[k] += x[k] * (cur + step * (k + 1) as f32);
                                }
                                for k in r..block {
                                    y[k] += x[k] * g;
                                }
                            } else {
                                for k in 0..block {
                                    y[k] += x[k] * g;
                                }
                            }
                        }
                    }
                    self.nodes[node as usize].finish_block(block);
                }
                Step::Clear { dst } => {
                    for d in dst.range() {
                        let range = self.buf(self.indices[d]);
                        self.buffers[range].fill(0.0);
                    }
                }
                Step::Send {
                    node,
                    src,
                    dst,
                    coefficients,
                } => {
                    let n = &self.nodes[node as usize];
                    if !n.ramping() && n.target[0] == 0.0 {
                        continue;
                    }
                    let node_copy = n.clone();
                    let columns = src.len as usize;
                    for d in 0..dst.len as usize {
                        let out = self.indices[dst.start as usize + d];
                        for s in 0..columns {
                            let w =
                                self.coefficients[coefficients.start as usize + d * columns + s];
                            if w == 0.0 {
                                continue;
                            }
                            let from = self.indices[src.start as usize + s];
                            let (x, y) = self.pair(from, out);
                            if node_copy.ramping() {
                                for k in 0..block {
                                    y[k] += x[k] * w * node_copy.at(0, k);
                                }
                            } else {
                                let g = w * node_copy.target[0];
                                for k in 0..block {
                                    y[k] += x[k] * g;
                                }
                            }
                        }
                    }
                    self.nodes[node as usize].finish_block(block);
                }
                Step::CurveGain { node, src, dst } => {
                    let mut g = std::mem::take(&mut self.scratch);
                    self.curve_gains(node, None, &mut g[..block]);
                    for c in 0..dst.len.min(src.len) as usize {
                        let (s, d) = (
                            self.indices[src.start as usize + c],
                            self.indices[dst.start as usize + c],
                        );
                        let (s, d) = self.pair(s, d);
                        for k in 0..block {
                            d[k] = s[k] * g[k];
                        }
                    }
                    self.scratch = g;
                }
                Step::SendCurve {
                    node,
                    curve,
                    src,
                    dst,
                    coefficients,
                } => {
                    let mut g = std::mem::take(&mut self.scratch);
                    if self.curve_gains(curve, Some(node), &mut g[..block]) {
                        let columns = src.len as usize;
                        for d in 0..dst.len as usize {
                            let out = self.indices[dst.start as usize + d];
                            for s in 0..columns {
                                let w = self.coefficients
                                    [coefficients.start as usize + d * columns + s];
                                if w == 0.0 {
                                    continue;
                                }
                                let from = self.indices[src.start as usize + s];
                                let (x, y) = self.pair(from, out);
                                for k in 0..block {
                                    y[k] += x[k] * w * g[k];
                                }
                            }
                        }
                    }
                    self.scratch = g;
                }
                Step::Advance { node } => {
                    self.nodes[node as usize].finish_block(block);
                }
                Step::Meter { src, slot } => {
                    let n = (src.len as usize).min(MAX_CH);
                    let mut chans: [&[f32]; MAX_CH] = [&[]; MAX_CH];
                    for (c, ch) in chans.iter_mut().enumerate().take(n) {
                        *ch = &self.buffers[self.buf(self.indices[src.start as usize + c])];
                    }
                    outputs.meter(self.generation, slot as usize, &chans[..n]);
                }
                Step::Output { src, slot } => {
                    let channels = src.len as usize;
                    for c in 0..channels {
                        let range = self.buf(self.indices[src.start as usize + c]);
                        outputs.write(slot as usize, c, channels, &self.buffers[range]);
                    }
                }
                Step::Loudness { src, slot } => {
                    for c in 0..src.len as usize {
                        let range = self.buf(self.indices[src.start as usize + c]);
                        outputs.loudness(slot as usize, start, c, &self.buffers[range]);
                    }
                }
                Step::Stream { src, slot } => {
                    for c in 0..(src.len as usize).min(2) {
                        let range = self.buf(self.indices[src.start as usize + c]);
                        outputs.stream(slot as usize, c, &self.buffers[range]);
                    }
                }
                Step::Analyse { src } => {
                    let n = (src.len as usize).min(2);
                    for c in 0..n {
                        let range = self.buf(self.indices[src.start as usize + c]);
                        outputs.analyse(c, n, &self.buffers[range]);
                    }
                }
                Step::Vad { src, slot } => {
                    let n = (src.len as usize).min(MAX_CH);
                    let mut chans: [&[f32]; MAX_CH] = [&[]; MAX_CH];
                    for (c, ch) in chans.iter_mut().enumerate().take(n) {
                        *ch = &self.buffers[self.buf(self.indices[src.start as usize + c])];
                    }
                    outputs.vad(self.generation, slot as usize, &chans[..n]);
                }
                Step::Process {
                    proc,
                    src,
                    dst,
                    key,
                } => {
                    let n = (dst.len.min(src.len) as usize).min(MAX_CH);
                    for c in 0..n {
                        let (s, d) = (
                            self.indices[src.start as usize + c],
                            self.indices[dst.start as usize + c],
                        );
                        let (s, d) = self.pair(s, d);
                        d.copy_from_slice(s);
                    }
                    let base = self.buffers.as_mut_ptr();
                    let mut io: [&mut [f32]; MAX_CH] =
                        std::array::from_fn(|_| <&mut [f32]>::default());
                    for (c, slot) in io.iter_mut().enumerate().take(n) {
                        let b = self.indices[dst.start as usize + c] as usize;
                        // SAFETY: the compiler gives every channel of a node its own
                        // buffer, distinct from the key's; all lie inside `buffers`.
                        *slot =
                            unsafe { std::slice::from_raw_parts_mut(base.add(b * block), block) };
                    }
                    let kn = (key.len as usize).min(MAX_CH);
                    let mut keys: [&[f32]; MAX_CH] = [&[]; MAX_CH];
                    for (c, slot) in keys.iter_mut().enumerate().take(kn) {
                        let b = self.indices[key.start as usize + c] as usize;
                        // SAFETY: as above; the key buffers are only read.
                        *slot = unsafe { std::slice::from_raw_parts(base.add(b * block), block) };
                    }
                    let meters = &self.node_meters;
                    if let Some(p) = self.procs.get_mut(proc as usize) {
                        p.start = start;
                        p.process(&mut io[..n], &keys[..kn], block, meters);
                    }
                }
                Step::HoldOut { proc, dst } => {
                    for c in 0..dst.len as usize {
                        let range = self.buf(self.indices[dst.start as usize + c]);
                        match self.procs.get(proc as usize) {
                            Some(p) => p.held(c, &mut self.buffers[range]),
                            None => self.buffers[range].fill(0.0),
                        }
                    }
                }
                Step::HoldIn { proc, src } => {
                    for c in 0..src.len as usize {
                        let range = self.buf(self.indices[src.start as usize + c]);
                        if let Some(p) = self.procs.get_mut(proc as usize) {
                            p.hold(c, &self.buffers[range]);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub struct TestInputs(pub Vec<Vec<Vec<f32>>>);

    impl InputSource for TestInputs {
        fn channel(&self, input: usize, channel: usize) -> Option<&[f32]> {
            self.0.get(input)?.get(channel).map(|c| c.as_slice())
        }
    }

    #[derive(Default)]
    pub struct TestOutputs(pub Vec<Vec<Vec<f32>>>);

    impl OutputSink for TestOutputs {
        fn write(&mut self, slot: usize, channel: usize, channels: usize, samples: &[f32]) {
            if self.0.len() <= slot {
                self.0.resize(slot + 1, Vec::new());
            }
            let out = &mut self.0[slot];
            if out.len() < channels {
                out.resize(channels, Vec::new());
            }
            out[channel].extend_from_slice(samples);
        }
    }

    /// One input channel → gain node → matrix (mono to stereo) → output.
    fn simple(block: usize, gain: f32, ramp: u32) -> Plan {
        let mut b = PlanBuilder::new(block);
        let input = b.buffers(1);
        let post = b.buffers(1);
        let pan = b.buffers(2);
        let i0 = b.buffer(input, 0);
        b.step(Step::Patch {
            input: 0,
            channel: 0,
            dst: i0,
        });
        let g = b.node(1, &[gain], ramp);
        b.step(Step::Gain {
            node: g,
            src: input,
            dst: post,
        });
        let m = b.node(2, &[0.5, 0.25], ramp);
        b.step(Step::Matrix {
            node: m,
            src: post,
            dst: pan,
        });
        b.step(Step::Output { src: pan, slot: 0 });
        b.finish()
    }

    /// 1.5.1: the inputs reaching each output slot. Sends add, a gain or a
    /// clear replaces, a key is not heard, a hold carries to the next block.
    #[test]
    fn output_sources_follow_the_signal() {
        let mut b = PlanBuilder::new(8);
        let a = b.buffers(1);
        let c = b.buffers(1);
        let k = b.buffers(1);
        for (input, span) in [(0u32, a), (5, c), (7, k)] {
            let dst = b.buffer(span, 0);
            b.step(Step::Patch {
                input,
                channel: 0,
                dst,
            });
        }
        let bus = b.buffers(1);
        b.step(Step::Clear { dst: bus });
        let w = b.coefficients(&[1.0]);
        for (id, src) in [(1, a), (2, c)] {
            let node = b.node(id, &[0.0], 0);
            b.step(Step::Send {
                node,
                src,
                dst: bus,
                coefficients: w,
            });
        }
        let proc = b.processor(Processor::hold_block(3, 1, 8));
        let keyed = b.buffers(1);
        let comp = b.processor(Processor::hold_block(4, 1, 8));
        b.step(Step::Process {
            proc: comp,
            src: a,
            dst: keyed,
            key: k,
        });
        let back = b.buffers(1);
        b.step(Step::HoldOut { proc, dst: back });
        b.step(Step::Output { src: bus, slot: 0 });
        b.step(Step::Output {
            src: keyed,
            slot: 1,
        });
        b.step(Step::Output { src: back, slot: 3 });
        b.step(Step::HoldIn { proc, src: c });
        let plan = b.finish();
        assert_eq!(
            plan.output_sources[0],
            vec![0, 5],
            "both sends, also at gain 0"
        );
        assert_eq!(plan.output_sources[1], vec![0], "the key is not heard");
        assert!(plan.output_sources[2].is_empty());
        assert_eq!(plan.output_sources[3], vec![5], "through the hold");
    }

    fn ones(block: usize) -> TestInputs {
        TestInputs(vec![vec![vec![1.0; block]]])
    }

    #[test]
    fn new_nodes_ramp_in_from_zero() {
        let mut plan = simple(4, 1.0, 8);
        let mut out = TestOutputs::default();
        plan.process(0, &ones(4), &mut out);
        plan.process(0, &ones(4), &mut out);
        plan.process(0, &ones(4), &mut out);
        let left = &out.0[0][0];
        // gain ramp k/8 times matrix ramp 0.5·k/8.
        let expected: Vec<f32> = (1..=12)
            .map(|k: usize| {
                let r = (k.min(8) as f32) / 8.0;
                r * 0.5 * r
            })
            .collect();
        for (a, b) in left.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-6, "{left:?}");
        }
        assert!((out.0[0][1][11] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn parameter_ramps_are_linear_and_continuous() {
        let mut plan = simple(48, 1.0, 0);
        let mut out = TestOutputs::default();
        plan.process(0, &ones(48), &mut out);
        assert!(plan.set_param(1, &[0.0], 480));
        assert!(!plan.set_param(99, &[0.0], 480));
        for _ in 0..12 {
            plan.process(0, &ones(48), &mut out);
        }
        let left = &out.0[0][0];
        assert!(left[..48].iter().all(|x| (*x - 0.5).abs() < 1e-6));
        let mut prev = 0.5;
        for x in &left[48..48 + 480] {
            assert!(
                *x <= prev && prev - *x < 0.5 / 480.0 + 1e-6,
                "step too large"
            );
            prev = *x;
        }
        assert!(left[48 + 480..].iter().all(|x| *x == 0.0));
    }

    proptest::proptest! {
        #[test]
        fn ramps_stay_between_old_and_new_and_land_exactly(
            from in -2.0f32..2.0,
            to in -2.0f32..2.0,
            ramp in 0u32..2000,
            block in proptest::sample::select(vec![48usize, 96, 144, 240]),
        ) {
            let mut plan = simple(block, from, 0);
            let mut out = TestOutputs::default();
            plan.set_param(1, &[to], ramp);
            let blocks = ramp as usize / block + 2;
            for _ in 0..blocks {
                plan.process(0, &ones(block), &mut out);
            }
            let (lo, hi) = (from.min(to) * 0.5, from.max(to) * 0.5);
            let left = &out.0[0][0];
            for x in left {
                proptest::prop_assert!(*x >= lo - 1e-5 && *x <= hi + 1e-5, "{} not in {}..{}", x, lo, hi);
            }
            for x in &left[ramp as usize..] {
                proptest::prop_assert_eq!(*x, to * 0.5);
            }
        }
    }

    #[test]
    fn a_swap_keeps_the_values_of_unchanged_nodes() {
        let block = 16;
        let mut old = simple(block, 1.0, 0);
        let mut out = TestOutputs::default();
        old.process(0, &ones(block), &mut out);
        // A new plan with the same nodes (now carried) plus an unrelated one.
        let mut b = PlanBuilder::new(block);
        let input = b.buffers(1);
        let post = b.buffers(1);
        let pan = b.buffers(2);
        let extra = b.buffers(1);
        let i0 = b.buffer(input, 0);
        b.step(Step::Patch {
            input: 0,
            channel: 0,
            dst: i0,
        });
        let g = b.node(1, &[1.0], 480);
        b.step(Step::Gain {
            node: g,
            src: input,
            dst: post,
        });
        let m = b.node(2, &[0.5, 0.25], 480);
        b.step(Step::Matrix {
            node: m,
            src: post,
            dst: pan,
        });
        let unrelated = b.node(3, &[1.0], 480);
        b.step(Step::Gain {
            node: unrelated,
            src: input,
            dst: extra,
        });
        b.step(Step::Output { src: pan, slot: 0 });
        let mut new = b.finish();
        new.carry = vec![(0, 0), (1, 1)];
        new.adopt(&mut old, 480);
        new.process(0, &ones(block), &mut out);
        let left = &out.0[0][0];
        // No discontinuity across the swap: every sample stays at 0.5.
        assert!(left.iter().all(|x| (*x - 0.5).abs() < 1e-6), "{left:?}");
        assert_eq!(new.nodes[2].current(), &[1.0 / 480.0 * block as f32]);
    }

    #[test]
    fn sends_sum_with_their_mapping() {
        let block = 8;
        let mut b = PlanBuilder::new(block);
        let a = b.buffers(1);
        let c = b.buffers(1);
        let bus = b.buffers(2);
        for (input, span) in [(0u32, a), (1, c)] {
            let dst = b.buffer(span, 0);
            b.step(Step::Patch {
                input,
                channel: 0,
                dst,
            });
        }
        b.step(Step::Clear { dst: bus });
        let w = b.coefficients(&[1.0, 0.0]);
        let s1 = b.node(10, &[0.5], 0);
        b.step(Step::Send {
            node: s1,
            src: a,
            dst: bus,
            coefficients: w,
        });
        let w2 = b.coefficients(&[0.5, 0.5]);
        let s2 = b.node(11, &[-1.0], 0);
        b.step(Step::Send {
            node: s2,
            src: c,
            dst: bus,
            coefficients: w2,
        });
        let off = b.node(12, &[0.0], 0);
        b.step(Step::Send {
            node: off,
            src: a,
            dst: bus,
            coefficients: w2,
        });
        b.step(Step::Output { src: bus, slot: 0 });
        let meter = b.meter(2);
        b.step(Step::Meter {
            src: bus,
            slot: meter,
        });
        let mut plan = b.finish();
        let inputs = TestInputs(vec![vec![vec![0.25; block]], vec![vec![0.5; block]]]);
        struct Metered(TestOutputs, crate::engine::meter::Meterer);
        impl OutputSink for Metered {
            fn write(&mut self, slot: usize, channel: usize, channels: usize, samples: &[f32]) {
                self.0.write(slot, channel, channels, samples);
            }
            fn meter(&mut self, generation: u32, slot: usize, chans: &[&[f32]]) {
                self.1.measure(generation, slot, chans);
            }
        }
        let mut meterer = crate::engine::meter::Meterer::default();
        meterer.plan(plan.generation, plan.meters.clone());
        let mut metered = Metered(TestOutputs::default(), meterer);
        plan.process(0, &inputs, &mut metered);
        let out = metered.0;
        // L = 0.25·0.5 − 0.5·0.5 = −0.125; R = −0.25.
        assert!(out.0[0][0].iter().all(|x| (*x + 0.125).abs() < 1e-7));
        assert!(out.0[0][1].iter().all(|x| (*x + 0.25).abs() < 1e-7));
        let m = &plan.meters.channels;
        assert_eq!(f32::from_bits(m[1].peak.load(Ordering::Relaxed)), 0.25);
        let energy = f64::from_bits(m[0].energy.load(Ordering::Relaxed));
        assert!((energy - 8.0 * 0.015625).abs() < 1e-9);
        assert_eq!(m[0].samples.load(Ordering::Relaxed), 8);
    }

    #[test]
    fn missing_inputs_and_denormals_are_silent_or_finite() {
        let block = 8;
        let mut plan = simple(block, 1.0, 0);
        let mut out = TestOutputs::default();
        plan.process(0, &TestInputs(vec![]), &mut out);
        assert!(out.0[0][0].iter().all(|x| *x == 0.0));
        let tiny = TestInputs(vec![vec![vec![f32::MIN_POSITIVE / 4.0; block]]]);
        plan.process(0, &tiny, &mut out);
        assert!(out.0[0][0].iter().all(|x| x.is_finite() && x.abs() < 1e-37));
    }

    fn db(g: f64) -> f64 {
        20.0 * g.log10()
    }

    /// A position node moved on by `samples` (whole blocks of 48).
    fn advance(n: &mut Node, samples: usize) {
        for _ in 0..samples / 48 {
            n.finish_block(48);
        }
    }

    fn curve(p: f32) -> Node {
        let mut n = Node::new(1, &[p], 0);
        n.curve = true;
        n
    }

    #[test]
    fn equal_power_position_and_gain() {
        assert_eq!(equal_power(0.0), 0.0);
        assert!((equal_power(1.0) - 1.0).abs() < 1e-7);
        assert!((equal_power(0.5) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        // Outside [0, 1] it holds at the ends.
        assert_eq!(equal_power(-0.5), 0.0);
        assert!((equal_power(1.5) - 1.0).abs() < 1e-7);
        assert_eq!(position_of_gain(0.0), 0.0);
        assert_eq!(position_of_gain(1.0), 1.0);
        for d in [-60.0, -30.0, -15.0, -6.0, -3.0, -0.5] {
            let g = 10f64.powf(d / 20.0);
            let p = position_of_gain(g);
            assert!((db(equal_power(p as f32) as f64) - d).abs() < 1e-3, "{d}");
        }
        // −15 dB is 11 % of the way open.
        let p = position_of_gain(10f64.powf(-15.0 / 20.0));
        assert!((p - 0.1138).abs() < 1e-3, "{p}");
        // The table of the concept (200 ms transition): fade in at 20, 50,
        // 100, 150, 180 ms; the fade out mirrors it.
        for (t, want) in [
            (0.1, -16.1),
            (0.25, -8.3),
            (0.5, -3.0),
            (0.75, -0.7),
            (0.9, -0.1),
        ] {
            // Fade in: p = t; fade out from open: p = 1 − t (cos over time).
            let fade_in = db(equal_power(t as f32) as f64);
            let fade_out = db(equal_power((1.0 - t) as f32) as f64);
            let cos = db((t * std::f64::consts::FRAC_PI_2).cos());
            assert!((fade_in - want).abs() < 0.1, "{t}: {fade_in}");
            assert!((fade_out - cos).abs() < 1e-4, "{t}: {fade_out} {cos}");
        }
        // Equal power: a strip opening and one closing at the same speed
        // add up to the same power all the way.
        for k in 0..=10 {
            let p = k as f32 / 10.0;
            let sum = equal_power(p).powi(2) + equal_power(1.0 - p).powi(2);
            assert!((sum - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn a_speed_ramp_takes_its_share_of_the_time() {
        let full = 48_000; // T = 1 s
                           // From closed at −∞ the whole way: T.
        let mut n = curve(0.0);
        n.set_speed(&[1.0], full);
        assert_eq!(n.left, 48_000);
        // From −15 dB: about 89 % of T.
        let p = position_of_gain(10f64.powf(-15.0 / 20.0)) as f32;
        let mut n = curve(p);
        n.set_speed(&[1.0], full);
        let share = n.left as f64 / full as f64;
        assert!((share - 0.886).abs() < 0.002, "{share}");
        // Closing to −15 dB from open: the same share.
        let mut n = curve(1.0);
        n.set_speed(&[p], full);
        assert!((n.left as f64 / full as f64 - 0.886).abs() < 0.002);
        // T = 0: a cut.
        let mut n = curve(0.0);
        n.set_speed(&[1.0], 0);
        assert_eq!(n.left, 0);
        assert_eq!(n.current(), &[1.0]);
        // Already there: nothing moves.
        let mut n = curve(1.0);
        n.set_speed(&[1.0], full);
        assert_eq!(n.left, 0);
    }

    #[test]
    fn a_fade_turns_around_and_changes_speed_without_a_jump() {
        let full = 9_600; // 200 ms
        let mut n = curve(0.0);
        n.set_speed(&[1.0], full);
        advance(&mut n, 4_800); // half-way
        let p = n.current()[0];
        assert!((p - 0.5).abs() < 1e-4, "{p}");
        // The tally flips back: closing from 0.5, half of T, no jump.
        n.set_speed(&[0.0], full);
        assert_eq!(n.current()[0], p);
        assert_eq!(n.left, 4_800);
        assert!((n.at(0, 0) - (p - 1.0 / full as f32)).abs() < 1e-6);
        advance(&mut n, 2_400);
        assert!((n.current()[0] - 0.25).abs() < 1e-4);
        // A new transition time mid-fade (400 ms): on from 0.25 at the new speed.
        n.set_speed(&[0.0], 2 * full);
        assert!((n.current()[0] - 0.25).abs() < 1e-4);
        assert_eq!(n.left, 4_800);
        // A new depth mid-fade (−20 dB): on from where it is.
        let d = position_of_gain(0.1) as f32;
        let before = n.current()[0];
        n.set_speed(&[d], 2 * full);
        assert_eq!(n.current()[0], before);
        assert_eq!(
            n.left,
            ((before - d).abs() * 2.0 * full as f32).round() as u32
        );
        advance(&mut n, 19_200);
        assert_eq!(n.current()[0], d);
        // A fixed length (no transition time): the strip's fade time, whatever
        // the distance.
        n.set(&[1.0], 4_800);
        assert_eq!(n.left, 4_800);
    }

    #[test]
    fn curve_steps_follow_the_sine_and_advance_once_per_block() {
        const B: usize = 48;
        let mut b = PlanBuilder::new(B);
        let src = b.buffers(1);
        b.step(Step::Patch {
            input: 0,
            channel: 0,
            dst: b.buffer(src, 0),
        });
        let pos = b.curve_node(7, 0.0, 0);
        // Two readers in one block: a gain and a send that follows.
        let wet = b.buffers(1);
        b.step(Step::CurveGain {
            node: pos,
            src,
            dst: wet,
        });
        let bus = b.buffers(1);
        b.step(Step::Clear { dst: bus });
        let send = b.node(8, &[1.0], 0);
        let coefficients = b.coefficients(&[1.0]);
        b.step(Step::SendCurve {
            node: send,
            curve: pos,
            src,
            dst: bus,
            coefficients,
        });
        b.step(Step::Output { src: wet, slot: 0 });
        b.step(Step::Output { src: bus, slot: 1 });
        b.step(Step::Advance { node: send });
        b.step(Step::Advance { node: pos });
        let mut plan = b.finish();
        // 4 blocks for the whole way.
        assert!(plan.set_param_speed(7, &[1.0], 4 * B as u32));
        let inputs = TestInputs(vec![vec![vec![1.0; B]]]);
        let mut out = TestOutputs::default();
        for k in 0..5 {
            plan.process((k * B) as u64, &inputs, &mut out);
        }
        for (i, (g, s)) in out.0[0][0].iter().zip(&out.0[1][0]).enumerate() {
            let p = ((i + 1) as f32 / (4 * B) as f32).min(1.0);
            let want = equal_power(p);
            assert!((g - want).abs() < 1e-5, "{i}: {g} {want}");
            assert!((s - want).abs() < 1e-5, "{i}: send {s} {want}");
        }
        // A swap carries the position node as it is (mid-fade too).
        assert!(plan.set_param_speed(7, &[0.0], 4 * B as u32));
        plan.process(5 * B as u64, &inputs, &mut out);
        let mut b = PlanBuilder::new(B);
        let pos2 = b.curve_node(7, 1.0, 480);
        b.step(Step::Advance { node: pos2 });
        let mut next = b.finish();
        next.carry = vec![(pos2, pos)];
        next.adopt(&mut plan, 480);
        assert_eq!(next.nodes[0].current(), plan.nodes[pos as usize].current());
        assert_eq!(next.nodes[0].target(), &[0.0]);
        assert_eq!(next.nodes[0].left, 3 * B as u32);
    }

    /// A send in two parts (a wide strip's surround columns) with a ramping
    /// send gain: both parts read the same ramp, which moves on once a block.
    #[test]
    fn a_send_in_parts_ramps_once_per_block() {
        const B: usize = 48;
        let mut b = PlanBuilder::new(B);
        let src = b.buffers(2);
        for c in 0..2 {
            b.step(Step::Patch {
                input: 0,
                channel: c as u32,
                dst: b.buffer(src, c),
            });
        }
        let bus = b.buffers(1);
        b.step(Step::Clear { dst: bus });
        let send = b.node(3, &[0.0], 0);
        let coefficients = b.coefficients(&[1.0]);
        for c in 0..2 {
            b.step(Step::SendCurve {
                node: send,
                curve: NO_CURVE,
                src: Span {
                    start: src.start + c,
                    len: 1,
                },
                dst: bus,
                coefficients,
            });
        }
        b.step(Step::Advance { node: send });
        b.step(Step::Output { src: bus, slot: 0 });
        let mut plan = b.finish();
        assert!(plan.set_param(3, &[1.0], 4 * B as u32));
        let inputs = TestInputs(vec![vec![vec![1.0; B], vec![1.0; B]]]);
        let mut out = TestOutputs::default();
        for k in 0..5 {
            plan.process((k * B) as u64, &inputs, &mut out);
        }
        for (i, y) in out.0[0][0].iter().enumerate() {
            let want = 2.0 * ((i + 1) as f32 / (4 * B) as f32).min(1.0);
            assert!((y - want).abs() < 1e-5, "{i}: {y} {want}");
        }
    }
}
