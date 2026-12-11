//! Audio players on the DSP thread (Livemotion fork, D333–D337): up to
//! [`MAX_PLAYERS`] stereo voices, engine inputs `inputs + MAX_TALK + slot`, so
//! a plan reads them like any input channel.
//!
//! A voice plays a [`Session`]: a clip with its points, from a start position.
//! A short clip is in RAM whole; a long one plays its first second from RAM
//! (`head`) and then from a ring the reader thread fills in play order
//! (`crate::player::reader`), so `play` starts in the next block either way.
//! Commands take effect at the start of a block: the transport is sample-exact.
//! A loop jumps from the out point to the loop point without a fade. An empty
//! ring plays silence, counts an underrun and keeps the position: the frames
//! that arrive late are skipped.
//!
//! Nothing here allocates, locks or does I/O; a session that is replaced or
//! ends goes back to the control side to be freed (`Returned::Player`).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Most players.
pub const MAX_PLAYERS: usize = 16;
/// The short fade of a pause, a resume and the old clip of a cut (10 ms).
pub const DECLICK: u32 = 480;
/// Frames a voice takes from its ring at once.
pub const STAGE_FRAMES: usize = 1024;

/// A fade's shape (AFV-7).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FadeCurve {
    #[default]
    Linear,
    EqualPower,
    Db,
    SCurve,
}

impl FadeCurve {
    /// The gain of a fade in at progress `x`: 0 at 0 (and below), 1 at 1 (and
    /// above). A fade out is `gain(1 − x)`.
    pub fn gain(self, x: f32) -> f32 {
        if x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        match self {
            FadeCurve::Linear => x,
            FadeCurve::EqualPower => (x * std::f32::consts::FRAC_PI_2).sin(),
            // Linear in dB, −60 dB … 0 dB.
            FadeCurve::Db => 10f32.powf(3.0 * (x - 1.0)),
            FadeCurve::SCurve => 0.5 - 0.5 * (x * std::f32::consts::PI).cos(),
        }
    }
}

/// The state of a player, as the API names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[repr(u8)]
pub enum PlayState {
    Empty = 0,
    Stopped = 1,
    Playing = 2,
    Paused = 3,
    Fading = 4,
}

impl PlayState {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => PlayState::Stopped,
            2 => PlayState::Playing,
            3 => PlayState::Paused,
            4 => PlayState::Fading,
            _ => PlayState::Empty,
        }
    }
}

/// A clip's points and fades, in samples at 48 kHz.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    pub in_point: u64,
    /// Exclusive.
    pub out_point: u64,
    pub loop_start: u64,
    pub fade_in: u64,
    pub fade_out: u64,
    pub curve: FadeCurve,
    /// Linear gain.
    pub gain: f32,
}

/// A clip's audio in RAM: whole, or the heads of a streamed clip.
pub struct ClipAudio {
    /// 1 or 2.
    pub channels: usize,
    /// Frames.
    pub length: u64,
    /// The whole clip, interleaved.
    pub full: Option<Box<[f32]>>,
    /// A streamed clip's heads: (first frame, interleaved samples).
    pub heads: Vec<(u64, Arc<[f32]>)>,
}

impl ClipAudio {
    /// The cached head that starts at `pos`, if any.
    pub fn head_at(&self, pos: u64) -> Option<Arc<[f32]>> {
        self.heads
            .iter()
            .find(|(start, _)| *start == pos)
            .map(|(_, h)| h.clone())
    }
}

/// One play of a clip from a start position, owned by a voice.
pub struct Session {
    /// Counts up per player on the control side.
    pub id: u64,
    pub audio: Arc<ClipAudio>,
    pub params: Params,
    /// Loop at the out point; the control side and the reader share it.
    pub looping: Arc<AtomicBool>,
    /// Play from the next block on (else stopped or paused at `pos`).
    pub play: bool,
    /// Paused rather than stopped while not playing.
    pub paused: bool,
    /// A streamed clip: its first frames from the start, in play order (not
    /// beyond the out point), then `ring`.
    pub head: Option<Arc<[f32]>>,
    pub ring: Option<rtrb::Consumer<f32>>,
    pos: u64,
    /// Frames played since the start (the place in the ring's order).
    t: u64,
    /// The `t` of the ring's next frame.
    ring_t: u64,
    head_frames: u64,
    wrapped: bool,
    loop_now: bool,
    /// An update without interruption: `pos` is the position at this sample
    /// clock (a block's start); the first block it plays in skips ahead to
    /// its own start, so it plays where the other mixer's session is.
    pub align: Option<u64>,
    stage: Box<[f32]>,
    stage_pos: usize,
    stage_len: usize,
}

impl Session {
    /// A session of `audio` from `start`. `head` and `ring` for a streamed
    /// clip (the ring continues where the head ends).
    pub fn new(
        id: u64,
        audio: Arc<ClipAudio>,
        params: Params,
        looping: Arc<AtomicBool>,
        start: u64,
        head: Option<Arc<[f32]>>,
        ring: Option<rtrb::Consumer<f32>>,
    ) -> Self {
        let ch = audio.channels.max(1);
        let head_frames = head.as_ref().map_or(0, |h| (h.len() / ch) as u64);
        Self {
            id,
            audio,
            params,
            looping,
            play: false,
            paused: false,
            head,
            ring,
            pos: start,
            t: 0,
            ring_t: head_frames,
            head_frames,
            wrapped: false,
            loop_now: false,
            align: None,
            stage: vec![0.0; STAGE_FRAMES * 2].into_boxed_slice(),
            stage_pos: 0,
            stage_len: 0,
        }
    }

    pub fn position(&self) -> u64 {
        self.pos
    }

    /// Looped at least once (the clip's fade in is over).
    pub fn wrapped(&self) -> bool {
        self.wrapped
    }

    /// Continue a play that looped already (`wrapped`), as another mixer's.
    pub fn set_wrapped(&mut self, wrapped: bool) {
        self.wrapped = wrapped;
    }

    /// Move `frames` ahead as playing would (looping at the out point), without
    /// sound; a streamed clip's ring frames are skipped as they come.
    pub fn skip(&mut self, mut frames: u64) {
        let p = self.params;
        while frames > 0 {
            if self.pos >= p.out_point {
                if self.loop_now && p.loop_start < p.out_point {
                    self.pos = p.loop_start;
                    self.wrapped = true;
                } else {
                    return;
                }
            }
            let step = frames.min(p.out_point - self.pos);
            self.pos += step;
            self.t += step;
            frames -= step;
        }
    }

    /// The clip's fades at the current position (a fade in only before the
    /// first loop, the fade out only without a loop).
    fn envelope(&self) -> f32 {
        let p = &self.params;
        let mut g = p.gain;
        if p.fade_in > 0 && !self.wrapped && self.pos >= p.in_point {
            let into = self.pos - p.in_point;
            if into < p.fade_in {
                g *= p.curve.gain(into as f32 / p.fade_in as f32);
            }
        }
        if p.fade_out > 0 && !self.loop_now && self.pos < p.out_point {
            let left = p.out_point - self.pos - 1;
            if left < p.fade_out {
                g *= p.curve.gain(left as f32 / p.fade_out as f32);
            }
        }
        g
    }

    fn refill(&mut self) -> bool {
        let ch = self.audio.channels.max(1);
        let Some(ring) = self.ring.as_mut() else {
            return false;
        };
        let n = (ring.slots() / ch).min(STAGE_FRAMES);
        if n == 0 {
            return false;
        }
        let Ok(chunk) = ring.read_chunk(n * ch) else {
            return false;
        };
        let (a, b) = chunk.as_slices();
        self.stage[..a.len()].copy_from_slice(a);
        self.stage[a.len()..a.len() + b.len()].copy_from_slice(b);
        chunk.commit_all();
        self.stage_pos = 0;
        self.stage_len = n;
        true
    }

    /// The ring's frame `t`: frames that came too late (after an underrun)
    /// are skipped first. `None`: not there yet.
    fn ring_frame(&mut self, t: u64) -> Option<usize> {
        while self.ring_t < t {
            if self.stage_pos < self.stage_len {
                let skip = ((t - self.ring_t) as usize).min(self.stage_len - self.stage_pos);
                self.stage_pos += skip;
                self.ring_t += skip as u64;
                continue;
            }
            if !self.refill() {
                return None;
            }
        }
        if self.stage_pos == self.stage_len && !self.refill() {
            return None;
        }
        let at = self.stage_pos;
        self.stage_pos += 1;
        self.ring_t += 1;
        Some(at)
    }

    /// The frame at the current position (L, R); `missing` when the ring had
    /// none.
    fn fetch(&mut self, missing: &mut bool) -> (f32, f32) {
        let ch = self.audio.channels.max(1);
        let pick = |s: &[f32], frame: usize| {
            let i = frame * ch;
            match (s.get(i), s.get(i + ch - 1)) {
                (Some(l), Some(r)) => (*l, *r),
                _ => (0.0, 0.0),
            }
        };
        if let Some(full) = self.audio.full.as_deref() {
            return pick(full, self.pos as usize);
        }
        if self.t < self.head_frames {
            if let Some(h) = self.head.as_deref() {
                return pick(h, self.t as usize);
            }
        }
        match self.ring_frame(self.t) {
            Some(at) => {
                let stage = &self.stage[..self.stage_len * ch];
                pick(stage, at)
            }
            None => {
                *missing = true;
                (0.0, 0.0)
            }
        }
    }

    /// The next frame with the clip's fades, advancing; `None` at the natural
    /// end (the out point without a loop).
    fn next(&mut self, missing: &mut bool) -> Option<(f32, f32)> {
        let p = self.params;
        if self.pos >= p.out_point {
            if self.loop_now && p.loop_start < p.out_point {
                self.pos = p.loop_start;
                self.wrapped = true;
            } else {
                return None;
            }
        }
        let (l, r) = self.fetch(missing);
        let g = self.envelope();
        self.pos += 1;
        self.t += 1;
        Some((l * g, r * g))
    }
}

/// What one player shares with the control side.
#[derive(Default)]
pub struct PlayerCounters {
    pub state: AtomicU8,
    pub position: AtomicU64,
    /// The session the voice plays (0: none).
    pub session: AtomicU64,
    pub underruns: AtomicU64,
    /// Natural ends (the out point without a loop).
    pub ends: AtomicU64,
    /// Fades (`fade`) that ended.
    pub faded: AtomicU64,
    /// The session looped at least once.
    pub wrapped: AtomicBool,
    /// Something moves besides the clip: a crossfade or cut, a pause's or
    /// resume's fade, a `fade`, the clip gain ramping.
    pub moving: AtomicBool,
}

/// The players' counters with the block they apply at (a sequence lock: odd
/// while the DSP thread writes).
pub struct BankCounters {
    seq: AtomicU64,
    /// The mixer sample clock at the end of the last block.
    pub index: AtomicU64,
    pub players: Vec<PlayerCounters>,
}

impl Default for BankCounters {
    fn default() -> Self {
        Self {
            seq: AtomicU64::new(0),
            index: AtomicU64::new(0),
            players: (0..MAX_PLAYERS)
                .map(|_| PlayerCounters::default())
                .collect(),
        }
    }
}

/// One player's values as of one block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerSample {
    pub state: PlayState,
    pub position: u64,
    pub session: u64,
    pub underruns: u64,
    pub ends: u64,
    pub faded: u64,
    pub wrapped: bool,
    pub moving: bool,
}

impl BankCounters {
    /// Every player's values and the sample clock they apply at, consistent.
    pub fn read(&self) -> (u64, [PlayerSample; MAX_PLAYERS]) {
        let empty = PlayerSample {
            state: PlayState::Empty,
            position: 0,
            session: 0,
            underruns: 0,
            ends: 0,
            faded: 0,
            wrapped: false,
            moving: false,
        };
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 % 2 == 1 {
                std::hint::spin_loop();
                continue;
            }
            let mut out = [empty; MAX_PLAYERS];
            for (o, c) in out.iter_mut().zip(&self.players) {
                *o = PlayerSample {
                    state: PlayState::from_u8(c.state.load(Ordering::Relaxed)),
                    position: c.position.load(Ordering::Relaxed),
                    session: c.session.load(Ordering::Relaxed),
                    underruns: c.underruns.load(Ordering::Relaxed),
                    ends: c.ends.load(Ordering::Relaxed),
                    faded: c.faded.load(Ordering::Relaxed),
                    wrapped: c.wrapped.load(Ordering::Relaxed),
                    moving: c.moving.load(Ordering::Relaxed),
                };
            }
            let index = self.index.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == s1 {
                return (index, out);
            }
        }
    }
}

/// A message for the players (inside `Command::Player`).
pub enum PlayerCommand {
    /// Load `session` (it plays at once with `session.play`). A playing
    /// session before it crossfades over `crossfade` samples (equal power),
    /// or is cut with a 10 ms fade (`crossfade` 0).
    Load {
        player: usize,
        session: Box<Session>,
        crossfade: u32,
    },
    /// Nothing loaded (a playing clip is cut with a 10 ms fade).
    Unload { player: usize },
    /// Play from the position (a paused one fades in over 10 ms).
    Play { player: usize },
    /// Pause after a 10 ms fade.
    Pause { player: usize },
    /// Fade out over `samples` with the clip's curve, then stop.
    Fade { player: usize, samples: u32 },
    /// New gain and fades for the loaded session (its points stay).
    Params { player: usize, params: Params },
}

struct Voice {
    current: Option<Box<Session>>,
    outgoing: Option<Box<Session>>,
    /// Crossfade of `outgoing` into `current`: length (0: a cut, the old one
    /// fades over [`DECLICK`] alone) and progress.
    xfade_len: u32,
    xfade_done: u32,
    /// The new clip's side of a crossfade: length and progress.
    xin_len: u32,
    xin_done: u32,
    state: PlayState,
    /// +1 fading in after a resume, −1 fading out into a pause.
    declick: i8,
    declick_done: u32,
    /// A user fade: length and progress.
    fade_len: u32,
    fade_done: u32,
    /// The clip gain as it ramps to a new value.
    gain: f32,
    left: Box<[f32]>,
    right: Box<[f32]>,
    sounding: bool,
}

impl Voice {
    fn new(block: usize) -> Self {
        Self {
            current: None,
            outgoing: None,
            xfade_len: 0,
            xfade_done: 0,
            xin_len: 0,
            xin_done: 0,
            state: PlayState::Empty,
            declick: 0,
            declick_done: 0,
            fade_len: 0,
            fade_done: 0,
            gain: 1.0,
            left: vec![0.0; block].into_boxed_slice(),
            right: vec![0.0; block].into_boxed_slice(),
            sounding: false,
        }
    }

    fn playing(&self) -> bool {
        matches!(self.state, PlayState::Playing | PlayState::Fading)
    }

    /// The state as the API shows it: the one the commands lead to. The
    /// 10 ms fade into a pause is internal, so it already reads paused (D343).
    fn shown_state(&self) -> PlayState {
        if self.declick == -1 && self.playing() {
            PlayState::Paused
        } else {
            self.state
        }
    }

    /// `old` stops sounding: kept as the outgoing clip of a fade, or returned.
    fn retire(&mut self, old: Box<Session>, len: u32, ret: &mut dyn FnMut(Box<Session>)) {
        if let Some(prev) = self.outgoing.take() {
            ret(prev);
        }
        self.outgoing = Some(old);
        self.xfade_len = len;
        self.xfade_done = 0;
    }

    fn command(&mut self, c: PlayerCommand, ret: &mut dyn FnMut(Box<Session>)) {
        match c {
            PlayerCommand::Load {
                session, crossfade, ..
            } => {
                let was_playing = self.playing();
                let mut session = session;
                session.loop_now = session.looping.load(Ordering::Relaxed);
                self.state = if session.play {
                    PlayState::Playing
                } else if session.paused {
                    PlayState::Paused
                } else {
                    PlayState::Stopped
                };
                self.gain = session.params.gain;
                self.declick = 0;
                self.fade_len = 0;
                self.fade_done = 0;
                self.xin_len = 0;
                self.xin_done = 0;
                match self.current.replace(session) {
                    Some(old) if was_playing => {
                        // A crossfade only into a clip that plays.
                        let len = if self.state == PlayState::Playing {
                            crossfade
                        } else {
                            0
                        };
                        self.xin_len = len;
                        self.retire(old, len, ret);
                    }
                    Some(old) => ret(old),
                    None => {}
                }
            }
            PlayerCommand::Unload { .. } => {
                let was_playing = self.playing();
                if let Some(old) = self.current.take() {
                    if was_playing {
                        self.retire(old, 0, ret);
                    } else {
                        ret(old);
                    }
                }
                self.state = PlayState::Empty;
                self.declick = 0;
                self.fade_len = 0;
            }
            PlayerCommand::Play { .. } => {
                if let Some(s) = self.current.as_mut() {
                    if matches!(self.state, PlayState::Stopped | PlayState::Paused) {
                        // A resume fades in; a start at the in point has the
                        // clip's own fade in.
                        if self.state == PlayState::Paused || s.pos != s.params.in_point {
                            self.declick = 1;
                            self.declick_done = 0;
                        }
                        s.play = true;
                        self.state = PlayState::Playing;
                    } else if self.declick == -1 {
                        // Play during the fade into a pause: back up from here.
                        self.declick = 1;
                        self.declick_done = DECLICK - self.declick_done.min(DECLICK);
                    }
                }
            }
            PlayerCommand::Pause { .. } => {
                if self.playing() && self.declick != -1 {
                    let from = if self.declick == 1 {
                        DECLICK - self.declick_done.min(DECLICK)
                    } else {
                        0
                    };
                    self.declick = -1;
                    self.declick_done = from;
                }
            }
            PlayerCommand::Fade { samples, .. } => {
                if self.playing() {
                    self.fade_len = samples.max(1);
                    self.fade_done = 0;
                    self.state = PlayState::Fading;
                }
            }
            PlayerCommand::Params { params, .. } => {
                if let Some(s) = self.current.as_mut() {
                    s.params.gain = params.gain;
                    s.params.fade_in = params.fade_in;
                    s.params.fade_out = params.fade_out;
                    s.params.curve = params.curve;
                }
            }
        }
    }

    /// A crossfade, cut, declick, fade or gain ramp runs.
    fn moving(&self) -> bool {
        self.outgoing.is_some()
            || self.declick != 0
            || self.state == PlayState::Fading
            || self.xin_done < self.xin_len
            || self
                .current
                .as_ref()
                .is_some_and(|s| (self.gain - s.params.gain).abs() > 1e-6 && self.playing())
    }

    /// Render the block that starts at sample clock `start` into `left`/`right`.
    fn process(
        &mut self,
        block: usize,
        start: u64,
        c: &PlayerCounters,
        ret: &mut dyn FnMut(Box<Session>),
    ) {
        if let Some(s) = self.current.as_mut() {
            if let Some(at) = s.align.take() {
                s.loop_now = s.looping.load(Ordering::Relaxed);
                s.skip(start.saturating_sub(at));
            }
        }
        if self.current.is_none() && self.outgoing.is_none() {
            if self.sounding {
                self.left[..block].fill(0.0);
                self.right[..block].fill(0.0);
                self.sounding = false;
            }
            return;
        }
        self.left[..block].fill(0.0);
        self.right[..block].fill(0.0);
        self.sounding = true;
        let mut missing = false;
        // The outgoing clip of a crossfade or a cut.
        if let Some(mut old) = self.outgoing.take() {
            old.loop_now = old.looping.load(Ordering::Relaxed);
            let len = if self.xfade_len == 0 {
                DECLICK
            } else {
                self.xfade_len
            };
            let mut done = self.xfade_done;
            let mut ended = false;
            let mut ignored = false;
            for k in 0..block {
                if done >= len {
                    ended = true;
                    break;
                }
                let x = (len - 1 - done) as f32 / len as f32;
                let g = if self.xfade_len == 0 {
                    x
                } else {
                    FadeCurve::EqualPower.gain(x)
                };
                match old.next(&mut ignored) {
                    Some((l, r)) => {
                        self.left[k] += l * g;
                        self.right[k] += r * g;
                    }
                    None => {
                        ended = true;
                        break;
                    }
                }
                done += 1;
            }
            self.xfade_done = done;
            if ended || done >= len {
                ret(old);
            } else {
                self.outgoing = Some(old);
            }
        }
        let Some(s) = self.current.as_mut() else {
            return;
        };
        s.loop_now = s.looping.load(Ordering::Relaxed);
        if !matches!(self.state, PlayState::Playing | PlayState::Fading) {
            c.position.store(s.pos, Ordering::Relaxed);
            return;
        }
        let target = s.params.gain;
        let step = 1.0 / DECLICK as f32;
        for k in 0..block {
            // The clip gain ramps (its value is in the envelope; this is the
            // ratio to the old one).
            let ramp = if (self.gain - target).abs() > 1e-6 && target != 0.0 {
                self.gain += (target - self.gain).clamp(-step, step);
                self.gain / target
            } else {
                self.gain = target;
                1.0
            };
            let mut g = ramp;
            if self.xin_done < self.xin_len {
                g *= FadeCurve::EqualPower.gain(self.xin_done as f32 / self.xin_len as f32);
                self.xin_done += 1;
            }
            match self.declick {
                1 => {
                    g *= self.declick_done as f32 / DECLICK as f32;
                    self.declick_done += 1;
                    if self.declick_done >= DECLICK {
                        self.declick = 0;
                    }
                }
                -1 => {
                    if self.declick_done >= DECLICK {
                        self.declick = 0;
                        self.state = PlayState::Paused;
                        s.play = false;
                        s.paused = true;
                        break;
                    }
                    g *= (DECLICK - 1 - self.declick_done) as f32 / DECLICK as f32;
                    self.declick_done += 1;
                }
                _ => {}
            }
            if self.state == PlayState::Fading {
                if self.fade_done >= self.fade_len {
                    self.state = PlayState::Stopped;
                    s.play = false;
                    c.faded.fetch_add(1, Ordering::Relaxed);
                    break;
                }
                let x = (self.fade_len - 1 - self.fade_done) as f32 / self.fade_len as f32;
                g *= s.params.curve.gain(x);
                self.fade_done += 1;
            }
            match s.next(&mut missing) {
                Some((l, r)) => {
                    self.left[k] += l * g;
                    self.right[k] += r * g;
                }
                None => {
                    self.state = PlayState::Stopped;
                    s.play = false;
                    c.ends.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
        }
        // The pause's fade may end exactly at the block's end.
        if self.declick == -1 && self.declick_done >= DECLICK {
            self.declick = 0;
            self.state = PlayState::Paused;
            s.play = false;
            s.paused = true;
        }
        if self.state == PlayState::Fading && self.fade_done >= self.fade_len {
            self.state = PlayState::Stopped;
            s.play = false;
            c.faded.fetch_add(1, Ordering::Relaxed);
        }
        if missing {
            c.underruns.fetch_add(1, Ordering::Relaxed);
        }
        c.position.store(s.pos, Ordering::Relaxed);
    }
}

/// The players of the DSP thread.
pub struct PlayerBank {
    voices: Vec<Voice>,
    block: usize,
}

impl PlayerBank {
    pub fn new(block: usize) -> Self {
        Self {
            voices: (0..MAX_PLAYERS).map(|_| Voice::new(block)).collect(),
            block,
        }
    }

    pub fn command(&mut self, c: PlayerCommand, ret: &mut dyn FnMut(Box<Session>)) {
        let player = match &c {
            PlayerCommand::Load { player, .. }
            | PlayerCommand::Unload { player }
            | PlayerCommand::Play { player }
            | PlayerCommand::Pause { player }
            | PlayerCommand::Fade { player, .. }
            | PlayerCommand::Params { player, .. } => *player,
        };
        match self.voices.get_mut(player) {
            Some(v) => v.command(c, ret),
            None => {
                if let PlayerCommand::Load { session, .. } = c {
                    ret(session);
                }
            }
        }
    }

    /// Render the block that ends at sample index `end` and publish the
    /// players' state.
    pub fn process(&mut self, end: u64, c: &BankCounters, ret: &mut dyn FnMut(Box<Session>)) {
        let block = self.block;
        let start = end.saturating_sub(block as u64);
        c.seq.fetch_add(1, Ordering::AcqRel);
        for (v, pc) in self.voices.iter_mut().zip(&c.players) {
            v.process(block, start, pc, ret);
            pc.state.store(v.shown_state() as u8, Ordering::Relaxed);
            pc.moving.store(v.moving(), Ordering::Relaxed);
            pc.wrapped.store(
                v.current.as_ref().is_some_and(|s| s.wrapped),
                Ordering::Relaxed,
            );
            pc.session
                .store(v.current.as_ref().map_or(0, |s| s.id), Ordering::Relaxed);
            if let Some(s) = v.current.as_ref() {
                pc.position.store(s.pos, Ordering::Relaxed);
            }
        }
        c.index.store(end, Ordering::Relaxed);
        c.seq.fetch_add(1, Ordering::Release);
    }

    /// Channel `channel` (0 or 1) of player `player`'s block, while it sounds.
    pub fn channel(&self, player: usize, channel: usize) -> Option<&[f32]> {
        let v = self.voices.get(player)?;
        if !v.sounding {
            return None;
        }
        match channel {
            0 => Some(&v.left[..self.block]),
            1 => Some(&v.right[..self.block]),
            _ => None,
        }
    }

    /// Hand every session back (the thread stops).
    pub fn drain(&mut self, ret: &mut dyn FnMut(Box<Session>)) {
        for v in &mut self.voices {
            if let Some(s) = v.current.take() {
                ret(s);
            }
            if let Some(s) = v.outgoing.take() {
                ret(s);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: usize = 96;

    fn params(len: u64) -> Params {
        Params {
            in_point: 0,
            out_point: len,
            loop_start: 0,
            fade_in: 0,
            fade_out: 0,
            curve: FadeCurve::Linear,
            gain: 1.0,
        }
    }

    /// A stereo clip in RAM whose sample n is n (L) and −n (R), scaled.
    fn ramp_clip(len: u64) -> Arc<ClipAudio> {
        let mut v = Vec::with_capacity(len as usize * 2);
        for n in 0..len {
            v.push(n as f32 / 1e6);
            v.push(-(n as f32) / 1e6);
        }
        Arc::new(ClipAudio {
            channels: 2,
            length: len,
            full: Some(v.into_boxed_slice()),
            heads: Vec::new(),
        })
    }

    fn sine_clip(len: u64, hz: f64) -> Arc<ClipAudio> {
        let v: Vec<f32> = (0..len)
            .map(|n| (2.0 * std::f64::consts::PI * hz * n as f64 / 48_000.0).sin() as f32)
            .collect();
        Arc::new(ClipAudio {
            channels: 1,
            length: len,
            full: Some(v.into_boxed_slice()),
            heads: Vec::new(),
        })
    }

    #[allow(clippy::vec_box)]
    struct Rig {
        bank: PlayerBank,
        counters: BankCounters,
        returned: Vec<Box<Session>>,
        end: u64,
    }

    impl Rig {
        fn new() -> Self {
            Self {
                bank: PlayerBank::new(B),
                counters: BankCounters::default(),
                returned: Vec::with_capacity(64),
                end: 0,
            }
        }
        fn cmd(&mut self, c: PlayerCommand) {
            let r = &mut self.returned;
            self.bank.command(c, &mut |s| r.push(s));
        }
        /// One block; player 0's L and R.
        fn block(&mut self) -> (Vec<f32>, Vec<f32>) {
            self.end += B as u64;
            let r = &mut self.returned;
            self.bank
                .process(self.end, &self.counters, &mut |s| r.push(s));
            let l = self
                .bank
                .channel(0, 0)
                .map_or(vec![0.0; B], <[f32]>::to_vec);
            let rr = self
                .bank
                .channel(0, 1)
                .map_or(vec![0.0; B], <[f32]>::to_vec);
            (l, rr)
        }
        fn sample(&self) -> PlayerSample {
            self.counters.read().1[0]
        }
    }

    fn session(id: u64, audio: Arc<ClipAudio>, p: Params, start: u64, play: bool) -> Box<Session> {
        let mut s = Session::new(
            id,
            audio,
            p,
            Arc::new(AtomicBool::new(false)),
            start,
            None,
            None,
        );
        s.play = play;
        Box::new(s)
    }

    #[test]
    fn curves_run_from_zero_to_one() {
        for c in [
            FadeCurve::Linear,
            FadeCurve::EqualPower,
            FadeCurve::Db,
            FadeCurve::SCurve,
        ] {
            assert_eq!(c.gain(0.0), 0.0);
            assert_eq!(c.gain(1.0), 1.0);
            let mut last = 0.0;
            for k in 1..100 {
                let g = c.gain(k as f32 / 100.0);
                assert!(g > last && g < 1.0, "{c:?} rises");
                last = g;
            }
        }
        assert!((FadeCurve::EqualPower.gain(0.5) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);
        assert!((FadeCurve::SCurve.gain(0.5) - 0.5).abs() < 1e-6);
        assert!((FadeCurve::Db.gain(0.5) - 10f32.powf(-1.5)).abs() < 1e-6);
        let names: Vec<String> = [
            FadeCurve::Linear,
            FadeCurve::EqualPower,
            FadeCurve::Db,
            FadeCurve::SCurve,
        ]
        .iter()
        .map(|c| serde_json::to_string(c).unwrap())
        .collect();
        assert_eq!(
            names,
            ["\"linear\"", "\"equal-power\"", "\"db\"", "\"s-curve\""]
        );
    }

    #[test]
    fn play_starts_in_the_first_block() {
        let mut r = Rig::new();
        r.block();
        r.cmd(PlayerCommand::Load {
            player: 0,
            session: session(1, ramp_clip(48_000), params(48_000), 0, true),
            crossfade: 0,
        });
        let (l, rr) = r.block();
        // Sample 0 is 0; sample k of the block is clip sample k.
        for k in 0..B {
            assert_eq!(l[k], k as f32 / 1e6);
            assert_eq!(rr[k], -(k as f32) / 1e6);
        }
        let s = r.sample();
        assert_eq!(s.state, PlayState::Playing);
        assert_eq!(s.position, B as u64);
        assert_eq!(s.session, 1);
        assert_eq!(r.counters.read().0, 2 * B as u64);
    }

    #[test]
    fn a_stopped_load_is_silent_until_play() {
        let mut r = Rig::new();
        let mut p = params(48_000);
        p.in_point = 1000;
        r.cmd(PlayerCommand::Load {
            player: 0,
            session: session(1, ramp_clip(48_000), p, 1000, false),
            crossfade: 0,
        });
        let (l, _) = r.block();
        assert!(l.iter().all(|x| *x == 0.0));
        assert_eq!(r.sample().state, PlayState::Stopped);
        assert_eq!(r.sample().position, 1000);
        r.cmd(PlayerCommand::Play { player: 0 });
        let (l, _) = r.block();
        assert_eq!(l[0], 1000.0 / 1e6, "from the in point, no fade");
        assert_eq!(r.sample().position, 1000 + B as u64);
    }

    #[test]
    fn pause_fades_and_holds_the_position() {
        let mut r = Rig::new();
        r.cmd(PlayerCommand::Load {
            player: 0,
            session: session(1, ramp_clip(48_000), params(48_000), 0, true),
            crossfade: 0,
        });
        for _ in 0..10 {
            r.block();
        }
        r.cmd(PlayerCommand::Pause { player: 0 });
        // The 10 ms fade (480 samples = 5 blocks), then paused; it reads
        // paused from the first block on (D343).
        let mut tail = Vec::new();
        for _ in 0..6 {
            tail.extend(r.block().0);
            assert_eq!(r.sample().state, PlayState::Paused);
        }
        assert_eq!(r.sample().state, PlayState::Paused);
        let at = r.sample().position;
        assert_eq!(at, 10 * B as u64 + DECLICK as u64);
        assert!(
            tail[DECLICK as usize - 1].abs() < 1e-9
                && tail[DECLICK as usize..].iter().all(|x| *x == 0.0)
        );
        for _ in 0..3 {
            r.block();
        }
        assert_eq!(r.sample().position, at, "paused");
        r.cmd(PlayerCommand::Play { player: 0 });
        let (l, _) = r.block();
        assert_eq!(l[0], 0.0, "resumes with a fade in");
        assert!(
            (l[B - 1] - (at + B as u64 - 1) as f32 / 1e6 * (B - 1) as f32 / DECLICK as f32).abs()
                < 1e-6
        );
        assert_eq!(r.sample().position, at + B as u64);
    }

    #[test]
    fn natural_end_stops_at_the_out_point_and_fades_to_zero() {
        for curve in [
            FadeCurve::Linear,
            FadeCurve::EqualPower,
            FadeCurve::Db,
            FadeCurve::SCurve,
        ] {
            let mut r = Rig::new();
            let mut p = params(4800);
            p.in_point = 480;
            p.out_point = 3000;
            p.fade_in = 960;
            p.fade_out = 960;
            p.curve = curve;
            let dc = Arc::new(ClipAudio {
                channels: 1,
                length: 4800,
                full: Some(vec![1.0; 4800].into_boxed_slice()),
                heads: Vec::new(),
            });
            r.cmd(PlayerCommand::Load {
                player: 0,
                session: session(1, dc, p, 480, true),
                crossfade: 0,
            });
            let mut out = Vec::new();
            for _ in 0..40 {
                out.extend(r.block().0);
            }
            let played = 3000 - 480;
            assert_eq!(out[0], 0.0, "{curve:?}: the fade in starts at 0");
            assert!(
                (out[960] - 1.0).abs() < 1e-6,
                "{curve:?}: full after the fade in"
            );
            assert_eq!(
                out[played - 1],
                0.0,
                "{curve:?}: the fade out ends at 0 at the out point"
            );
            assert!(out[played - 2] > 0.0 && out[played - 2] < 0.05);
            assert!(out[played..].iter().all(|x| *x == 0.0));
            let s = r.sample();
            assert_eq!(s.state, PlayState::Stopped);
            assert_eq!(s.position, 3000);
            assert_eq!(s.ends, 1);
        }
    }

    #[test]
    fn a_loop_of_a_sine_has_no_seam() {
        // 1 kHz at 48 kHz: 48 samples per period; a loop of whole periods.
        let mut r = Rig::new();
        let mut p = params(48_000);
        p.in_point = 0;
        p.loop_start = 4800;
        p.out_point = 9600;
        p.fade_out = 2400; // not used while looping
        let s = Session::new(
            1,
            sine_clip(48_000, 1000.0),
            p,
            Arc::new(AtomicBool::new(true)),
            0,
            None,
            None,
        );
        let mut s = Box::new(s);
        s.play = true;
        r.cmd(PlayerCommand::Load {
            player: 0,
            session: s,
            crossfade: 0,
        });
        let mut out = Vec::new();
        for _ in 0..401 {
            out.extend(r.block().0);
        }
        // The largest step between samples is that of the sine itself.
        let max_step = 2.0 * (std::f32::consts::PI / 48.0).sin() + 1e-4;
        for w in out.windows(2) {
            assert!((w[1] - w[0]).abs() <= max_step, "a jump at the seam");
        }
        // Across the seam the sine goes on exactly (no fade at the seam).
        for k in 0..96 {
            assert!((out[9600 + k] - out[4800 + k]).abs() < 1e-6);
        }
        assert_eq!(r.sample().state, PlayState::Playing);
        // 401 blocks = 38496 samples: 9600 + 6 loops of 4800 + 96.
        assert_eq!(r.sample().position, 4800 + 96);
    }

    #[test]
    fn a_handed_over_play_goes_on_sample_exact() {
        // Mixer A plays a looping ramp clip with a fade in; mixer B takes it
        // over from A's position at a sample clock, loads it a few blocks
        // later and plays the same samples as A from then on (loop seam and
        // the fade in already done included).
        let mut p = params(20_000);
        p.loop_start = 1_000;
        p.out_point = 6_000;
        p.fade_in = 960;
        let clip = ramp_clip(20_000);
        let looping = || Arc::new(AtomicBool::new(true));
        let mut a = Rig::new();
        let mut sa = Session::new(1, clip.clone(), p, looping(), 0, None, None);
        sa.play = true;
        a.cmd(PlayerCommand::Load {
            player: 0,
            session: Box::new(sa),
            crossfade: 0,
        });
        let mut out_a = Vec::new();
        for _ in 0..70 {
            out_a.push(a.block());
        }
        // The snapshot: A's state after block 70 (past the first loop).
        let (index, samples) = a.counters.read();
        let snap = samples[0];
        assert!(snap.wrapped && !snap.moving && snap.state == PlayState::Playing);
        // B runs on the same block clock, its own players stopped, and gets
        // the session four blocks later.
        let mut b = Rig::new();
        b.end = a.end;
        for _ in 0..4 {
            out_a.push(a.block());
            b.block();
        }
        let mut sb = Session::new(2, clip, p, looping(), snap.position, None, None);
        sb.play = true;
        sb.set_wrapped(snap.wrapped);
        sb.align = Some(index);
        b.cmd(PlayerCommand::Load {
            player: 0,
            session: Box::new(sb),
            crossfade: 0,
        });
        for k in 0..120 {
            let x = a.block();
            let y = b.block();
            assert_eq!(x, y, "block {k} after the takeover");
        }
        assert_eq!(a.sample().position, b.sample().position);
        assert!(!b.sample().moving);
    }

    #[test]
    fn skip_loops_and_stops_at_the_out_point() {
        let mut p = params(1_000);
        p.loop_start = 200;
        let mut s = session(1, ramp_clip(1_000), p, 100, true);
        s.loop_now = true;
        s.skip(1_000);
        // 100 + 900 to the out point, then 100 into the loop.
        assert_eq!((s.position(), s.wrapped()), (300, true));
        let mut once = session(2, ramp_clip(1_000), p, 100, true);
        once.skip(5_000);
        assert_eq!((once.position(), once.wrapped()), (1_000, false));
    }

    #[test]
    fn fade_ends_at_zero_and_stops() {
        let mut r = Rig::new();
        let dc = Arc::new(ClipAudio {
            channels: 1,
            length: 48_000,
            full: Some(vec![1.0; 48_000].into_boxed_slice()),
            heads: Vec::new(),
        });
        let mut p = params(48_000);
        p.curve = FadeCurve::SCurve;
        r.cmd(PlayerCommand::Load {
            player: 0,
            session: session(1, dc, p, 0, true),
            crossfade: 0,
        });
        r.block();
        r.cmd(PlayerCommand::Fade {
            player: 0,
            samples: 960,
        });
        let (l, _) = r.block();
        assert_eq!(r.sample().state, PlayState::Fading);
        assert!((l[0] - 1.0).abs() < 1e-3);
        let mut out = l;
        for _ in 0..12 {
            out.extend(r.block().0);
        }
        assert_eq!(out[959], 0.0);
        assert!(out[960..].iter().all(|x| *x == 0.0));
        let s = r.sample();
        assert_eq!(s.state, PlayState::Stopped);
        assert_eq!(s.faded, 1);
        assert_eq!(s.position, B as u64 + 960);
    }

    #[test]
    fn crossfade_into_a_new_clip() {
        let mut r = Rig::new();
        let ones = |v: f32| {
            Arc::new(ClipAudio {
                channels: 1,
                length: 48_000,
                full: Some(vec![v; 48_000].into_boxed_slice()),
                heads: Vec::new(),
            })
        };
        r.cmd(PlayerCommand::Load {
            player: 0,
            session: session(1, ones(1.0), params(48_000), 0, true),
            crossfade: 0,
        });
        r.block();
        r.cmd(PlayerCommand::Load {
            player: 0,
            session: session(2, ones(0.5), params(48_000), 0, true),
            crossfade: 960,
        });
        let mut out = Vec::new();
        for _ in 0..12 {
            out.extend(r.block().0);
        }
        // Start: all old; middle: both at −3 dB; end: all new.
        assert!((out[0] - 1.0).abs() < 1e-3);
        let mid = 480;
        let g = FadeCurve::EqualPower.gain(0.5);
        assert!(
            (out[mid] - (g * 1.0 + g * 0.5)).abs() < 2e-3,
            "{}",
            out[mid]
        );
        assert!((out[959] - 0.5).abs() < 2e-3);
        assert!(out[960..].iter().all(|x| (*x - 0.5).abs() < 1e-6));
        assert_eq!(r.returned.len(), 1, "the old session came back");
        assert_eq!(r.sample().session, 2);
    }

    #[test]
    fn a_cut_fades_the_old_clip_over_10_ms() {
        let mut r = Rig::new();
        let ones = Arc::new(ClipAudio {
            channels: 1,
            length: 48_000,
            full: Some(vec![1.0; 48_000].into_boxed_slice()),
            heads: Vec::new(),
        });
        r.cmd(PlayerCommand::Load {
            player: 0,
            session: session(1, ones.clone(), params(48_000), 0, true),
            crossfade: 0,
        });
        r.block();
        // Stop: a stopped session at the in point replaces it.
        r.cmd(PlayerCommand::Load {
            player: 0,
            session: session(2, ones, params(48_000), 0, false),
            crossfade: 0,
        });
        let mut out = Vec::new();
        for _ in 0..6 {
            out.extend(r.block().0);
        }
        assert!(out[0] > 0.99 && out[479] == 0.0 && out[480..].iter().all(|x| *x == 0.0));
        assert_eq!(r.sample().state, PlayState::Stopped);
        assert_eq!(r.sample().position, 0);
    }

    #[test]
    fn a_streamed_clip_counts_underruns_and_keeps_its_position() {
        // A mono clip whose sample n is n; head of 960 frames, the rest from
        // a ring we feed by hand.
        let len = 48_000u64;
        let all: Vec<f32> = (0..len).map(|n| n as f32).collect();
        let head: Arc<[f32]> = all[..960].to_vec().into();
        let audio = Arc::new(ClipAudio {
            channels: 1,
            length: len,
            full: None,
            heads: vec![(0, head.clone())],
        });
        let (mut tx, rx) = rtrb::RingBuffer::new(48_000);
        let mut s = Session::new(
            1,
            audio,
            params(len),
            Arc::new(AtomicBool::new(false)),
            0,
            Some(head),
            Some(rx),
        );
        s.play = true;
        let mut r = Rig::new();
        r.cmd(PlayerCommand::Load {
            player: 0,
            session: Box::new(s),
            crossfade: 0,
        });
        // The ring has 960 … 1439 (5 blocks); then it stalls.
        for n in 960..1440 {
            tx.push(n as f32).unwrap();
        }
        let mut out = Vec::new();
        for _ in 0..15 {
            out.extend(r.block().0);
        }
        // Head (10 blocks) and ring (5 blocks) played in order.
        for (n, x) in out.iter().enumerate() {
            assert_eq!(*x, n as f32);
        }
        assert_eq!(r.sample().underruns, 0);
        // Two blocks with nothing: silence, two underruns, position moves on.
        for _ in 0..2 {
            let (l, _) = r.block();
            assert!(l.iter().all(|x| *x == 0.0));
        }
        assert_eq!(r.sample().underruns, 2);
        assert_eq!(r.sample().position, 17 * B as u64);
        // The reader catches up: the late frames are skipped, the audio is
        // at its right place.
        for n in 1440..4000 {
            tx.push(n as f32).unwrap();
        }
        let (l, _) = r.block();
        for (k, x) in l.iter().enumerate() {
            assert_eq!(*x, (17 * B + k) as f32);
        }
        assert_eq!(r.sample().underruns, 2);
        assert_eq!(r.sample().position, 18 * B as u64);
    }

    #[test]
    fn no_allocation_while_players_play() {
        let mut r = Rig::new();
        let mut rings = Vec::new();
        // 16 players: half in RAM, half streamed, all looping.
        let len = 96_000u64;
        let mut sessions = Vec::new();
        for p in 0..MAX_PLAYERS {
            let mut pp = params(len);
            pp.fade_in = 4800;
            pp.loop_start = 1000;
            let s = if p % 2 == 0 {
                Session::new(
                    p as u64 + 1,
                    sine_clip(len, 440.0),
                    pp,
                    Arc::new(AtomicBool::new(true)),
                    0,
                    None,
                    None,
                )
            } else {
                let head: Arc<[f32]> = vec![0.25; 2 * 4800].into();
                let audio = Arc::new(ClipAudio {
                    channels: 2,
                    length: len,
                    full: None,
                    heads: vec![(0, head.clone())],
                });
                let (tx, rx) = rtrb::RingBuffer::new(2 * 96_000);
                rings.push(tx);
                Session::new(
                    p as u64 + 1,
                    audio,
                    pp,
                    Arc::new(AtomicBool::new(true)),
                    0,
                    Some(head),
                    Some(rx),
                )
            };
            let mut s = Box::new(s);
            s.play = true;
            sessions.push((p, s));
        }
        for tx in &mut rings {
            for _ in 0..2 * 60_000 {
                tx.push(0.5).unwrap();
            }
        }
        let mut ring_back = rtrb::RingBuffer::<Box<Session>>::new(64);
        let before = crate::test_alloc::allocations();
        for (p, s) in sessions.drain(..) {
            r.bank.command(
                PlayerCommand::Load {
                    player: p,
                    session: s,
                    crossfade: 0,
                },
                &mut |s| {
                    let _ = ring_back.0.push(s);
                },
            );
        }
        let started = std::time::Instant::now();
        let blocks = 1000;
        for n in 0..blocks {
            if n == 300 {
                for p in 0..MAX_PLAYERS {
                    r.bank
                        .command(PlayerCommand::Pause { player: p }, &mut |_| {});
                }
            }
            if n == 320 {
                for p in 0..MAX_PLAYERS {
                    r.bank
                        .command(PlayerCommand::Play { player: p }, &mut |_| {});
                }
            }
            if n == 600 {
                for p in 0..MAX_PLAYERS {
                    r.bank.command(
                        PlayerCommand::Fade {
                            player: p,
                            samples: 4800,
                        },
                        &mut |_| {},
                    );
                }
            }
            r.bank.process((n + 1) * B as u64, &r.counters, &mut |s| {
                let _ = ring_back.0.push(s);
            });
        }
        let elapsed = started.elapsed();
        assert_eq!(crate::test_alloc::allocations() - before, 0);
        eprintln!(
            "16 players: {:.1} µs per {B}-sample block ({blocks} blocks, debug build: {})",
            elapsed.as_secs_f64() * 1e6 / blocks as f64,
            cfg!(debug_assertions)
        );
        // Every player played, paused, resumed and faded out.
        for p in 0..MAX_PLAYERS {
            let s = r.counters.read().1[p];
            assert_eq!(s.state, PlayState::Stopped, "player {p}");
            assert_eq!(s.faded, 1);
        }
    }
}
