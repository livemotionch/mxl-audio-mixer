//! Audio players and the audio pool on the control side (Livemotion fork,
//! lm-mxl-stack `docs/audio-player.md` §4, D333–D338).
//!
//! [`Players`] holds the pool, the reader thread and per player what was last
//! sent to the DSP thread (the clip, the loop switch, where it was played
//! from). The transport's state and position come from the DSP thread's
//! counters. The players' names, load modes and loaded clips and the cart
//! pages are part of the show ([`crate::mix::player`]).

pub mod decode;
pub mod pool;
pub mod reader;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde_json::{json, Value};

use crate::engine::player::{PlayState, PlayerCommand, PlayerSample, Session, MAX_PLAYERS};
use crate::mix::model::Patch;
use crate::mix::player::{player_slot, LoadMode};
use crate::mix::Mix;
use pool::{EndAction, Pool, PoolError};

/// The shortest `fade` (10 ms).
pub const MIN_FADE_MS: f64 = 10.0;

/// A clip without a loop that ends sooner than this keeps a handover waiting:
/// its end action (`next`) would run in both mixers.
pub const HANDOVER_END_MARGIN: u64 = 3 * 48_000;

/// One player as an update without interruption hands it over (`crate::handover`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Live {
    pub clip: Option<String>,
    pub state: PlayState,
    /// At the sample clock of the snapshot (a block's start).
    pub position: u64,
    /// Looped at least once (no fade in again).
    #[serde(default)]
    pub wrapped: bool,
    #[serde(rename = "loop")]
    pub looping: bool,
    /// The cart key it was played from (its end action `next`).
    #[serde(default)]
    pub from_cart: Option<(String, usize)>,
}

/// Where player commands go and the players' state comes from: the engine,
/// or a test's player bank.
pub trait Sink {
    fn send(&mut self, c: PlayerCommand);
    /// The sample clock and every player's values as of the last block.
    fn sample(&self) -> (u64, [PlayerSample; MAX_PLAYERS]);
}

impl Sink for crate::engine::Engine {
    fn send(&mut self, c: PlayerCommand) {
        crate::engine::Engine::send(self, crate::engine::Command::Player(c));
    }

    fn sample(&self) -> (u64, [PlayerSample; MAX_PLAYERS]) {
        self.counters.players.read()
    }
}

/// Why a player action failed, with the HTTP status the API answers.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// 400
    Invalid(String),
    /// 404
    NotFound(String),
    /// 409
    Conflict(String),
    /// 413
    Full(String),
    /// 415
    Unsupported(String),
    /// 500
    Internal(String),
}

impl Error {
    pub fn status(&self) -> u16 {
        match self {
            Error::Invalid(_) => 400,
            Error::NotFound(_) => 404,
            Error::Conflict(_) => 409,
            Error::Full(_) => 413,
            Error::Unsupported(_) => 415,
            Error::Internal(_) => 500,
        }
    }

    pub fn message(&self) -> &str {
        match self {
            Error::Invalid(m)
            | Error::NotFound(m)
            | Error::Conflict(m)
            | Error::Full(m)
            | Error::Unsupported(m)
            | Error::Internal(m) => m,
        }
    }
}

impl From<PoolError> for Error {
    fn from(e: PoolError) -> Self {
        match e {
            PoolError::NotFound(m) => Error::NotFound(m),
            PoolError::Invalid(m) => Error::Invalid(m),
            PoolError::Conflict(m) => Error::Conflict(m),
            PoolError::Full(m) => Error::Full(m),
            PoolError::Io(m) => Error::Internal(m),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// What the control side last sent to one player.
#[derive(Default)]
struct Rt {
    clip: Option<String>,
    looping: Arc<AtomicBool>,
    /// The last session sent (0: none).
    session: u64,
    /// The cart key it was played from (page id, key index).
    from_cart: Option<(String, usize)>,
    seen_ends: u64,
    seen_faded: u64,
}

pub struct Players {
    pub pool: Pool,
    reader: reader::Reader,
    rt: Vec<Rt>,
    next_session: u64,
    /// Counts changes of the players' transport (the events push them).
    pub revision: tokio::sync::watch::Sender<u64>,
    /// Counts changes of the pool.
    pub pool_revision: tokio::sync::watch::Sender<u64>,
}

fn not_found(id: &str) -> Error {
    Error::NotFound(format!("player {id} does not exist"))
}

impl Players {
    /// The players with the pool in `dir`, limited to `limit` bytes.
    pub fn new(dir: &std::path::Path, limit: u64) -> Self {
        Self {
            pool: Pool::open(dir, limit),
            reader: reader::Reader::start(),
            rt: (0..MAX_PLAYERS).map(|_| Rt::default()).collect(),
            next_session: 1,
            revision: tokio::sync::watch::channel(0).0,
            pool_revision: tokio::sync::watch::channel(0).0,
        }
    }

    fn changed(&self) {
        self.revision.send_modify(|r| *r += 1);
    }

    fn pool_changed(&self) {
        self.pool_revision.send_modify(|r| *r += 1);
    }

    /// The slot of player `id` of `mix`.
    fn slot(mix: &Mix, id: &str) -> Result<usize> {
        let slot = player_slot(id).ok_or_else(|| not_found(id))?;
        if slot >= mix.players.len() {
            return Err(not_found(id));
        }
        Ok(slot)
    }

    /// A session of clip `clip` from `start`; a streamed clip's ring is given
    /// to the reader.
    fn session(
        &mut self,
        slot: usize,
        clip: &str,
        start: u64,
        play: bool,
        paused: bool,
    ) -> Result<Box<Session>> {
        let c = self
            .pool
            .get(clip)
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("clip {clip} does not exist")))?;
        let audio = self.pool.audio(clip)?;
        let params = c.params();
        let looping = self.rt[slot].looping.clone();
        let id = self.next_session;
        self.next_session += 1;
        let (head, ring) = if audio.full.is_some() {
            (None, None)
        } else {
            let n = pool::HEAD_FRAMES.min(params.out_point.saturating_sub(start));
            let head = match audio.head_at(start) {
                Some(h) if (h.len() / c.channels) as u64 == n => h,
                _ => self.pool.read_frames(clip, start, n)?.into(),
            };
            let (tx, rx) = reader::ring(c.channels);
            self.reader.add(reader::Job {
                path: self.pool.pcm_file(clip),
                audio: audio.clone(),
                out_point: params.out_point,
                loop_start: params.loop_start,
                looping: looping.clone(),
                next: start + n,
                ring: tx,
            });
            (Some(head), Some(rx))
        };
        let mut s = Session::new(id, audio, params, looping, start, head, ring);
        s.play = play;
        s.paused = paused;
        self.rt[slot].session = id;
        Ok(Box::new(s))
    }

    fn state(&self, slot: usize, sink: &dyn Sink) -> (PlayState, u64) {
        if self.rt[slot].clip.is_none() {
            return (PlayState::Empty, 0);
        }
        let s = sink.sample().1[slot];
        (s.state, s.position)
    }

    fn loaded(&self, slot: usize, id: &str) -> Result<String> {
        self.rt[slot]
            .clip
            .clone()
            .ok_or_else(|| Error::Conflict(format!("player {id} has nothing loaded")))
    }

    /// Load `clip` (cut or crossfade by the player's load mode while it
    /// plays); the loop is the clip's.
    pub fn load(
        &mut self,
        mix: &Mix,
        sink: &mut dyn Sink,
        id: &str,
        clip: &str,
        play: bool,
    ) -> Result<()> {
        self.load_from(mix, sink, id, clip, play, None)
    }

    fn load_from(
        &mut self,
        mix: &Mix,
        sink: &mut dyn Sink,
        id: &str,
        clip: &str,
        play: bool,
        cart: Option<(String, usize)>,
    ) -> Result<()> {
        let slot = Self::slot(mix, id)?;
        let c = self
            .pool
            .get(clip)
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("clip {clip} does not exist")))?;
        // While it plays, the new clip takes over (cut or crossfade).
        let play = play || self.playing(slot, sink);
        // A new loop switch: the old session (fading out) keeps its own.
        self.rt[slot].looping = Arc::new(AtomicBool::new(c.looping));
        let session = self.session(slot, clip, c.in_samples, play, false)?;
        let config = &mix.players[slot];
        let crossfade = match config.load_mode {
            LoadMode::Crossfade => (config.crossfade_ms * 48.0).round() as u32,
            LoadMode::Cut => 0,
        };
        sink.send(PlayerCommand::Load {
            player: slot,
            session,
            crossfade,
        });
        self.rt[slot].clip = Some(clip.to_string());
        self.rt[slot].from_cart = cart;
        self.keep_cached(mix);
        self.changed();
        Ok(())
    }

    /// A new stopped (or paused) session of the loaded clip at `pos`.
    fn recue(
        &mut self,
        slot: usize,
        sink: &mut dyn Sink,
        pos: u64,
        play: bool,
        paused: bool,
    ) -> Result<()> {
        let Some(clip) = self.rt[slot].clip.clone() else {
            return Ok(());
        };
        let session = self.session(slot, &clip, pos, play, paused)?;
        sink.send(PlayerCommand::Load {
            player: slot,
            session,
            crossfade: 0,
        });
        self.changed();
        Ok(())
    }

    /// Play from the position; at the out point (after the end) from the in
    /// point.
    pub fn play(&mut self, mix: &Mix, sink: &mut dyn Sink, id: &str) -> Result<()> {
        let slot = Self::slot(mix, id)?;
        let clip = self.loaded(slot, id)?;
        let (state, pos) = self.state(slot, sink);
        let sample = sink.sample().1[slot];
        let applied = sample.session == self.rt[slot].session;
        let out = self.pool.get(&clip).map_or(0, |c| c.out_samples);
        if applied && state == PlayState::Stopped && pos >= out {
            let start = self.pool.get(&clip).map_or(0, |c| c.in_samples);
            return self.recue(slot, sink, start, true, false);
        }
        sink.send(PlayerCommand::Play { player: slot });
        self.changed();
        Ok(())
    }

    pub fn pause(&mut self, mix: &Mix, sink: &mut dyn Sink, id: &str) -> Result<()> {
        let slot = Self::slot(mix, id)?;
        self.loaded(slot, id)?;
        sink.send(PlayerCommand::Pause { player: slot });
        self.changed();
        Ok(())
    }

    /// Stop at the in point (a playing clip fades over 10 ms).
    pub fn stop(&mut self, mix: &Mix, sink: &mut dyn Sink, id: &str) -> Result<()> {
        let slot = Self::slot(mix, id)?;
        let clip = self.loaded(slot, id)?;
        let start = self.pool.get(&clip).map_or(0, |c| c.in_samples);
        self.rt[slot].from_cart = None;
        self.recue(slot, sink, start, false, false)
    }

    /// Go to `pos`. A cue only moves the position (D343): a playing (or
    /// fading) player plays on from there, a paused one stays paused there,
    /// a stopped one stays stopped there.
    pub fn cue(&mut self, mix: &Mix, sink: &mut dyn Sink, id: &str, pos: u64) -> Result<()> {
        let slot = Self::slot(mix, id)?;
        let clip = self.loaded(slot, id)?;
        let c = self
            .pool
            .get(&clip)
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("clip {clip} does not exist")))?;
        if pos >= c.out_samples {
            return Err(Error::Invalid(format!(
                "position_samples must be below the out point {}",
                c.out_samples
            )));
        }
        let (state, _) = self.state(slot, sink);
        let play = matches!(state, PlayState::Playing | PlayState::Fading);
        self.recue(slot, sink, pos, play, state == PlayState::Paused)
    }

    /// Fade out over `ms` (default the clip's fade out, at least 10 ms), then
    /// stop at the in point.
    pub fn fade(
        &mut self,
        mix: &Mix,
        sink: &mut dyn Sink,
        id: &str,
        ms: Option<f64>,
    ) -> Result<()> {
        let slot = Self::slot(mix, id)?;
        let clip = self.loaded(slot, id)?;
        let default = self.pool.get(&clip).map_or(0.0, |c| c.fade_out_ms);
        let ms = ms.unwrap_or(default);
        if !ms.is_finite() || !(0.0..=pool::MAX_FADE_MS).contains(&ms) {
            return Err(Error::Invalid(format!(
                "ms must be 0 to {}",
                pool::MAX_FADE_MS
            )));
        }
        let samples = (ms.max(MIN_FADE_MS) * 48.0).round() as u32;
        sink.send(PlayerCommand::Fade {
            player: slot,
            samples,
        });
        self.changed();
        Ok(())
    }

    /// Loop this play or not.
    pub fn set_loop(&mut self, mix: &Mix, sink: &mut dyn Sink, id: &str, on: bool) -> Result<()> {
        let _ = sink;
        let slot = Self::slot(mix, id)?;
        self.loaded(slot, id)?;
        self.rt[slot].looping.store(on, Ordering::Relaxed);
        self.changed();
        Ok(())
    }

    pub fn unload(&mut self, mix: &Mix, sink: &mut dyn Sink, id: &str) -> Result<()> {
        let slot = Self::slot(mix, id)?;
        self.unload_slot(slot, sink);
        self.keep_cached(mix);
        Ok(())
    }

    fn unload_slot(&mut self, slot: usize, sink: &mut dyn Sink) {
        if self.rt[slot].clip.take().is_some() {
            sink.send(PlayerCommand::Unload { player: slot });
        }
        self.rt[slot].session = 0;
        self.rt[slot].from_cart = None;
        self.changed();
    }

    /// An uploaded clip is in the pool.
    pub fn clip_added(&mut self, clip: pool::Clip) {
        self.pool.commit(clip);
        self.pool_changed();
    }

    /// The cart pages changed: their clips stay in RAM.
    pub fn carts_changed(&mut self, mix: &Mix) {
        self.keep_cached(mix);
    }

    /// Player `slot` plays or fades.
    pub fn playing(&self, slot: usize, sink: &dyn Sink) -> bool {
        matches!(
            self.state(slot, sink).0,
            PlayState::Playing | PlayState::Fading
        )
    }

    /// The players that play clip `clip`, and those that have it loaded.
    fn using(&self, clip: &str, sink: &dyn Sink) -> (Vec<usize>, Vec<usize>) {
        let loaded: Vec<usize> = (0..MAX_PLAYERS)
            .filter(|&s| self.rt[s].clip.as_deref() == Some(clip))
            .collect();
        let playing = loaded
            .iter()
            .copied()
            .filter(|&s| self.playing(s, sink))
            .collect();
        (playing, loaded)
    }

    /// Clip `clip` may be removed: no player plays it (409 otherwise).
    pub fn check_remove(&self, clip: &str, sink: &dyn Sink) -> Result<()> {
        if self.pool.get(clip).is_none() {
            return Err(Error::NotFound(format!("clip {clip} does not exist")));
        }
        let (playing, _) = self.using(clip, sink);
        if let Some(s) = playing.first() {
            return Err(Error::Conflict(format!(
                "clip {clip} plays on {}",
                crate::mix::player::player_id(s + 1)
            )));
        }
        Ok(())
    }

    /// Remove clip `clip`: players that have it loaded unload it (the cart
    /// keys are the show's: the caller clears them).
    pub fn remove_clip(&mut self, mix: &Mix, sink: &mut dyn Sink, clip: &str) -> Result<()> {
        self.check_remove(clip, sink)?;
        let (_, loaded) = self.using(clip, sink);
        for s in loaded {
            self.unload_slot(s, sink);
        }
        self.pool.remove(clip)?;
        self.keep_cached(mix);
        self.pool_changed();
        Ok(())
    }

    /// After a clip's PATCH: a loaded, waiting player takes its new points;
    /// a playing one its gain and fades (its points at the next load or stop).
    pub fn clip_changed(&mut self, sink: &mut dyn Sink, clip: &str) {
        self.pool_changed();
        let Some(c) = self.pool.get(clip).cloned() else {
            return;
        };
        let (_, loaded) = self.using(clip, sink);
        for slot in loaded {
            let (state, pos) = self.state(slot, sink);
            match state {
                PlayState::Playing | PlayState::Fading => sink.send(PlayerCommand::Params {
                    player: slot,
                    params: c.params(),
                }),
                PlayState::Paused if (c.in_samples..c.out_samples).contains(&pos) => {
                    let _ = self.recue(slot, sink, pos, false, true);
                }
                _ => {
                    let _ = self.recue(slot, sink, c.in_samples, false, false);
                }
            }
        }
    }

    /// Play cart key `index` of page `page`: load and play it on its player;
    /// if that player plays that very clip, stop it.
    pub fn play_key(
        &mut self,
        mix: &Mix,
        sink: &mut dyn Sink,
        page: &str,
        index: usize,
    ) -> Result<String> {
        let p = mix
            .carts
            .iter()
            .find(|p| p.id == page)
            .ok_or_else(|| Error::NotFound(format!("cart page {page} does not exist")))?;
        let key = p
            .keys
            .get(index)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::NotFound(format!("cart page {page} has no key {index}")))?;
        let player = p
            .key_player(index)
            .ok_or_else(|| Error::Conflict(format!("cart page {page} key {index} has no player")))?
            .to_string();
        let slot = Self::slot(mix, &player)?;
        if self.rt[slot].clip.as_deref() == Some(key.clip.as_str()) && self.playing(slot, sink) {
            self.stop(mix, sink, &player)?;
        } else {
            let clip = key.clip.clone();
            self.load_from(
                mix,
                sink,
                &player,
                &clip,
                true,
                Some((page.to_string(), index)),
            )?;
        }
        Ok(player)
    }

    /// The DSP thread's ends: a fade that ended stops at the in point; a
    /// natural end of a clip with the end action `next` plays the next key of
    /// the cart page it was played from. Every 10 ms.
    pub fn tick(&mut self, mix: &Mix, sink: &mut dyn Sink) {
        let (_, samples) = sink.sample();
        for (slot, s) in samples.iter().enumerate() {
            let rt = &mut self.rt[slot];
            let faded = s.faded != rt.seen_faded;
            let ended = s.ends != rt.seen_ends;
            rt.seen_faded = s.faded;
            rt.seen_ends = s.ends;
            if (!faded && !ended) || s.session != rt.session {
                continue;
            }
            let Some(clip) = rt.clip.clone() else {
                continue;
            };
            let from_cart = rt.from_cart.clone();
            self.changed();
            let c = self.pool.get(&clip).cloned();
            if faded {
                let start = c.map_or(0, |c| c.in_samples);
                let _ = self.recue(slot, sink, start, false, false);
                continue;
            }
            let next = c.map(|c| c.end_action) == Some(EndAction::Next);
            if let (true, Some((page, index))) = (next, from_cart) {
                let has = mix
                    .carts
                    .iter()
                    .find(|p| p.id == page)
                    .is_some_and(|p| p.keys.get(index + 1).is_some_and(Option::is_some));
                if has {
                    if let Err(e) = self.play_key(mix, sink, &page, index + 1) {
                        tracing::warn!(
                            "player: end action next of cart {page} key {index}: {}",
                            e.message()
                        );
                    }
                }
            }
        }
    }

    /// The show's players changed (count): players that are gone unload.
    pub fn sync(&mut self, mix: &Mix, sink: &mut dyn Sink) {
        for slot in mix.players.len()..MAX_PLAYERS {
            if self.rt[slot].clip.is_some() {
                self.unload_slot(slot, sink);
            }
        }
        self.keep_cached(mix);
    }

    /// After a start: every player of the show loads its clip again, stopped
    /// at its in point. Clips missing from the pool are reported.
    pub fn restore(&mut self, mix: &Mix, sink: &mut dyn Sink) -> Vec<String> {
        let mut warnings = Vec::new();
        for (slot, p) in mix.players.iter().enumerate() {
            let Some(clip) = &p.clip else { continue };
            if self.pool.get(clip).is_none() {
                warnings.push(format!(
                    "player {}: clip {clip} is missing from the pool",
                    p.id
                ));
                continue;
            }
            if let Err(e) = self.load(mix, sink, &p.id, clip, false) {
                warnings.push(format!("player {}: clip {clip}: {}", p.id, e.message()));
            }
            let _ = slot;
        }
        for page in &mix.carts {
            for (i, key) in page.keys.iter().enumerate() {
                if let Some(k) = key.as_ref().filter(|k| self.pool.get(&k.clip).is_none()) {
                    warnings.push(format!(
                        "cart page {} key {i}: clip {} is missing from the pool",
                        page.id, k.clip
                    ));
                }
            }
        }
        warnings
    }

    /// Write the loaded clips into the show's players; `true` if one changed.
    pub fn store_loaded(&self, mix: &mut Mix) -> bool {
        let mut changed = false;
        for (slot, p) in mix.players.iter_mut().enumerate() {
            let clip = self.rt[slot].clip.clone();
            if p.clip != clip {
                p.clip = clip;
                changed = true;
            }
        }
        changed
    }

    /// Keep in RAM the clips that are loaded or on a cart key.
    fn keep_cached(&mut self, mix: &Mix) {
        let mut keep: std::collections::BTreeSet<String> =
            self.rt.iter().filter_map(|r| r.clip.clone()).collect();
        for page in &mix.carts {
            keep.extend(page.keys.iter().flatten().map(|k| k.clip.clone()));
        }
        self.pool.keep_cached(&keep);
    }

    /// Player `slot` of `mix` as the API shows it.
    fn player_json(&self, mix: &Mix, slot: usize, s: &PlayerSample) -> Value {
        let p = &mix.players[slot];
        let rt = &self.rt[slot];
        let clip = rt.clip.as_deref().and_then(|c| self.pool.get(c));
        let (state, position) = match clip {
            None => (PlayState::Empty, 0),
            Some(_) => (s.state, s.position),
        };
        let remaining = clip.map(|c| c.out_samples.saturating_sub(position));
        json!({
            "id": p.id,
            "name": p.name,
            "clip": rt.clip,
            "state": state,
            "position_samples": position,
            "remaining_samples": remaining,
            "loop": rt.looping.load(Ordering::Relaxed),
            "load_mode": p.load_mode,
            "crossfade_ms": p.crossfade_ms,
            "underruns": s.underruns,
        })
    }

    pub fn player(&self, mix: &Mix, sink: &dyn Sink, id: &str) -> Result<Value> {
        let slot = Self::slot(mix, id)?;
        let (_, samples) = sink.sample();
        Ok(self.player_json(mix, slot, &samples[slot]))
    }

    /// `{"players": [...]}` and the sample clock it applies at.
    pub fn list(&self, mix: &Mix, sink: &dyn Sink) -> (u64, Value) {
        let (index, samples) = sink.sample();
        let list: Vec<Value> = (0..mix.players.len())
            .map(|slot| self.player_json(mix, slot, &samples[slot]))
            .collect();
        (index, json!({"players": list}))
    }

    /// Why the players can't be handed over now (a command under way, a fade,
    /// a clip about to end), or `None`.
    pub fn moving(&self, mix: &Mix, sink: &dyn Sink) -> Option<String> {
        let (_, samples) = sink.sample();
        for (slot, p) in mix.players.iter().enumerate() {
            let (rt, s) = (&self.rt[slot], &samples[slot]);
            if rt.clip.is_none() {
                continue;
            }
            if s.session != rt.session {
                return Some(format!("player {}: a command is under way", p.id));
            }
            if s.moving {
                return Some(format!("player {} fades", p.id));
            }
            let looping = rt.looping.load(Ordering::Relaxed);
            let out = rt
                .clip
                .as_deref()
                .and_then(|c| self.pool.get(c))
                .map_or(0, |c| c.out_samples);
            if s.state == PlayState::Playing
                && !looping
                && out.saturating_sub(s.position) < HANDOVER_END_MARGIN
            {
                return Some(format!("player {} ends in less than 3 s", p.id));
            }
        }
        None
    }

    /// Every player of `mix` as handed over, and the sample clock its
    /// position applies at.
    pub fn live(&self, mix: &Mix, sink: &dyn Sink) -> (u64, Vec<Live>) {
        let (index, samples) = sink.sample();
        let live = (0..mix.players.len())
            .map(|slot| {
                let (rt, s) = (&self.rt[slot], &samples[slot]);
                let state = if rt.clip.is_none() {
                    PlayState::Empty
                } else {
                    s.state
                };
                Live {
                    clip: rt.clip.clone(),
                    state,
                    position: s.position,
                    wrapped: s.wrapped,
                    looping: rt.looping.load(Ordering::Relaxed),
                    from_cart: rt.from_cart.clone(),
                }
            })
            .collect();
        (index, live)
    }

    /// Take over another mixer's players (`live` at sample clock `index`): a
    /// playing one plays on where that mixer's is at each block, a paused or
    /// stopped one waits at its position. Answers what could not be taken.
    pub fn restore_live(
        &mut self,
        mix: &Mix,
        sink: &mut dyn Sink,
        index: u64,
        live: &[Live],
    ) -> Vec<String> {
        let mut warnings = Vec::new();
        for (slot, l) in live.iter().enumerate().take(mix.players.len()) {
            let id = &mix.players[slot].id;
            let Some(clip) = l.clip.clone() else {
                self.unload_slot(slot, sink);
                continue;
            };
            if self.pool.get(&clip).is_none() {
                warnings.push(format!("player {id}: clip {clip} is missing from the pool"));
                self.unload_slot(slot, sink);
                continue;
            }
            self.rt[slot].looping = Arc::new(AtomicBool::new(l.looping));
            let playing = matches!(l.state, PlayState::Playing | PlayState::Fading);
            let paused = l.state == PlayState::Paused;
            match self.session(slot, &clip, l.position, playing, paused) {
                Ok(mut session) => {
                    session.set_wrapped(l.wrapped);
                    if playing {
                        session.align = Some(index);
                    }
                    sink.send(PlayerCommand::Load {
                        player: slot,
                        session,
                        crossfade: 0,
                    });
                    self.rt[slot].clip = Some(clip);
                    self.rt[slot].from_cart = l.from_cart.clone();
                }
                Err(e) => {
                    warnings.push(format!("player {id}: clip {clip}: {}", e.message()));
                }
            }
        }
        self.keep_cached(mix);
        self.changed();
        warnings
    }

    /// The pool as it is on disk now (another mixer's uploads).
    pub fn reread_pool(&mut self, mix: &Mix) {
        self.pool.reread();
        self.keep_cached(mix);
        self.pool_changed();
    }

    /// Some player plays or fades.
    pub fn any_playing(&self, mix: &Mix, sink: &dyn Sink) -> bool {
        (0..mix.players.len()).any(|s| self.playing(s, sink))
    }

    /// For the status: `{"count", "playing"}`.
    pub fn status(&self, mix: &Mix, sink: &dyn Sink) -> Value {
        let playing = (0..mix.players.len())
            .filter(|&s| self.playing(s, sink))
            .count();
        json!({"count": mix.players.len(), "playing": playing})
    }

    pub fn pool_status(&self) -> Value {
        json!({
            "used_bytes": self.pool.used_bytes(),
            "limit_bytes": self.pool.limit_bytes(),
            "clips": self.pool.len(),
        })
    }

    /// Players that strip patches of `mix` read.
    pub fn patched(mix: &Mix) -> std::collections::BTreeSet<String> {
        mix.strips
            .iter()
            .flat_map(|s| s.patches())
            .filter_map(|p| match p {
                Some(Patch::Player(p)) => Some(p.player.clone()),
                _ => None,
            })
            .collect()
    }

    /// For the metrics: underruns per player, the pool's bytes and the
    /// players that play.
    pub fn metric_values(&self, mix: &Mix, sink: &dyn Sink) -> (Vec<(String, u64)>, u64, usize) {
        let (_, samples) = sink.sample();
        let underruns = mix
            .players
            .iter()
            .enumerate()
            .map(|(slot, p)| (p.id.clone(), samples[slot].underruns))
            .collect();
        let playing = (0..mix.players.len())
            .filter(|&s| self.playing(s, sink))
            .count();
        (underruns, self.pool.used_bytes(), playing)
    }
}
