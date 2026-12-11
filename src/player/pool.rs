//! The audio pool (D334): clips decoded once to 48 kHz float32 in
//! `<MIXER_STATE_DIR>/pool/`: `c-<n>.f32` (interleaved little-endian PCM),
//! `c-<n>.json` (the clip's settings) and `c-<n>.peaks.json` (the waveform
//! overview). `pool.json` holds the next clip number (never reused).

use std::collections::{BTreeMap, HashMap};
use std::io::Write as _;
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::decode::Decoded;
use crate::engine::player::{ClipAudio, FadeCurve, Params};

/// A clip shorter than this is kept in RAM whole (frames: 30 s).
pub const FULL_FRAMES: u64 = 30 * 48_000;
/// The head kept in RAM of a streamed clip, at its in point and its loop
/// point (frames: 1 s).
pub const HEAD_FRAMES: u64 = 48_000;
/// The waveform overview's step (10 ms).
pub const PEAK_STEP: usize = 480;
/// Most gain of a clip.
pub const GAIN_MIN_DB: f64 = -60.0;
pub const GAIN_MAX_DB: f64 = 40.0;
/// The longest fade of a clip.
pub const MAX_FADE_MS: f64 = 600_000.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EndAction {
    #[default]
    Stop,
    Next,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Source {
    pub filename: String,
    pub format: String,
    pub rate: u32,
    pub channels: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClipLoudness {
    pub integrated_lufs: Option<f64>,
    pub lra_lu: Option<f64>,
    pub true_peak_dbtp: Option<f64>,
}

/// A clip of the pool, as the API shows it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub id: String,
    pub name: String,
    pub colour: Option<String>,
    pub tags: Vec<String>,
    pub channels: usize,
    pub length_samples: u64,
    pub source: Source,
    pub loudness: ClipLoudness,
    pub in_samples: u64,
    pub out_samples: u64,
    pub loop_samples: u64,
    pub fade_in_ms: f64,
    pub fade_out_ms: f64,
    pub fade_curve: FadeCurve,
    pub gain_db: f64,
    #[serde(rename = "loop")]
    pub looping: bool,
    pub end_action: EndAction,
    pub bytes: u64,
}

impl Clip {
    /// The DSP's view of the clip's points and fades.
    pub fn params(&self) -> Params {
        let ms = |v: f64| (v * 48.0).round().max(0.0) as u64;
        Params {
            in_point: self.in_samples,
            out_point: self.out_samples,
            loop_start: self.loop_samples,
            fade_in: ms(self.fade_in_ms),
            fade_out: ms(self.fade_out_ms),
            curve: self.fade_curve,
            gain: 10f64.powf(self.gain_db / 20.0) as f32,
        }
    }

    /// The clip number of `c-<n>`.
    fn number(&self) -> u64 {
        clip_number(&self.id).unwrap_or(0)
    }
}

fn clip_number(id: &str) -> Option<u64> {
    id.strip_prefix("c-")?.parse().ok()
}

/// The editable fields (`PATCH /api/v1/pool/clips/{id}`, a JSON merge).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClipPatch {
    pub name: Option<String>,
    #[serde(default, deserialize_with = "double_option")]
    pub colour: Option<Option<String>>,
    pub tags: Option<Vec<String>>,
    pub in_samples: Option<u64>,
    pub out_samples: Option<u64>,
    pub loop_samples: Option<u64>,
    pub fade_in_ms: Option<f64>,
    pub fade_out_ms: Option<f64>,
    pub fade_curve: Option<FadeCurve>,
    pub gain_db: Option<f64>,
    #[serde(rename = "loop")]
    pub looping: Option<bool>,
    pub end_action: Option<EndAction>,
}

/// `null` is `Some(None)` (clear), absent is `None` (keep).
fn double_option<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<Option<String>>, D::Error> {
    Option::<String>::deserialize(d).map(Some)
}

/// Why a pool action failed (the API maps it to a status).
#[derive(Debug, Clone, PartialEq)]
pub enum PoolError {
    NotFound(String),
    Invalid(String),
    /// The clip is not in a state for this (no loudness to normalise to).
    Conflict(String),
    Full(String),
    Io(String),
}

impl PoolError {
    pub fn message(&self) -> &str {
        match self {
            PoolError::NotFound(m)
            | PoolError::Invalid(m)
            | PoolError::Conflict(m)
            | PoolError::Full(m)
            | PoolError::Io(m) => m,
        }
    }
}

fn io(e: impl std::fmt::Display) -> PoolError {
    PoolError::Io(e.to_string())
}

/// A decoded upload with what was measured, ready to be stored.
pub struct Prepared {
    pub clip: Clip,
    pub samples: Vec<f32>,
    pub waveform: serde_json::Value,
}

/// Measure and describe a decoded upload (CPU work, no lock needed).
pub fn prepare(d: Decoded, filename: &str, name: Option<String>) -> Prepared {
    let frames = d.frames();
    let loudness = measure(&d.samples, d.channels);
    let waveform = waveform(&d.samples, d.channels);
    let stem = Path::new(filename)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Clip".into());
    let clip = Clip {
        id: String::new(),
        name: name.filter(|n| !n.trim().is_empty()).unwrap_or(stem),
        colour: None,
        tags: Vec::new(),
        channels: d.channels,
        length_samples: frames,
        source: Source {
            filename: filename.to_string(),
            format: d.format.clone(),
            rate: d.rate,
            channels: d.channels,
        },
        loudness,
        in_samples: 0,
        out_samples: frames,
        loop_samples: 0,
        fade_in_ms: 0.0,
        fade_out_ms: 0.0,
        fade_curve: FadeCurve::Linear,
        gain_db: 0.0,
        looping: false,
        end_action: EndAction::Stop,
        bytes: d.samples.len() as u64 * 4,
    };
    Prepared {
        clip,
        samples: d.samples,
        waveform,
    }
}

/// EBU R128 loudness of the clip as it is heard (a mono clip plays on both
/// channels: measured as two equal channels), its range and true peak.
pub fn measure(samples: &[f32], channels: usize) -> ClipLoudness {
    use crate::dsp::loudness::{Loudness, SegmentMeter};
    use crate::dsp::truepeak::{taps, TruePeak};
    let ch = channels.max(1);
    let (mut meter, mut segments) = SegmentMeter::new(2);
    let mut loudness = Loudness::new(vec![1.0, 1.0]);
    let taps = taps();
    let mut tp = [TruePeak::default(), TruePeak::default()];
    let mut peak = 0f32;
    // The segment meter takes blocks of at most one segment (480).
    let block = 480;
    let mut bufs = [vec![0f32; block], vec![0f32; block]];
    let frames = samples.len() / ch;
    let mut start = 0usize;
    while start < frames {
        let n = block.min(frames - start);
        for (c, buf) in bufs.iter_mut().enumerate() {
            let src = c.min(ch - 1);
            for (k, x) in buf[..n].iter_mut().enumerate() {
                *x = samples[(start + k) * ch + src];
            }
        }
        for (c, buf) in bufs.iter().enumerate() {
            meter.feed(start as u64, c, &buf[..n]);
            if c < ch {
                peak = peak.max(tp[c].run(&taps, &buf[..n]));
            }
        }
        while let Ok(s) = segments.pop() {
            loudness.push(&s);
        }
        start += n;
    }
    let v = loudness.values();
    let finite = |x: f64| x.is_finite().then(|| (x * 10.0).round() / 10.0);
    let integrated = finite(v.integrated);
    ClipLoudness {
        integrated_lufs: integrated,
        lra_lu: integrated.and_then(|_| finite(v.range)),
        true_peak_dbtp: (peak > 0.0)
            .then(|| (20.0 * f64::from(peak).log10() * 10.0).round() / 10.0),
    }
}

/// Per channel the largest |sample| of every 10 ms, 3 decimals.
pub fn waveform(samples: &[f32], channels: usize) -> serde_json::Value {
    let ch = channels.max(1);
    let frames = samples.len() / ch;
    let peaks: Vec<Vec<f64>> = (0..ch)
        .map(|c| {
            (0..frames)
                .step_by(PEAK_STEP)
                .map(|start| {
                    let end = (start + PEAK_STEP).min(frames);
                    let m = (start..end).fold(0f32, |m, f| m.max(samples[f * ch + c].abs()));
                    (f64::from(m.min(1.0)) * 1000.0).round() / 1000.0
                })
                .collect()
        })
        .collect();
    serde_json::json!({"step_samples": PEAK_STEP, "channels": ch, "peaks": peaks})
}

pub struct Pool {
    dir: PathBuf,
    limit: u64,
    clips: BTreeMap<u64, Clip>,
    next: u64,
    /// Bytes of uploads being written.
    reserved: u64,
    /// Clips in RAM for the players (whole or their heads).
    cache: HashMap<String, Arc<ClipAudio>>,
}

#[derive(Serialize, Deserialize, Default)]
struct PoolFile {
    next: u64,
}

impl Pool {
    /// The pool in `dir` (created when missing); broken clip files are left
    /// out with a warning.
    pub fn open(dir: &Path, limit: u64) -> Self {
        let _ = std::fs::create_dir_all(dir);
        let mut clips = BTreeMap::new();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let Some(stem) = name.strip_suffix(".json") else {
                    continue;
                };
                if clip_number(stem).is_none() {
                    continue;
                }
                let clip = std::fs::read(e.path())
                    .ok()
                    .and_then(|b| serde_json::from_slice::<Clip>(&b).ok());
                match clip {
                    Some(c) if dir.join(format!("{}.f32", c.id)).is_file() => {
                        clips.insert(c.number(), c);
                    }
                    _ => tracing::warn!(
                        "pool: {name} is not a clip (or its audio is missing); left out"
                    ),
                }
            }
        }
        let file: PoolFile = std::fs::read(dir.join("pool.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let highest = clips.keys().next_back().copied().unwrap_or(0);
        Self {
            dir: dir.to_path_buf(),
            limit,
            clips,
            next: file.next.max(highest + 1).max(1),
            reserved: 0,
            cache: HashMap::new(),
        }
    }

    /// Read the pool from its directory again: clips another mixer added,
    /// changed or removed since this one opened it (an update without
    /// interruption). The audio of clips still there stays in RAM.
    pub fn reread(&mut self) {
        let mut fresh = Pool::open(&self.dir, self.limit);
        let cache = std::mem::take(&mut self.cache);
        fresh.cache = cache
            .into_iter()
            .filter(|(id, _)| fresh.get(id).is_some())
            .collect();
        *self = fresh;
    }

    pub fn limit_bytes(&self) -> u64 {
        self.limit
    }

    pub fn used_bytes(&self) -> u64 {
        self.clips.values().map(|c| c.bytes).sum()
    }

    pub fn len(&self) -> usize {
        self.clips.len()
    }

    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }

    pub fn clips(&self) -> impl Iterator<Item = &Clip> {
        self.clips.values()
    }

    pub fn get(&self, id: &str) -> Option<&Clip> {
        self.clips.get(&clip_number(id)?)
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "used_bytes": self.used_bytes(),
            "limit_bytes": self.limit,
            "clips": self.clips.values().collect::<Vec<_>>(),
        })
    }

    fn pcm_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.f32"))
    }

    /// Room for `bytes` more: a clip id and the room, held until
    /// [`commit`](Self::commit) or [`release`](Self::release).
    pub fn reserve(&mut self, bytes: u64) -> Result<String, PoolError> {
        let used = self.used_bytes() + self.reserved;
        if used + bytes > self.limit {
            return Err(PoolError::Full(format!(
                "the pool is full: the clip needs {} MB, {} MB of {} MB are free",
                bytes.div_ceil(1 << 20),
                self.limit.saturating_sub(used) >> 20,
                self.limit >> 20
            )));
        }
        let id = format!("c-{}", self.next);
        self.next += 1;
        self.reserved += bytes;
        let _ = crate::state::write_atomic(
            &self.dir.join("pool.json"),
            &serde_json::to_vec(&PoolFile { next: self.next }).unwrap_or_default(),
        );
        Ok(id)
    }

    pub fn release(&mut self, bytes: u64) {
        self.reserved = self.reserved.saturating_sub(bytes);
    }

    /// Write a prepared clip's files (no lock needed: the id is reserved).
    pub fn write_files(dir: &Path, p: &Prepared) -> Result<(), PoolError> {
        let id = &p.clip.id;
        let tmp = dir.join(format!("{id}.f32.tmp"));
        {
            let f = std::fs::File::create(&tmp).map_err(io)?;
            let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
            for chunk in p.samples.chunks(1 << 16) {
                let bytes: Vec<u8> = chunk.iter().flat_map(|x| x.to_le_bytes()).collect();
                w.write_all(&bytes).map_err(io)?;
            }
            w.flush().map_err(io)?;
        }
        std::fs::rename(&tmp, dir.join(format!("{id}.f32"))).map_err(io)?;
        crate::state::write_atomic(
            &dir.join(format!("{id}.peaks.json")),
            &serde_json::to_vec(&p.waveform).unwrap_or_default(),
        )
        .map_err(PoolError::Io)?;
        crate::state::write_atomic(
            &dir.join(format!("{id}.json")),
            &serde_json::to_vec_pretty(&p.clip).unwrap_or_default(),
        )
        .map_err(PoolError::Io)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The written clip is part of the pool.
    pub fn commit(&mut self, clip: Clip) {
        self.release(clip.bytes);
        self.clips.insert(clip.number(), clip);
    }

    /// Store a decoded upload at once (tests, small clips): reserve, write,
    /// commit.
    pub fn add(&mut self, mut p: Prepared) -> Result<Clip, PoolError> {
        let bytes = p.clip.bytes;
        let id = self.reserve(bytes)?;
        p.clip.id = id;
        if let Err(e) = Self::write_files(&self.dir, &p) {
            self.release(bytes);
            return Err(e);
        }
        self.commit(p.clip.clone());
        Ok(p.clip)
    }

    /// Apply a PATCH (validated as a whole).
    pub fn patch(&mut self, id: &str, patch: ClipPatch) -> Result<Clip, PoolError> {
        let old = self
            .get(id)
            .cloned()
            .ok_or_else(|| PoolError::NotFound(format!("clip {id} does not exist")))?;
        let mut c = old.clone();
        let in_moved = patch.in_samples.is_some_and(|v| v != c.in_samples);
        if let Some(v) = patch.name {
            if v.trim().is_empty() || v.len() > 128 {
                return Err(PoolError::Invalid(
                    "name must be 1 to 128 characters".into(),
                ));
            }
            c.name = v;
        }
        if let Some(v) = patch.colour {
            if let Some(col) = &v {
                let hex = col.strip_prefix('#').unwrap_or("");
                if hex.len() != 6 || !hex.chars().all(|x| x.is_ascii_hexdigit()) {
                    return Err(PoolError::Invalid(format!("colour {col:?} is not #rrggbb")));
                }
            }
            c.colour = v;
        }
        if let Some(v) = patch.tags {
            c.tags = v;
        }
        if let Some(v) = patch.in_samples {
            c.in_samples = v;
        }
        if let Some(v) = patch.out_samples {
            c.out_samples = v;
        }
        match patch.loop_samples {
            Some(v) => c.loop_samples = v,
            // The loop point follows the in point while it was there.
            None if in_moved && old.loop_samples == old.in_samples => c.loop_samples = c.in_samples,
            None => {}
        }
        let check_ms = |name: &str, v: f64| {
            if v.is_finite() && (0.0..=MAX_FADE_MS).contains(&v) {
                Ok(v)
            } else {
                Err(PoolError::Invalid(format!(
                    "{name} must be 0 to {MAX_FADE_MS}"
                )))
            }
        };
        if let Some(v) = patch.fade_in_ms {
            c.fade_in_ms = check_ms("fade_in_ms", v)?;
        }
        if let Some(v) = patch.fade_out_ms {
            c.fade_out_ms = check_ms("fade_out_ms", v)?;
        }
        if let Some(v) = patch.fade_curve {
            c.fade_curve = v;
        }
        if let Some(v) = patch.gain_db {
            if !v.is_finite() || !(GAIN_MIN_DB..=GAIN_MAX_DB).contains(&v) {
                return Err(PoolError::Invalid(format!(
                    "gain_db must be {GAIN_MIN_DB} to {GAIN_MAX_DB}"
                )));
            }
            c.gain_db = v;
        }
        if let Some(v) = patch.looping {
            c.looping = v;
        }
        if let Some(v) = patch.end_action {
            c.end_action = v;
        }
        if !(c.in_samples < c.out_samples && c.out_samples <= c.length_samples) {
            return Err(PoolError::Invalid(format!(
                "the points must be in < out ≤ length ({} < {} ≤ {})",
                c.in_samples, c.out_samples, c.length_samples
            )));
        }
        if !(c.in_samples..c.out_samples).contains(&c.loop_samples) {
            return Err(PoolError::Invalid(format!(
                "loop_samples must be in [in, out): {} not in [{}, {})",
                c.loop_samples, c.in_samples, c.out_samples
            )));
        }
        self.save(&c)?;
        if (c.in_samples, c.loop_samples) != (old.in_samples, old.loop_samples) {
            self.cache.remove(id);
        }
        self.clips.insert(c.number(), c.clone());
        Ok(c)
    }

    /// Set the gain so the integrated loudness meets `target`.
    pub fn normalise(&mut self, id: &str, target: f64) -> Result<Clip, PoolError> {
        let c = self
            .get(id)
            .ok_or_else(|| PoolError::NotFound(format!("clip {id} does not exist")))?;
        let Some(integrated) = c.loudness.integrated_lufs else {
            return Err(PoolError::Conflict(format!(
                "clip {id} has no integrated loudness (silence)"
            )));
        };
        if !target.is_finite() || !(-70.0..=0.0).contains(&target) {
            return Err(PoolError::Invalid("target_lufs must be -70 to 0".into()));
        }
        let gain = ((target - integrated) * 10.0).round() / 10.0;
        self.patch(
            id,
            ClipPatch {
                gain_db: Some(gain.clamp(GAIN_MIN_DB, GAIN_MAX_DB)),
                ..Default::default()
            },
        )
    }

    fn save(&self, c: &Clip) -> Result<(), PoolError> {
        crate::state::write_atomic(
            &self.dir.join(format!("{}.json", c.id)),
            &serde_json::to_vec_pretty(c).unwrap_or_default(),
        )
        .map_err(PoolError::Io)
    }

    pub fn remove(&mut self, id: &str) -> Result<Clip, PoolError> {
        let n = clip_number(id).filter(|n| self.clips.contains_key(n));
        let Some(n) = n else {
            return Err(PoolError::NotFound(format!("clip {id} does not exist")));
        };
        let c = self.clips.remove(&n).unwrap_or_else(|| unreachable!());
        self.cache.remove(id);
        for ext in ["json", "f32", "peaks.json"] {
            let _ = std::fs::remove_file(self.dir.join(format!("{id}.{ext}")));
        }
        Ok(c)
    }

    pub fn waveform(&self, id: &str) -> Result<serde_json::Value, PoolError> {
        if self.get(id).is_none() {
            return Err(PoolError::NotFound(format!("clip {id} does not exist")));
        }
        std::fs::read(self.dir.join(format!("{id}.peaks.json")))
            .map_err(io)
            .and_then(|b| serde_json::from_slice(&b).map_err(io))
    }

    /// `frames` frames from `start` of clip `id`'s PCM (fewer at its end).
    pub fn read_frames(&self, id: &str, start: u64, frames: u64) -> Result<Vec<f32>, PoolError> {
        let c = self
            .get(id)
            .ok_or_else(|| PoolError::NotFound(format!("clip {id} does not exist")))?;
        read_pcm(
            &self.pcm_path(id),
            c.channels,
            start,
            frames.min(c.length_samples.saturating_sub(start)),
        )
    }

    /// Clip `id` in RAM for a player: whole when shorter than 30 s, else its
    /// heads at the in and loop points.
    pub fn audio(&mut self, id: &str) -> Result<Arc<ClipAudio>, PoolError> {
        if let Some(a) = self.cache.get(id) {
            return Ok(a.clone());
        }
        let c = self
            .get(id)
            .cloned()
            .ok_or_else(|| PoolError::NotFound(format!("clip {id} does not exist")))?;
        let path = self.pcm_path(id);
        let audio = if c.length_samples < FULL_FRAMES {
            let all = read_pcm(&path, c.channels, 0, c.length_samples)?;
            ClipAudio {
                channels: c.channels,
                length: c.length_samples,
                full: Some(all.into_boxed_slice()),
                heads: Vec::new(),
            }
        } else {
            let mut heads = Vec::new();
            for start in [c.in_samples, c.loop_samples] {
                if heads.iter().any(|(s, _)| *s == start) {
                    continue;
                }
                let n = HEAD_FRAMES.min(c.out_samples.saturating_sub(start));
                let h: Arc<[f32]> = read_pcm(&path, c.channels, start, n)?.into();
                heads.push((start, h));
            }
            ClipAudio {
                channels: c.channels,
                length: c.length_samples,
                full: None,
                heads,
            }
        };
        let audio = Arc::new(audio);
        self.cache.insert(id.to_string(), audio.clone());
        Ok(audio)
    }

    /// Keep only these clips in RAM.
    pub fn keep_cached(&mut self, ids: &std::collections::BTreeSet<String>) {
        self.cache.retain(|id, _| ids.contains(id));
    }

    pub fn pcm_file(&self, id: &str) -> PathBuf {
        self.pcm_path(id)
    }
}

/// `frames` frames from `start` of a PCM file with `channels`.
pub fn read_pcm(
    path: &Path,
    channels: usize,
    start: u64,
    frames: u64,
) -> Result<Vec<f32>, PoolError> {
    let f = std::fs::File::open(path).map_err(io)?;
    let mut bytes = vec![0u8; (frames as usize) * channels * 4];
    f.read_exact_at(&mut bytes, start * channels as u64 * 4)
        .map_err(io)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decoded(frames: usize, channels: usize) -> Decoded {
        Decoded {
            format: "wav".into(),
            rate: 48_000,
            channels,
            samples: (0..frames * channels)
                .map(|n| ((n / channels) as f32 * 0.001).sin() * 0.5)
                .collect(),
        }
    }

    #[test]
    fn add_patch_remove_and_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let mut pool = Pool::open(dir.path(), 100 << 20);
        let c = pool
            .add(prepare(decoded(48_000, 2), "opener.wav", None))
            .unwrap();
        assert_eq!(c.id, "c-1");
        assert_eq!(c.name, "opener");
        assert_eq!(
            (c.length_samples, c.out_samples, c.bytes),
            (48_000, 48_000, 384_000)
        );
        assert_eq!(pool.used_bytes(), 384_000);
        let c2 = pool
            .add(prepare(decoded(4800, 1), "x.wav", Some("Bed".into())))
            .unwrap();
        assert_eq!((c2.id.as_str(), c2.name.as_str()), ("c-2", "Bed"));
        // Points: in < out ≤ length, loop in [in, out).
        let mut bad = |p: ClipPatch| matches!(pool_patch(&mut pool, p), Err(PoolError::Invalid(_)));
        assert!(bad(ClipPatch {
            in_samples: Some(48_000),
            ..Default::default()
        }));
        assert!(bad(ClipPatch {
            out_samples: Some(48_001),
            ..Default::default()
        }));
        assert!(bad(ClipPatch {
            loop_samples: Some(48_000),
            ..Default::default()
        }));
        assert!(bad(ClipPatch {
            gain_db: Some(100.0),
            ..Default::default()
        }));
        assert!(bad(ClipPatch {
            colour: Some(Some("red".into())),
            ..Default::default()
        }));
        let c = pool
            .patch(
                "c-1",
                ClipPatch {
                    in_samples: Some(480),
                    out_samples: Some(40_000),
                    fade_curve: Some(FadeCurve::SCurve),
                    looping: Some(true),
                    colour: Some(Some("#ff0000".into())),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            (c.in_samples, c.loop_samples, c.out_samples),
            (480, 480, 40_000)
        );
        let p = c.params();
        assert_eq!((p.in_point, p.out_point, p.loop_start), (480, 40_000, 480));
        // Normalise.
        let target = -23.0;
        let n = pool.normalise("c-1", target).unwrap();
        let i = n.loudness.integrated_lufs.unwrap();
        assert!((n.gain_db - (target - i)).abs() < 0.051);
        // The waveform.
        let w = pool.waveform("c-1").unwrap();
        assert_eq!(w["step_samples"], 480);
        assert_eq!(w["peaks"].as_array().unwrap().len(), 2);
        assert_eq!(w["peaks"][0].as_array().unwrap().len(), 100);
        // Reopen: the same clips; the next id is never reused.
        drop(pool);
        let mut pool = Pool::open(dir.path(), 100 << 20);
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.get("c-1").unwrap().in_samples, 480);
        pool.remove("c-2").unwrap();
        assert!(pool.get("c-2").is_none());
        let c3 = pool.add(prepare(decoded(480, 1), "y.wav", None)).unwrap();
        assert_eq!(c3.id, "c-3");
        assert!(matches!(pool.remove("c-2"), Err(PoolError::NotFound(_))));
        // RAM: a short clip whole.
        let a = pool.audio("c-1").unwrap();
        assert_eq!(a.full.as_ref().unwrap().len(), 96_000);
    }

    fn pool_patch(pool: &mut Pool, p: ClipPatch) -> Result<Clip, PoolError> {
        pool.patch("c-1", p)
    }

    #[test]
    fn the_limit_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let mut pool = Pool::open(dir.path(), 500_000);
        pool.add(prepare(decoded(48_000, 2), "a.wav", None))
            .unwrap();
        assert!(matches!(
            pool.add(prepare(decoded(48_000, 2), "b.wav", None)),
            Err(PoolError::Full(_))
        ));
        assert_eq!(pool.len(), 1);
    }

    #[test]
    fn a_long_clip_keeps_its_heads() {
        let dir = tempfile::tempdir().unwrap();
        let mut pool = Pool::open(dir.path(), 1 << 30);
        let c = pool
            .add(prepare(decoded(31 * 48_000, 1), "long.wav", None))
            .unwrap();
        pool.patch(
            &c.id,
            ClipPatch {
                loop_samples: Some(96_000),
                ..Default::default()
            },
        )
        .unwrap();
        let a = pool.audio(&c.id).unwrap();
        assert!(a.full.is_none());
        assert_eq!(a.heads.len(), 2);
        let h = a.head_at(96_000).unwrap();
        assert_eq!(h.len(), 48_000);
        let direct = pool.read_frames(&c.id, 96_000, 10).unwrap();
        assert_eq!(&h[..10], &direct[..]);
    }

    #[test]
    fn loudness_of_a_sine() {
        // A 997 Hz sine of peak 0.1 (−20 dBFS) on both channels (a mono clip
        // is measured as heard): −20 LUFS (EBU Tech 3341: a stereo 1 kHz
        // sine at −23 dBFS reads −23 LUFS); true peak −20 dBTP.
        let amp = 0.1f32;
        let s: Vec<f32> = (0..10 * 48_000)
            .map(|n| amp * (2.0 * std::f32::consts::PI * 997.0 * n as f32 / 48_000.0).sin())
            .collect();
        let l = measure(&s, 1);
        let i = l.integrated_lufs.unwrap();
        assert!((i + 20.0).abs() < 0.3, "{i}");
        let tp = l.true_peak_dbtp.unwrap();
        assert!((tp + 20.0).abs() < 0.2, "{tp}");
        let silent = measure(&vec![0.0; 48_000], 2);
        assert_eq!(silent.integrated_lufs, None);
        assert_eq!(silent.true_peak_dbtp, None);
    }
}
