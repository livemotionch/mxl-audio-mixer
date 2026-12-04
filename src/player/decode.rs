//! Decoding an uploaded clip once (D334): symphonia (WAV/BWF, AIFF, FLAC,
//! MP3, AAC/M4A, Ogg Vorbis), Ogg Opus with libopus, then a band-limited
//! resampler (rubato, FFT) to 48 kHz. The result is float32, interleaved, 1
//! or 2 channels; wider files are refused.
//!
//! Lossy files lose the encoder's delay and padding (D344): symphonia's
//! gapless mode trims MP3 (LAME/Xing tag); for M4A the audio track's edit
//! list (or an `iTunSMPB` tag) is read here, for Ogg Vorbis the last page's
//! granule position, for Ogg Opus the header's pre-skip and the last
//! granule position. A file without such information is kept whole.

use std::io::Cursor;

use rubato::{FftFixedInOut, Resampler};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL, CODEC_TYPE_OPUS};
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub const RATE: u32 = 48_000;

/// A decoded clip at 48 kHz.
#[derive(Debug, Clone)]
pub struct Decoded {
    /// The source's container or codec (`wav`, `aiff`, `flac`, `mp3`, `m4a`,
    /// `aac`, `ogg`, `opus`).
    pub format: String,
    /// The source's sample rate and channels.
    pub rate: u32,
    pub channels: usize,
    /// Interleaved samples at 48 kHz.
    pub samples: Vec<f32>,
}

impl Decoded {
    pub fn frames(&self) -> u64 {
        (self.samples.len() / self.channels.max(1)) as u64
    }
}

/// Why a clip was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum DecodeError {
    /// No bytes.
    Empty,
    /// Not a format or codec this mixer decodes, or broken.
    Unsupported(String),
    /// More than two channels (open point 3 of the concept).
    Channels(usize),
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::Empty => write!(f, "the upload is empty"),
            DecodeError::Unsupported(why) => write!(f, "cannot decode the file: {why}"),
            DecodeError::Channels(n) => {
                write!(f, "the file has {n} channels; clips are mono or stereo")
            }
        }
    }
}

/// The container by its first bytes.
fn sniff(bytes: &[u8]) -> &'static str {
    let at = |r: std::ops::Range<usize>| bytes.get(r).unwrap_or_default();
    if at(0..4) == b"RIFF" || at(0..4) == b"RF64" || at(0..4) == b"BW64" {
        "wav"
    } else if at(0..4) == b"FORM" {
        "aiff"
    } else if at(0..4) == b"fLaC" {
        "flac"
    } else if at(0..4) == b"OggS" {
        if bytes.windows(8).take(200).any(|w| w == b"OpusHead") {
            "opus"
        } else {
            "ogg"
        }
    } else if at(4..8) == b"ftyp" {
        "m4a"
    } else if at(0..3) == b"ID3" {
        "mp3"
    } else if bytes.len() > 1 && bytes[0] == 0xff && bytes[1] & 0xf6 == 0xf0 {
        "aac"
    } else if bytes.len() > 1 && bytes[0] == 0xff && bytes[1] & 0xe0 == 0xe0 {
        "mp3"
    } else {
        "unknown"
    }
}

/// Decode `bytes` (any supported file) to 48 kHz float32. `name` (the
/// upload's file name) helps to tell formats apart.
pub fn decode(bytes: Vec<u8>, name: Option<&str>) -> Result<Decoded, DecodeError> {
    if bytes.is_empty() {
        return Err(DecodeError::Empty);
    }
    let format = sniff(&bytes).to_string();
    let mut hint = Hint::new();
    match name.and_then(|n| n.rsplit_once('.')).map(|(_, e)| e) {
        Some(ext) => {
            hint.with_extension(&ext.to_ascii_lowercase());
        }
        None if format != "unknown" => {
            hint.with_extension(&format);
        }
        None => {}
    }
    let bytes: std::sync::Arc<[u8]> = bytes.into();
    let source = MediaSourceStream::new(
        Box::new(Cursor::new(SharedBytes(bytes.clone()))),
        Default::default(),
    );
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            source,
            &FormatOptions {
                enable_gapless: true,
                ..Default::default()
            },
            &MetadataOptions::default(),
        )
        .map_err(|e| DecodeError::Unsupported(e.to_string()))?;
    let mut reader = probed.format;
    let track = reader
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| DecodeError::Unsupported("no audio track".into()))?;
    let track_id = track.id;
    let params = track.codec_params.clone();
    if let Some(n) = params.channels.map(|c| c.count()) {
        if n > 2 {
            return Err(DecodeError::Channels(n));
        }
    }
    let (rate, channels, mut samples) = if params.codec == CODEC_TYPE_OPUS {
        let (rate, channels, mut samples) = decode_opus(&mut *reader, track_id, &params)?;
        if let Some(head) = opus_head(&bytes) {
            trim(
                &mut samples,
                channels,
                head.pre_skip,
                ogg_last_granule(&bytes, head.serial)
                    .and_then(|g| g.checked_sub(head.pre_skip as u64)),
            );
        }
        (rate, channels, samples)
    } else {
        let mut decoder = symphonia::default::get_codecs()
            .make(&params, &DecoderOptions::default())
            .map_err(|e| DecodeError::Unsupported(e.to_string()))?;
        let mut rate = params.sample_rate.unwrap_or(0);
        let mut channels = params.channels.map_or(0, |c| c.count());
        let mut samples: Vec<f32> = Vec::new();
        let mut buffer: Option<SampleBuffer<f32>> = None;
        loop {
            let packet = match reader.next_packet() {
                Ok(p) => p,
                Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(SymError::ResetRequired) => break,
                Err(e) => {
                    if samples.is_empty() {
                        return Err(DecodeError::Unsupported(e.to_string()));
                    }
                    break;
                }
            };
            if packet.track_id() != track_id {
                continue;
            }
            let decoded = match decoder.decode(&packet) {
                Ok(d) => d,
                // A broken packet is skipped (as players do).
                Err(SymError::DecodeError(_)) => continue,
                Err(e) => return Err(DecodeError::Unsupported(e.to_string())),
            };
            let spec = *decoded.spec();
            if spec.channels.count() > 2 {
                return Err(DecodeError::Channels(spec.channels.count()));
            }
            rate = spec.rate;
            channels = spec.channels.count();
            let need = decoded.capacity() as u64;
            let buf = match &mut buffer {
                Some(b) if b.capacity() >= need as usize * channels => b,
                _ => buffer.insert(SampleBuffer::new(need, spec)),
            };
            buf.copy_interleaved_ref(decoded);
            samples.extend_from_slice(buf.samples());
        }
        (rate, channels, samples)
    };
    if channels == 0 || rate == 0 {
        return Err(DecodeError::Unsupported("no audio".into()));
    }
    if format == "ogg" {
        // Vorbis: the last granule position is the length (symphonia 0.5's
        // gapless mode leaves the end padding of ffmpeg's files).
        let serial = ogg_pages(&bytes)
            .find(|(_, _, p)| p.starts_with(b"\x01vorbis"))
            .map(|(s, _, _)| s);
        if let Some(serial) = serial {
            trim(&mut samples, channels, 0, ogg_last_granule(&bytes, serial));
        }
    }
    if format == "m4a" {
        if let Some(edit) = mp4_edit(&bytes) {
            // The edit counts in the track's time scale (normally its rate),
            // an `iTunSMPB` tag at the sample rate (time scale 0).
            let at = |t: u64| match edit.timescale {
                0 => t,
                ts => ((t as u128 * rate as u128) / ts as u128) as u64,
            };
            trim(
                &mut samples,
                channels,
                at(edit.skip) as usize,
                edit.keep.map(at),
            );
        }
    }
    if samples.is_empty() {
        return Err(DecodeError::Unsupported("no audio samples".into()));
    }
    let samples = resample(&samples, channels, rate)?;
    Ok(Decoded {
        format,
        rate,
        channels,
        samples,
    })
}

/// The upload, shared between symphonia's reader and the gapless parsers.
struct SharedBytes(std::sync::Arc<[u8]>);

impl AsRef<[u8]> for SharedBytes {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

/// Drop `skip` frames at the start, then keep at most `keep` frames (when
/// known). Nothing happens when the numbers do not fit the decoded audio
/// (a broken tag must not cut a clip short).
fn trim(samples: &mut Vec<f32>, channels: usize, skip: usize, keep: Option<u64>) {
    let frames = samples.len() / channels.max(1);
    if skip >= frames {
        return;
    }
    samples.drain(..skip * channels);
    if let Some(keep) = keep {
        let keep = keep as usize;
        if keep > 0 && keep < frames - skip {
            samples.truncate(keep * channels);
        }
    }
}

/// An Ogg Opus stream's header (RFC 7845 §5.1).
struct OpusHead {
    serial: u32,
    pre_skip: usize,
}

/// The Ogg pages in `bytes`: (serial, granule position, payload).
fn ogg_pages(bytes: &[u8]) -> impl Iterator<Item = (u32, u64, &[u8])> {
    let mut at = 0usize;
    std::iter::from_fn(move || {
        while at + 27 <= bytes.len() {
            if &bytes[at..at + 4] != b"OggS" {
                at += 1;
                continue;
            }
            let n = bytes[at + 26] as usize;
            let lacing = bytes.get(at + 27..at + 27 + n)?;
            let len: usize = lacing.iter().map(|&l| l as usize).sum();
            let body = at + 27 + n;
            let payload = bytes.get(body..body + len)?;
            let granule = u64::from_le_bytes(bytes[at + 6..at + 14].try_into().ok()?);
            let serial = u32::from_le_bytes(bytes[at + 14..at + 18].try_into().ok()?);
            at = body + len;
            return Some((serial, granule, payload));
        }
        None
    })
}

fn opus_head(bytes: &[u8]) -> Option<OpusHead> {
    ogg_pages(bytes).find_map(|(serial, _, p)| {
        (p.len() >= 19 && &p[..8] == b"OpusHead").then(|| OpusHead {
            serial,
            pre_skip: u16::from_le_bytes([p[10], p[11]]) as usize,
        })
    })
}

/// The granule position of the stream's last page that has one: the end of
/// the audio (RFC 7845 §4: samples past it are padding).
fn ogg_last_granule(bytes: &[u8], serial: u32) -> Option<u64> {
    ogg_pages(bytes)
        .filter(|(s, g, _)| *s == serial && *g != u64::MAX)
        .map(|(_, g, _)| g)
        .last()
}

/// The audio of an MP4/M4A track as its edit list or `iTunSMPB` tag gives
/// it: `skip` units from the start (the encoder's priming), then `keep`;
/// units of `timescale` per second (0: the decoded sample rate).
#[derive(Debug, PartialEq)]
struct Mp4Edit {
    timescale: u32,
    skip: u64,
    keep: Option<u64>,
}

/// The boxes in `data`: (type, payload).
fn mp4_boxes(data: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    let mut at = 0usize;
    std::iter::from_fn(move || {
        let head = data.get(at..at + 8)?;
        let size = u32::from_be_bytes(head[..4].try_into().ok()?) as u64;
        let kind = &data[at + 4..at + 8];
        let (start, size) = match size {
            0 => (at + 8, (data.len() - at) as u64),
            1 => (
                at + 16,
                u64::from_be_bytes(data.get(at + 8..at + 16)?.try_into().ok()?),
            ),
            n => (at + 8, n),
        };
        let end = at.checked_add(usize::try_from(size).ok()?)?;
        if end > data.len() || end < start {
            return None;
        }
        let payload = &data[start..end];
        at = end;
        Some((kind, payload))
    })
}

fn mp4_child<'a>(data: &'a [u8], kind: &[u8]) -> Option<&'a [u8]> {
    mp4_boxes(data).find(|(k, _)| *k == kind).map(|(_, p)| p)
}

fn be32(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(d.get(at..at + 4)?.try_into().ok()?))
}

fn be64(d: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(d.get(at..at + 8)?.try_into().ok()?))
}

/// The time scale of an `mvhd` or `mdhd` box.
fn mp4_timescale(full: &[u8]) -> Option<u32> {
    be32(full, if full.first()? == &1 { 20 } else { 12 })
}

fn mp4_edit(bytes: &[u8]) -> Option<Mp4Edit> {
    let moov = mp4_child(bytes, b"moov")?;
    let movie_scale = mp4_timescale(mp4_child(moov, b"mvhd")?)?;
    let trak = mp4_boxes(moov).find_map(|(k, trak)| {
        let mdia = mp4_child(trak, b"mdia")?;
        let hdlr = mp4_child(mdia, b"hdlr")?;
        (k == b"trak" && hdlr.get(8..12)? == b"soun").then_some((trak, mdia))
    });
    let (trak, mdia) = trak?;
    let media_scale = mp4_timescale(mp4_child(mdia, b"mdhd")?)?;
    // The edit list: one non-empty entry (empty ones, media time −1, are
    // a delay before the track and are ignored, as other players do).
    if let Some(elst) = mp4_child(trak, b"edts").and_then(|e| mp4_child(e, b"elst")) {
        let v1 = elst.first()? == &1;
        let count = be32(elst, 4)? as usize;
        let size = if v1 { 20 } else { 12 };
        let mut edits = Vec::new();
        for i in 0..count.min(64) {
            let at = 8 + i * size;
            let (dur, time) = if v1 {
                (be64(elst, at)?, be64(elst, at + 8)? as i64)
            } else {
                (be32(elst, at)? as u64, be32(elst, at + 4)? as i32 as i64)
            };
            if time >= 0 {
                edits.push((dur, time as u64));
            }
        }
        if let [(dur, time)] = edits[..] {
            if time > 0 || dur > 0 {
                let keep = (dur > 0).then(|| {
                    (dur as u128 * media_scale as u128 / movie_scale.max(1) as u128) as u64
                });
                return Some(Mp4Edit {
                    timescale: media_scale,
                    skip: time,
                    keep,
                });
            }
        }
    }
    // iTunes: `----` item `iTunSMPB`, " 00000000 <delay> <padding> <length> …"
    // (hex) at the sample rate.
    let ilst = mp4_child(moov, b"udta")
        .and_then(|u| mp4_child(u, b"meta"))
        .and_then(|m| {
            // `meta` is a full box in MP4 (version and flags first), a plain
            // one in QuickTime files.
            mp4_child(m.get(4..)?, b"ilst").or_else(|| mp4_child(m, b"ilst"))
        })?;
    mp4_boxes(ilst).find_map(|(k, item)| {
        if k != b"----" || mp4_child(item, b"name")?.get(4..)? != b"iTunSMPB" {
            return None;
        }
        let text = std::str::from_utf8(mp4_child(item, b"data")?.get(8..)?).ok()?;
        let f: Vec<u64> = text
            .split_whitespace()
            .map(|w| u64::from_str_radix(w, 16).ok())
            .collect::<Option<_>>()?;
        let (delay, length) = (*f.get(1)?, *f.get(3)?);
        Some(Mp4Edit {
            timescale: 0,
            skip: delay,
            keep: (length > 0).then_some(length),
        })
    })
}

/// Ogg Opus through libopus (symphonia 0.5 has no Opus decoder): 48 kHz,
/// untrimmed (the caller drops the pre-skip and the end padding).
fn decode_opus(
    reader: &mut dyn symphonia::core::formats::FormatReader,
    track_id: u32,
    params: &symphonia::core::codecs::CodecParameters,
) -> Result<(u32, usize, Vec<f32>), DecodeError> {
    let channels = params.channels.map_or(0, |c| c.count());
    let ch = match channels {
        1 => opus::Channels::Mono,
        2 => opus::Channels::Stereo,
        n => return Err(DecodeError::Channels(n)),
    };
    let mut decoder =
        opus::Decoder::new(RATE, ch).map_err(|e| DecodeError::Unsupported(format!("opus: {e}")))?;
    let mut out = vec![0f32; 5760 * channels];
    let mut samples = Vec::new();
    while let Ok(packet) = reader.next_packet() {
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode_float(&packet.data, &mut out, false) {
            Ok(n) => samples.extend_from_slice(&out[..n * channels]),
            Err(_) => continue,
        }
    }
    Ok((RATE, channels, samples))
}

/// `samples` (interleaved, `channels`) from `rate` to 48 kHz: an FFT
/// resampler (rubato), its delay removed, the length `round(n · 48000 /
/// rate)`.
pub fn resample(samples: &[f32], channels: usize, rate: u32) -> Result<Vec<f32>, DecodeError> {
    if rate == RATE {
        return Ok(samples.to_vec());
    }
    let frames = samples.len() / channels;
    let want = ((frames as u128 * RATE as u128 + rate as u128 / 2) / rate as u128) as usize;
    // An even number of the rates' smallest whole chunks, so the filter's
    // delay is a whole number of output samples (an odd one is off by half a
    // sample, e.g. 44.1 kHz with 7 × 147 frames).
    let gcd = {
        let (mut a, mut b) = (rate as usize, RATE as usize);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let unit = 2 * (rate as usize / gcd);
    let chunk_in = unit * 1024usize.div_ceil(unit);
    let mut r = FftFixedInOut::<f32>::new(rate as usize, RATE as usize, chunk_in, channels)
        .map_err(|e| DecodeError::Unsupported(format!("resampler: {e}")))?;
    let delay = r.output_delay();
    let chunk = r.input_frames_next();
    let mut planar: Vec<Vec<f32>> = (0..channels)
        .map(|c| samples.iter().skip(c).step_by(channels).copied().collect())
        .collect();
    // Zeros after the end flush the delay out.
    let tail = chunk * (2 + delay / chunk.max(1));
    for p in &mut planar {
        p.resize(frames + tail, 0.0);
    }
    let mut out: Vec<Vec<f32>> = vec![Vec::with_capacity(want + delay + 2 * chunk); channels];
    let mut input: Vec<&[f32]> = vec![&[]; channels];
    let mut at = 0;
    while at + chunk <= planar[0].len() && out[0].len() < want + delay {
        for (c, p) in planar.iter().enumerate() {
            input[c] = &p[at..at + chunk];
        }
        let block = r
            .process(&input, None)
            .map_err(|e| DecodeError::Unsupported(format!("resampler: {e}")))?;
        for (o, b) in out.iter_mut().zip(block) {
            o.extend_from_slice(&b);
        }
        at += chunk;
    }
    let mut result = vec![0f32; want * channels];
    for (c, o) in out.iter().enumerate() {
        for (n, x) in o.iter().skip(delay).take(want).enumerate() {
            result[n * channels + c] = *x;
        }
    }
    Ok(result)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A WAV file of `samples` (interleaved) as 16-bit PCM.
    pub fn wav16(rate: u32, channels: u16, samples: &[f32]) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::new(&mut out, spec).unwrap();
        for s in samples {
            w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)
                .unwrap();
        }
        w.finalize().unwrap();
        out.into_inner()
    }

    /// A WAV file of `samples` as 32-bit float.
    pub fn wav_f32(rate: u32, channels: u16, samples: &[f32]) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::new(&mut out, spec).unwrap();
        for s in samples {
            w.write_sample(*s).unwrap();
        }
        w.finalize().unwrap();
        out.into_inner()
    }

    pub fn sine(rate: u32, hz: f64, frames: usize, amp: f32) -> Vec<f32> {
        (0..frames)
            .map(|n| amp * (2.0 * std::f64::consts::PI * hz * n as f64 / rate as f64).sin() as f32)
            .collect()
    }

    /// A minimal FLAC file: 16-bit, VERBATIM subframes, one frame per 4096
    /// samples (no compression, but a valid stream).
    pub fn flac16(rate: u32, channels: u8, samples: &[i16]) -> Vec<u8> {
        struct Bits {
            out: Vec<u8>,
            acc: u64,
            n: u32,
        }
        impl Bits {
            fn put(&mut self, v: u64, bits: u32) {
                for i in (0..bits).rev() {
                    self.acc = (self.acc << 1) | ((v >> i) & 1);
                    self.n += 1;
                    if self.n == 8 {
                        self.out.push(self.acc as u8);
                        self.acc = 0;
                        self.n = 0;
                    }
                }
            }
            fn align(&mut self) {
                while self.n != 0 {
                    self.put(0, 1);
                }
            }
        }
        fn crc8(d: &[u8]) -> u8 {
            let mut c = 0u8;
            for &b in d {
                c ^= b;
                for _ in 0..8 {
                    c = if c & 0x80 != 0 {
                        (c << 1) ^ 0x07
                    } else {
                        c << 1
                    };
                }
            }
            c
        }
        fn crc16(d: &[u8]) -> u16 {
            let mut c = 0u16;
            for &b in d {
                c ^= (b as u16) << 8;
                for _ in 0..8 {
                    c = if c & 0x8000 != 0 {
                        (c << 1) ^ 0x8005
                    } else {
                        c << 1
                    };
                }
            }
            c
        }
        let ch = channels as usize;
        let frames = samples.len() / ch;
        let block = 4096usize;
        let mut out = b"fLaC".to_vec();
        // STREAMINFO, last metadata block.
        let mut si = Bits {
            out: Vec::new(),
            acc: 0,
            n: 0,
        };
        si.put(block as u64, 16);
        si.put(block as u64, 16);
        si.put(0, 24);
        si.put(0, 24);
        si.put(rate as u64, 20);
        si.put((channels - 1) as u64, 3);
        si.put(15, 5);
        si.put(frames as u64, 36);
        si.put(0, 64);
        si.put(0, 64);
        out.push(0x80);
        out.extend_from_slice(&[0, 0, 34]);
        out.extend_from_slice(&si.out);
        for (fi, start) in (0..frames).step_by(block).enumerate() {
            let n = block.min(frames - start);
            let mut f = Bits {
                out: Vec::new(),
                acc: 0,
                n: 0,
            };
            f.put(0x3ffe, 14);
            f.put(0, 1);
            f.put(0, 1); // fixed block size
            f.put(7, 4); // block size: 16-bit (n−1) at the end of the header
            f.put(0, 4); // rate from STREAMINFO
            f.put((channels - 1) as u64, 4); // independent channels
            f.put(4, 3); // 16 bits
            f.put(0, 1);
            // Frame number, UTF-8 coded (fi < 128 here … larger in general).
            let num = fi as u32;
            if num < 0x80 {
                f.put(num as u64, 8);
            } else {
                f.put(0xc0 | (num >> 6) as u64, 8);
                f.put(0x80 | (num & 0x3f) as u64, 8);
            }
            f.put((n - 1) as u64, 16);
            let crc = crc8(&f.out);
            f.put(crc as u64, 8);
            for c in 0..ch {
                f.put(0, 1);
                f.put(1, 6); // VERBATIM
                f.put(0, 1);
                for k in 0..n {
                    f.put(samples[(start + k) * ch + c] as u16 as u64, 16);
                }
            }
            f.align();
            let crc = crc16(&f.out);
            f.put(crc as u64, 16);
            out.extend_from_slice(&f.out);
        }
        out
    }

    #[test]
    fn wav_at_48k_decodes_exactly() {
        let s = sine(48_000, 1000.0, 4800, 0.5);
        let d = decode(wav_f32(48_000, 1, &s), Some("tone.wav")).unwrap();
        assert_eq!((d.format.as_str(), d.rate, d.channels), ("wav", 48_000, 1));
        assert_eq!(d.samples, s);
    }

    #[test]
    fn wav_44k1_stereo_resamples_to_48k() {
        let frames = 44_100;
        let l = sine(44_100, 1000.0, frames, 0.5);
        let r = sine(44_100, 3000.0, frames, 0.25);
        let inter: Vec<f32> = l.iter().zip(&r).flat_map(|(a, b)| [*a, *b]).collect();
        let d = decode(wav16(44_100, 2, &inter), None).unwrap();
        assert_eq!((d.format.as_str(), d.rate, d.channels), ("wav", 44_100, 2));
        assert_eq!(d.frames(), 48_000);
        // The resampled tones match ideal 48 kHz sines (no delay, amplitude
        // kept) away from the edges.
        let want_l = sine(48_000, 1000.0, 48_000, 0.5);
        let want_r = sine(48_000, 3000.0, 48_000, 0.25);
        let mut err: f32 = 0.0;
        for n in 2000..46_000 {
            err = err
                .max((d.samples[2 * n] - want_l[n]).abs())
                .max((d.samples[2 * n + 1] - want_r[n]).abs());
        }
        assert!(err < 2e-3, "resampling error {err}");
    }

    #[test]
    fn flac_decodes() {
        let s: Vec<i16> = sine(96_000, 500.0, 20_000, 0.5)
            .iter()
            .flat_map(|x| {
                let v = (x * 32767.0) as i16;
                [v, -v]
            })
            .collect();
        let d = decode(flac16(96_000, 2, &s), Some("x.flac")).unwrap();
        assert_eq!((d.format.as_str(), d.rate, d.channels), ("flac", 96_000, 2));
        assert_eq!(d.frames(), 10_000);
        let want = sine(48_000, 500.0, 10_000, 0.5);
        for (n, w) in want.iter().enumerate().take(9000).skip(1000) {
            assert!((d.samples[2 * n] - w).abs() < 2e-3);
            assert!((d.samples[2 * n + 1] + w).abs() < 2e-3);
        }
    }

    #[test]
    fn refusals() {
        assert_eq!(decode(Vec::new(), None).unwrap_err(), DecodeError::Empty);
        assert!(matches!(
            decode(b"this is not audio at all".to_vec(), Some("x.txt")),
            Err(DecodeError::Unsupported(_))
        ));
        let three = vec![0.1f32; 3 * 480];
        assert_eq!(
            decode(wav16(48_000, 3, &three), None).unwrap_err(),
            DecodeError::Channels(3)
        );
    }

    #[test]
    fn opus_decodes() {
        // An Ogg Opus file made with libopus (the encoder of the preview).
        let pcm = sine(48_000, 1000.0, 48_000, 0.5);
        let bytes = ogg_opus(&pcm);
        let d = decode(bytes, Some("x.opus")).unwrap();
        assert_eq!((d.format.as_str(), d.channels), ("opus", 1));
        assert!(
            d.frames() >= 47_000 && d.frames() <= 48_000,
            "{}",
            d.frames()
        );
        let peak = d.samples[10_000..20_000]
            .iter()
            .fold(0f32, |a, b| a.max(b.abs()));
        assert!((peak - 0.5).abs() < 0.05, "{peak}");
    }

    /// A lossy file made by ffmpeg 8.1 (libmp3lame, aac, libvorbis, libopus)
    /// from `sine=frequency=1000:duration=1` (amplitude 1/8; the MP3
    /// stereo at half of it) decodes to exactly 1 s: no encoder delay at the
    /// start, no padding at the end, the tone in phase with the source.
    fn assert_gapless(bytes: &[u8], name: &str, format: &str, amp: f32) {
        let d = decode(bytes.to_vec(), Some(name)).unwrap();
        assert_eq!(d.format, format);
        let frames = d.frames() as i64;
        assert!((frames - 48_000).abs() <= 48, "{name}: {frames} frames");
        let ch = d.channels;
        let first = (0..48).fold(0f32, |a, n| a.max(d.samples[n * ch].abs()));
        assert!(first > 0.3 * amp, "{name}: silence at the start ({first})");
        // The lag (within one period of the tone) that matches the source.
        let ideal = sine(48_000, 1000.0, 48_000, amp);
        let lag = (-24i64..24)
            .max_by(|a, b| {
                let corr = |lag: i64| -> f32 {
                    (2000..40_000)
                        .map(|n| d.samples[(n + lag) as usize * ch] * ideal[n as usize])
                        .sum()
                };
                corr(*a).total_cmp(&corr(*b))
            })
            .unwrap();
        assert!(lag.abs() <= 2, "{name}: {lag} samples late");
    }

    #[test]
    fn mp3_without_encoder_delay() {
        let f = include_bytes!("../../tests/fixtures/gapless/tone-1s-44k1.mp3");
        assert_gapless(f, "tone.mp3", "mp3", 0.0625);
    }

    #[test]
    fn m4a_without_priming() {
        let f = include_bytes!("../../tests/fixtures/gapless/tone-1s-48k.m4a");
        assert_gapless(f, "tone.m4a", "m4a", 0.125);
    }

    #[test]
    fn vorbis_without_end_padding() {
        let f = include_bytes!("../../tests/fixtures/gapless/tone-1s-44k1.ogg");
        assert_gapless(f, "tone.ogg", "ogg", 0.125);
    }

    #[test]
    fn opus_without_pre_skip_and_padding() {
        let f = include_bytes!("../../tests/fixtures/gapless/tone-1s-48k.opus");
        assert_gapless(f, "tone.opus", "opus", 0.125);
    }

    #[test]
    fn mp4_edit_list_and_itunsmpb() {
        fn atom(kind: &[u8], body: &[u8]) -> Vec<u8> {
            let mut a = ((body.len() + 8) as u32).to_be_bytes().to_vec();
            a.extend_from_slice(kind);
            a.extend_from_slice(body);
            a
        }
        fn header(scale: u32) -> Vec<u8> {
            let mut h = vec![0u8; 12];
            h.extend_from_slice(&scale.to_be_bytes());
            h.extend_from_slice(&[0; 4]);
            h
        }
        let hdlr = atom(b"hdlr", &[&[0u8; 8][..], b"soun", &[0; 12]].concat());
        let mdia = atom(b"mdia", &[atom(b"mdhd", &header(44_100)), hdlr].concat());
        // Edit list: 1000 movie units (1/1000 s) from media time 2112.
        let mut elst = vec![0u8, 0, 0, 0, 0, 0, 0, 1];
        elst.extend_from_slice(&1000u32.to_be_bytes());
        elst.extend_from_slice(&2112u32.to_be_bytes());
        elst.extend_from_slice(&[0, 1, 0, 0]);
        let edts = atom(b"edts", &atom(b"elst", &elst));
        let trak = atom(b"trak", &[edts, mdia.clone()].concat());
        let mvhd = atom(b"mvhd", &header(1000));
        let file = atom(b"moov", &[mvhd.clone(), trak].concat());
        assert_eq!(
            mp4_edit(&file),
            Some(Mp4Edit {
                timescale: 44_100,
                skip: 2112,
                keep: Some(44_100)
            })
        );
        // No edit list: the iTunes tag.
        let smpb = b" 00000000 00000840 000001CA 0000000000015888 00000000";
        let item = atom(
            b"----",
            &[
                atom(b"mean", b"\0\0\0\0com.apple.iTunes"),
                atom(b"name", b"\0\0\0\0iTunSMPB"),
                atom(b"data", &[&[0u8, 0, 0, 1, 0, 0, 0, 0][..], smpb].concat()),
            ]
            .concat(),
        );
        let meta = atom(b"meta", &[&[0u8; 4][..], &atom(b"ilst", &item)].concat());
        let trak = atom(b"trak", &mdia);
        let file = atom(b"moov", &[mvhd, trak, atom(b"udta", &meta)].concat());
        assert_eq!(
            mp4_edit(&file),
            Some(Mp4Edit {
                timescale: 0,
                skip: 0x840,
                keep: Some(0x15888)
            })
        );
        // Neither: nothing to trim.
        assert_eq!(mp4_edit(b"\0\0\0\x08moov"), None);
    }

    #[test]
    fn trim_keeps_implausible_numbers_out() {
        let mut s: Vec<f32> = (0..20).map(|n| n as f32).collect();
        trim(&mut s, 2, 2, Some(5));
        assert_eq!(s, (4..14).map(|n| n as f32).collect::<Vec<_>>());
        let mut s = vec![0f32; 10];
        trim(&mut s, 1, 20, Some(3));
        assert_eq!(s.len(), 10);
        trim(&mut s, 1, 0, Some(30));
        assert_eq!(s.len(), 10);
    }

    /// A mono Ogg Opus stream of `pcm` (20 ms packets).
    fn ogg_opus(pcm: &[f32]) -> Vec<u8> {
        fn crc32(d: &[u8]) -> u32 {
            let mut c = 0u32;
            for &b in d {
                c ^= (b as u32) << 24;
                for _ in 0..8 {
                    c = if c & 0x8000_0000 != 0 {
                        (c << 1) ^ 0x04c1_1db7
                    } else {
                        c << 1
                    };
                }
            }
            c
        }
        fn page(out: &mut Vec<u8>, seq: u32, granule: u64, flags: u8, packet: &[u8]) {
            let mut p = b"OggS".to_vec();
            p.push(0);
            p.push(flags);
            p.extend_from_slice(&granule.to_le_bytes());
            p.extend_from_slice(&7u32.to_le_bytes());
            p.extend_from_slice(&seq.to_le_bytes());
            p.extend_from_slice(&0u32.to_le_bytes());
            let mut lacing = vec![255u8; packet.len() / 255];
            lacing.push((packet.len() % 255) as u8);
            p.push(lacing.len() as u8);
            p.extend_from_slice(&lacing);
            p.extend_from_slice(packet);
            let crc = crc32(&p);
            p[22..26].copy_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&p);
        }
        let mut head = b"OpusHead".to_vec();
        head.push(1);
        head.push(1);
        head.extend_from_slice(&312u16.to_le_bytes());
        head.extend_from_slice(&48_000u32.to_le_bytes());
        head.extend_from_slice(&0i16.to_le_bytes());
        head.push(0);
        let mut tags = b"OpusTags".to_vec();
        tags.extend_from_slice(&4u32.to_le_bytes());
        tags.extend_from_slice(b"test");
        tags.extend_from_slice(&0u32.to_le_bytes());
        let mut out = Vec::new();
        page(&mut out, 0, 0, 2, &head);
        page(&mut out, 1, 0, 0, &tags);
        let mut enc =
            opus::Encoder::new(48_000, opus::Channels::Mono, opus::Application::Audio).unwrap();
        let mut buf = vec![0u8; 4000];
        let mut granule = 0u64;
        let chunks: Vec<&[f32]> = pcm.chunks_exact(960).collect();
        for (i, c) in chunks.iter().enumerate() {
            let n = enc.encode_float(c, &mut buf).unwrap();
            granule += 960;
            let last = i + 1 == chunks.len();
            page(
                &mut out,
                2 + i as u32,
                granule,
                if last { 4 } else { 0 },
                &buf[..n],
            );
        }
        out
    }
}
