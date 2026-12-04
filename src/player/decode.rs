//! Decoding an uploaded clip once (D334): symphonia (WAV/BWF, AIFF, FLAC,
//! MP3, AAC/M4A, Ogg Vorbis), Ogg Opus with libopus, then a band-limited
//! resampler (rubato, FFT) to 48 kHz. The result is float32, interleaved, 1
//! or 2 channels; wider files are refused.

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
    let source = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            source,
            &FormatOptions::default(),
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
    let (rate, channels, samples) = if params.codec == CODEC_TYPE_OPUS {
        decode_opus(&mut *reader, track_id, &params)?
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

/// Ogg Opus through libopus (symphonia 0.5 has no Opus decoder): 48 kHz,
/// the header's pre-skip dropped.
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
    let skip = (params.delay.unwrap_or(0) as usize * channels).min(samples.len());
    samples.drain(..skip);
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
