//! The players' reader thread (D335): one per mixer. It streams every
//! streamed session's clip into that session's ring in play order (the loop
//! from the out point back to the loop point included), up to [`AHEAD_FRAMES`]
//! ahead. Parts of the clip that are in RAM (its heads) are copied from there.
//! A session the DSP thread has given back (its ring's consumer is gone) is
//! dropped.

use std::os::unix::fs::FileExt as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;

use crate::engine::player::ClipAudio;

/// Read-ahead (2 s).
pub const AHEAD_FRAMES: usize = 96_000;
/// One read.
const CHUNK_FRAMES: usize = 4_800;

/// A stream for one session.
pub struct Job {
    pub path: PathBuf,
    pub audio: Arc<ClipAudio>,
    pub out_point: u64,
    pub loop_start: u64,
    pub looping: Arc<AtomicBool>,
    /// The clip position of the ring's first frame.
    pub next: u64,
    pub ring: rtrb::Producer<f32>,
}

/// The ring of a streamed session: [`AHEAD_FRAMES`] of `channels`.
pub fn ring(channels: usize) -> (rtrb::Producer<f32>, rtrb::Consumer<f32>) {
    rtrb::RingBuffer::new(AHEAD_FRAMES * channels.max(1))
}

struct Stream {
    job: Job,
    file: Option<std::fs::File>,
    bytes: Vec<u8>,
    failed: bool,
}

impl Stream {
    /// Read one chunk into the ring if there is room. `true` if it did.
    fn step(&mut self) -> bool {
        let j = &mut self.job;
        let ch = j.audio.channels.max(1);
        if self.failed || j.ring.slots() < CHUNK_FRAMES * ch {
            return false;
        }
        if j.next >= j.out_point {
            if j.looping.load(Ordering::Relaxed) && j.loop_start < j.out_point {
                j.next = j.loop_start;
            } else {
                // At the end; the loop may still be switched on.
                return false;
            }
        }
        let n = (CHUNK_FRAMES as u64).min(j.out_point - j.next) as usize;
        let Ok(chunk) = j.ring.write_chunk_uninit(n * ch) else {
            return false;
        };
        // From a head in RAM when it covers the frames.
        let cached = j.audio.heads.iter().find(|(start, h)| {
            *start <= j.next && j.next + n as u64 <= *start + (h.len() / ch) as u64
        });
        if let Some((start, h)) = cached {
            let at = ((j.next - start) as usize) * ch;
            chunk.fill_from_iter(h[at..at + n * ch].iter().copied());
        } else {
            if self.file.is_none() {
                match std::fs::File::open(&j.path) {
                    Ok(f) => self.file = Some(f),
                    Err(e) => {
                        tracing::error!("player reader: {}: {e}", j.path.display());
                        self.failed = true;
                        return false;
                    }
                }
            }
            self.bytes.resize(n * ch * 4, 0);
            let read = self
                .file
                .as_ref()
                .map(|f| f.read_exact_at(&mut self.bytes, j.next * ch as u64 * 4));
            if let Some(Err(e)) = read {
                tracing::error!("player reader: {}: {e}", j.path.display());
                self.failed = true;
                return false;
            }
            chunk.fill_from_iter(
                self.bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            );
        }
        j.next += n as u64;
        true
    }
}

/// The reader thread's handle.
pub struct Reader {
    tx: Option<mpsc::Sender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Reader {
    pub fn start() -> Self {
        let (tx, rx) = mpsc::channel::<Job>();
        let thread = std::thread::Builder::new()
            .name("player-reader".into())
            .spawn(move || run(rx))
            .ok();
        Self {
            tx: Some(tx),
            thread,
        }
    }

    pub fn add(&self, job: Job) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(job);
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run(rx: mpsc::Receiver<Job>) {
    let mut streams: Vec<Stream> = Vec::new();
    loop {
        // New jobs first: they are about to play.
        let wait = if streams.is_empty() {
            Duration::from_secs(3600)
        } else {
            Duration::from_millis(5)
        };
        match rx.recv_timeout(wait) {
            Ok(job) => streams.push(Stream {
                job,
                file: None,
                bytes: Vec::new(),
                failed: false,
            }),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        }
        while let Ok(job) = rx.try_recv() {
            streams.push(Stream {
                job,
                file: None,
                bytes: Vec::new(),
                failed: false,
            });
        }
        streams.retain(|s| !s.job.ring.is_abandoned());
        // Round-robin, one chunk per stream per round, until all are full.
        loop {
            let mut any = false;
            for s in &mut streams {
                any |= s.step();
            }
            if !any {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_in_play_order_with_the_loop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c-1.f32");
        let len = 20_000u64;
        let bytes: Vec<u8> = (0..len).flat_map(|n| (n as f32).to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        let head: Arc<[f32]> = (1000..2000).map(|n| n as f32).collect::<Vec<_>>().into();
        let audio = Arc::new(ClipAudio {
            channels: 1,
            length: len,
            full: None,
            heads: vec![(1000, head)],
        });
        let (tx, mut rx) = ring(1);
        let looping = Arc::new(AtomicBool::new(true));
        let reader = Reader::start();
        reader.add(Job {
            path,
            audio,
            out_point: 15_000,
            loop_start: 1000,
            looping: looping.clone(),
            next: 10_000,
            ring: tx,
        });
        let mut got = Vec::new();
        let start = std::time::Instant::now();
        while got.len() < 30_000 && start.elapsed() < Duration::from_secs(5) {
            while let Ok(x) = rx.pop() {
                got.push(x as u64);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        got.truncate(30_000);
        // 10000 … 14999, then 1000 … 14999 again and again.
        let mut want = Vec::new();
        let mut p = 10_000;
        while want.len() < got.len() {
            want.push(p);
            p += 1;
            if p == 15_000 {
                p = 1000;
            }
        }
        assert_eq!(got.len(), 30_000);
        assert_eq!(got, want);
        // Without the loop the stream ends at the out point.
        looping.store(false, Ordering::Relaxed);
        drop(rx);
        drop(reader);
    }
}
