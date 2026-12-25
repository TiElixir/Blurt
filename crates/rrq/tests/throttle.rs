//! In a test binary of its own, so that other tests do not run at the same time.
//!
//! The lower bound needs a source faster than the limit. A file just written comes from the Windows
//! cache in buffered mode, so both bounds are checked there. Unbuffered reads depend on the drive,
//! which right after writes can fall below 0.5 GB/s for a while, so only the upper bound is checked
//! by default. `cargo test -p rrq --release --test throttle -- --ignored` checks both on the drive.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use rrq::{Mode, ReadOptions, Reader, Throttle};

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// (limit in bytes per second, bytes read, chunk size, queue depth)
const CASES: [(f64, u64, usize, usize); 3] = [
    (0.125e9, 64 << 20, 4 << 20, 4),
    (0.5e9, 160 << 20, 4 << 20, 4),
    (0.5e9, 160 << 20, 1 << 20, 1),
];

fn test_file(name: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(&vec![7u8; 160 << 20]).unwrap();
    file.sync_all().unwrap(); // no write-back while the reads are timed
    path
}

/// Bytes per second of two readers that share one limit, one after the other.
fn measure(path: &Path, mode: Mode, (rate, len, chunk_size, queue_depth): (f64, u64, usize, usize)) -> f64 {
    let o = ReadOptions {
        mode,
        chunk_size,
        queue_depth,
        throttle: Some(Throttle::new(rate)),
    };
    let started = Instant::now();
    let half = len / 2 + 5;
    for (offset, n) in [(0, half), (half, len - half)] {
        let mut reader = Reader::open(path, offset, n, &o).unwrap();
        reader.read_all(o.buffers().unwrap(), |_, _| Ok(())).unwrap();
    }
    let got = len as f64 / started.elapsed().as_secs_f64();
    println!(
        "{mode:?} limit {:.3} GB/s, chunk {chunk_size}, depth {queue_depth}: {:.4} GB/s",
        rate / 1e9,
        got / 1e9
    );
    assert!(got < rate * 1.05, "{mode:?}: {got} B/s is over a limit of {rate}");
    got
}

#[test]
fn throttle_holds_its_limit() {
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let path = test_file("throttle.bin");
    for case in CASES {
        // Buffered first: unbuffered reads may drop the file from the cache.
        let got = measure(&path, Mode::Buffered, case);
        assert!(got > case.0 * 0.95, "{got} B/s is under a limit of {}", case.0);
    }
    for case in CASES {
        measure(&path, Mode::Unbuffered, case);
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
#[ignore]
fn throttle_holds_its_limit_on_the_drive() {
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let path = test_file("throttle-drive.bin");
    for case in CASES {
        let got = measure(&path, Mode::Unbuffered, case);
        assert!(got > case.0 * 0.95, "{got} B/s is under a limit of {}", case.0);
    }
    std::fs::remove_file(&path).unwrap();
}
