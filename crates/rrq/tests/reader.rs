use std::path::PathBuf;

use rrq::{AlignedBuf, ChunkBuf, Mode, ReadOptions, Reader};

const MODES: [Mode; 2] = [Mode::Unbuffered, Mode::Buffered];

/// Bytes that differ from place to place, so that a read from the wrong position shows.
fn pattern(len: usize) -> Vec<u8> {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

fn file(name: &str, data: &[u8]) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, data).unwrap();
    path
}

fn options(mode: Mode, chunk_size: usize, queue_depth: usize) -> ReadOptions {
    ReadOptions {
        mode,
        chunk_size,
        queue_depth,
        throttle: None,
    }
}

fn read(path: &PathBuf, offset: usize, len: usize, o: &ReadOptions) -> Vec<u8> {
    let mut reader = Reader::open(path, offset as u64, len as u64, o).unwrap();
    let mut out = Vec::new();
    let mut at = offset as u64;
    reader
        .read_all(o.buffers().unwrap(), |range, data| {
            assert_eq!(range.start, at, "chunks arrive in file order without gaps");
            assert_eq!((range.end - range.start) as usize, data.len());
            at = range.end;
            out.extend_from_slice(data);
            Ok(())
        })
        .unwrap();
    assert_eq!(reader.stats().bytes, len as u64);
    assert!(reader.stats().disk_bytes >= len as u64);
    assert_eq!(reader.in_flight(), 0);
    out
}

#[test]
fn matches_std_fs_at_any_offset_and_length() {
    const SIZE: usize = (1 << 20) + 1234; // the end of the file is not sector aligned
    let data = pattern(SIZE);
    let path = file("ranges.bin", &data);
    let ranges = [
        (0, SIZE),
        (0, 4096),
        (4096, 8192),
        (0, 0),
        (17, 0),
        (SIZE, 0),
        (1, 1),
        (4095, 2),
        (4097, 100_000),
        (8191, 65537),
        (123, SIZE - 123),
        (SIZE - 5, 5),
        (SIZE - 5000, 5000),
        (65536, 65536),
    ];
    for mode in MODES {
        for (chunk, depth) in [(4096, 1), (8192, 3), (65536, 4), (1 << 22, 2)] {
            for (offset, len) in ranges {
                let got = read(&path, offset, len, &options(mode, chunk, depth));
                assert!(
                    got == data[offset..offset + len],
                    "{mode:?} chunk {chunk} depth {depth} at {offset}+{len}"
                );
            }
        }
    }
}

#[test]
fn the_caller_can_hold_chunks_while_reads_continue() {
    let data = pattern(300_000);
    let path = file("hold.bin", &data);
    for mode in MODES {
        let o = options(mode, 16384, 3);
        let mut reader = Reader::open(&path, 100, 250_000, &o).unwrap();
        // Two more buffers than the queue holds: the caller keeps chunks for a while.
        let mut free: Vec<AlignedBuf> = (0..5).map(|_| AlignedBuf::new(16384).unwrap()).collect();
        let mut held = std::collections::VecDeque::new();
        let mut out = Vec::new();
        loop {
            while reader.wants_buffer() {
                let Some(buf) = free.pop() else { break };
                assert!(reader.submit(buf).unwrap().is_none());
            }
            let Some(chunk) = reader.next_chunk().unwrap() else {
                break;
            };
            held.push_back(chunk);
            if held.len() > 2 {
                let chunk = held.pop_front().unwrap();
                out.extend_from_slice(chunk.data());
                free.push(chunk.buf);
            }
        }
        for chunk in held {
            out.extend_from_slice(chunk.data());
        }
        assert!(out == data[100..250_100], "{mode:?}");
        // A finished reader hands a buffer straight back.
        assert!(reader.submit(AlignedBuf::new(16384).unwrap()).unwrap().is_some());
    }
}

#[test]
fn dropping_a_reader_with_reads_in_flight_is_safe() {
    let path = file("drop.bin", &pattern(8 << 20));
    for _ in 0..20 {
        let o = options(Mode::Unbuffered, 1 << 20, 8);
        let mut reader = Reader::open(&path, 0, 8 << 20, &o).unwrap();
        for buf in o.buffers().unwrap() {
            reader.submit(buf).unwrap();
        }
        assert_eq!(reader.in_flight(), 8);
        drop(reader);
    }
}

#[test]
fn bad_arguments_are_errors() {
    let path = file("errors.bin", &pattern(10_000));
    let o = ReadOptions::default();
    let open = |offset, len, o: &ReadOptions| Reader::<AlignedBuf>::open(&path, offset, len, o);
    assert!(open(0, 10_001, &o).is_err());
    assert!(open(10_001, 0, &o).is_err());
    assert!(open(u64::MAX, 2, &o).is_err());
    assert!(open(0, 1, &options(Mode::Unbuffered, 1000, 1)).is_err());
    assert!(open(0, 1, &options(Mode::Unbuffered, 4096, 0)).is_err());
    let mut reader = open(0, 10_000, &o).unwrap();
    assert!(reader.next_chunk().is_err(), "nothing was submitted");
    assert!(
        reader.submit(AlignedBuf::new(4096).unwrap()).is_err(),
        "buffer smaller than a chunk"
    );
}

#[test]
fn a_file_cut_short_while_it_is_read_is_an_error() {
    for mode in MODES {
        let path = file(&format!("short-{mode:?}.bin"), &pattern(100_000));
        let o = options(mode, 8192, 1);
        let mut reader = Reader::open(&path, 0, 100_000, &o).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(20_000)
            .unwrap();
        assert!(
            reader.read_all(o.buffers().unwrap(), |_, _| Ok(())).is_err(),
            "{mode:?}"
        );
    }
}

#[test]
fn aligned_buffers_are_page_aligned() {
    let mut b = AlignedBuf::new(12345).unwrap();
    assert_eq!(b.as_mut_ptr() as usize % 4096, 0);
    assert_eq!(b.capacity(), 12345);
    assert_eq!(b.len(), 12345);
}

/// A whole large file in one range, against std. Run with
/// `RRQ_BIG_FILE=<a file over 4 GiB> cargo test -p rrq --release -- --ignored`.
#[test]
#[ignore]
fn matches_std_fs_beyond_4_gib() {
    use std::io::Read;
    let path = PathBuf::from(std::env::var_os("RRQ_BIG_FILE").expect("set RRQ_BIG_FILE"));
    let size = std::fs::metadata(&path).unwrap().len();
    assert!(size > 1 << 32, "the file is not over 4 GiB");
    for mode in MODES {
        let o = options(mode, 4 << 20, 4);
        let mut std_file = std::fs::File::open(&path).unwrap();
        std::io::Seek::seek(&mut std_file, std::io::SeekFrom::Start(1)).unwrap();
        let mut expected = vec![0u8; o.chunk_size];
        let mut reader = Reader::open(&path, 1, size - 1, &o).unwrap();
        reader
            .read_all(o.buffers().unwrap(), |range, data| {
                std_file.read_exact(&mut expected[..data.len()]).unwrap();
                assert!(data == &expected[..data.len()], "{mode:?} at {range:?}");
                Ok(())
            })
            .unwrap();
        assert_eq!(reader.stats().bytes, size - 1);
    }
}
