//! Sequential reads of one byte range into buffers lent by the caller.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut, Range};
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut, NonNull};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use windows_sys::Win32::Foundation::{ERROR_HANDLE_EOF, ERROR_IO_PENDING};
use windows_sys::Win32::Storage::FileSystem::{
    ReadFile, FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_FLAG_SEQUENTIAL_SCAN,
};
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
};
use windows_sys::Win32::System::Threading::CreateEventW;
use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};

/// Offsets, lengths and addresses of unbuffered reads are multiples of this. It covers 512 and
/// 4096 byte sectors.
const SECTOR: u64 = 4096;
/// The capacity of the token bucket, in time at the limit: how far a throttled reader may fall behind
/// its schedule, through a stall or a pause between requests, and catch up again.
const THROTTLE_BURST: Duration = Duration::from_millis(20);
pub const DEFAULT_CHUNK_SIZE: usize = 4 << 20;
pub const DEFAULT_QUEUE_DEPTH: usize = 4;

/// Memory that the reader can read into.
///
/// # Safety
/// Both pointers return the same address, valid for `capacity()` bytes, for as long as the value
/// lives, also after the value has been moved. The value owns that memory rather than borrowing it, so
/// that forgetting a reader with reads in flight stays safe. Unbuffered reads need it aligned to 4096.
pub unsafe trait ChunkBuf {
    fn as_ptr(&self) -> *const u8;
    fn as_mut_ptr(&mut self) -> *mut u8;
    fn capacity(&self) -> usize;
}

/// Page-aligned host memory from `VirtualAlloc`, zeroed.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize) -> Result<AlignedBuf> {
        ensure!(len > 0, "empty buffer");
        let ptr = unsafe { VirtualAlloc(null(), len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        let ptr = NonNull::new(ptr as *mut u8)
            .ok_or_else(io::Error::last_os_error)
            .with_context(|| format!("cannot allocate {len} bytes"))?;
        Ok(AlignedBuf { ptr, len })
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { VirtualFree(self.ptr.as_ptr() as *mut c_void, 0, MEM_RELEASE) };
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

unsafe impl ChunkBuf for AlignedBuf {
    fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
    fn capacity(&self) -> usize {
        self.len
    }
}

/// A limit in bytes per second. Clones share one limit.
///
/// It is a token bucket in its virtual-clock form: each request is due when a disk of that speed,
/// serving requests one after another, would have finished it, and is not handed out earlier. The
/// bucket starts empty and holds 20 ms worth, so a short stall is made up and a long pause is not.
#[derive(Debug, Clone)]
pub struct Throttle {
    rate: f64,
    due: Arc<Mutex<Option<Instant>>>,
}

impl Throttle {
    pub fn new(bytes_per_second: f64) -> Throttle {
        assert!(bytes_per_second > 0.0, "the throttle rate must be positive");
        Throttle {
            rate: bytes_per_second,
            due: Arc::new(Mutex::new(None)),
        }
    }

    pub fn bytes_per_second(&self) -> f64 {
        self.rate
    }

    fn schedule(&self, bytes: u64) -> Instant {
        let mut due = self.due.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let start = match *due {
            Some(last) => last.max(now.checked_sub(THROTTLE_BURST).unwrap_or(now)),
            None => now,
        };
        let at = start + Duration::from_secs_f64(bytes as f64 / self.rate);
        *due = Some(at);
        at
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// `FILE_FLAG_NO_BUFFERING`, overlapped: straight from the disk, `queue_depth` reads at a time.
    Unbuffered,
    /// Normal cached reads, one at a time, done inside `next_chunk`.
    Buffered,
}

#[derive(Debug, Clone)]
pub struct ReadOptions {
    pub mode: Mode,
    /// Bytes per read, a multiple of 4096. Every buffer must hold this much.
    pub chunk_size: usize,
    /// Most reads lent to the reader at once.
    pub queue_depth: usize,
    pub throttle: Option<Throttle>,
}

impl Default for ReadOptions {
    fn default() -> Self {
        ReadOptions {
            mode: Mode::Unbuffered,
            chunk_size: DEFAULT_CHUNK_SIZE,
            queue_depth: DEFAULT_QUEUE_DEPTH,
            throttle: None,
        }
    }
}

impl ReadOptions {
    /// `queue_depth` host buffers of `chunk_size` bytes.
    pub fn buffers(&self) -> Result<Vec<AlignedBuf>> {
        (0..self.queue_depth)
            .map(|_| AlignedBuf::new(self.chunk_size))
            .collect()
    }
}

/// One piece of the range, in the buffer that was lent for it.
pub struct Chunk<B> {
    /// The bytes of the file that `data()` holds.
    pub range: Range<u64>,
    /// Where `range.start` is in the buffer: not 0 only for the first chunk of an unaligned range.
    pub start: usize,
    pub buf: B,
}

impl<B: ChunkBuf> Chunk<B> {
    pub fn data(&self) -> &[u8] {
        // The reader has written these bytes and no longer touches the buffer.
        unsafe {
            std::slice::from_raw_parts(
                self.buf.as_ptr().add(self.start),
                (self.range.end - self.range.start) as usize,
            )
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    /// Bytes of the range handed to the caller.
    pub bytes: u64,
    /// Bytes transferred, the sector alignment included.
    pub disk_bytes: u64,
    /// From the first buffer lent to the latest chunk handed out. It includes any time the caller
    /// took in between.
    pub elapsed: Duration,
    /// Time blocked in `next_chunk` waiting for the file.
    pub io_wait: Duration,
    /// Time slept in `next_chunk` because of the throttle.
    pub throttle_wait: Duration,
}

impl Stats {
    /// Range bytes per second of `elapsed`, in units of 1e9.
    pub fn gb_per_s(&self) -> f64 {
        if self.elapsed.is_zero() {
            0.0
        } else {
            self.bytes as f64 / self.elapsed.as_secs_f64() / 1e9
        }
    }
}

struct Pending<B> {
    buf: B,
    /// File position of the read, its length and how much of it the range needs.
    pos: u64,
    ask: u32,
    need: u32,
    due: Option<Instant>,
    /// Only for unbuffered reads. Boxed: the kernel holds its address.
    io: Option<Box<Overlapped>>,
}

struct Overlapped {
    ov: OVERLAPPED,
    event: OwnedHandle,
    /// `ReadFile` reported the end of the file and queued nothing.
    at_eof: bool,
}

impl Overlapped {
    fn new() -> Result<Box<Overlapped>> {
        let event = unsafe { CreateEventW(null(), 1, 0, null()) };
        ensure!(!event.is_null(), "CreateEventW: {}", io::Error::last_os_error());
        let event = unsafe { OwnedHandle::from_raw_handle(event) };
        Ok(Box::new(Overlapped {
            ov: unsafe { std::mem::zeroed() },
            event,
            at_eof: false,
        }))
    }

    /// # Safety
    /// `ptr..ptr+len` and `self` must stay alive until `finish` has returned.
    unsafe fn start(&mut self, file: &File, ptr: *mut u8, len: u32, pos: u64) -> io::Result<()> {
        self.ov = std::mem::zeroed();
        self.ov.Anonymous.Anonymous.Offset = pos as u32;
        self.ov.Anonymous.Anonymous.OffsetHigh = (pos >> 32) as u32;
        self.ov.hEvent = self.event.as_raw_handle();
        self.at_eof = false;
        if ReadFile(file.as_raw_handle(), ptr, len, null_mut(), &mut self.ov) == 0 {
            let error = io::Error::last_os_error();
            match error.raw_os_error().map(|e| e as u32) {
                Some(ERROR_IO_PENDING) => {}
                Some(ERROR_HANDLE_EOF) => self.at_eof = true,
                _ => return Err(error),
            }
        }
        Ok(())
    }

    /// Waits for the read and returns the bytes transferred.
    fn finish(&mut self, file: &File) -> io::Result<u32> {
        if self.at_eof {
            return Ok(0);
        }
        let mut n = 0;
        if unsafe { GetOverlappedResult(file.as_raw_handle(), &self.ov, &mut n, 1) } == 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(ERROR_HANDLE_EOF as i32) {
                return Err(error);
            }
        }
        Ok(n)
    }
}

/// Streams `len` bytes from `offset` of a file, at any offset and length.
///
/// Lend buffers with `submit` while `wants_buffer`, take them back in file order with `next_chunk`,
/// and lend them again once their contents have been used. `read_all` does this for a simple caller.
/// Use a reader on one thread while reads are in flight: Windows cancels the reads of a thread that exits.
pub struct Reader<B: ChunkBuf = AlignedBuf> {
    file: File,
    path: PathBuf,
    mode: Mode,
    chunk_size: usize,
    queue_depth: usize,
    throttle: Option<Throttle>,
    range: Range<u64>,
    /// Aligned position of the next read, and where the reads end.
    next: u64,
    end: u64,
    pending: VecDeque<Pending<B>>,
    /// Finished reads keep their box for the next one.
    #[allow(clippy::vec_box)]
    spare: Vec<Box<Overlapped>>,
    started: Option<Instant>,
    stats: Stats,
    failed: bool,
    _buffers: PhantomData<B>,
}

// The raw pointers inside OVERLAPPED refer to memory that the reader owns.
unsafe impl<B: ChunkBuf + Send> Send for Reader<B> {}

impl<B: ChunkBuf> Reader<B> {
    pub fn open(path: impl AsRef<Path>, offset: u64, len: u64, options: &ReadOptions) -> Result<Reader<B>> {
        let path = path.as_ref();
        let chunk_size = options.chunk_size;
        ensure!(
            chunk_size > 0 && (chunk_size as u64).is_multiple_of(SECTOR) && chunk_size <= 1 << 30,
            "chunk size {chunk_size} is not a multiple of {SECTOR} up to 1 GiB"
        );
        ensure!(options.queue_depth > 0, "the queue depth must be at least 1");
        let flags = match options.mode {
            Mode::Unbuffered => FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN,
            Mode::Buffered => FILE_FLAG_SEQUENTIAL_SCAN,
        };
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(flags)
            .open(path)
            .with_context(|| format!("cannot open {}", path.display()))?;
        let size = file.metadata()?.len();
        let stop = offset.checked_add(len).filter(|&stop| stop <= size);
        let stop =
            stop.with_context(|| format!("{}: {len} bytes at {offset} do not fit in {size} bytes", path.display()))?;
        let next = offset / SECTOR * SECTOR;
        let end = if len == 0 { next } else { stop.next_multiple_of(SECTOR) };
        Ok(Reader {
            file,
            path: path.to_owned(),
            mode: options.mode,
            chunk_size,
            queue_depth: options.queue_depth,
            throttle: options.throttle.clone(),
            range: offset..stop,
            next,
            end,
            pending: VecDeque::new(),
            spare: Vec::new(),
            started: None,
            stats: Stats::default(),
            failed: false,
            _buffers: PhantomData,
        })
    }

    /// There is something left to read and room in the queue.
    pub fn wants_buffer(&self) -> bool {
        !self.failed && self.next < self.end && self.pending.len() < self.queue_depth
    }

    /// Buffers currently held by the reader.
    pub fn in_flight(&self) -> usize {
        self.pending.len()
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Lends a buffer for the next chunk, which starts reading at once in unbuffered mode.
    /// The buffer comes back as `Some` if the reader does not want one now.
    pub fn submit(&mut self, mut buf: B) -> Result<Option<B>> {
        if !self.wants_buffer() {
            return Ok(Some(buf));
        }
        ensure!(
            buf.capacity() >= self.chunk_size,
            "a buffer of {} bytes cannot hold a chunk of {}",
            buf.capacity(),
            self.chunk_size
        );
        let ptr = buf.as_mut_ptr();
        ensure!(
            self.mode == Mode::Buffered || (ptr as u64).is_multiple_of(SECTOR),
            "unbuffered reads need a buffer aligned to {SECTOR}"
        );
        self.started.get_or_insert_with(Instant::now);
        let pos = self.next;
        let ask = (self.end - pos).min(self.chunk_size as u64) as u32;
        let need = (self.range.end - pos).min(ask as u64) as u32;
        let due = self.throttle.as_ref().map(|t| t.schedule(need as u64));
        let io = match self.mode {
            Mode::Buffered => None,
            Mode::Unbuffered => {
                let mut io = match self.spare.pop() {
                    Some(io) => io,
                    None => Overlapped::new()?,
                };
                // The buffer and the OVERLAPPED stay in `pending` until the read has finished.
                if let Err(error) = unsafe { io.start(&self.file, ptr, ask, pos) } {
                    self.failed = true;
                    bail!("{}: read at {pos}: {error}", self.path.display());
                }
                Some(io)
            }
        };
        self.next = pos + ask as u64;
        self.pending.push_back(Pending {
            buf,
            pos,
            ask,
            need,
            due,
            io,
        });
        Ok(None)
    }

    /// Waits for the oldest chunk. `None` when the whole range has been handed out.
    pub fn next_chunk(&mut self) -> Result<Option<Chunk<B>>> {
        ensure!(!self.failed, "{}: an earlier read failed", self.path.display());
        let Some(mut p) = self.pending.pop_front() else {
            ensure!(self.next >= self.end, "next_chunk: no buffer has been submitted");
            return Ok(None);
        };
        let waiting = Instant::now();
        let got = self.complete(&mut p);
        self.stats.io_wait += waiting.elapsed();
        let got = match got {
            Ok(got) => got,
            Err(error) => {
                self.failed = true;
                return Err(error);
            }
        };
        if let Some(due) = p.due {
            let sleeping = Instant::now();
            if due > sleeping {
                std::thread::sleep(due - sleeping);
                self.stats.throttle_wait += sleeping.elapsed();
            }
        }
        let first = p.pos.max(self.range.start);
        let range = first..p.pos + p.need as u64;
        self.stats.bytes += range.end - range.start;
        self.stats.disk_bytes += got as u64;
        self.stats.elapsed = self.started.map_or(Duration::ZERO, |s| s.elapsed());
        Ok(Some(Chunk {
            start: (first - p.pos) as usize,
            range,
            buf: p.buf,
        }))
    }

    /// Finishes one read, asking again for whatever a short read left out.
    fn complete(&mut self, p: &mut Pending<B>) -> Result<u32> {
        let ptr = p.buf.as_mut_ptr();
        let mut got = 0u32;
        let mut first = true;
        while got < p.need {
            let at = p.pos + got as u64;
            let n = match p.io.as_mut() {
                None => {
                    let rest =
                        unsafe { std::slice::from_raw_parts_mut(ptr.add(got as usize), (p.need - got) as usize) };
                    match self.file.seek_read(rest, at) {
                        Ok(n) => n as u32,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => bail!("{}: read at {at}: {e}", self.path.display()),
                    }
                }
                Some(io) => {
                    if !first {
                        ensure!(
                            (got as u64).is_multiple_of(SECTOR),
                            "{}: short read of {got} bytes at {}",
                            self.path.display(),
                            p.pos
                        );
                        unsafe { io.start(&self.file, ptr.add(got as usize), p.ask - got, at) }
                            .with_context(|| format!("{}: read at {at}", self.path.display()))?;
                    }
                    io.finish(&self.file)
                        .with_context(|| format!("{}: read at {at}", self.path.display()))?
                }
            };
            first = false;
            ensure!(n > 0, "{} is truncated: nothing at {at}", self.path.display());
            got += n;
        }
        self.spare.extend(p.io.take());
        Ok(got)
    }

    /// Reads the whole range, calling `f` with each file range and its bytes, in order.
    /// Returns the buffers.
    pub fn read_all(
        &mut self,
        mut buffers: Vec<B>,
        mut f: impl FnMut(Range<u64>, &[u8]) -> Result<()>,
    ) -> Result<Vec<B>> {
        loop {
            while self.wants_buffer() {
                let Some(buf) = buffers.pop() else { break };
                self.submit(buf)?;
            }
            let Some(chunk) = self.next_chunk()? else { break };
            f(chunk.range.clone(), chunk.data())?;
            buffers.push(chunk.buf);
        }
        Ok(buffers)
    }
}

impl<B: ChunkBuf> Drop for Reader<B> {
    /// The kernel must be done with every buffer before it is freed.
    fn drop(&mut self) {
        if self.mode == Mode::Unbuffered && !self.pending.is_empty() {
            unsafe { CancelIoEx(self.file.as_raw_handle(), null()) };
            for p in &mut self.pending {
                if let Some(io) = p.io.as_mut() {
                    let _ = io.finish(&self.file);
                }
            }
        }
    }
}
