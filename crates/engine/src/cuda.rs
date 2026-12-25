//! The CUDA runtime and our kernels, behind small owning types.
use anyhow::{bail, Result};
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicUsize, Ordering};

pub type RawStream = *mut c_void;
type Ptr = *mut c_void;

/// Mirrors `Weight` in cuda/weight.h. Device addresses; 0 means "not loaded". The kernels pick the
/// path from what is set, so attaching a precision stage is only filling in two addresses.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Weight {
    pub codes: [u64; 3],
    pub scales: [u64; 3],
    pub full: u64,
    pub bias: u64,
    pub rows: i32,
    pub cols: i32,
    pub group: i32,
    pub embed: i32,
}

#[allow(non_snake_case)]
extern "C" {
    fn cudaGetErrorString(e: i32) -> *const c_char;
    fn cudaMalloc(p: *mut Ptr, n: usize) -> i32;
    fn cudaFree(p: Ptr) -> i32;
    fn cudaHostAlloc(p: *mut Ptr, n: usize, flags: u32) -> i32;
    fn cudaFreeHost(p: Ptr) -> i32;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn cudaMemcpy(dst: Ptr, src: *const c_void, n: usize, kind: i32) -> i32;
    fn cudaMemcpyAsync(dst: Ptr, src: *const c_void, n: usize, kind: i32, s: RawStream) -> i32;
    fn cudaStreamCreate(s: *mut RawStream) -> i32;
    fn cudaStreamDestroy(s: RawStream) -> i32;
    fn cudaStreamSynchronize(s: RawStream) -> i32;
    fn cudaStreamQuery(s: RawStream) -> i32;
    fn cudaEventCreate(e: *mut Ptr) -> i32;
    fn cudaEventDestroy(e: Ptr) -> i32;
    fn cudaEventRecord(e: Ptr, s: RawStream) -> i32;
    fn cudaEventSynchronize(e: Ptr) -> i32;
    fn cudaDeviceSynchronize() -> i32;

    pub fn di_gemv(w: *const *const Weight, y: *const u64, count: i32, x: u64, s: RawStream) -> i32;
    pub fn di_gemm(w: *const Weight, x: u64, y: u64, t: i32, s: RawStream) -> i32;
    pub fn di_embed(w: *const Weight, ids: u64, t: i32, out: u64, s: RawStream) -> i32;
    pub fn di_rmsnorm(x: u64, add: u64, weight: u64, out: u64, t: i32, h: i32, eps: f32, s: RawStream) -> i32;
    pub fn di_add(y: u64, x: u64, n: i64, s: RawStream) -> i32;
    pub fn di_silu_mul(gate: u64, up: u64, n: i64, s: RawStream) -> i32;
    pub fn di_rope(q: u64, k: u64, cos: u64, sin: u64, start: i32, t: i32, heads: i32, kv: i32, hd: i32,
                   s: RawStream) -> i32;
    pub fn di_argmax(x: u64, n: i32, out: u64, s: RawStream) -> i32;
    pub fn di_attention(q: u64, k: u64, v: u64, out: u64, start: i32, t: i32, heads: i32, kv: i32, hd: i32,
                        s: RawStream) -> i32;
}

const HOST_TO_DEVICE: i32 = 1;
const DEVICE_TO_HOST: i32 = 2;

pub fn check(code: i32) -> Result<()> {
    if code != 0 {
        // SAFETY: cudaGetErrorString returns a static C string for any code.
        let text = unsafe { CStr::from_ptr(cudaGetErrorString(code)) };
        bail!("CUDA error {code}: {}", text.to_string_lossy());
    }
    Ok(())
}

/// Free and total bytes of the device as CUDA reports them.
pub fn mem_info() -> Result<(usize, usize)> {
    let (mut free, mut total) = (0, 0);
    check(unsafe { cudaMemGetInfo(&mut free, &mut total) })?;
    Ok((free, total))
}

pub fn synchronize_device() -> Result<()> {
    check(unsafe { cudaDeviceSynchronize() })
}

static DEVICE: AtomicUsize = AtomicUsize::new(0);
static DEVICE_PEAK: AtomicUsize = AtomicUsize::new(0);

/// Bytes of device memory held in `DevBuf`s: now, and the most at any moment so far.
pub fn device_bytes() -> (usize, usize) {
    (DEVICE.load(Ordering::Relaxed), DEVICE_PEAK.load(Ordering::Relaxed))
}

/// Starts the peak of `device_bytes` again from what is held now.
pub fn reset_device_peak() {
    DEVICE_PEAK.store(DEVICE.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// Device memory. `ptr` is passed to kernels as is.
pub struct DevBuf {
    ptr: u64,
    len: usize,
}

impl DevBuf {
    pub fn new(len: usize) -> Result<Self> {
        let mut p = std::ptr::null_mut();
        check(unsafe { cudaMalloc(&mut p, len.max(1)) })?;
        DEVICE_PEAK.fetch_max(DEVICE.fetch_add(len, Ordering::Relaxed) + len, Ordering::Relaxed);
        Ok(Self { ptr: p as u64, len })
    }

    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    pub fn at(&self, offset: usize) -> u64 {
        debug_assert!(offset <= self.len);
        self.ptr + offset as u64
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Blocking upload, for tests and tables made at start-up.
    pub fn upload<T: Copy>(&self, offset: usize, data: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(data);
        assert!(offset + n <= self.len, "upload past the end of a buffer");
        check(unsafe { cudaMemcpy(self.at(offset) as Ptr, data.as_ptr().cast(), n, HOST_TO_DEVICE) })
    }

    pub fn from_slice<T: Copy>(data: &[T]) -> Result<Self> {
        let b = Self::new(std::mem::size_of_val(data))?;
        b.upload(0, data)?;
        Ok(b)
    }

    /// Blocking download of `n` values starting at byte `offset`.
    pub fn download<T: Copy + Default>(&self, offset: usize, n: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); n];
        let bytes = n * std::mem::size_of::<T>();
        assert!(offset + bytes <= self.len, "download past the end of a buffer");
        check(unsafe { cudaMemcpy(out.as_mut_ptr().cast(), self.at(offset) as *const c_void, bytes, DEVICE_TO_HOST) })?;
        Ok(out)
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe { cudaFree(self.ptr as Ptr) };
        DEVICE.fetch_sub(self.len, Ordering::Relaxed);
    }
}

static PINNED: AtomicUsize = AtomicUsize::new(0);

/// Bytes of page-locked host memory we hold. Windows counts them as shared GPU memory.
pub fn pinned_bytes() -> usize {
    PINNED.load(Ordering::Relaxed)
}

/// Page-locked, page-aligned host memory.
pub struct Pinned {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the allocation is plain memory owned by this value.
unsafe impl Send for Pinned {}

impl Pinned {
    pub fn new(len: usize) -> Result<Self> {
        let mut p = std::ptr::null_mut();
        check(unsafe { cudaHostAlloc(&mut p, len, 0) })?;
        // SAFETY: just allocated with this length; zeroed so that it may be viewed as a slice.
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0, len) };
        PINNED.fetch_add(len, Ordering::Relaxed);
        Ok(Self { ptr: p.cast(), len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// The first `n` values. The buffer is page aligned, so any plain type fits.
    pub fn view<T: Copy>(&self, n: usize) -> &[T] {
        assert!(n * std::mem::size_of::<T>() <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.cast(), n) }
    }

    pub fn view_mut<T: Copy>(&mut self, n: usize) -> &mut [T] {
        assert!(n * std::mem::size_of::<T>() <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), n) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { cudaFreeHost(self.ptr.cast()) };
        PINNED.fetch_sub(self.len, Ordering::Relaxed);
    }
}

pub struct Stream(RawStream);

impl Stream {
    pub fn new() -> Result<Self> {
        let mut s = std::ptr::null_mut();
        check(unsafe { cudaStreamCreate(&mut s) })?;
        Ok(Self(s))
    }

    pub fn raw(&self) -> RawStream {
        self.0
    }

    pub fn sync(&self) -> Result<()> {
        check(unsafe { cudaStreamSynchronize(self.0) })
    }

    /// Hands queued work to the GPU now. Under WDDM the driver otherwise holds commands back to batch them.
    pub fn flush(&self) {
        // The result only says whether the stream is idle; errors surface at the next sync.
        unsafe { cudaStreamQuery(self.0) };
    }

    /// Queues a copy from host memory, which must stay untouched until the stream has passed it.
    pub fn upload(&self, dst: u64, src: &[u8]) -> Result<()> {
        check(unsafe { cudaMemcpyAsync(dst as Ptr, src.as_ptr().cast(), src.len(), HOST_TO_DEVICE, self.0) })
    }

    pub fn download(&self, dst: &mut Pinned, src: u64, n: usize) -> Result<()> {
        assert!(n <= dst.len);
        check(unsafe { cudaMemcpyAsync(dst.ptr.cast(), src as *const c_void, n, DEVICE_TO_HOST, self.0) })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { cudaStreamDestroy(self.0) };
    }
}

pub struct Event(Ptr);

impl Event {
    pub fn new() -> Result<Self> {
        let mut e = std::ptr::null_mut();
        check(unsafe { cudaEventCreate(&mut e) })?;
        Ok(Self(e))
    }

    pub fn record(&self, s: &Stream) -> Result<()> {
        check(unsafe { cudaEventRecord(self.0, s.0) })
    }

    pub fn wait(&self) -> Result<()> {
        check(unsafe { cudaEventSynchronize(self.0) })
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cudaEventDestroy(self.0) };
    }
}
