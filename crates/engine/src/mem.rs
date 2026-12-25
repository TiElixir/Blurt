//! This process's GPU memory as Windows sees it. Dedicated is VRAM; shared is system memory the GPU
//! reaches over PCIe, which is where VRAM spills to and where pinned host buffers are counted.
use crate::cuda;
use anyhow::{bail, Context, Result};
use windows::core::Interface;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter3, IDXGIFactory1, DXGI_MEMORY_SEGMENT_GROUP, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
};

const NVIDIA: u32 = 0x10de;
/// Shared memory the CUDA driver may take for itself (command buffers and the like) before we call
/// it a spill.
const SPILL_SLACK: usize = 64 << 20;
/// VRAM left untouched, for the driver and the desktop.
pub const HEADROOM: usize = 256 << 20;

pub struct Memory {
    adapter: IDXGIAdapter3,
    baseline_shared: usize,
    pub peak_dedicated: usize,
    pub peak_shared: usize,
    pub peak_spill: usize,
}

impl Memory {
    /// Call before any pinned allocation: what is shared now is the driver's own.
    pub fn new() -> Result<Self> {
        cuda::mem_info()?;          // creates the CUDA context
        let adapter = unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1()?;
            let mut found = None;
            for i in 0.. {
                let Ok(a) = factory.EnumAdapters1(i) else { break };
                if a.GetDesc1()?.VendorId == NVIDIA {
                    found = Some(a.cast::<IDXGIAdapter3>()?);
                    break;
                }
            }
            found.context("no NVIDIA adapter found")?
        };
        let mut m = Self { adapter, baseline_shared: 0, peak_dedicated: 0, peak_shared: 0, peak_spill: 0 };
        m.baseline_shared = m.query(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)?.CurrentUsage as usize;
        Ok(m)
    }

    fn query(&self, group: DXGI_MEMORY_SEGMENT_GROUP) -> Result<DXGI_QUERY_VIDEO_MEMORY_INFO> {
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        unsafe { self.adapter.QueryVideoMemoryInfo(0, group, &mut info)? };
        Ok(info)
    }

    /// VRAM we can still take: the smaller of what CUDA reports free and what Windows will budget.
    pub fn available(&self) -> Result<usize> {
        let local = self.query(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)?;
        let budget = local.Budget.saturating_sub(local.CurrentUsage) as usize;
        Ok(budget.min(cuda::mem_info()?.0))
    }

    /// Fails, with the figures, if `need` bytes would not fit in VRAM.
    pub fn require(&self, need: usize, what: &str) -> Result<()> {
        let free = self.available()?;
        if need + HEADROOM > free {
            bail!(
                "not enough VRAM: {what} needs {:.2} GiB plus {:.2} GiB headroom, {:.2} GiB is free. \
                 Use fewer bits, a smaller --ctx or a smaller model.",
                gib(need),
                gib(HEADROOM),
                gib(free)
            );
        }
        Ok(())
    }

    pub fn sample(&mut self) -> Result<()> {
        let dedicated = self.query(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)?.CurrentUsage as usize;
        let shared = self.query(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)?.CurrentUsage as usize;
        self.peak_dedicated = self.peak_dedicated.max(dedicated);
        self.peak_shared = self.peak_shared.max(shared);
        let ours = self.baseline_shared + cuda::pinned_bytes();
        self.peak_spill = self.peak_spill.max(shared.saturating_sub(ours));
        Ok(())
    }

    pub fn spilled(&self) -> bool {
        self.peak_spill > SPILL_SLACK
    }

    pub fn report(&self) -> String {
        format!(
            "peak memory: dedicated {:.2} GiB, shared {:.0} MiB ({:.0} MiB beyond pinned buffers and driver)\n\
             run: {}",
            gib(self.peak_dedicated),
            self.peak_shared as f64 / 1048576.0,
            self.peak_spill as f64 / 1048576.0,
            if self.spilled() { "INVALID (spilled into shared memory)" } else { "VALID" }
        )
    }
}

pub fn gib(n: usize) -> f64 {
    n as f64 / (1u64 << 30) as f64
}
