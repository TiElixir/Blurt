//! The clock of a run and its event log (docs/LOG.md).
use anyhow::{Context, Result};
use serde_json::Value;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;
use windows::Win32::Foundation::FILETIME;
use windows::Win32::System::SystemInformation::GetSystemTimePreciseAsFileTime;
use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};

/// Milliseconds since the clock was made, at the top of `main`. `Instant` is
/// QueryPerformanceCounter on Windows.
#[derive(Clone, Copy)]
pub struct Clock {
    start: Instant,
    /// How long the process had existed by then. Windows records the creation in wall-clock time,
    /// so this part is coarser than the rest.
    pub process_ms: f64,
}

impl Clock {
    pub fn new() -> Result<Self> {
        let [mut created, mut exited, mut kernel, mut user] = [FILETIME::default(); 4];
        // SAFETY: all four outputs are valid, and the pseudo-handle of this process needs no closing.
        let (now, start) = unsafe {
            GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user)
                .context("GetProcessTimes")?;
            (GetSystemTimePreciseAsFileTime(), Instant::now())
        };
        let ticks = |t: FILETIME| (t.dwHighDateTime as u64) << 32 | t.dwLowDateTime as u64;
        Ok(Self { start, process_ms: ticks(now).saturating_sub(ticks(created)) as f64 / 1e4 })
    }

    pub fn ms(&self) -> f64 {
        self.at(Instant::now())
    }

    pub fn at(&self, t: Instant) -> f64 {
        t.saturating_duration_since(self.start).as_secs_f64() * 1e3
    }
}

/// JSON lines, or nothing.
#[derive(Default)]
pub struct Log(Option<BufWriter<File>>);

impl Log {
    pub fn create(path: &Path) -> Result<Self> {
        let file = File::create(path).with_context(|| format!("cannot write {}", path.display()))?;
        Ok(Self(Some(BufWriter::new(file))))
    }

    /// `fields` is a JSON object; its members follow "t_ms" and "event" on the line.
    pub fn event(&mut self, t_ms: f64, event: &str, fields: Value) -> Result<()> {
        let Some(out) = &mut self.0 else { return Ok(()) };
        let fields = fields.to_string();
        let members = fields.strip_prefix('{').and_then(|f| f.strip_suffix('}')).context("fields are not an object")?;
        let comma = if members.is_empty() { "" } else { "," };
        writeln!(out, "{{\"t_ms\":{t_ms:.3},\"event\":\"{event}\"{comma}{members}}}")?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        if let Some(out) = &mut self.0 {
            out.flush()?;
        }
        Ok(())
    }
}
