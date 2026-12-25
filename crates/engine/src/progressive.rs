//! Progressive loading. A loader thread brings the weights in from the start precision up to the
//! final one while this thread generates, and the model moves up only between tokens. A token once
//! emitted is never looked at again: a higher precision continues the text as it is.
//!
//! Stages 4 and 8 add residual buffers and take effect all at once. 16-bit arrives unit by unit
//! (embedding, layers, tail), and each unit's staged buffers are handed back to the loader to free, so
//! that the model is never held twice. In between, the model is mixed.
use crate::cuda::{self, DevBuf};
use crate::log::{Clock, Log};
use crate::mem::Memory;
use crate::model::{Sizes, State};
use crate::sample::{Sampler, Sampling};
use crate::weights::{self, stages_for, Io, Loader, StageBuf, Weights};
use crate::Engine;
use anyhow::{anyhow, bail, ensure, Context, Result};
use rrq::{Mode, Rrq, Sources, Throttle};
use serde_json::json;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Most units whose 16-bit weights may be on the device while their staged buffers still are. The
/// loader waits beyond that, which bounds the peak whatever the two threads' speeds are.
pub const AHEAD: usize = 4;

/// What happens to the KV cache when the precision goes up.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kv {
    /// Run the prompt and the tokens so far again.
    Rebuild,
    /// Go on with the cache as it is.
    Keep,
}

#[derive(Clone)]
pub struct Options {
    /// 2, 4, 8 or 16.
    pub start: u32,
    pub last: u32,
    pub kv: Kv,
    pub mode: Mode,
    /// Bytes per second over all weight reads.
    pub throttle: Option<f64>,
    /// (precision, tokens emitted before it is used), ascending; empty: switch when a stage arrives.
    pub switch_at: Vec<(u32, usize)>,
    /// Give up loading when generation ends.
    pub stop_at_end: bool,
    pub ctx: usize,
    pub max_new: usize,
    pub sampling: Sampling,
    /// Off only to measure long runs.
    pub stop_at_eos: bool,
    /// Keep the logits of every token, for tests.
    pub record_logits: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            start: 2,
            last: 16,
            kv: Kv::Rebuild,
            mode: Mode::Unbuffered,
            throttle: None,
            switch_at: Vec::new(),
            stop_at_end: false,
            ctx: 4096,
            max_new: 512,
            sampling: Sampling::Greedy,
            stop_at_eos: true,
            record_logits: false,
        }
    }
}

impl Options {
    fn validate(&self) -> Result<()> {
        stages_for(self.start)?;
        stages_for(self.last)?;
        ensure!(self.start <= self.last, "--start {} is above --final {}", self.start, self.last);
        ensure!(self.throttle.is_none_or(|t| t > 0.0 && t.is_finite()), "the throttle rate must be positive");
        let mut before = (self.start, 0);
        for &(bits, n) in &self.switch_at {
            stages_for(bits)?;
            ensure!(bits > before.0 && n >= before.1, "--switch-at must go up, in precision and in tokens");
            before = (bits, n);
        }
        ensure!(self.switch_at.is_empty() || before.0 == self.last,
                "--switch-at must end at the final precision, {}-bit", self.last);
        Ok(())
    }
}

/// Parses `4:10,8:30,16:60`.
pub fn parse_script(text: &str) -> Result<Vec<(u32, usize)>> {
    text.split(',')
        .map(|item| {
            let (bits, n) = item.split_once(':').with_context(|| format!("--switch-at: {item:?} is not BITS:TOKENS"))?;
            Ok((bits.trim().parse()?, n.trim().parse()?))
        })
        .collect()
}

/// The most device memory the weights will take at any moment on the way from `start` to `last`.
pub fn planned_weight_bytes(rrq: &Rrq, start: u32, last: u32) -> Result<usize> {
    if start == 16 {
        return weights::weight_bytes(rrq, 16);
    }
    let staged = weights::weight_bytes(rrq, last.min(8))?;
    if last < 16 {
        return Ok(staged);
    }
    let new = weights::full_unit_bytes(rrq)?;
    let mut old = vec![0; new.len()];
    for &s in stages_for(8)? {
        for (o, b) in old.iter_mut().zip(weights::stage_unit_bytes(rrq, s)?) {
            *o += b;
        }
    }
    // While unit u is read, units from u + 1 - AHEAD on may still hold their staged buffers.
    let (mut peak, mut full) = (staged, 0);
    for (u, bytes) in new.iter().enumerate() {
        full += bytes;
        peak = peak.max(full + old[(u + 1).saturating_sub(AHEAD)..].iter().sum::<usize>());
    }
    Ok(peak)
}

/// What the loader hands over.
enum Part {
    Stage(usize, StageBuf),
    Unit(usize, DevBuf),
    Full(Vec<DevBuf>),
}

enum Message {
    Part { part: Part, at: Instant, read_ms: f64, free_ms: f64, file_bytes: u64, io_ms: f64 },
    Failed(String, Instant),
    Done,
}

impl Message {
    /// The precision a part belongs to; 0 for news that need not wait.
    fn level(&self) -> u32 {
        match self {
            Message::Part { part: Part::Stage(s, _), .. } => [2, 4, 8][*s],
            Message::Part { .. } => 16,
            Message::Failed(..) | Message::Done => 0,
        }
    }
}

/// The loader thread's side.
struct Job {
    rrq: Rrq,
    model_dir: PathBuf,
    start: u32,
    last: u32,
    io: Io,
    out: Sender<Message>,
    /// Staged buffers that are no longer used, to be freed here and not on the generating thread.
    retired: Receiver<Vec<DevBuf>>,
    /// Set while this thread is reading.
    busy: Arc<AtomicBool>,
}

impl Job {
    fn run(self) {
        let end = match self.load() {
            Ok(()) => Message::Done,
            Err(error) => Message::Failed(format!("{error:#}"), Instant::now()),
        };
        self.busy.store(false, Ordering::Relaxed);
        // The other side may be gone already; then there is nobody to tell.
        let _ = self.out.send(end);
        for old in &self.retired {
            drop(old);
        }
    }

    fn send(&self, loader: &mut Loader, part: Part, started: Instant, free_ms: f64) -> Result<()> {
        let at = Instant::now();
        let read_ms = (at - started).as_secs_f64() * 1e3;
        let (file_bytes, read_time) = loader.take_io();
        let io_ms = read_time.as_secs_f64() * 1e3;
        let message = Message::Part { part, at, read_ms, free_ms, file_bytes, io_ms };
        self.out.send(message).map_err(|_| anyhow!("generation is over"))
    }

    fn load(&self) -> Result<()> {
        let rrq = &self.rrq;
        let mut loader = Loader::with_io(self.io.clone())?;
        if self.start == 16 {
            let started = Instant::now();
            let bufs = loader.read_full(rrq, &self.model_dir).context("loading the 16-bit weights")?;
            return self.send(&mut loader, Part::Full(bufs), started, 0.0);
        }
        for &s in stages_for(self.last.min(8))? {
            let started = Instant::now();
            let buf = loader.read_stage(rrq, s).with_context(|| format!("loading the {}-bit stage", [2, 4, 8][s]))?;
            self.send(&mut loader, Part::Stage(s, buf), started, 0.0)?;
        }
        if self.last != 16 {
            return Ok(());
        }
        let sources = Sources::open(rrq, &self.model_dir).context("loading the 16-bit weights")?;
        let mut waiting = 0; // units sent whose staged buffers have not come back
        for (u, unit) in weights::full_units(rrq)?.iter().enumerate() {
            let mut free_ms = 0.0;
            loop {
                let old = if waiting >= AHEAD {
                    self.busy.store(false, Ordering::Relaxed);
                    let old = self.retired.recv().map_err(|_| anyhow!("generation is over"))?;
                    self.busy.store(true, Ordering::Relaxed);
                    old
                } else {
                    match self.retired.try_recv() {
                        Ok(old) => old,
                        Err(_) => break,
                    }
                };
                let freeing = Instant::now();
                drop(old);
                free_ms += freeing.elapsed().as_secs_f64() * 1e3;
                waiting -= 1;
            }
            let started = Instant::now();
            let buf = loader.read_unit(rrq, &sources, unit).context("loading the 16-bit weights")?;
            self.send(&mut loader, Part::Unit(u, buf), started, free_ms)?;
            waiting += 1;
        }
        Ok(())
    }
}

/// One generated token.
#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub id: u32,
    /// The weights it was computed with: the staged precision, and how many units were at 16-bit
    /// already. `bits` is 16 once all of them are.
    pub bits: u32,
    pub full_units: usize,
    /// The loader was reading at the time.
    pub loading: bool,
    pub t_ms: f64,
}

/// A boundary between tokens at which the weights changed.
#[derive(Clone, Copy, Debug)]
pub struct Switch {
    /// Tokens emitted before it.
    pub after: usize,
    /// (bits, units at 16-bit), as in `Token`.
    pub from: (u32, usize),
    pub to: (u32, usize),
    /// Spent waiting for the loader here (scripted runs, and after the end).
    pub waited_ms: f64,
    pub rebuild_ms: Option<f64>,
    /// Made after the last token.
    pub after_end: bool,
}

#[derive(Default, Debug)]
pub struct Outcome {
    pub tokens: Vec<Token>,
    pub switches: Vec<Switch>,
    /// "eos", "max_new", "context" or "stopped".
    pub end: &'static str,
    /// When the model, and in rebuild mode its cache, reached the final precision.
    pub final_ms: Option<f64>,
    pub total_ms: f64,
    /// The loader failed; the run went on at the precision it had.
    pub error: Option<String>,
    /// The logits each token was picked from, if `record_logits`.
    pub logits: Vec<Vec<f32>>,
}

/// An engine that is being filled. Made by `start`, which begins loading at once.
pub struct Session {
    pub engine: Engine,
    pub options: Options,
    pub log: Log,
    pub clock: Clock,
    created: Instant,
    /// Weights and state together, at their largest on the planned path.
    pub planned_bytes: usize,
    from: Receiver<Message>,
    retire: Option<Sender<Vec<DevBuf>>>,
    thread: Option<JoinHandle<()>>,
    /// Arrived but not yet applied.
    pending: VecDeque<Message>,
    finished: bool,
    error: Option<String>,
    final_ms: Option<f64>,
    cancel: Arc<AtomicBool>,
    busy: Arc<AtomicBool>,
    /// Bytes read from files for the parts handed over so far, and the time reading them took.
    file_bytes: u64,
    io_ms: f64,
}

impl Session {
    /// Checks that the whole path from the start to the final precision fits in free VRAM, allocates
    /// the model state and starts the loader.
    pub fn start(rrq_path: &Path, model_dir: &Path, options: Options, clock: Clock, mut log: Log) -> Result<Self> {
        options.validate()?;
        let created = Instant::now();
        cuda::reset_device_peak();
        let mem = Memory::new()?;
        let rrq = Rrq::open(rrq_path)?;
        if options.last == 16 {
            // Found missing only when the loader got there, a run would stay at 8-bit.
            Sources::open(&rrq, model_dir).context("the 16-bit weights are needed for a final precision of 16-bit")?;
        }
        let sizes = Sizes { ctx: options.ctx, logit_rows: 1 };
        let weight = planned_weight_bytes(&rrq, options.start, options.last)?;
        let planned_bytes = weight + State::bytes(&rrq.config, sizes);
        let path = if options.start == options.last {
            format!("at {}-bit", options.start)
        } else {
            format!("going from {}-bit to {}-bit", options.start, options.last)
        };
        mem.require(planned_bytes, &format!("{} {path} with a context of {}", rrq.model, sizes.ctx))?;
        log.event(clock.ms(), "start", json!({
            "model": rrq.model,
            "start": options.start,
            "final": options.last,
            "kv": if options.kv == Kv::Rebuild { "rebuild" } else { "keep" },
            "io": if options.mode == Mode::Unbuffered { "unbuffered" } else { "buffered" },
            "throttle_gbs": options.throttle.map(|t| t / 1e9),
            "scripted": !options.switch_at.is_empty(),
            "switch_at": options.switch_at,
            "stop_at_end": options.stop_at_end,
            "ctx": options.ctx,
            "max_new": options.max_new,
            "process_ms_at_main": clock.process_ms,
            "planned_bytes": planned_bytes,
        }))?;

        let state = State::new(&rrq.config, sizes)?;
        let weights = Weights::empty(&rrq)?;
        let (out, from) = channel();
        let (retire, retired) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let busy = Arc::new(AtomicBool::new(true));
        let job = Job {
            rrq: rrq.clone(),
            model_dir: model_dir.to_owned(),
            start: options.start,
            last: options.last,
            io: Io { mode: options.mode, throttle: options.throttle.map(Throttle::new), cancel: cancel.clone() },
            out,
            retired,
            busy: busy.clone(),
        };
        let thread = std::thread::Builder::new().name("loader".into()).spawn(move || job.run())?;
        Ok(Self {
            // `load_time` is set once the start stage is in.
            engine: Engine { rrq, weights, state, mem, load_time: Duration::ZERO },
            options,
            log,
            clock,
            created,
            planned_bytes,
            from,
            retire: Some(retire),
            thread: Some(thread),
            pending: VecDeque::new(),
            finished: false,
            error: None,
            final_ms: None,
            cancel,
            busy,
            file_bytes: 0,
            io_ms: 0.0,
        })
    }

    fn precision(&self) -> (u32, usize) {
        (self.engine.weights.bits(), self.engine.weights.full_units())
    }

    /// Logs a message and queues it.
    fn arrived(&mut self, m: Message) -> Result<()> {
        match &m {
            Message::Part { part, at, read_ms, free_ms, file_bytes, io_ms } => {
                let t = self.clock.at(*at);
                self.file_bytes += file_bytes;
                self.io_ms += io_ms;
                match part {
                    Part::Stage(s, buf) => self.log.event(t, "stage_ready", json!({
                        "bits": ([2, 4, 8][*s]), "bytes": buf.bytes(), "read_ms": read_ms,
                        "file_bytes": file_bytes, "io_ms": io_ms,
                    }))?,
                    Part::Unit(u, buf) => self.log.event(t, "unit_ready", json!({
                        "unit": u, "bytes": buf.len(), "read_ms": read_ms, "free_ms": free_ms,
                        "file_bytes": file_bytes, "io_ms": io_ms,
                    }))?,
                    Part::Full(bufs) => self.log.event(t, "stage_ready", json!({
                        "bits": 16, "bytes": bufs.iter().map(DevBuf::len).sum::<usize>(), "read_ms": read_ms,
                        "file_bytes": file_bytes, "io_ms": io_ms,
                    }))?,
                }
            }
            Message::Failed(error, at) => {
                self.log.event(self.clock.at(*at), "error", json!({ "message": error }))?;
                self.log.flush()?;
            }
            Message::Done => {}
        }
        self.pending.push_back(m);
        Ok(())
    }

    fn apply(&mut self, m: Message) -> Result<()> {
        let e = &mut self.engine;
        match m {
            Message::Part { part: Part::Stage(s, buf), .. } => e.weights.attach(&e.rrq, s, buf)?,
            Message::Part { part: Part::Full(bufs), .. } => e.weights.attach_full(&e.rrq, bufs)?,
            Message::Part { part: Part::Unit(u, buf), .. } => {
                e.weights.attach_unit(&e.rrq, u, buf)?;
                let old = e.weights.take_unit_stages(u)?;
                if let Some(retire) = &self.retire {
                    // If the loader is gone the buffers are dropped, and so freed, right here.
                    let _ = retire.send(old);
                }
            }
            Message::Failed(error, _) => {
                eprintln!("\nloader failed: {error}");
                self.error = Some(error);
                self.finished = true;
            }
            Message::Done => self.finished = true,
        }
        e.mem.sample()
    }

    /// Applies what has arrived of precision `take` or lower, and waits until the model is at `need`
    /// unless the loader stops first. Returns the milliseconds waited.
    fn advance(&mut self, take: u32, need: u32) -> Result<f64> {
        let mut waited = 0.0;
        loop {
            while let Ok(m) = self.from.try_recv() {
                self.arrived(m)?;
            }
            while self.pending.front().is_some_and(|m| m.level() <= take) {
                if let Some(m) = self.pending.pop_front() {
                    self.apply(m)?;
                }
            }
            if self.engine.weights.bits() >= need || self.finished {
                return Ok(waited);
            }
            let waiting = Instant::now();
            let m = self.from.recv().unwrap_or_else(|_| {
                Message::Failed("the loader thread stopped".into(), Instant::now())
            });
            waited += waiting.elapsed().as_secs_f64() * 1e3;
            self.arrived(m)?;
        }
    }

    /// The precision a scripted run is to have after `n` tokens.
    fn scripted(&self, n: usize) -> u32 {
        let due = self.options.switch_at.iter().filter(|s| s.1 <= n).map(|s| s.0).max();
        due.unwrap_or(0).max(self.options.start)
    }

    /// The boundary after `n` tokens: moves the weights up as far as they may go here. Returns the
    /// record if anything changed.
    fn boundary(&mut self, n: usize, after_end: bool) -> Result<Option<Switch>> {
        let (take, need) = if after_end {
            (self.options.last, self.options.last)
        } else if !self.options.switch_at.is_empty() {
            (self.scripted(n), self.scripted(n))
        } else {
            // Take all there is; wait only for the start stage, before the first token.
            (16, if n == 0 { self.options.start } else { 0 })
        };
        let from = self.precision();
        let waited_ms = self.advance(take, need)?;
        let to = self.precision();
        if from == to {
            return Ok(None);
        }
        let event = if from.0 == to.0 { "swap" } else { "switch" };
        self.log.event(self.clock.ms(), event, json!({
            "after_tokens": n, "from_bits": from.0, "bits": to.0, "units16": to.1,
            "waited_ms": waited_ms, "after_end": after_end,
        }))?;
        Ok(Some(Switch { after: n, from, to, waited_ms, rebuild_ms: None, after_end }))
    }

    fn note_final(&mut self) -> Result<()> {
        if self.final_ms.is_none() && self.engine.weights.bits() >= self.options.last {
            let t = self.clock.ms();
            self.final_ms = Some(t);
            self.log.event(t, "final", json!({ "bits": self.options.last }))?;
        }
        Ok(())
    }

    /// Continues `prompt` until an end-of-sequence token, `max_new` tokens or a full context, then
    /// (unless `stop_at_end`) finishes loading. `on_token` sees every token, the end-of-sequence
    /// token included, and stops the run by returning false.
    pub fn generate(&mut self, prompt: &[u32], mut on_token: impl FnMut(&Token) -> Result<bool>) -> Result<Outcome> {
        let ctx = self.options.ctx;
        ensure!(!prompt.is_empty() && prompt.len() < ctx,
                "the prompt has {} tokens and the context holds {ctx} (see --ctx)", prompt.len());
        let mut out = Outcome { end: "max_new", ..Outcome::default() };
        let mut sampler = Sampler::new(self.options.sampling);
        self.engine.state.reset();
        self.log.event(self.clock.ms(), "prompt", json!({ "tokens": prompt.len() }))?;

        if self.options.max_new > 0 {
            out.switches.extend(self.boundary(0, false)?);
            if self.engine.weights.bits() < self.options.start {
                bail!("{}", self.error.as_deref().unwrap_or("the start stage was not loaded"));
            }
            self.engine.load_time = self.created.elapsed();
            self.note_final()?;
            // The prompt and every token so far, for rebuilding the cache.
            let mut all = prompt.to_vec();
            let mut rows = self.engine.state.forward(&self.engine.weights, prompt)?;
            loop {
                self.engine.state.queue_logits(&self.engine.weights, rows - 1, 1)?;
                let id = sampler.pick(&mut self.engine, 0)?;
                let (bits, full_units) = self.precision();
                let loading = self.busy.load(Ordering::Relaxed);
                let token = Token { id, bits, full_units, loading, t_ms: self.clock.ms() };
                all.push(id);
                out.tokens.push(token);
                if self.options.record_logits {
                    out.logits.push(self.engine.state.logits(&self.engine.weights, 0)?.to_vec());
                }
                let n = out.tokens.len();
                self.log.event(token.t_ms, "token", json!({
                    "n": n, "id": id, "bits": bits, "units16": full_units, "loading": loading,
                }))?;
                let go_on = on_token(&token)?;
                self.engine.mem.sample()?;
                if self.options.stop_at_eos && self.engine.rrq.config.eos_token_ids.contains(&id) {
                    out.end = "eos";
                } else if !go_on {
                    out.end = "stopped";
                } else if n == self.options.max_new {
                    out.end = "max_new";
                } else if self.engine.state.len == ctx {
                    out.end = "context";
                } else {
                    let mut switch = self.boundary(n, false)?;
                    // A cache made at a lower precision is replaced; more units at 16-bit alone
                    // do not count until the last one.
                    let rebuild = self.options.kv == Kv::Rebuild && switch.is_some_and(|s| s.from.0 != s.to.0);
                    rows = if rebuild {
                        let started = Instant::now();
                        self.engine.state.reset();
                        let rows = self.engine.state.forward(&self.engine.weights, &all)?;
                        self.engine.state.stream.sync()?;
                        let ms = started.elapsed().as_secs_f64() * 1e3;
                        if let Some(s) = &mut switch {
                            s.rebuild_ms = Some(ms);
                        }
                        self.log.event(self.clock.ms(), "rebuild", json!({
                            "after_tokens": n, "tokens": all.len(), "bits": self.precision().0, "ms": ms,
                        }))?;
                        rows
                    } else {
                        self.engine.state.forward(&self.engine.weights, &[id])?
                    };
                    out.switches.extend(switch);
                    self.note_final()?;
                    continue;
                }
                break;
            }
        }
        let n = out.tokens.len();
        self.log.event(self.clock.ms(), "generation_end", json!({ "tokens": n, "reason": out.end }))?;

        if !self.options.stop_at_end {
            out.switches.extend(self.boundary(n, true)?);
            self.note_final()?;
        }
        self.stop_loader();
        out.final_ms = self.final_ms;
        out.error = self.error.clone();
        out.total_ms = self.clock.ms();
        self.engine.mem.sample()?;
        let mem = &self.engine.mem;
        self.log.event(out.total_ms, "end", json!({
            "tokens": n,
            "bits": self.engine.weights.bits(),
            "units16": self.engine.weights.full_units(),
            "peak_dedicated_bytes": mem.peak_dedicated,
            "peak_allocated_bytes": cuda::device_bytes().1,
            "spill_bytes": mem.peak_spill,
            "valid": !mem.spilled(),
            "file_bytes": self.file_bytes,
            "io_ms": self.io_ms,
        }))?;
        self.log.flush()?;
        Ok(out)
    }

    /// Ends the loader thread, cancelling whatever it is still reading.
    fn stop_loader(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.retire = None;
        if let Some(thread) = self.thread.take() {
            // A panic there has already been reported on stderr.
            let _ = thread.join();
        }
        self.busy.store(false, Ordering::Relaxed);
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.stop_loader();
    }
}
