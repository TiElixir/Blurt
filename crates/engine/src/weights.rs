//! Weights on the GPU and how they get there.
//!
//! Each matrix is a [`Weight`]: a set of optional device addresses. The model is cut into units (the
//! embedding, each layer, the final norm and head), and every unit of every stage has a device buffer
//! of its own holding that part of the stage region unchanged. Attaching fills in addresses and
//! dropping clears them; nothing is ever rewritten. Separate buffers let one unit move to 16-bit and
//! give its lower stages back while the others stay.
use crate::cuda::{DevBuf, Event, Pinned, Stream, Weight};
use anyhow::{bail, ensure, Context, Result};
use rrq::{Blobs, ChunkBuf, Config, Kind, Mode, ReadOptions, Reader, Rrq, Sources, Tensor, Throttle, STAGES};
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

const CHUNK: usize = 8 << 20;
const QUEUE: usize = 4;
/// Buffers beyond the read queue, so the disk stays busy while the GPU copies.
const SPARE: usize = 3;
/// Unwanted bytes between two tensors of a unit that are read through rather than skipped.
const READ_THROUGH: u64 = 4 << 20;
/// Device allocations are planned as whole multiples of this, about what the driver takes for a
/// large one.
const GRANULE: usize = 2 << 20;

struct HostChunk(Pinned);

// SAFETY: the allocation is page aligned, fixed for the life of the value and does not move with it.
unsafe impl ChunkBuf for HostChunk {
    fn as_ptr(&self) -> *const u8 {
        self.0.as_slice().as_ptr()
    }
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.0.as_mut_slice().as_mut_ptr()
    }
    fn capacity(&self) -> usize {
        self.0.len()
    }
}

/// Part of a file and where it goes on the device.
struct Span {
    file_offset: u64,
    len: u64,
    dst: u64,
}

/// Units are the embedding, the layers in order, and the tail (final norm and, if untied, the head).
pub fn unit_count(c: &Config) -> usize {
    c.num_hidden_layers + 2
}

fn unit_of(slot: Slot, c: &Config) -> usize {
    match slot {
        Slot::Embed => 0,
        Slot::Layer(i, _) => i + 1,
        Slot::Norm | Slot::Head => c.num_hidden_layers + 1,
    }
}

/// Where each unit lies in stage `s`, from the start of the stage; empty where it has nothing there.
fn stage_units(rrq: &Rrq, s: usize) -> Result<Vec<Range<u64>>> {
    let mut units: Vec<Option<Range<u64>>> = vec![None; unit_count(&rrq.config)];
    for t in &rrq.tensors {
        let Some(blobs) = &t.stages[s] else { continue };
        let u = unit_of(slot_of(&t.name)?.0, &rrq.config);
        let unit = units.get_mut(u).context("layer out of range")?;
        let spans = match blobs {
            Blobs::Quant { codes, scales } => [Some(codes), Some(scales)],
            Blobs::Plain { data } => [Some(data), None],
        };
        for span in spans.into_iter().flatten() {
            let range = unit.get_or_insert(span.offset..span.offset);
            *range = range.start.min(span.offset)..range.end.max(span.offset + span.len);
        }
    }
    Ok(units.into_iter().map(|r| r.unwrap_or(0..0)).collect())
}

/// The 16-bit buffer of one unit: its tensors, each on a multiple of 256.
pub struct FullUnit {
    /// (index in `Rrq::tensors`, offset in the buffer)
    pub tensors: Vec<(usize, usize)>,
    pub bytes: usize,
}

pub fn full_units(rrq: &Rrq) -> Result<Vec<FullUnit>> {
    let mut units: Vec<FullUnit> =
        (0..unit_count(&rrq.config)).map(|_| FullUnit { tensors: Vec::new(), bytes: 0 }).collect();
    for (i, t) in rrq.tensors.iter().enumerate() {
        let u = unit_of(slot_of(&t.name)?.0, &rrq.config);
        let unit = units.get_mut(u).context("layer out of range")?;
        unit.tensors.push((i, unit.bytes));
        unit.bytes += (t.source.length as usize).next_multiple_of(256);
    }
    Ok(units)
}

fn allocated(bytes: usize) -> usize {
    bytes.next_multiple_of(GRANULE)
}

/// Device bytes of each unit in file stage `s`, as allocated.
pub fn stage_unit_bytes(rrq: &Rrq, s: usize) -> Result<Vec<usize>> {
    Ok(stage_units(rrq, s)?.into_iter().map(|r| allocated((r.end - r.start) as usize)).collect())
}

/// Device bytes of each unit at 16-bit, as allocated.
pub fn full_unit_bytes(rrq: &Rrq) -> Result<Vec<usize>> {
    Ok(full_units(rrq)?.into_iter().map(|u| allocated(u.bytes)).collect())
}

/// Bytes of device memory the weights of an operating point take.
pub fn weight_bytes(rrq: &Rrq, bits: u32) -> Result<usize> {
    if bits == 16 {
        return Ok(full_unit_bytes(rrq)?.iter().sum());
    }
    let mut total = 0;
    for &s in stages_for(bits)? {
        total += stage_unit_bytes(rrq, s)?.iter().sum::<usize>();
    }
    Ok(total)
}

/// One file stage on the device: a buffer per unit that has something in it.
pub struct StageBuf(Vec<Option<DevBuf>>);

impl StageBuf {
    pub fn bytes(&self) -> usize {
        self.0.iter().flatten().map(DevBuf::len).sum()
    }
}

/// How weight files are read.
#[derive(Clone)]
pub struct Io {
    pub mode: Mode,
    /// A limit shared by everything read through clones of it.
    pub throttle: Option<Throttle>,
    /// Set from another thread to make a read in progress fail.
    pub cancel: Arc<AtomicBool>,
}

impl Default for Io {
    fn default() -> Self {
        Self { mode: Mode::Unbuffered, throttle: None, cancel: Arc::default() }
    }
}

/// Disk to pinned buffers to GPU in one sequential pass, reads and copies overlapped.
pub struct Loader {
    stream: Stream,
    free: Vec<(HostChunk, Event)>,
    io: Io,
    /// Bytes taken from files and the time the readers took for them, since `take_io`.
    file_bytes: u64,
    read_time: Duration,
}

impl Loader {
    pub const PINNED_BYTES: usize = CHUNK * (QUEUE + SPARE);

    pub fn new() -> Result<Self> {
        Self::with_io(Io::default())
    }

    pub fn with_io(io: Io) -> Result<Self> {
        let free = (0..QUEUE + SPARE)
            .map(|_| Ok((HostChunk(Pinned::new(CHUNK)?), Event::new()?)))
            .collect::<Result<_>>()?;
        Ok(Self { stream: Stream::new()?, free, io, file_bytes: 0, read_time: Duration::ZERO })
    }

    /// The bytes read from files since the last call, and how long reading them took: from the first
    /// request of a pass to its last chunk, so it includes a throttle and any wait for the GPU.
    pub fn take_io(&mut self) -> (u64, Duration) {
        (std::mem::take(&mut self.file_bytes), std::mem::take(&mut self.read_time))
    }

    /// File stage `s` in new device buffers, for `Weights::attach`. A loader on its own thread can do
    /// this while another thread generates.
    pub fn read_stage(&mut self, rrq: &Rrq, s: usize) -> Result<StageBuf> {
        let stage = rrq.stages.get(s).context("there is no such stage")?;
        let units = stage_units(rrq, s)?;
        let mut bufs = Vec::with_capacity(units.len());
        let mut spans = Vec::with_capacity(units.len());
        for r in units {
            if r.is_empty() {
                bufs.push(None);
                continue;
            }
            let buf = DevBuf::new((r.end - r.start) as usize)?;
            spans.push(Span { file_offset: stage.offset + r.start, len: r.end - r.start, dst: buf.ptr() });
            bufs.push(Some(buf));
        }
        spans.sort_by_key(|s| s.file_offset);
        self.run(&rrq.path, &spans)?;
        Ok(StageBuf(bufs))
    }

    /// The 16-bit weights of one unit in a new device buffer, for `Weights::attach_unit`.
    pub fn read_unit(&mut self, rrq: &Rrq, sources: &Sources, unit: &FullUnit) -> Result<DevBuf> {
        let buf = DevBuf::new(unit.bytes)?;
        let mut files: BTreeMap<usize, Vec<Span>> = BTreeMap::new();
        for &(i, at) in &unit.tensors {
            let t = &rrq.tensors[i];
            let span = Span { file_offset: t.source.offset, len: t.source.length, dst: buf.at(at) };
            files.entry(t.source.file).or_default().push(span);
        }
        for (file, mut spans) in files {
            spans.sort_by_key(|s| s.file_offset);
            // A unit's tensors can lie far apart in a file: read each cluster of them on its own.
            let mut from = 0;
            for i in 1..=spans.len() {
                let end = spans[i - 1].file_offset + spans[i - 1].len;
                if i == spans.len() || spans[i].file_offset > end + READ_THROUGH {
                    self.run(&sources.paths[file], &spans[from..i])?;
                    from = i;
                }
            }
        }
        Ok(buf)
    }

    /// The 16-bit weights from the original files in new device buffers, one per unit, for
    /// `Weights::attach_full`. Each file is read in one pass.
    pub fn read_full(&mut self, rrq: &Rrq, model_dir: &Path) -> Result<Vec<DevBuf>> {
        let sources = Sources::open(rrq, model_dir)?;
        let mut bufs = Vec::new();
        let mut files: BTreeMap<usize, Vec<Span>> = BTreeMap::new();
        for unit in full_units(rrq)? {
            let buf = DevBuf::new(unit.bytes)?;
            for &(i, at) in &unit.tensors {
                let t = &rrq.tensors[i];
                let span = Span { file_offset: t.source.offset, len: t.source.length, dst: buf.at(at) };
                files.entry(t.source.file).or_default().push(span);
            }
            bufs.push(buf);
        }
        for (file, mut spans) in files {
            spans.sort_by_key(|s| s.file_offset);
            self.run(&sources.paths[file], &spans)?;
        }
        Ok(bufs)
    }

    /// `spans` must be in file order. Returns once the bytes are on the device.
    fn run(&mut self, path: &Path, spans: &[Span]) -> Result<()> {
        let (Some(first), Some(last)) = (spans.first(), spans.last()) else { return Ok(()) };
        let (start, end) = (first.file_offset, last.file_offset + last.len);
        let options = ReadOptions {
            mode: self.io.mode,
            chunk_size: CHUNK,
            queue_depth: QUEUE,
            throttle: self.io.throttle.clone(),
        };
        let mut reader: Reader<HostChunk> = Reader::open(path, start, end - start, &options)?;
        let mut lent: VecDeque<Event> = VecDeque::new();    // events of the buffers the reader holds
        let mut copying: VecDeque<(HostChunk, Event)> = VecDeque::new();
        let mut next_span = 0;
        loop {
            ensure!(!self.io.cancel.load(Ordering::Relaxed), "loading was cancelled");
            while reader.wants_buffer() {
                let (buf, event) = match self.free.pop() {
                    Some(b) => b,
                    None => {
                        let b = copying.pop_front().context("no buffer left to read into")?;
                        b.1.wait()?;
                        b
                    }
                };
                ensure!(reader.submit(buf)?.is_none(), "the reader refused a buffer");
                lent.push_back(event);
            }
            let Some(chunk) = reader.next_chunk()? else { break };
            let data = chunk.data();
            while next_span < spans.len() {
                let s = &spans[next_span];
                let from = s.file_offset.max(chunk.range.start);
                let to = (s.file_offset + s.len).min(chunk.range.end);
                if from < to {
                    let part = &data[(from - chunk.range.start) as usize..(to - chunk.range.start) as usize];
                    self.stream.upload(s.dst + (from - s.file_offset), part)?;
                }
                if s.file_offset + s.len > chunk.range.end {
                    break;
                }
                next_span += 1;
            }
            let event = lent.pop_front().context("chunk without a buffer")?;
            event.record(&self.stream)?;
            self.stream.flush();
            copying.push_back((chunk.buf, event));
        }
        self.stream.sync()?;
        self.free.extend(copying);
        let stats = reader.stats();
        self.file_bytes += stats.disk_bytes;
        self.read_time += stats.elapsed;
        Ok(())
    }
}

/// After a failed or cancelled read, copies may still be running from the pinned buffers.
impl Drop for Loader {
    fn drop(&mut self) {
        let _ = self.stream.sync();
    }
}

#[derive(Clone, Copy, Default)]
pub struct Layer {
    pub input_norm: u64,
    pub q: Weight,
    pub k: Weight,
    pub v: Weight,
    pub o: Weight,
    pub post_norm: u64,
    pub gate: Weight,
    pub up: Weight,
    pub down: Weight,
}

/// Which slot of the model a tensor fills.
#[derive(Clone, Copy)]
enum Slot {
    Embed,
    Head,
    Norm,
    Layer(usize, Part),
}

#[derive(Clone, Copy)]
enum Part {
    InputNorm,
    Q,
    K,
    V,
    O,
    PostNorm,
    Gate,
    Up,
    Down,
}

fn slot_of(name: &str) -> Result<(Slot, bool)> {
    let bias = name.ends_with(".bias");
    let slot = match name {
        "model.embed_tokens.weight" => Slot::Embed,
        "lm_head.weight" => Slot::Head,
        "model.norm.weight" => Slot::Norm,
        _ => {
            let rest = name.strip_prefix("model.layers.").with_context(|| format!("unknown tensor {name}"))?;
            let (i, what) = rest.split_once('.').with_context(|| format!("unknown tensor {name}"))?;
            let part = match what.trim_end_matches(".weight").trim_end_matches(".bias") {
                "input_layernorm" => Part::InputNorm,
                "self_attn.q_proj" => Part::Q,
                "self_attn.k_proj" => Part::K,
                "self_attn.v_proj" => Part::V,
                "self_attn.o_proj" => Part::O,
                "post_attention_layernorm" => Part::PostNorm,
                "mlp.gate_proj" => Part::Gate,
                "mlp.up_proj" => Part::Up,
                "mlp.down_proj" => Part::Down,
                _ => bail!("unknown tensor {name}"),
            };
            Slot::Layer(i.parse()?, part)
        }
    };
    Ok((slot, bias))
}

/// Which of the file stages an operating point needs: linear tensors use them all in order,
/// the embedding has nothing in stage 1 and no 2-bit version.
pub fn stages_for(bits: u32) -> Result<&'static [usize]> {
    Ok(match bits {
        2 => &[0],
        4 => &[0, 1],
        8 => &[0, 1, 2],
        16 => &[],
        _ => bail!("precision must be 2, 4, 8 or 16 bits"),
    })
}

pub struct Weights {
    pub config: Config,
    pub embed: Weight,
    head: Option<Weight>,
    pub layers: Vec<Layer>,
    pub norm: u64,
    stages: [Option<StageBuf>; STAGES],
    /// The 16-bit buffer of each unit that has one.
    full: Vec<Option<DevBuf>>,
}

impl Weights {
    /// No buffers yet: every address is null.
    pub fn empty(rrq: &Rrq) -> Result<Self> {
        let config = rrq.config.clone();
        ensure!(config.hidden_act == "silu", "only SiLU is supported, not {}", config.hidden_act);
        ensure!(rrq.group_size % 32 == 0, "the kernels need a group size that is a multiple of 32");
        ensure!(config.hidden_size % 64 == 0, "hidden_size must be a multiple of 64");
        let mut w = Self {
            embed: Weight::default(),
            head: (!config.tie_word_embeddings).then(Weight::default),
            layers: vec![Layer::default(); config.num_hidden_layers],
            norm: 0,
            stages: Default::default(),
            full: (0..unit_count(&config)).map(|_| None).collect(),
            config,
        };
        for t in rrq.tensors.iter().filter(|t| t.kind != Kind::Plain) {
            let m = w.matrix(slot_of(&t.name)?.0)?;
            m.rows = t.shape[0] as i32;
            m.cols = t.shape[1] as i32;
            m.group = rrq.group_size as i32;
            m.embed = (t.kind == Kind::Embed) as i32;
        }
        Ok(w)
    }

    /// The head: its own matrix, or the embedding at whatever precision that now has.
    pub fn head(&self) -> Weight {
        self.head.unwrap_or(self.embed)
    }

    /// How many units are at 16-bit.
    pub fn full_units(&self) -> usize {
        self.full.iter().flatten().count()
    }

    /// The precision of the units that are not at 16-bit: 2, 4 or 8. It is 16 once there is no such
    /// unit, and 0 while nothing is attached.
    pub fn bits(&self) -> u32 {
        if self.full_units() == self.full.len() {
            return 16;
        }
        [0, 2, 4, 8][self.stages.iter().flatten().count()]
    }

    fn matrix(&mut self, slot: Slot) -> Result<&mut Weight> {
        Ok(match slot {
            Slot::Embed => &mut self.embed,
            Slot::Head => self.head.as_mut().context("a tied model has no head tensor")?,
            Slot::Norm => bail!("a norm is not a matrix"),
            Slot::Layer(i, p) => {
                let l = self.layers.get_mut(i).context("layer out of range")?;
                match p {
                    Part::Q => &mut l.q,
                    Part::K => &mut l.k,
                    Part::V => &mut l.v,
                    Part::O => &mut l.o,
                    Part::Gate => &mut l.gate,
                    Part::Up => &mut l.up,
                    Part::Down => &mut l.down,
                    Part::InputNorm | Part::PostNorm => bail!("a norm is not a matrix"),
                }
            }
        })
    }

    /// The matrices of one unit.
    fn unit_matrices(&mut self, u: usize) -> Vec<&mut Weight> {
        if u == 0 {
            vec![&mut self.embed]
        } else if let Some(l) = self.layers.get_mut(u - 1) {
            vec![&mut l.q, &mut l.k, &mut l.v, &mut l.o, &mut l.gate, &mut l.up, &mut l.down]
        } else {
            self.head.as_mut().into_iter().collect()
        }
    }

    /// Points a norm or bias at its bf16 data.
    fn set_plain(&mut self, t: &Tensor, at: u64) -> Result<()> {
        let (slot, bias) = slot_of(&t.name)?;
        match slot {
            Slot::Norm => self.norm = at,
            Slot::Layer(i, Part::InputNorm) => self.layers[i].input_norm = at,
            Slot::Layer(i, Part::PostNorm) => self.layers[i].post_norm = at,
            _ if bias => self.matrix(slot)?.bias = at,
            _ => bail!("{} is not a plain tensor", t.name),
        }
        Ok(())
    }

    /// Reads file stage `s` and attaches it. Stages must be attached in ascending order; the next
    /// forward pass uses the new precision.
    pub fn load_stage(&mut self, rrq: &Rrq, s: usize, loader: &mut Loader) -> Result<()> {
        let buf = loader.read_stage(rrq, s)?;
        self.attach(rrq, s, buf)
    }

    /// Attaches buffers that already hold the bytes of file stage `s`.
    pub fn attach(&mut self, rrq: &Rrq, s: usize, buf: StageBuf) -> Result<()> {
        ensure!(s < STAGES && self.stages[s].is_none(), "stage {s} is already attached or does not exist");
        ensure!(s == 0 || self.stages[s - 1].is_some(), "stage {s} needs the stage before it");
        ensure!(self.full_units() == 0, "stages go below the 16-bit weights: attach them first");
        let units = stage_units(rrq, s)?;
        ensure!(buf.0.len() == units.len(), "the buffers are not those of this model");
        for t in &rrq.tensors {
            let Some(blobs) = &t.stages[s] else { continue };
            let slot = slot_of(&t.name)?.0;
            let u = unit_of(slot, &rrq.config);
            let (start, b) = (units[u].start, buf.0[u].as_ref().context("a unit has no buffer")?);
            ensure!(b.len() as u64 == units[u].end - start, "a buffer is not the size of its part of stage {s}");
            let at = |offset: u64| b.at((offset - start) as usize);
            match blobs {
                Blobs::Quant { codes, scales } => {
                    // The embedding has no 2-bit residual: its file stage 2 is its second stage.
                    let k = if t.kind == Kind::Embed && s == 2 { 1 } else { s };
                    let m = self.matrix(slot)?;
                    m.codes[k] = at(codes.offset);
                    m.scales[k] = at(scales.offset);
                }
                Blobs::Plain { data } => self.set_plain(t, at(data.offset))?,
            }
        }
        self.stages[s] = Some(buf);
        Ok(())
    }

    /// Frees stage `s`, the highest one attached. Stage 0 holds the norms and biases, so it can only
    /// go once the 16-bit weights are attached.
    pub fn drop_stage(&mut self, s: usize) -> Result<()> {
        ensure!(s < STAGES && self.stages[s].is_some(), "there is no stage {s} to drop");
        ensure!(s + 1 == STAGES || self.stages[s + 1].is_none(), "drop the higher stages first");
        ensure!(s > 0 || self.full_units() == self.full.len(), "without stage 0 there is nothing to run");
        // Kernels already queued may still read the buffers.
        crate::cuda::synchronize_device()?;
        for u in 0..self.full.len() {
            for m in self.unit_matrices(u) {
                // The embedding's second stage is file stage 2; it has nothing in file stage 1.
                let k = match (m.embed != 0, s) {
                    (false, _) => s,
                    (true, 1) => continue,
                    (true, _) => s / 2,
                };
                (m.codes[k], m.scales[k]) = (0, 0);
            }
        }
        self.stages[s] = None;
        Ok(())
    }

    /// Moves unit `u` to 16-bit: attaches a buffer made by `Loader::read_unit`, which overrides any
    /// stage that is attached. The next forward pass uses it.
    pub fn attach_unit(&mut self, rrq: &Rrq, u: usize, buf: DevBuf) -> Result<()> {
        ensure!(u < self.full.len() && self.full[u].is_none(), "unit {u} is already at 16-bit or does not exist");
        let layout = full_units(rrq)?;
        ensure!(buf.len() == layout[u].bytes, "the buffer is not the size of unit {u}");
        for &(i, at) in &layout[u].tensors {
            let t = &rrq.tensors[i];
            match t.kind {
                Kind::Plain => self.set_plain(t, buf.at(at))?,
                _ => self.matrix(slot_of(&t.name)?.0)?.full = buf.at(at),
            }
        }
        self.full[u] = Some(buf);
        Ok(())
    }

    /// Detaches the staged buffers of a unit that is at 16-bit and hands them over; dropping them
    /// frees the memory. No queued kernel may still be reading them.
    pub fn take_unit_stages(&mut self, u: usize) -> Result<Vec<DevBuf>> {
        ensure!(u < self.full.len() && self.full[u].is_some(), "unit {u} is not at 16-bit");
        for m in self.unit_matrices(u) {
            (m.codes, m.scales) = ([0; 3], [0; 3]);
        }
        Ok(self.stages.iter_mut().flatten().filter_map(|s| s.0[u].take()).collect())
    }

    /// Reads the 16-bit weights and attaches them. They override any stage that is attached.
    pub fn load_full(&mut self, rrq: &Rrq, model_dir: &Path, loader: &mut Loader) -> Result<()> {
        let buf = loader.read_full(rrq, model_dir)?;
        self.attach_full(rrq, buf)
    }

    /// Attaches the buffers made by `Loader::read_full`.
    pub fn attach_full(&mut self, rrq: &Rrq, bufs: Vec<DevBuf>) -> Result<()> {
        ensure!(self.full_units() == 0, "the 16-bit weights are already attached");
        ensure!(bufs.len() == self.full.len(), "the buffers are not those of this model");
        for (u, buf) in bufs.into_iter().enumerate() {
            self.attach_unit(rrq, u, buf)?;
        }
        Ok(())
    }

    /// Everything an operating point needs, from the files.
    pub fn load(rrq: &Rrq, model_dir: &Path, bits: u32) -> Result<Self> {
        let mut w = Self::empty(rrq)?;
        let mut loader = Loader::new()?;
        if bits == 16 {
            w.load_full(rrq, model_dir, &mut loader)?;
        } else {
            for &s in stages_for(bits)? {
                w.load_stage(rrq, s, &mut loader)?;
            }
        }
        Ok(w)
    }
}
