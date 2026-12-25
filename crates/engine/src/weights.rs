//! Weights on the GPU and how they get there.
//!
//! Each matrix is a [`Weight`]: a set of optional device addresses. A stage is one device buffer
//! holding the stage region of the file unchanged, so attaching it fills in addresses and dropping
//! it clears them. Nothing is ever rewritten.
use crate::cuda::{DevBuf, Event, Pinned, Stream, Weight};
use anyhow::{bail, ensure, Context, Result};
use rrq::{Blobs, ChunkBuf, Config, Kind, ReadOptions, Reader, Rrq, Sources, Tensor, STAGES};
use std::collections::{HashMap, VecDeque};
use std::path::Path;

const CHUNK: usize = 8 << 20;
const QUEUE: usize = 4;
/// Buffers beyond the read queue, so the disk stays busy while the GPU copies.
const SPARE: usize = 3;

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

/// Disk to pinned buffers to GPU in one sequential pass, reads and copies overlapped.
pub struct Loader {
    stream: Stream,
    free: Vec<(HostChunk, Event)>,
}

impl Loader {
    pub const PINNED_BYTES: usize = CHUNK * (QUEUE + SPARE);

    pub fn new() -> Result<Self> {
        let free = (0..QUEUE + SPARE)
            .map(|_| Ok((HostChunk(Pinned::new(CHUNK)?), Event::new()?)))
            .collect::<Result<_>>()?;
        Ok(Self { stream: Stream::new()?, free })
    }

    /// File stage `s` in a new device buffer, for `Weights::attach`. A loader on its own thread can do
    /// this while another thread generates.
    pub fn read_stage(&mut self, rrq: &Rrq, s: usize) -> Result<DevBuf> {
        let stage = rrq.stages.get(s).context("there is no such stage")?;
        let buf = DevBuf::new(stage.length as usize)?;
        self.run(&rrq.path, &[Span { file_offset: stage.offset, len: stage.length, dst: buf.ptr() }])?;
        Ok(buf)
    }

    /// The 16-bit weights from the original files in a new device buffer, for `Weights::attach_full`.
    pub fn read_full(&mut self, rrq: &Rrq, model_dir: &Path) -> Result<DevBuf> {
        let sources = Sources::open(rrq, model_dir)?;
        let buf = DevBuf::new(weight_bytes(rrq, 16)?)?;
        let mut files: HashMap<usize, Vec<Span>> = HashMap::new();
        for (t, at) in rrq.tensors.iter().zip(full_offsets(rrq)) {
            let span = Span { file_offset: t.source.offset, len: t.source.length, dst: buf.at(at) };
            files.entry(t.source.file).or_default().push(span);
        }
        for (file, mut spans) in files {
            spans.sort_by_key(|s| s.file_offset);
            self.run(&sources.paths[file], &spans)?;
        }
        Ok(buf)
    }

    /// `spans` must be in file order.
    fn run(&mut self, path: &Path, spans: &[Span]) -> Result<()> {
        let (Some(first), Some(last)) = (spans.first(), spans.last()) else { return Ok(()) };
        let (start, end) = (first.file_offset, last.file_offset + last.len);
        let options = ReadOptions { chunk_size: CHUNK, queue_depth: QUEUE, ..ReadOptions::default() };
        let mut reader: Reader<HostChunk> = Reader::open(path, start, end - start, &options)?;
        let mut lent: VecDeque<Event> = VecDeque::new();    // events of the buffers the reader holds
        let mut copying: VecDeque<(HostChunk, Event)> = VecDeque::new();
        let mut next_span = 0;
        loop {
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
        Ok(())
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

/// Where each tensor goes in the 16-bit buffer: in header order, each on a multiple of 256.
fn full_offsets(rrq: &Rrq) -> impl Iterator<Item = usize> + '_ {
    rrq.tensors.iter().scan(0, |end, t| {
        let at = *end;
        *end += (t.source.length as usize).next_multiple_of(256);
        Some(at)
    })
}

/// Bytes of device memory the weights of an operating point take.
pub fn weight_bytes(rrq: &Rrq, bits: u32) -> Result<usize> {
    Ok(if bits == 16 {
        rrq.tensors.iter().map(|t| (t.source.length as usize).next_multiple_of(256)).sum()
    } else {
        stages_for(bits)?.iter().map(|&s| rrq.stages[s].length as usize).sum()
    })
}

pub struct Weights {
    pub config: Config,
    pub embed: Weight,
    head: Option<Weight>,
    pub layers: Vec<Layer>,
    pub norm: u64,
    stages: [Option<DevBuf>; STAGES],
    full: Option<DevBuf>,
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
            full: None,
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

    /// Attaches a buffer that already holds the bytes of file stage `s`.
    pub fn attach(&mut self, rrq: &Rrq, s: usize, buf: DevBuf) -> Result<()> {
        ensure!(s < STAGES && self.stages[s].is_none(), "stage {s} is already attached or does not exist");
        ensure!(s == 0 || self.stages[s - 1].is_some(), "stage {s} needs the stage before it");
        ensure!(buf.len() == rrq.stages[s].length as usize, "the buffer is not the size of stage {s}");
        for t in &rrq.tensors {
            let Some(blobs) = &t.stages[s] else { continue };
            match blobs {
                Blobs::Quant { codes, scales } => {
                    // The embedding has no 2-bit residual: its file stage 2 is its second stage.
                    let k = if t.kind == Kind::Embed && s == 2 { 1 } else { s };
                    let m = self.matrix(slot_of(&t.name)?.0)?;
                    m.codes[k] = buf.at(codes.offset as usize);
                    m.scales[k] = buf.at(scales.offset as usize);
                }
                Blobs::Plain { data } => self.set_plain(t, buf.at(data.offset as usize))?,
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
        ensure!(s > 0 || self.full.is_some(), "without stage 0 there is nothing to run");
        // Kernels already queued may still read the buffer.
        crate::cuda::synchronize_device()?;
        for l in &mut self.layers {
            for m in [&mut l.q, &mut l.k, &mut l.v, &mut l.o, &mut l.gate, &mut l.up, &mut l.down] {
                (m.codes[s], m.scales[s]) = (0, 0);
            }
        }
        if s != 1 {
            let k = s / 2;          // the embedding's second stage is file stage 2
            for m in [Some(&mut self.embed), self.head.as_mut()].into_iter().flatten() {
                (m.codes[k], m.scales[k]) = (0, 0);
            }
        }
        self.stages[s] = None;
        Ok(())
    }

    /// Reads the 16-bit weights and attaches them. They override any stage that is attached.
    pub fn load_full(&mut self, rrq: &Rrq, model_dir: &Path, loader: &mut Loader) -> Result<()> {
        let buf = loader.read_full(rrq, model_dir)?;
        self.attach_full(rrq, buf)
    }

    /// Attaches a buffer made by `Loader::read_full`.
    pub fn attach_full(&mut self, rrq: &Rrq, buf: DevBuf) -> Result<()> {
        ensure!(self.full.is_none(), "the 16-bit weights are already attached");
        ensure!(buf.len() == weight_bytes(rrq, 16)?, "the buffer is not the size of the 16-bit weights");
        for (t, at) in rrq.tensors.iter().zip(full_offsets(rrq)) {
            match t.kind {
                Kind::Plain => self.set_plain(t, buf.at(at))?,
                _ => self.matrix(slot_of(&t.name)?.0)?.full = buf.at(at),
            }
        }
        self.full = Some(buf);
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
