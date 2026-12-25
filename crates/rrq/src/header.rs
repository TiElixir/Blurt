use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::reader::{AlignedBuf, ReadOptions, Reader};

pub const VERSION: u32 = 1;
/// Header length, stage offsets and stage lengths.
pub const ALIGN: u64 = 4096;
/// Every codes, scales or data blob, from its stage start.
pub const BLOB_ALIGN: u64 = 256;
pub const STAGES: usize = 3;
const MAGIC: &[u8; 8] = b"RRQFILE\0";
const PREAMBLE: u64 = 24;
const MAX_HEADER: u64 = 1 << 28;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: usize,
    pub hidden_act: String,
    pub eos_token_ids: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Linear,
    Embed,
    Plain,
}

/// A blob: `[offset, length]` in bytes, the offset relative to the start of its stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(from = "(u64, u64)")]
pub struct Span {
    pub offset: u64,
    pub len: u64,
}

impl From<(u64, u64)> for Span {
    fn from((offset, len): (u64, u64)) -> Self {
        Span { offset, len }
    }
}

/// What one stage holds for one tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Blobs {
    Quant { codes: Span, scales: Span },
    Plain { data: Span },
}

/// The 16-bit weight: `offset` is from the start of source file number `file`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct SourceRange {
    pub file: usize,
    pub offset: u64,
    pub length: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tensor {
    pub name: String,
    pub kind: Kind,
    pub shape: Vec<usize>,
    pub source: SourceRange,
    /// Indexed by file stage; `None` where the stage holds nothing for this tensor.
    pub stages: [Option<Blobs>; STAGES],
}

#[derive(Debug, Clone, Deserialize)]
pub struct Stage {
    /// From the start of the file.
    pub offset: u64,
    pub length: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SourceFile {
    pub name: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Deserialize)]
struct Json {
    model: String,
    quantiser: String,
    group_size: usize,
    alignment: u64,
    blob_alignment: u64,
    levels: serde_json::Value,
    config: Config,
    stages: [Stage; STAGES],
    sources: Vec<SourceFile>,
    tensors: Vec<Tensor>,
}

/// A validated .rrq header.
#[derive(Debug, Clone)]
pub struct Rrq {
    pub path: PathBuf,
    pub model: String,
    pub quantiser: String,
    pub group_size: usize,
    pub header_len: u64,
    pub config: Config,
    pub stages: [Stage; STAGES],
    pub sources: Vec<SourceFile>,
    /// In execution order.
    pub tensors: Vec<Tensor>,
}

impl Rrq {
    /// Reads only the header and checks everything that docs/FORMAT.md fixes, except the checksums.
    pub fn open(path: impl AsRef<Path>) -> Result<Rrq> {
        let path = path.as_ref();
        Self::parse(path).with_context(|| format!("{}", path.display()))
    }

    fn parse(path: &Path) -> Result<Rrq> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        ensure!(size >= PREAMBLE, "not an rrq file: {size} bytes");
        let mut preamble = [0u8; PREAMBLE as usize];
        file.read_exact(&mut preamble)?;
        ensure!(&preamble[..8] == MAGIC, "not an rrq file: wrong magic");
        let version = u32::from_le_bytes(preamble[8..12].try_into()?);
        ensure!(
            version == VERSION,
            "format version {version}, this reader has {VERSION}"
        );
        let json_len = u32::from_le_bytes(preamble[12..16].try_into()?) as u64;
        let header_len = u64::from_le_bytes(preamble[16..24].try_into()?);
        ensure!(
            header_len.is_multiple_of(ALIGN),
            "header length {header_len} is not aligned"
        );
        ensure!(
            header_len <= size && header_len <= MAX_HEADER,
            "header length {header_len} is out of range"
        );
        ensure!(
            PREAMBLE + json_len <= header_len,
            "JSON length {json_len} does not fit in the header"
        );
        let mut rest = vec![0u8; (header_len - PREAMBLE) as usize];
        file.read_exact(&mut rest)?;
        let (text, padding) = rest.split_at(json_len as usize);
        ensure!(padding.iter().all(|&b| b == 0), "header padding is not zero");
        let json: Json = serde_json::from_slice(text).context("bad JSON header")?;
        validate(&json, header_len, size)?;
        Ok(Rrq {
            path: path.to_owned(),
            model: json.model,
            quantiser: json.quantiser,
            group_size: json.group_size,
            header_len,
            config: json.config,
            stages: json.stages,
            sources: json.sources,
            tensors: json.tensors,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Reads stage `s` once more from disk and compares its SHA-256 with the header.
    pub fn verify_stage(&self, s: usize) -> Result<()> {
        let stage = self.stages.get(s).context("there is no such stage")?;
        let options = ReadOptions::default();
        let mut reader: Reader<AlignedBuf> = Reader::open(&self.path, stage.offset, stage.length, &options)?;
        let mut hash = Sha256::new();
        reader.read_all(options.buffers()?, |_, data| {
            hash.update(data);
            Ok(())
        })?;
        let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if hex != stage.sha256 {
            bail!("{}: stage {s} is corrupted (checksum mismatch)", self.path.display());
        }
        Ok(())
    }
}

/// The original safetensors files of a model, checked by size only.
#[derive(Debug, Clone)]
pub struct Sources {
    /// In the order of `Rrq::sources`.
    pub paths: Vec<PathBuf>,
}

impl Sources {
    pub fn open(rrq: &Rrq, model_dir: impl AsRef<Path>) -> Result<Sources> {
        let mut paths = Vec::with_capacity(rrq.sources.len());
        for source in &rrq.sources {
            let path = model_dir.as_ref().join(&source.name);
            let size = File::open(&path)
                .and_then(|f| f.metadata())
                .with_context(|| format!("{}", path.display()))?
                .len();
            ensure!(
                size == source.size,
                "{} is not the file this .rrq was made from: {size} bytes, expected {}",
                path.display(),
                source.size
            );
            paths.push(path);
        }
        Ok(Sources { paths })
    }

    /// Where the 16-bit weight of a tensor is: file, offset, length.
    pub fn range(&self, tensor: &Tensor) -> (&Path, u64, u64) {
        (
            &self.paths[tensor.source.file],
            tensor.source.offset,
            tensor.source.length,
        )
    }
}

/// Names, kinds and shapes of the tensors, in execution order.
fn layout(c: &Config) -> Vec<(String, Kind, Vec<usize>)> {
    let (h, inter, vocab) = (c.hidden_size, c.intermediate_size, c.vocab_size);
    let kv = c.num_key_value_heads * (h / c.num_attention_heads);
    let mut out = vec![("model.embed_tokens.weight".to_owned(), Kind::Embed, vec![vocab, h])];
    for i in 0..c.num_hidden_layers {
        let mut add = |name: &str, kind, shape| out.push((format!("model.layers.{i}.{name}"), kind, shape));
        add("input_layernorm.weight", Kind::Plain, vec![h]);
        for (p, n) in [("q", h), ("k", kv), ("v", kv)] {
            add(&format!("self_attn.{p}_proj.weight"), Kind::Linear, vec![n, h]);
            add(&format!("self_attn.{p}_proj.bias"), Kind::Plain, vec![n]);
        }
        add("self_attn.o_proj.weight", Kind::Linear, vec![h, h]);
        add("post_attention_layernorm.weight", Kind::Plain, vec![h]);
        add("mlp.gate_proj.weight", Kind::Linear, vec![inter, h]);
        add("mlp.up_proj.weight", Kind::Linear, vec![inter, h]);
        add("mlp.down_proj.weight", Kind::Linear, vec![h, inter]);
    }
    out.push(("model.norm.weight".to_owned(), Kind::Plain, vec![h]));
    if !c.tie_word_embeddings {
        out.push(("lm_head.weight".to_owned(), Kind::Embed, vec![vocab, h]));
    }
    out
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn validate(json: &Json, header_len: u64, file_size: u64) -> Result<()> {
    ensure!(json.alignment == ALIGN, "alignment {}", json.alignment);
    ensure!(
        json.blob_alignment == BLOB_ALIGN,
        "blob alignment {}",
        json.blob_alignment
    );
    let levels = serde_json::json!({"linear": [4, 4, 16], "embed": [16, null, 16]});
    ensure!(json.levels == levels, "unknown quantisation levels {}", json.levels);

    let c = &json.config;
    for n in [
        c.hidden_size,
        c.num_hidden_layers,
        c.num_attention_heads,
        c.num_key_value_heads,
        c.intermediate_size,
        c.vocab_size,
    ] {
        ensure!(n > 0 && n <= 1 << 24, "a model dimension is out of range: {n}");
    }
    ensure!(c.num_hidden_layers <= 4096, "too many layers");
    ensure!(
        c.hidden_size.is_multiple_of(c.num_attention_heads),
        "hidden_size is not a multiple of the head count"
    );
    ensure!(
        c.num_attention_heads.is_multiple_of(c.num_key_value_heads),
        "heads are not a multiple of the key/value heads"
    );
    ensure!(!c.eos_token_ids.is_empty(), "no end-of-sequence token");
    let group = json.group_size;
    ensure!(
        group > 0 && group.is_multiple_of(4),
        "group size {group} does not give whole bytes per group"
    );

    let mut at = header_len;
    for (s, stage) in json.stages.iter().enumerate() {
        ensure!(
            stage.offset == at,
            "stage {s} starts at {}, expected {at}",
            stage.offset
        );
        ensure!(stage.length.is_multiple_of(ALIGN), "stage {s} length is not aligned");
        ensure!(is_sha256(&stage.sha256), "stage {s} has a bad checksum string");
        at = at.checked_add(stage.length).context("stage lengths overflow")?;
    }
    ensure!(
        at == file_size,
        "the file has {file_size} bytes, the header describes {at}"
    );

    ensure!(!json.sources.is_empty(), "no source files");
    for f in &json.sources {
        let bare = !f.name.is_empty() && f.name != "." && f.name != ".." && !f.name.contains(['/', '\\', ':']);
        ensure!(bare, "source name {:?} is not a bare file name", f.name);
        ensure!(is_sha256(&f.sha256), "{} has a bad checksum string", f.name);
    }

    let expected = layout(c);
    ensure!(
        json.tensors.len() == expected.len(),
        "{} tensors, expected {}",
        json.tensors.len(),
        expected.len()
    );
    let mut ends = [0u64; STAGES];
    for (t, (name, kind, shape)) in json.tensors.iter().zip(&expected) {
        let what = &t.name;
        ensure!(&t.name == name, "tensor {what} where {name} was expected");
        ensure!(t.kind == *kind, "{what}: wrong kind");
        ensure!(&t.shape == shape, "{what}: shape {:?}, expected {shape:?}", t.shape);
        let count = shape
            .iter()
            .try_fold(1u64, |a, &n| a.checked_mul(n as u64))
            .filter(|&n| n <= 1 << 40)
            .with_context(|| format!("{what}: too large"))?;

        let source = json
            .sources
            .get(t.source.file)
            .with_context(|| format!("{what}: no such source file"))?;
        ensure!(
            t.source.length == 2 * count,
            "{what}: source length {}",
            t.source.length
        );
        let inside = t
            .source
            .offset
            .checked_add(t.source.length)
            .is_some_and(|end| end <= source.size);
        ensure!(inside, "{what}: source range is outside {}", source.name);

        for (s, entry) in t.stages.iter().enumerate() {
            let cols = shape.last().copied().unwrap_or(0) as u64;
            // The code width in bits of a quantised tensor in this stage.
            let bits = match (kind, s) {
                (Kind::Linear, 0 | 1) => Some(2),
                (Kind::Linear, _) | (Kind::Embed, 0 | 2) => Some(4),
                _ => None,
            };
            let blobs: Vec<(Span, u64)> = match (bits, entry) {
                (Some(bits), Some(Blobs::Quant { codes, scales })) => {
                    ensure!(
                        cols.is_multiple_of(group as u64),
                        "{what}: row length is not a multiple of the group size"
                    );
                    vec![(*codes, count * bits / 8), (*scales, count / group as u64 * 2)]
                }
                (None, Some(Blobs::Plain { data })) if *kind == Kind::Plain && s == 0 => vec![(*data, 2 * count)],
                (None, None) if !(*kind == Kind::Plain && s == 0) => vec![],
                _ => bail!("{what}: wrong contents in stage {s}"),
            };
            for (span, len) in blobs {
                let start = ends[s].next_multiple_of(BLOB_ALIGN);
                ensure!(
                    span.offset == start,
                    "{what}: blob at {} in stage {s}, expected {start}",
                    span.offset
                );
                ensure!(
                    span.len == len,
                    "{what}: blob of {} bytes in stage {s}, expected {len}",
                    span.len
                );
                ends[s] = start + len;
                ensure!(ends[s] <= json.stages[s].length, "{what}: blob ends outside stage {s}");
            }
        }
    }
    for (s, stage) in json.stages.iter().enumerate() {
        let length = ends[s].next_multiple_of(ALIGN);
        ensure!(
            stage.length == length,
            "stage {s} has {} bytes, its blobs need {length}",
            stage.length
        );
    }
    Ok(())
}
