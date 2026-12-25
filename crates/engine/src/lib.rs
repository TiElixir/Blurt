//! A Qwen2 engine for one NVIDIA GPU with weights from a .rrq file, batch size 1: at one precision, or
//! loading progressively while it generates.
pub mod cuda;
pub mod log;
pub mod mem;
pub mod model;
pub mod progressive;
pub mod sample;
pub mod synth;
pub mod text;
pub mod weights;

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub struct Engine {
    pub rrq: rrq::Rrq,
    pub weights: weights::Weights,
    pub state: model::State,
    pub mem: mem::Memory,
    pub load_time: Duration,
}

impl Engine {
    /// Checks that everything fits in free VRAM, then allocates and loads.
    pub fn load(rrq_path: &Path, model_dir: &Path, bits: u32, sizes: model::Sizes) -> Result<Self> {
        let start = Instant::now();
        let mut mem = mem::Memory::new()?;
        let rrq = rrq::Rrq::open(rrq_path)?;
        let need = weights::weight_bytes(&rrq, bits)? + model::State::bytes(&rrq.config, sizes);
        mem.require(need, &format!("{} at {bits}-bit with a context of {}", rrq.model, sizes.ctx))?;
        let state = model::State::new(&rrq.config, sizes)?;
        let weights = weights::Weights::load(&rrq, model_dir, bits)?;
        cuda::synchronize_device()?;
        mem.sample()?;
        Ok(Self { rrq, weights, state, mem, load_time: start.elapsed() })
    }
}

/// Where a model's files are: `--rrq` or data/rrq/<model>.rrq, and the folder of the originals.
pub fn paths(model: &str, rrq: Option<&str>, models_path: &str) -> Result<(PathBuf, PathBuf)> {
    let rrq = match rrq {
        Some(p) => PathBuf::from(p),
        None => {
            let name = format!("data/rrq/{model}.rrq");
            let here = PathBuf::from(&name);
            let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(&name);
            [here, repo].into_iter().find(|p| p.exists()).with_context(|| format!("{name} not found; use --rrq"))?
        }
    };
    Ok((rrq, Path::new(models_path).join(model)))
}
