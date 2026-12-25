//! Choosing tokens and the generation loop.
use crate::Engine;
use anyhow::Result;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub enum Sampling {
    Greedy,
    Temperature { t: f32, seed: u64 },
}

pub struct Sampler {
    kind: Sampling,
    random: u64,
}

impl Sampler {
    pub fn new(kind: Sampling) -> Self {
        let seed = match kind {
            Sampling::Temperature { seed, .. } => seed,
            Sampling::Greedy => 0,
        };
        Self { kind, random: seed }
    }

    /// The next token from logit row `row`. Synchronises with the GPU once.
    pub fn pick(&mut self, e: &mut Engine, row: usize) -> Result<u32> {
        match self.kind {
            Sampling::Greedy => e.state.argmax(&e.weights, row),
            Sampling::Temperature { t, .. } => {
                let u = self.uniform();
                Ok(draw(e.state.logits(&e.weights, row)?, t, u))
            }
        }
    }

    /// splitmix64, as a number in [0, 1).
    fn uniform(&mut self) -> f64 {
        self.random = self.random.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.random;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Draws from softmax(logits / t) with `u` uniform in [0, 1).
fn draw(logits: &[f32], t: f32, u: f64) -> u32 {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let p: Vec<f64> = logits.iter().map(|&l| (((l - top) / t) as f64).exp()).collect();
    let mut left = u * p.iter().sum::<f64>();
    for (i, &v) in p.iter().enumerate() {
        left -= v;
        if left < 0.0 {
            return i as u32;
        }
    }
    (p.len() - 1) as u32
}

#[derive(Default)]
pub struct Generated {
    pub tokens: Vec<u32>,
    /// Prompt in to first token out, weights already loaded.
    pub first_token: Duration,
    /// The rest of the tokens.
    pub rest: Duration,
    pub stopped: bool,
}

impl Generated {
    pub fn tokens_per_second(&self) -> Option<f64> {
        (self.tokens.len() > 1).then(|| (self.tokens.len() - 1) as f64 / self.rest.as_secs_f64())
    }
}

/// Continues `prompt` until an end-of-sequence token, `max_new` tokens or a full context.
/// `on_token` sees every token, the end-of-sequence token included.
pub fn generate(
    e: &mut Engine,
    prompt: &[u32],
    max_new: usize,
    sampling: Sampling,
    mut on_token: impl FnMut(u32) -> Result<()>,
) -> Result<Generated> {
    let mut sampler = Sampler::new(sampling);
    let mut out = Generated::default();
    let start = Instant::now();
    e.state.reset();
    if max_new == 0 {
        return Ok(out);
    }
    let mut rows = e.state.forward(&e.weights, prompt)?;
    let mut first = start;
    loop {
        e.state.queue_logits(&e.weights, rows - 1, 1)?;
        let token = sampler.pick(e, 0)?;
        if out.tokens.is_empty() {
            out.first_token = start.elapsed();
            first = Instant::now();
        }
        out.tokens.push(token);
        out.stopped = e.rrq.config.eos_token_ids.contains(&token);
        on_token(token)?;
        if out.tokens.len() % 32 == 0 {
            e.mem.sample()?;
        }
        if out.stopped || out.tokens.len() == max_new || e.state.len == e.state.sizes.ctx {
            break;
        }
        rows = e.state.forward(&e.weights, &[token])?;
    }
    out.rest = first.elapsed();
    e.mem.sample()?;
    Ok(out)
}
