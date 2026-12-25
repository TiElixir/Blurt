//! Choosing tokens. The generation loop is in `progressive`.
use crate::Engine;
use anyhow::Result;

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
