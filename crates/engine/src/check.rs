//! `check`: compares the engine with the float32 reference logits of python/phase2/reference.py, for
//! prefill, chunked prefill and token-by-token decode.
use anyhow::{bail, ensure, Context, Result};
use engine::model::Sizes;
use engine::Engine;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

/// Reference logits per sequence.
const KEEP: usize = 32;
/// Tokens per `forward` in the chunked prefill.
const CHUNK: usize = 257;

/// Largest accepted differences. Both sides compute in float32 from bit-identical weights, so only the
/// order of additions and the rounding of exp, sin and sqrt differ. The reference moves by about 1.5e-4
/// in the logits when only its attention implementation changes, and the engine is within 4e-4 of it.
/// 1e-3 leaves room for that and is still tight enough to catch a prefill kernel that summed
/// 11,008 products in one accumulator (2e-3 on the 3B). A wrong weight, position or mask moves
/// logits by 0.1 or more.
///
/// The plain-quantised model at 2 bits is the exception: it writes junk and amplifies rounding (the
/// reference against itself: 2.3e-3 on the 0.5B; the engine: 5e-3), so it gets ten times the room.
#[derive(Clone, Copy)]
struct Tolerance {
    logit: f32,
    /// |difference| of a hidden state over the largest |reference value| of that vector.
    hidden: f32,
}

const TIGHT: Tolerance = Tolerance { logit: 1e-3, hidden: 5e-5 };
const CHAOTIC: Tolerance = Tolerance { logit: 1e-2, hidden: 1e-3 };

struct Reference {
    data: Vec<u8>,
    tensors: HashMap<String, (Vec<usize>, usize, usize)>,
}

impl Reference {
    fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("{}", path.display()))?;
        ensure!(data.len() >= 8, "not a safetensors file");
        let n = u64::from_le_bytes(data[..8].try_into()?) as usize;
        let head: serde_json::Map<String, Value> = serde_json::from_slice(data.get(8..8 + n).context("short file")?)?;
        let mut tensors = HashMap::new();
        for (name, t) in head.iter().filter(|(name, _)| *name != "__metadata__") {
            let list = |key: &str| -> Result<Vec<usize>> {
                Ok(serde_json::from_value(t.get(key).with_context(|| format!("{name} has no {key}"))?.clone())?)
            };
            let at = list("data_offsets")?;
            ensure!(at.len() == 2 && at[0] <= at[1] && 8 + n + at[1] <= data.len(), "{name}: bad offsets");
            tensors.insert(name.clone(), (list("shape")?, 8 + n + at[0], 8 + n + at[1]));
        }
        Ok(Self { data, tensors })
    }

    fn words(&self, name: &str) -> Result<(Vec<usize>, Vec<[u8; 4]>)> {
        let (shape, a, b) = self.tensors.get(name).with_context(|| format!("the reference has no {name}"))?;
        let words = self.data[*a..*b].as_chunks::<4>().0.to_vec();
        Ok((shape.clone(), words))
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.words(name)?.1.into_iter().map(f32::from_le_bytes).collect())
    }

    fn ints(&self, name: &str) -> Result<Vec<u32>> {
        Ok(self.words(name)?.1.into_iter().map(u32::from_le_bytes).collect())
    }
}

#[derive(Default)]
struct Tally {
    logit: f32,
    logit_top10: f32,
    hidden: f32,
    agree: usize,
    compared: usize,
    /// Disagreements where the reference's own top two were further apart than the tolerance allows.
    real: usize,
}

impl Tally {
    fn logits(&mut self, got: &[f32], want: &[f32]) {
        let mut top: Vec<(f32, usize)> = want.iter().copied().zip(0..).collect();
        top.select_nth_unstable_by(9, |a, b| b.0.total_cmp(&a.0));
        for (&g, &w) in got.iter().zip(want) {
            let d = (g - w).abs();
            // NaN must fail, so no f32::max, which ignores it.
            if d.is_nan() || d > self.logit {
                self.logit = if d.is_nan() { f32::INFINITY } else { d };
            }
        }
        self.logit_top10 = top[..10].iter().fold(self.logit_top10, |m, &(w, i)| m.max((got[i] - w).abs()));
    }

    /// `gap`: how far apart the reference logits of the two tokens are, if that is known.
    fn argmax(&mut self, got: u32, want: u32, gap: Option<f32>, tol: Tolerance) {
        self.compared += 1;
        if got == want {
            self.agree += 1;
        } else if gap.is_none_or(|g| g > 2.0 * tol.logit) {
            self.real += 1;
        }
    }

    fn show(&self, label: &str) {
        println!(
            "  {label:<16} max |logit diff| {:.2e} (reference top 10: {:.2e}), argmax {}/{}",
            self.logit, self.logit_top10, self.agree, self.compared
        );
    }

    fn passed(&self, tol: Tolerance) -> bool {
        self.logit <= tol.logit && self.hidden <= tol.hidden && self.real == 0
    }
}

/// Compares the logits in row `row`, which belong to position `n - KEEP + j` of a sequence.
fn last_position(e: &mut Engine, row: usize, j: usize, want: &[f32], argmax: u32, tally: &mut Tally,
                 tol: Tolerance) -> Result<()> {
    let vocab = e.rrq.config.vocab_size;
    let want = &want[j * vocab..(j + 1) * vocab];
    let got = e.state.argmax(&e.weights, row)?;
    tally.argmax(got, argmax, Some(want[argmax as usize] - want[got as usize]), tol);
    tally.logits(e.state.logits(&e.weights, row)?, want);
    Ok(())
}

pub fn run(a: &crate::Args) -> Result<()> {
    let path = a.reference.as_deref().context("check needs --reference")?;
    let reference = Reference::open(Path::new(path))?;
    let count = (0..).take_while(|i| reference.tensors.contains_key(&format!("seq{i}.input_ids"))).count();
    ensure!(count > 0, "no sequences in the reference");
    let sequences: Vec<Vec<u32>> =
        (0..count).map(|i| reference.ints(&format!("seq{i}.input_ids"))).collect::<Result<_>>()?;
    let ctx = sequences.iter().map(Vec::len).max().unwrap_or(0);

    let (rrq, dir) = engine::paths(&a.model, a.rrq.as_deref(), &a.models_path)?;
    let mut e = Engine::load(&rrq, &dir, a.bits, Sizes { ctx, logit_rows: KEEP })?;
    let (layers, hidden, vocab) =
        (e.rrq.config.num_hidden_layers, e.rrq.config.hidden_size, e.rrq.config.vocab_size);
    let (mut prefill, mut chunked, mut decode) = (Tally::default(), Tally::default(), Tally::default());
    let tol = if a.bits == 2 && e.rrq.quantiser == "plain" { CHAOTIC } else { TIGHT };

    for (i, ids) in sequences.iter().enumerate() {
        let n = ids.len();
        ensure!(n > KEEP, "sequence {i} is too short");
        let (shape, _) = reference.words(&format!("seq{i}.logits"))?;
        ensure!(shape == [KEEP, vocab], "seq{i}.logits has shape {shape:?}");
        let logits = reference.floats(&format!("seq{i}.logits"))?;
        let argmax = reference.ints(&format!("seq{i}.argmax"))?;
        ensure!(argmax.len() == n, "seq{i}.argmax does not match the input");

        // Prefill of the whole sequence: argmax at every position, logits at the last 32.
        e.state.reset();
        e.state.capture = vec![0, 1, layers];
        e.state.captured.clear();
        let rows = e.state.forward(&e.weights, ids)?;
        ensure!(rows == n, "the sequence must fit in one pass");
        e.state.capture.clear();
        for (at, name) in [(0, "embed"), (1, "layer0"), (layers, "last")] {
            let want = reference.floats(&format!("seq{i}.hidden_{name}"))?;
            let got = e.state.captured.iter().find(|c| c.0 == at).context("hidden state not captured")?;
            let got = &got.1[(n - 1) * hidden..];
            let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
            prefill.hidden = prefill.hidden.max(worst / size);
        }
        for first in (0..n - KEEP).step_by(KEEP) {
            let many = KEEP.min(n - KEEP - first);
            e.state.queue_logits(&e.weights, first, many)?;
            for row in 0..many {
                let got = e.state.argmax(&e.weights, row)?;
                prefill.argmax(got, argmax[first + row], None, tol);
            }
        }
        e.state.queue_logits(&e.weights, n - KEEP, KEEP)?;
        for j in 0..KEEP {
            last_position(&mut e, j, j, &logits, argmax[n - KEEP + j], &mut prefill, tol)?;
        }

        // The same in pieces, each continuing the KV cache.
        e.state.reset();
        let mut rows = 0;
        for piece in ids.chunks(CHUNK) {
            rows = e.state.forward(&e.weights, piece)?;
        }
        let many = rows.min(KEEP);
        e.state.queue_logits(&e.weights, rows - many, many)?;
        for row in 0..many {
            let j = KEEP - many + row;
            last_position(&mut e, row, j, &logits, argmax[n - KEEP + j], &mut chunked, tol)?;
        }

        // Prompt, then the last 32 tokens one at a time through the KV cache.
        e.state.reset();
        e.state.forward(&e.weights, &ids[..n - KEEP])?;
        for j in 0..KEEP {
            e.state.forward(&e.weights, &ids[n - KEEP + j..n - KEEP + j + 1])?;
            e.state.queue_logits(&e.weights, 0, 1)?;
            last_position(&mut e, 0, j, &logits, argmax[n - KEEP + j], &mut decode, tol)?;
        }
    }

    e.mem.sample()?;
    println!("{} {}-bit against {path}, sequences of {:?} tokens", e.rrq.model, a.bits,
             sequences.iter().map(Vec::len).collect::<Vec<_>>());
    prefill.show("prefill");
    chunked.show("chunked prefill");
    decode.show("decode");
    println!("  hidden states    max relative difference {:.2e}", prefill.hidden);
    println!("  tolerance: logits {}, hidden {}; argmax must agree, except where the logits are stored and", tol.logit,
             tol.hidden);
    println!("  the reference's own top two are within {} of each other", 2.0 * tol.logit);
    println!("{}", e.mem.report());
    if !(prefill.passed(tol) && chunked.passed(tol) && decode.passed(tol)) {
        bail!("check FAILED");
    }
    println!("check PASSED");
    Ok(())
}
