//! Development timings on this machine: kernel speed on synthetic matrices, and whole-model decode
//! and prefill. Not benchmarks: no repeats across runs, no control of clocks or other GPU users.
use anyhow::{Context, Result};
use engine::cuda::{self, check, DevBuf, Stream};
use engine::model::Sizes;
use engine::synth::{Precision, Rng, Synth};
use engine::Engine;
use std::time::Instant;

/// Median of `reps` timings of `f`, in seconds, after one warm-up call.
fn time(reps: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    f()?;
    let mut t = Vec::with_capacity(reps);
    for _ in 0..reps {
        let start = Instant::now();
        f()?;
        t.push(start.elapsed().as_secs_f64());
    }
    t.sort_by(f64::total_cmp);
    Ok(t[reps / 2])
}

pub fn kernels() -> Result<()> {
    const LAUNCHES: usize = 20;
    const CYCLE_BYTES: usize = 256 << 20;
    const T: usize = 512;
    let stream = Stream::new()?;
    let s = stream.raw();
    let mut rng = Rng(1);
    println!("Development measurements, median of 7. Matrix shapes are those of the 3B.");
    println!("decode: one token, weights read from VRAM (copies in turn). prefill: T = {T}.");
    println!("{:<14}{:>5}{:>12}{:>12}{:>14}{:>12}", "rows x cols", "bits", "decode us", "read GB/s", "prefill ms", "TFLOP/s");
    for (rows, cols) in [(2048, 2048), (256, 2048), (11008, 2048), (2048, 11008), (151936, 2048)] {
        for (bits, p) in Precision::LINEAR {
            // The head has 4-bit codes where a linear weight has 2-bit ones.
            let p = match (rows > 100_000, p) {
                (true, Precision::Linear2 | Precision::Linear4) => Precision::Embed4,
                (true, Precision::Linear8) => Precision::Embed8,
                _ => p,
            };
            // Several copies in turn, more than the 48 MiB L2 holds, so that weights come from VRAM.
            let first = Synth::new(rows, cols, p, false, &mut rng)?;
            let copies = (CYCLE_BYTES / first.bytes()).clamp(1, 64);
            let mut w = vec![first];
            for _ in 1..copies {
                w.push(Synth::new(rows, cols, p, false, &mut rng)?);
            }
            let x = DevBuf::from_slice(&rng.floats(cols))?;
            let y = DevBuf::new(rows * 4)?;
            let launches = copies.max(LAUNCHES);
            let decode = time(7, || {
                for i in 0..launches {
                    let weights = [&w[i % copies].weight as *const _];
                    check(unsafe { cuda::di_gemv(weights.as_ptr(), [y.ptr()].as_ptr(), 1, x.ptr(), s) })?;
                }
                stream.sync()
            })? / launches as f64;
            let mut line = format!(
                "{:<14}{bits:>5}{:>12.1}{:>12.0}",
                format!("{rows}x{cols}"),
                decode * 1e6,
                w[0].bytes() as f64 / decode / 1e9
            );
            if rows <= 100_000 {
                let xs = DevBuf::from_slice(&rng.floats(T * cols))?;
                let ys = DevBuf::new(T * rows * 4)?;
                let mut next = 0;
                let prefill = time(7, || {
                    next = (next + 1) % copies;
                    check(unsafe { cuda::di_gemm(&w[next].weight, xs.ptr(), ys.ptr(), T as i32, s) })?;
                    stream.sync()
                })?;
                line += &format!("{:>14.2}{:>12.1}", prefill * 1e3, 2.0 * (T * rows * cols) as f64 / prefill / 1e12);
            }
            println!("{line}");
        }
    }
    Ok(())
}

/// Decode speed and prefill time of a whole model, on random token ids.
pub fn model(a: &crate::Args) -> Result<()> {
    const DECODED: usize = 64;
    const LENGTHS: [usize; 3] = [100, 500, 1000];
    let (rrq, dir) = engine::paths(&a.model, a.rrq.as_deref(), &a.models_path)?;
    let mut e = Engine::load(&rrq, &dir, a.bits, Sizes { ctx: 2048, logit_rows: 1 })?;
    let mut rng = Rng(1);
    let vocab = e.rrq.config.vocab_size as u64;
    let ids: Vec<u32> = (0..1000).map(|_| (rng.bits() % vocab.min(150_000)) as u32).collect();
    let mut line = format!("{} {}-bit: load {:.2} s;", e.rrq.model, a.bits, e.load_time.as_secs_f64());
    for n in LENGTHS {
        let seconds = time(3, || {
            e.state.reset();
            let rows = e.state.forward(&e.weights, &ids[..n])?;
            e.state.queue_logits(&e.weights, rows - 1, 1)?;
            e.state.argmax(&e.weights, 0).map(drop)
        })?;
        line += &format!(" prefill {n}: {:.0} ms;", seconds * 1e3);
    }
    // Decode after a 100-token prompt, feeding back the model's own choices.
    e.state.reset();
    let rows = e.state.forward(&e.weights, &ids[..100])?;
    e.state.queue_logits(&e.weights, rows - 1, 1)?;
    let mut token = e.state.argmax(&e.weights, 0)?;
    let mut steps = Vec::with_capacity(DECODED);
    for _ in 0..DECODED {
        let start = Instant::now();
        e.state.forward(&e.weights, &[token])?;
        e.state.queue_logits(&e.weights, 0, 1)?;
        token = e.state.argmax(&e.weights, 0)?;
        steps.push(start.elapsed().as_secs_f64());
    }
    e.mem.sample()?;
    steps.sort_by(f64::total_cmp);
    let median = steps.get(DECODED / 2).context("nothing decoded")?;
    println!("{line} decode {:.1} tok/s;", 1.0 / median);
    println!("{}", e.mem.report());
    Ok(())
}
