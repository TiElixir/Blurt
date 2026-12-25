//! Every kernel against a plain CPU implementation on random data.
use engine::cuda::{self, check, DevBuf, Stream, Weight};
use engine::synth::{bf16_to_f32, Precision, Rng, Synth};

/// Largest error of a float32 matrix product we accept, relative to sum |w x| of that output. It is
/// about 170 rounding units: far below the effect of one wrong weight among a few thousand.
const TOL: f64 = 1e-5;

fn run(w: &Weight, x: &[f32], t: usize, stream: &Stream, tiled: bool) -> Vec<f32> {
    let rows = w.rows as usize;
    let xb = DevBuf::from_slice(x).unwrap();
    // One spare value at the end shows a write past the output.
    let yb = DevBuf::from_slice(&vec![f32::NAN; t * rows + 1]).unwrap();
    let s = stream.raw();
    let code = unsafe {
        if tiled {
            cuda::di_gemm(w, xb.ptr(), yb.ptr(), t as i32, s)
        } else {
            cuda::di_gemv([w as *const Weight].as_ptr(), [yb.ptr()].as_ptr(), 1, xb.ptr(), s)
        }
    };
    check(code).unwrap();
    stream.sync().unwrap();
    let mut y: Vec<f32> = yb.download(0, t * rows + 1).unwrap();
    assert!(y.pop().unwrap().is_nan(), "wrote past the output");
    y
}

fn compare(synth: &Synth, t: usize, tiled: bool, rng: &mut Rng, what: &str) {
    let (rows, cols) = (synth.weight.rows as usize, synth.weight.cols as usize);
    let x = rng.floats(t * cols);
    let dense = synth.dense();
    let y = run(&synth.weight, &x, t, &Stream::new().unwrap(), tiled);
    let mut worst = 0.0f64;
    // Checking every output of the large cases costs more than it tells: take a spread of them.
    let step = (t * rows * cols / 40_000_000).max(1) | 1;
    for o in (0..t * rows).step_by(step).chain([t * rows - 1]) {
        let (ti, r) = (o / rows, o % rows);
        let (mut sum, mut size) = (0.0f64, 0.0f64);
        for k in 0..cols {
            let p = x[ti * cols + k] as f64 * dense[r * cols + k] as f64;
            sum += p;
            size += p.abs();
        }
        if let Some(b) = &synth.bias {
            sum += bf16_to_f32(b[r]) as f64;
            size += (bf16_to_f32(b[r]) as f64).abs();
        }
        let error = (y[o] as f64 - sum).abs() / size.max(1e-30);
        assert!(error <= TOL, "{what}: output [{ti}][{r}] is {}, expected {sum} (relative {error:.2e})", y[o]);
        worst = worst.max(error);
    }
    assert!(worst.is_finite());
}

#[test]
fn decode_matches_cpu() {
    let mut rng = Rng(1);
    for p in Precision::ALL {
        for (rows, cols, bias) in [(1, 64, false), (7, 128, true), (256, 896, true), (129, 2048, false), (64, 11008, false), (1030, 256, true)] {
            let s = Synth::new(rows, cols, p, bias, &mut rng).unwrap();
            compare(&s, 1, false, &mut rng, &format!("decode {p:?} {rows}x{cols}"));
        }
    }
}

#[test]
fn prefill_matches_cpu() {
    let mut rng = Rng(2);
    for p in Precision::ALL {
        for (rows, cols, t, bias) in [
            (1, 64, 1, false),
            (7, 128, 2, true),
            (130, 896, 17, true),
            (256, 2048, 65, false),
            (257, 64, 200, true),
            (64, 4864, 32, false),
            (64, 11008, 3, true),
            // Enough blocks for the large tile, T past 1000 and not a multiple of it.
            (1500, 128, 1050, true),
        ] {
            let s = Synth::new(rows, cols, p, bias, &mut rng).unwrap();
            compare(&s, t, true, &mut rng, &format!("prefill {p:?} {rows}x{cols} T={t}"));
        }
    }
}

/// With one-hot inputs a product returns weights, so reconstruction is checked bit for bit.
#[test]
fn reconstruction_is_exact() {
    let mut rng = Rng(3);
    let (rows, cols) = (5, 192);
    for p in Precision::ALL {
        let s = Synth::new(rows, cols, p, false, &mut rng).unwrap();
        let dense = s.dense();
        let stream = Stream::new().unwrap();

        let mut identity = vec![0.0f32; cols * cols];
        (0..cols).for_each(|i| identity[i * cols + i] = 1.0);
        let y = run(&s.weight, &identity, cols, &stream, true);
        for c in 0..cols {
            for r in 0..rows {
                assert_eq!(y[c * rows + r], dense[r * cols + c], "prefill {p:?} weight [{r}][{c}]");
            }
        }
        for c in [0, 1, 63, 64, 100, cols - 1] {
            let y = run(&s.weight, &identity[c * cols..(c + 1) * cols], 1, &stream, false);
            for r in 0..rows {
                assert_eq!(y[r], dense[r * cols + c], "decode {p:?} weight [{r}][{c}]");
            }
        }
    }
}

#[test]
fn embedding_is_exact() {
    let mut rng = Rng(4);
    let stream = Stream::new().unwrap();
    for p in [Precision::Full, Precision::Embed4, Precision::Embed8] {
        for (vocab, hidden, t) in [(300, 64, 1), (1000, 896, 37), (200, 2048, 1100)] {
            let s = Synth::new(vocab, hidden, p, false, &mut rng).unwrap();
            let dense = s.dense();
            let ids: Vec<i32> = (0..t).map(|_| (rng.bits() % vocab as u64) as i32).collect();
            let idb = DevBuf::from_slice(&ids).unwrap();
            let out = DevBuf::new(t * hidden * 4).unwrap();
            check(unsafe { cuda::di_embed(&s.weight, idb.ptr(), t as i32, out.ptr(), stream.raw()) }).unwrap();
            stream.sync().unwrap();
            let got: Vec<f32> = out.download(0, t * hidden).unwrap();
            for (i, &id) in ids.iter().enumerate() {
                let want = &dense[id as usize * hidden..(id as usize + 1) * hidden];
                assert_eq!(&got[i * hidden..(i + 1) * hidden], want, "{p:?} token {i} of {t}");
            }
        }
    }
}

/// The worked example of docs/FORMAT.md section 9.
#[test]
fn format_example() {
    let mut s = Synth::new(1, 64, Precision::Linear8, false, &mut Rng(5)).unwrap();
    let set = |codes: &mut Vec<u8>, head: &[u8]| {
        codes.fill(0);
        codes[..head.len()].copy_from_slice(head);
    };
    set(&mut s.codes[0], &[0x63]);
    set(&mut s.codes[1], &[0x29]);
    set(&mut s.codes[2], &[0x39, 0x0f]);
    let mut bufs = Vec::new();
    for (k, scale) in [0x3c80u16, 0x3b80, 0x3980].into_iter().enumerate() {
        let c = DevBuf::from_slice(&s.codes[k]).unwrap();
        let v = DevBuf::from_slice(&[scale]).unwrap();
        (s.weight.codes[k], s.weight.scales[k]) = (c.ptr(), v.ptr());
        bufs.push((c, v));
    }
    let want = [
        [0.0234375, -0.0234375, 0.0078125, -0.0078125],
        [0.021484375, -0.021484375, 0.009765625, -0.013671875],
        [0.021_850_586, -0.022_583_008, 0.011_596_68, -0.015_502_93f32],
    ];
    let stream = Stream::new().unwrap();
    for stages in 1..=3 {
        let mut w = s.weight;
        (stages..3).for_each(|k| (w.codes[k], w.scales[k]) = (0, 0));
        for col in 0..4 {
            let mut x = [0.0f32; 64];
            x[col] = 1.0;
            assert_eq!(run(&w, &x, 1, &stream, false)[0], want[stages - 1][col], "{stages} stages, weight {col}");
        }
    }
}

#[test]
fn batched_decode_and_residual_norm() {
    let mut rng = Rng(8);
    let stream = Stream::new().unwrap();
    let s = stream.raw();
    for p in Precision::ALL {
        let cols = 896;
        let m: Vec<Synth> =
            [(896, true), (128, true), (1100, false)].map(|(r, b)| Synth::new(r, cols, p, b, &mut rng).unwrap()).into();
        let x = rng.floats(cols);
        let xb = DevBuf::from_slice(&x).unwrap();
        let y: Vec<DevBuf> = m.iter().map(|m| DevBuf::new(m.weight.rows as usize * 4).unwrap()).collect();
        let weights: Vec<*const Weight> = m.iter().map(|m| &m.weight as *const _).collect();
        let outputs: Vec<u64> = y.iter().map(DevBuf::ptr).collect();
        check(unsafe { cuda::di_gemv(weights.as_ptr(), outputs.as_ptr(), 3, xb.ptr(), s) }).unwrap();
        stream.sync().unwrap();
        for (m, y) in m.iter().zip(&y) {
            let got: Vec<f32> = y.download(0, m.weight.rows as usize).unwrap();
            // The single-matrix path is checked against the CPU above.
            let alone = run(&m.weight, &x, 1, &stream, false);
            for (i, (a, b)) in got.iter().zip(&alone).enumerate() {
                assert!((a - b).abs() <= 1e-5, "{p:?} row {i}: {a} vs {b}");
            }
        }
    }

    let (t, h) = (5, 896);
    let (x, add) = (rng.floats(t * h), rng.floats(t * h));
    let weight = vec![0x3f80u16; h];    // bf16 1.0
    let (xb, ab, wb) = (DevBuf::from_slice(&x).unwrap(), DevBuf::from_slice(&add).unwrap(), DevBuf::from_slice(&weight).unwrap());
    let out = DevBuf::new(t * h * 4).unwrap();
    check(unsafe { cuda::di_rmsnorm(xb.ptr(), ab.ptr(), wb.ptr(), out.ptr(), t as i32, h as i32, 1e-6, s) }).unwrap();
    stream.sync().unwrap();
    let (sum, got): (Vec<f32>, Vec<f32>) = (xb.download(0, t * h).unwrap(), out.download(0, t * h).unwrap());
    for i in 0..t * h {
        assert_eq!(sum[i], x[i] + add[i], "residual {i}");
        let row = i / h * h..i / h * h + h;
        let mean = row.map(|j| ((x[j] + add[j]) as f64).powi(2)).sum::<f64>() / h as f64;
        let want = (x[i] + add[i]) as f64 / (mean + 1e-6).sqrt();
        assert!((got[i] as f64 - want).abs() <= 1e-5 * want.abs().max(1.0), "rmsnorm {i}");
    }
}

#[test]
fn attention_matches_cpu() {
    let mut rng = Rng(6);
    let stream = Stream::new().unwrap();
    for (hd, heads, kv_heads, start, t) in
        [(64, 14, 2, 0, 1), (128, 16, 2, 40, 1), (128, 12, 2, 0, 33), (64, 14, 2, 700, 300), (128, 28, 4, 5, 50), (64, 14, 2, 3, 16), (128, 16, 2, 0, 1027)]
    {
        let n = start + t;
        let q = rng.floats(t * heads * hd);
        let keys = rng.floats(n * kv_heads * hd);
        let values = rng.floats(n * kv_heads * hd);
        let (qb, kb, vb) =
            (DevBuf::from_slice(&q).unwrap(), DevBuf::from_slice(&keys).unwrap(), DevBuf::from_slice(&values).unwrap());
        let out = DevBuf::new(t * heads * hd * 4).unwrap();
        check(unsafe {
            cuda::di_attention(qb.ptr(), kb.ptr(), vb.ptr(), out.ptr(), start as i32, t as i32, heads as i32,
                               kv_heads as i32, hd as i32, stream.raw())
        })
        .unwrap();
        stream.sync().unwrap();
        let got: Vec<f32> = out.download(0, t * heads * hd).unwrap();
        for i in 0..t {
            for h in 0..heads {
                let mine = &q[(i * heads + h) * hd..][..hd];
                let at = |p: usize| (p * kv_heads + h / (heads / kv_heads)) * hd;
                let scores: Vec<f64> = (0..=start + i)
                    .map(|p| mine.iter().zip(&keys[at(p)..]).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>()
                        / (hd as f64).sqrt())
                    .collect();
                let top = scores.iter().copied().fold(f64::MIN, f64::max);
                let e: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = e.iter().sum();
                for d in 0..hd {
                    let want: f64 =
                        e.iter().enumerate().map(|(p, w)| w * values[at(p) + d] as f64).sum::<f64>() / total;
                    let g = got[(i * heads + h) * hd + d] as f64;
                    assert!((g - want).abs() < 2e-5, "hd {hd} start {start} token {i} head {h} dim {d}: {g} vs {want}");
                }
            }
        }
    }
}

#[test]
fn norm_rope_and_argmax_match_cpu() {
    let mut rng = Rng(7);
    let stream = Stream::new().unwrap();
    let s = stream.raw();
    let (t, h) = (37, 896);
    let x = rng.floats(t * h);
    let weight: Vec<u16> = (0..h).map(|_| (rng.signed().to_bits() >> 16) as u16).collect();
    let (xb, wb) = (DevBuf::from_slice(&x).unwrap(), DevBuf::from_slice(&weight).unwrap());
    let out = DevBuf::new(t * h * 4).unwrap();
    check(unsafe { cuda::di_rmsnorm(xb.ptr(), 0, wb.ptr(), out.ptr(), t as i32, h as i32, 1e-6, s) }).unwrap();
    stream.sync().unwrap();
    let got: Vec<f32> = out.download(0, t * h).unwrap();
    for i in 0..t * h {
        let row = &x[i / h * h..][..h];
        let mean = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / h as f64;
        let want = x[i] as f64 / (mean + 1e-6).sqrt() * bf16_to_f32(weight[i % h]) as f64;
        assert!((got[i] as f64 - want).abs() <= 1e-5 * want.abs().max(1.0), "rmsnorm {i}");
    }

    let (heads, hd, start) = (14, 64, 9);
    let half = hd / 2;
    let angle = |p: usize, j: usize| (p * 31 + j) as f32 * 0.01;
    let n = start + t;
    let cos: Vec<f32> = (0..n * half).map(|i| angle(i / half, i % half).cos()).collect();
    let sin: Vec<f32> = (0..n * half).map(|i| angle(i / half, i % half).sin()).collect();
    let (cb, sb) = (DevBuf::from_slice(&cos).unwrap(), DevBuf::from_slice(&sin).unwrap());
    xb.upload(0, &x).unwrap();
    // Queries and keys in one launch, with their own head counts.
    let kv_heads = 2;
    let keys = rng.floats(t * kv_heads as usize * hd);
    let kb = DevBuf::from_slice(&keys).unwrap();
    check(unsafe {
        cuda::di_rope(xb.ptr(), kb.ptr(), cb.ptr(), sb.ptr(), start as i32, t as i32, heads, kv_heads, hd as i32, s)
    })
    .unwrap();
    stream.sync().unwrap();
    for (input, buf, heads) in [(&x, &xb, heads as usize), (&keys, &kb, kv_heads as usize)] {
        let got: Vec<f32> = buf.download(0, t * heads * hd).unwrap();
        for i in 0..t * heads {
            let v = &input[i * hd..][..hd];
            let p = start + i / heads;
            for j in 0..half {
                let (c, sn) = (cos[p * half + j], sin[p * half + j]);
                assert!((got[i * hd + j] - (v[j] * c - v[j + half] * sn)).abs() < 1e-6, "rope {i} {j}");
                assert!((got[i * hd + j + half] - (v[j + half] * c + v[j] * sn)).abs() < 1e-6, "rope {i} {j}");
            }
        }
    }

    let best = DevBuf::new(8).unwrap();
    for n in [1usize, 31, 1000, 151936] {
        let mut v = rng.floats(n);
        if n > 100 {
            (v[77], v[n - 5]) = (3.0, 3.0);     // a tie goes to the lower index
        }
        let vb = DevBuf::from_slice(&v).unwrap();
        check(unsafe { cuda::di_argmax(vb.ptr(), n as i32, best.ptr(), s) }).unwrap();
        stream.sync().unwrap();
        let key: Vec<u64> = best.download(0, 1).unwrap();
        let want = (0..n).fold(0, |b, i| if v[i] > v[b] { i } else { b });
        assert_eq!(0xffff_ffff - key[0] as u32, want as u32, "argmax of {n}");
    }
}
