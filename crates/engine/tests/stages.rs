//! Attaching and dropping precision stages on a loaded model, as Phase 3 will, must give exactly the
//! logits of a model loaded at that precision. Uses the 0.5B; skipped if its files are not there.
use engine::cuda::DevBuf;
use engine::model::{Sizes, State};
use engine::weights::{Loader, Weights};

#[test]
fn switching_stages_equals_loading_at_that_precision() {
    let found = engine::paths("Qwen2.5-0.5B-Instruct", None, "D:/Research Paper/models");
    let Ok((path, dir)) = found else {
        eprintln!("skipped: no .rrq file for the 0.5B");
        return;
    };
    let rrq = rrq::Rrq::open(&path).unwrap();
    let ids: Vec<u32> = (0..40).map(|i| 1000 + i * 37).collect();
    let mut state = State::new(&rrq.config, Sizes { ctx: 64, logit_rows: 1 }).unwrap();
    // A rebuild: forget the cache, run all tokens again (prefill, then one decode step).
    let mut logits = |w: &Weights| -> Vec<f32> {
        state.reset();
        state.forward(w, &ids[..39]).unwrap();
        state.forward(w, &ids[39..]).unwrap();
        state.queue_logits(w, 0, 1).unwrap();
        state.logits(w, 0).unwrap().to_vec()
    };
    let fresh: Vec<Vec<f32>> = [2, 4, 8, 16].map(|bits| logits(&Weights::load(&rrq, &dir, bits).unwrap())).into();
    assert!(fresh.windows(2).all(|p| p[0] != p[1]), "the precisions should differ");

    let mut loader = Loader::new().unwrap();
    let mut w = Weights::empty(&rrq).unwrap();
    assert!(w.load_stage(&rrq, 1, &mut loader).is_err(), "stage 1 before stage 0");
    w.load_stage(&rrq, 0, &mut loader).unwrap();
    assert_eq!(logits(&w), fresh[0], "2-bit");
    // Stage 1 read on another thread, attached here.
    let buf: DevBuf = std::thread::scope(|s| s.spawn(|| Loader::new().unwrap().read_stage(&rrq, 1).unwrap()).join().unwrap());
    w.attach(&rrq, 1, buf).unwrap();
    assert_eq!(logits(&w), fresh[1], "4-bit after upgrading");
    w.load_stage(&rrq, 2, &mut loader).unwrap();
    assert_eq!(logits(&w), fresh[2], "8-bit after upgrading");
    assert!(w.drop_stage(1).is_err(), "stage 2 is still on top");
    w.drop_stage(2).unwrap();
    assert_eq!(logits(&w), fresh[1], "4-bit after dropping");
    w.load_stage(&rrq, 2, &mut loader).unwrap();
    w.load_full(&rrq, &dir, &mut loader).unwrap();
    assert_eq!(logits(&w), fresh[3], "16-bit on top of the stages");
    assert!(w.drop_stage(0).is_err());
    for s in [2, 1, 0] {
        w.drop_stage(s).unwrap();
    }
    assert_eq!(logits(&w), fresh[3], "16-bit with the stages freed");
}

/// A `forward` longer than one pass is split; the result must match feeding the pieces by hand.
#[test]
fn long_input_is_split_into_passes() {
    let Ok((path, dir)) = engine::paths("Qwen2.5-0.5B-Instruct", None, "D:/Research Paper/models") else {
        eprintln!("skipped: no .rrq file for the 0.5B");
        return;
    };
    let rrq = rrq::Rrq::open(&path).unwrap();
    let w = Weights::load(&rrq, &dir, 4).unwrap();
    let n = engine::model::MAX_CHUNK + 6;
    let ids: Vec<u32> = (0..n as u32).map(|i| 1000 + i * 37 % 5000).collect();
    let mut state = State::new(&rrq.config, Sizes { ctx: n, logit_rows: 8 }).unwrap();
    // The last pass keeps all the rows whose logits may be asked for.
    let rows = state.forward(&w, &ids).unwrap();
    assert!(rows >= 8 && state.len == n);
    state.queue_logits(&w, rows - 1, 1).unwrap();
    let whole = state.logits(&w, 0).unwrap().to_vec();
    state.reset();
    state.forward(&w, &ids[..500]).unwrap();
    let rows = state.forward(&w, &ids[500..]).unwrap();
    state.queue_logits(&w, rows - 1, 1).unwrap();
    let pieces = state.logits(&w, 0).unwrap();
    let worst = whole.iter().zip(pieces).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-3, "split and unsplit logits differ by {worst}");
}
