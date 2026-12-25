//! Progressive loading end to end. A test that needs a model is skipped if its files are not there.
//! The tests share one GPU, so they take turns.
use engine::cuda;
use engine::log::{Clock, Log};
use engine::model::{Sizes, State};
use engine::progressive::{planned_weight_bytes, Kv, Options, Outcome, Session};
use engine::weights::{self, Loader, Weights};
use rrq::Rrq;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

const SMALL: &str = "Qwen2.5-0.5B-Instruct";
const MEDIUM: &str = "Qwen2.5-3B-Instruct";
const LARGE: &str = "Qwen2.5-7B-Instruct";

fn gpu() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn files(model: &str) -> Option<(PathBuf, PathBuf)> {
    match engine::paths(model, None, "D:/Research Paper/models") {
        Ok((rrq, dir)) if dir.exists() => Some((rrq, dir)),
        _ => {
            eprintln!("skipped: no files for {model}");
            None
        }
    }
}

fn prompt() -> Vec<u32> {
    (0..30).map(|i| 1000 + i * 37).collect()
}

/// A run of exactly `max_new` tokens with its logits kept.
fn options(start: u32, last: u32, script: &[(u32, usize)], max_new: usize) -> Options {
    Options {
        start,
        last,
        switch_at: script.to_vec(),
        max_new,
        ctx: 256,
        stop_at_eos: false,
        record_logits: true,
        ..Options::default()
    }
}

fn session(files: &(PathBuf, PathBuf), o: Options) -> anyhow::Result<Session> {
    Session::start(&files.0, &files.1, o, Clock::new()?, Log::default())
}

fn run(files: &(PathBuf, PathBuf), o: Options) -> Outcome {
    session(files, o).unwrap().generate(&prompt(), |_| Ok(true)).unwrap()
}

fn ids(out: &Outcome) -> Vec<u32> {
    out.tokens.iter().map(|t| t.id).collect()
}

fn bits(out: &Outcome) -> Vec<u32> {
    out.tokens.iter().map(|t| t.bits).collect()
}

fn assert_same_logits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let differ = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(differ, 0, "{what}: {differ} of {} logits differ in their bits", got.len());
}

/// Holds `out.logits[from..to]` against a fresh engine at `precision`: the prompt and the first `from`
/// tokens in one prefill, as a rebuild does, then token by token.
fn against_fresh(rrq: &Rrq, dir: &Path, out: &Outcome, precision: u32, from: usize, to: usize) {
    let w = Weights::load(rrq, dir, precision).unwrap();
    let mut state = State::new(&rrq.config, Sizes { ctx: 256, logit_rows: 1 }).unwrap();
    let mut tokens = prompt();
    tokens.extend(ids(out).into_iter().take(from));
    let mut rows = state.forward(&w, &tokens).unwrap();
    for i in from..to {
        if i > from {
            rows = state.forward(&w, &[out.tokens[i - 1].id]).unwrap();
        }
        state.queue_logits(&w, rows - 1, 1).unwrap();
        let want = state.logits(&w, 0).unwrap();
        assert_same_logits(&out.logits[i], want, &format!("{} {precision}-bit, token {}", rrq.model, i + 1));
    }
}

#[test]
fn after_a_rebuild_the_logits_are_those_of_a_fresh_engine() {
    let _gpu = gpu();
    for model in [SMALL, MEDIUM] {
        let Some(f) = files(model) else { continue };
        let out = run(&f, options(2, 16, &[(4, 4), (8, 9), (16, 14)], 20));
        let want: Vec<u32> = [(2, 4), (4, 5), (8, 5), (16, 6)].iter().flat_map(|&(b, n)| vec![b; n]).collect();
        assert_eq!(bits(&out), want);
        let rebuilt: Vec<usize> = out.switches.iter().filter(|s| s.rebuild_ms.is_some()).map(|s| s.after).collect();
        assert_eq!(rebuilt, [4, 9, 14], "one rebuild per switch, none for single units");
        assert_eq!(out.error, None);
        let rrq = Rrq::open(&f.0).unwrap();
        // The loader had to wait with its 16-bit units, and the plan must cover that.
        let planned = planned_weight_bytes(&rrq, 2, 16).unwrap();
        let two_copies = weights::weight_bytes(&rrq, 8).unwrap() + weights::weight_bytes(&rrq, 16).unwrap();
        assert!(planned < two_copies, "{planned} is not below {two_copies}");
        for (precision, from, to) in [(2, 0, 4), (4, 4, 9), (8, 9, 14), (16, 14, 20)] {
            against_fresh(&rrq, &f.1, &out, precision, from, to);
        }
    }
}

#[test]
fn switches_at_the_first_token_mid_way_and_after_the_end() {
    let _gpu = gpu();
    let Some(f) = files(SMALL) else { return };
    let rrq = Rrq::open(&f.0).unwrap();
    let low = run(&f, options(2, 2, &[], 24));
    assert_eq!(bits(&low), vec![2; 24]);
    let mut after_switch = Vec::new();
    for kv in [Kv::Rebuild, Kv::Keep] {
        let go = |script: &[(u32, usize)], max_new| run(&f, Options { kv, ..options(2, 16, script, max_new) });
        let rebuilds = |o: &Outcome| o.switches.iter().filter(|s| s.rebuild_ms.is_some()).count();

        // Before the first token there is no cache to rebuild.
        let out = go(&[(16, 0)], 8);
        assert_eq!(bits(&out), vec![16; 8]);
        assert_eq!(rebuilds(&out), 0);

        // Right after it: three stages at one boundary, one rebuild.
        let out = go(&[(4, 1), (8, 1), (16, 1)], 12);
        assert_eq!(out.tokens[0].id, low.tokens[0].id);
        assert_eq!(bits(&out), [vec![2], vec![16; 11]].concat());
        assert_eq!(out.switches.iter().filter(|s| s.after == 1).count(), 1);
        assert_eq!(rebuilds(&out), (kv == Kv::Rebuild) as usize);

        // Mid-way. What was emitted before a switch is what a run without it emits.
        let out = go(&[(4, 10), (8, 14), (16, 18)], 24);
        assert_eq!(out.tokens.len(), 24);
        assert_eq!(ids(&out)[..10], ids(&low)[..10]);
        assert_eq!(rebuilds(&out), if kv == Kv::Rebuild { 3 } else { 0 });
        after_switch.push(out);

        // After generation has ended: loading goes on to the final precision.
        let o = Options { kv, ..options(2, 16, &[(4, 8), (8, 9), (16, 10)], 5) };
        let mut s = session(&f, o).unwrap();
        let out = s.generate(&prompt(), |_| Ok(true)).unwrap();
        assert_eq!(ids(&out), ids(&low)[..5]);
        assert!(out.switches.last().is_some_and(|s| s.after_end && s.to.0 == 16));
        assert_eq!(rebuilds(&out), 0);
        assert!(out.final_ms.is_some());
        assert_eq!(s.engine.weights.bits(), 16);
        // The model is ready for the next prompt.
        let next = s.generate(&prompt(), |_| Ok(true)).unwrap();
        assert_eq!(bits(&next), vec![16; 5]);
        drop(s);
        against_fresh(&rrq, &f.1, &next, 16, 0, 5);
    }

    // Keep mode goes on with the cache as it is: exactly what attaching a stage between two decode
    // steps does by hand. A rebuild gives something else.
    let [rebuild, keep] = &after_switch[..] else { unreachable!() };
    assert!(rebuild.logits[10] != keep.logits[10]);
    let mut w = Weights::load(&rrq, &f.1, 2).unwrap();
    let mut state = State::new(&rrq.config, Sizes { ctx: 256, logit_rows: 1 }).unwrap();
    let mut rows = state.forward(&w, &prompt()).unwrap();
    for i in 0..14 {
        if i == 10 {
            w.load_stage(&rrq, 1, &mut Loader::new().unwrap()).unwrap();
        }
        if i > 0 {
            rows = state.forward(&w, &[keep.tokens[i - 1].id]).unwrap();
        }
        state.queue_logits(&w, rows - 1, 1).unwrap();
        assert_same_logits(&keep.logits[i], state.logits(&w, 0).unwrap(), &format!("keep, token {}", i + 1));
    }
}

#[test]
fn a_throttled_3b_generates_at_every_stage_while_it_loads() {
    let _gpu = gpu();
    let Some(f) = files(MEDIUM) else { return };
    let rrq = Rrq::open(&f.0).unwrap();
    let log = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("throttled.jsonl");
    let o = Options {
        throttle: Some(0.5e9),
        ctx: 8192,
        max_new: 8000,
        stop_at_eos: false,
        ..Options::default()
    };
    let mut s = Session::start(&f.0, &f.1, o, Clock::new().unwrap(), Log::create(&log).unwrap()).unwrap();
    // Stop 20 tokens after the last unit is in.
    let mut at_16 = 0;
    let out = s.generate(&prompt(), |t| {
        at_16 += (t.bits == 16) as usize;
        Ok(at_16 < 20)
    })
    .unwrap();
    assert_eq!((out.end, out.error.clone()), ("stopped", None));

    let count = |b: u32, mixed: bool| out.tokens.iter().filter(|t| t.bits == b && (t.full_units > 0 && b != 16) == mixed).count();
    let (two, four, eight, mixed, sixteen) = (count(2, false), count(4, false), count(8, false), count(8, true), count(16, false));
    println!("tokens: 2-bit {two}, 4-bit {four}, 8-bit {eight}, mixed {mixed}, 16-bit {sixteen}");
    assert!(two > 0 && four > 0 && eight + mixed > 0 && mixed > 0 && sixteen == 20);
    // Generation does not wait for loading: apart from the switches, no two tokens are far apart.
    let switched: Vec<usize> = out.switches.iter().filter(|s| s.from.0 != s.to.0).map(|s| s.after).collect();
    let worst = (1..out.tokens.len())
        .filter(|i| !switched.contains(i))
        .map(|i| out.tokens[i].t_ms - out.tokens[i - 1].t_ms)
        .fold(0.0, f64::max);
    println!("longest interval away from a switch: {worst:.1} ms");
    assert!(worst < 250.0, "generation stalled for {worst} ms");
    assert!(out.tokens.iter().filter(|t| t.loading).count() > out.tokens.len() / 2);

    // Tokens before the first switch are those of a run that never switches.
    let first = out.switches.iter().find(|s| s.from.0 == 2).unwrap().after;
    let peak = cuda::device_bytes().1;
    let planned = s.planned_bytes;
    drop(s);
    let same = first.min(60);
    let low = run(&f, Options { ctx: 8192, ..options(2, 2, &[], same) });
    assert_eq!(ids(&low), ids(&out)[..same]);

    let (eight, full) = (weights::weight_bytes(&rrq, 8).unwrap(), weights::weight_bytes(&rrq, 16).unwrap());
    let gib = |n: usize| n as f64 / (1u64 << 30) as f64;
    println!("peak {:.2} GiB, planned {:.2}; 8-bit and 16-bit copies would be {:.2} without state",
             gib(peak), gib(planned), gib(eight + full));
    assert!(peak <= planned, "the plan was exceeded");
    assert!(peak < eight + full - (1 << 30), "not clearly below two copies");

    let text = std::fs::read_to_string(&log).unwrap();
    let events: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let named = |name: &str| events.iter().filter(|e| e["event"] == name).count();
    assert!(events.iter().all(|e| e["t_ms"].is_f64()));
    assert_eq!(named("token"), out.tokens.len());
    assert_eq!(named("stage_ready"), 3);
    assert_eq!(named("unit_ready"), weights::unit_count(&rrq.config));
    assert_eq!(named("switch") + named("swap"), out.switches.len());
    assert_eq!(named("rebuild"), out.switches.iter().filter(|s| s.rebuild_ms.is_some()).count());
    assert_eq!((named("start"), named("final"), named("end")), (1, 1, 1));
}

#[test]
fn the_7b_goes_to_8_bit_and_refuses_16_bit_at_once() {
    let _gpu = gpu();
    let Some(f) = files(LARGE) else { return };
    let started = Instant::now();
    let error = session(&f, options(2, 16, &[], 4)).err().expect("16-bit cannot fit").to_string();
    println!("refused after {} ms: {error}", started.elapsed().as_millis());
    assert!(error.contains("not enough VRAM") && error.contains("16-bit"), "{error}");
    assert!(started.elapsed().as_secs_f64() < 5.0);
    assert_eq!(cuda::device_bytes().0, 0, "nothing was allocated");

    let out = run(&f, options(2, 8, &[(4, 3), (8, 6)], 10));
    assert_eq!(bits(&out), [vec![2; 3], vec![4; 3], vec![8; 4]].concat());
    assert_eq!(out.error, None);
    against_fresh(&Rrq::open(&f.0).unwrap(), &f.1, &out, 8, 6, 10);
}

#[test]
fn a_loader_error_is_reported_and_the_tokens_stand() {
    let _gpu = gpu();
    let Some(f) = files(SMALL) else { return };
    // A model folder whose 16-bit files have the right size but are locked: they pass the check at
    // the start, stages 4 and 8 load from the .rrq, then reading for 16-bit fails.
    let (folder, locks) = stand_ins(&f, "locked-weights", 0);
    for file in &locks {
        file.lock().unwrap();
    }
    let missing = (f.0.clone(), folder.clone());
    let good = run(&f, options(2, 8, &[(4, 3), (8, 6)], 15));
    for kv in [Kv::Rebuild, Kv::Keep] {
        let mut s = session(&missing, Options { kv, ..options(2, 16, &[(4, 3), (8, 6), (16, 9)], 15) }).unwrap();
        let mut seen = Vec::new();
        let out = s.generate(&prompt(), |t| {
            seen.push(t.id);
            Ok(true)
        })
        .unwrap();
        let error = out.error.clone().expect("the loader should fail");
        println!("{error}");
        assert!(error.contains("16-bit") && error.contains("safetensors"), "{error}");
        assert_eq!(ids(&out), seen);
        assert_eq!(out.tokens.len(), 15, "generation goes on at 8-bit");
        assert_eq!(s.engine.weights.bits(), 8);
        assert_eq!(out.final_ms, None);
        if kv == Kv::Rebuild {
            assert_eq!(ids(&out), ids(&good));
        }
    }
    // With nothing to run at all, the run fails.
    let mut s = session(&missing, options(16, 16, &[], 4)).unwrap();
    let error = s.generate(&prompt(), |_| Ok(true)).unwrap_err().to_string();
    assert!(error.contains("16-bit"), "{error}");
    drop(s);
    drop(locks);
    std::fs::remove_dir_all(folder).unwrap();
}

/// A model folder with empty files in place of the 16-bit ones, each `short` bytes smaller.
fn stand_ins(f: &(PathBuf, PathBuf), name: &str, short: u64) -> (PathBuf, Vec<std::fs::File>) {
    let folder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&folder).unwrap();
    let files = Rrq::open(&f.0)
        .unwrap()
        .sources
        .iter()
        .map(|source| {
            let file = std::fs::File::create(folder.join(&source.name)).unwrap();
            file.set_len(source.size - short).unwrap();
            file
        })
        .collect();
    (folder, files)
}

#[test]
fn missing_or_wrong_16_bit_files_are_refused_before_loading() {
    let _gpu = gpu();
    let Some(f) = files(SMALL) else { return };
    let empty = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("no-weights");
    std::fs::create_dir_all(&empty).unwrap();
    let (short, handles) = stand_ins(&f, "short-weights", 1);
    drop(handles);
    for folder in [&empty, &short] {
        for start in [2, 16] {
            let files = (f.0.clone(), folder.clone());
            let error = session(&files, options(start, 16, &[], 4)).err().expect("no 16-bit weights");
            let error = format!("{error:#}");
            assert!(error.contains("16-bit") && error.contains("safetensors"), "{error}");
            assert_eq!(cuda::device_bytes().0, 0, "nothing was allocated");
        }
    }
    // A run that ends below 16-bit does not need them.
    assert_eq!(run(&(f.0.clone(), empty), options(2, 8, &[], 2)).error, None);
    std::fs::remove_dir_all(short).unwrap();
}

#[test]
fn stop_at_end_gives_up_loading() {
    let _gpu = gpu();
    let Some(f) = files(SMALL) else { return };
    // At 20 MB/s the whole path would take over half a minute; the 2-bit stage takes a few seconds.
    let o = Options { stop_at_end: true, throttle: Some(0.05e9), ..options(2, 16, &[], 3) };
    let started = Instant::now();
    let mut s = session(&f, o).unwrap();
    let out = s.generate(&prompt(), |_| Ok(true)).unwrap();
    assert_eq!(out.tokens.len(), 3);
    assert_eq!((out.final_ms, out.error), (None, None));
    assert!(s.engine.weights.bits() < 16);
    let taken = started.elapsed().as_secs_f64();
    assert!(taken < 12.0, "took {taken} s");
}

#[test]
fn options_that_make_no_sense_are_refused() {
    let _gpu = gpu();
    let Some(f) = files(SMALL) else { return };
    let bad = [
        options(8, 4, &[], 1),
        options(3, 16, &[], 1),
        options(2, 16, &[(4, 5)], 1),           // stops short of the final precision
        options(2, 16, &[(8, 5), (4, 6), (16, 7)], 1),
        options(2, 8, &[(4, 5), (8, 4)], 1),
        options(4, 8, &[(4, 1), (8, 2)], 1),    // the start needs no entry
    ];
    for o in bad {
        let what = format!("{} -> {} {:?}", o.start, o.last, o.switch_at);
        assert!(session(&f, o).is_err(), "{what}");
    }
}
