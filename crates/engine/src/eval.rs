//! `eval`: many prompts through the real progressive path, one at a time, for accuracy runs
//! (python/phase4/gsm8k_eval.py). Every question loads from the start stage, generates, moves up and
//! drops everything before the next one. Only a fixed-precision run, where nothing changes, keeps its
//! weights from question to question.
//!
//! A finished question is one appended line, so a run that is killed loses at most one.
use crate::Args;
use anyhow::{bail, ensure, Context, Result};
use engine::log::{Clock, Log};
use engine::progressive::{Kv, Options, Outcome, Session};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

struct Prompt {
    id: u64,
    ids: Vec<u32>,
}

fn read_prompts(path: &Path) -> Result<Vec<Prompt>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("{}", path.display()))?;
    let mut seen = HashSet::new();
    let mut prompts = Vec::new();
    for (n, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let at = || format!("{}: line {}", path.display(), n + 1);
        let v: Value = serde_json::from_str(line).with_context(at)?;
        let id = v["id"].as_u64().with_context(|| format!("{}: no \"id\"", at()))?;
        let ids: Vec<u32> = serde_json::from_value(v["ids"].clone()).with_context(|| format!("{}: \"ids\"", at()))?;
        ensure!(seen.insert(id), "{}: id {id} appears twice", at());
        prompts.push(Prompt { id, ids });
    }
    ensure!(!prompts.is_empty(), "{} holds no prompts", path.display());
    Ok(prompts)
}

/// The questions that are finished in `path`: id to prompt length, for the valid records. A last line
/// that a kill cut off is removed, so that appending goes on after a whole line.
fn finished(path: &Path) -> Result<HashMap<u64, usize>> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(HashMap::new()),
        Err(e) => return Err(e).with_context(|| format!("{}", path.display())),
    };
    let whole = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    if whole < bytes.len() {
        OpenOptions::new().write(true).open(path)?.set_len(whole as u64)?;
    }
    let mut done = HashMap::new();
    for line in bytes[..whole].split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        let v: Value = serde_json::from_slice(line).with_context(|| format!("{}: a damaged line", path.display()))?;
        // An invalid record (it spilled) is done again; the later line is the one that counts.
        if v["valid"] == true {
            let id = v["id"].as_u64().context("a record without an id")?;
            done.insert(id, v["prompt_tokens"].as_u64().context("a record without prompt_tokens")? as usize);
        }
    }
    Ok(done)
}

/// Writes the settings next to the output, or checks that they are the ones it was started with.
fn same_settings(out: &Path, settings: &Value) -> Result<()> {
    let mut path = out.as_os_str().to_owned();
    path.push(".settings.json");
    let path = PathBuf::from(path);
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let old: Value = serde_json::from_str(&text).with_context(|| format!("{}", path.display()))?;
            if old != *settings {
                bail!("{} was made with other settings: {old}, now {settings}", out.display());
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::fs::write(&path, settings.to_string())?,
        Err(e) => return Err(e).with_context(|| format!("{}", path.display())),
    }
    Ok(())
}

/// The line of one question. `started` is the clock when its turn began.
fn record(p: &Prompt, out: &Outcome, session: &Session, started: f64) -> Value {
    let mem = &session.engine.mem;
    let switches: Vec<Value> = out
        .switches
        .iter()
        .filter(|s| s.from.0 != s.to.0)
        .map(|s| {
            json!({
                "after": s.after, "from_bits": s.from.0, "bits": s.to.0, "units16": s.to.1,
                "waited_ms": s.waited_ms, "rebuild_ms": s.rebuild_ms, "after_end": s.after_end,
            })
        })
        .collect();
    json!({
        "id": p.id,
        "prompt_tokens": p.ids.len(),
        "tokens": out.tokens.iter().map(|t| t.id).collect::<Vec<_>>(),
        "bits": out.tokens.iter().map(|t| t.bits).collect::<Vec<_>>(),
        "units16": out.tokens.iter().map(|t| t.full_units).collect::<Vec<_>>(),
        "switches": switches,
        "end": out.end,
        "first_ms": out.tokens.first().map(|t| t.t_ms - started),
        // None in a fixed-precision run whose weights were already there.
        "final_ms": out.final_ms.filter(|&t| t >= started).map(|t| t - started),
        "ms": session.clock.ms() - started,
        "peak_dedicated_bytes": mem.peak_dedicated,
        "spill_bytes": mem.peak_spill,
        "valid": !mem.spilled(),
    })
}

pub fn run(a: &Args, clock: Clock) -> Result<()> {
    let prompts = read_prompts(Path::new(a.prompts.as_deref().context("eval needs --prompts")?))?;
    let path = PathBuf::from(a.out.as_deref().context("eval needs --out")?);
    let (rrq, dir) = engine::paths(&a.model, a.rrq.as_deref(), &a.models_path)?;
    if let Some(folder) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(folder)?;
    }
    // A scripted run never waits after the end for stages that no token will use.
    let stop_at_end = a.stop_at_end || !a.switch_at.is_empty();
    same_settings(
        &path,
        &json!({
            "model": a.model, "start": a.start, "final": a.last,
            "kv": if a.kv == Kv::Rebuild { "rebuild" } else { "keep" },
            "switch_at": a.switch_at, "stop_at_end": stop_at_end,
            "throttle_gbs": a.throttle.map(|t| t / 1e9),
            "io": if a.mode == rrq::Mode::Unbuffered { "unbuffered" } else { "buffered" },
            "max_new": a.max_new, "ctx": a.ctx,
        }),
    )?;
    let done = finished(&path)?;
    let mut pending = Vec::new();
    for p in &prompts {
        match done.get(&p.id) {
            Some(&n) => ensure!(n == p.ids.len(), "question {} in {} had another prompt", p.id, path.display()),
            None => pending.push(p),
        }
    }
    println!("{}: {} of {} questions are done", path.display(), prompts.len() - pending.len(), prompts.len());
    if pending.is_empty() {
        return Ok(());
    }

    let options = Options {
        start: a.start,
        last: a.last,
        kv: a.kv,
        mode: a.mode,
        throttle: a.throttle,
        switch_at: a.switch_at.clone(),
        stop_at_end,
        ctx: a.ctx,
        max_new: a.max_new,
        ..Options::default()
    };
    let fixed = a.start == a.last;
    let mut file: File = OpenOptions::new().create(true).append(true).open(&path)?;
    let mut kept: Option<Session> = None;
    for (n, p) in pending.iter().enumerate() {
        let started = clock.ms();
        let mut session = match kept.take() {
            Some(session) => session,
            None => Session::start(&rrq, &dir, options.clone(), clock, Log::default())?,
        };
        let out = session.generate(&p.ids, |_| Ok(true))?;
        // Tokens made while the loader had failed are at the wrong precision: leave the question undone.
        if let Some(error) = &out.error {
            bail!("question {}: the loader failed: {error}", p.id);
        }
        let line = record(p, &out, &session, started);
        file.write_all(format!("{line}\n").as_bytes())?;
        file.flush()?;
        println!(
            "{}/{} id {}: {} tokens ({}), {:.1} s{}",
            n + 1,
            pending.len(),
            p.id,
            out.tokens.len(),
            out.end,
            (clock.ms() - started) / 1e3,
            if session.engine.mem.spilled() { ", INVALID (spilled)" } else { "" }
        );
        if fixed {
            let mem = &mut session.engine.mem;
            (mem.peak_dedicated, mem.peak_shared, mem.peak_spill) = (0, 0, 0);
            kept = Some(session);
        }
        // Otherwise the session is dropped here, before the next question starts loading.
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("dumbinfer-eval-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        path
    }

    #[test]
    fn resuming_skips_valid_questions_and_drops_a_cut_off_line() {
        let path = scratch("resume.jsonl");
        assert!(finished(&path).unwrap().is_empty(), "no file yet");
        let whole = "{\"id\":0,\"prompt_tokens\":5,\"valid\":true}\n\
                     {\"id\":1,\"prompt_tokens\":6,\"valid\":false}\n\
                     {\"id\":2,\"prompt_tokens\":7,\"valid\":true}\n";
        std::fs::write(&path, format!("{whole}{{\"id\":3,\"prompt_to")).unwrap();
        let done = finished(&path).unwrap();
        assert_eq!(done, HashMap::from([(0, 5), (2, 7)]), "the invalid one and the cut one are done again");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), whole);
        std::fs::write(&path, "not json\n").unwrap();
        assert!(finished(&path).is_err(), "a whole line that is damaged is not skipped over");
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn other_settings_are_refused() {
        let out = scratch("settings.jsonl");
        let sidecar = scratch("settings.jsonl.settings.json");
        same_settings(&out, &json!({"start": 2})).unwrap();
        same_settings(&out, &json!({"start": 2})).unwrap();
        assert!(same_settings(&out, &json!({"start": 4})).is_err());
        std::fs::remove_file(sidecar).unwrap();
    }
}
