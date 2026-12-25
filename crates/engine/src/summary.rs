//! The readable end of a `run`.
use engine::cuda;
use engine::mem::gib;
use engine::progressive::{Outcome, Session, Switch, Token};

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    (n > 0).then(|| (v[(n - 1) / 2] + v[n / 2]) / 2.0)
}

fn weights(bits: u32, full_units: usize) -> String {
    if bits != 16 && full_units > 0 {
        format!("mixed {bits}/16-bit")
    } else {
        format!("{bits}-bit")
    }
}

fn kind(t: &Token) -> String {
    weights(t.bits, t.full_units)
}

/// Milliseconds between token `i - 1` and token `i`, for every `i` with no switch between them.
fn steady<'a>(out: &'a Outcome) -> impl Iterator<Item = (usize, f64)> + 'a {
    (1..out.tokens.len())
        .filter(|&i| !out.switches.iter().any(|s| s.after == i && !s.after_end))
        .map(|i| (i, out.tokens[i].t_ms - out.tokens[i - 1].t_ms))
}

/// The usual interval between tokens computed with the weights of token `i`, near it: decode slows
/// as the cache grows, so the median is over the nearest such intervals only.
fn usual(out: &Outcome, i: usize) -> Option<f64> {
    let like = kind(&out.tokens[i]);
    let mut near: Vec<(usize, f64)> = steady(out).filter(|&(j, _)| kind(&out.tokens[j]) == like).collect();
    near.sort_by_key(|&(j, _)| j.abs_diff(i));
    median(near.into_iter().take(32).map(|s| s.1).collect())
}

/// How much longer than usual the two tokens around a switch were apart: (gap, extra).
fn stall(out: &Outcome, s: &Switch) -> Option<(f64, Option<f64>)> {
    if s.after_end || s.after == 0 || s.after >= out.tokens.len() {
        return None;
    }
    let gap = out.tokens[s.after].t_ms - out.tokens[s.after - 1].t_ms;
    // Compared with the step after it, or if there is none like it, the step before.
    Some((gap, usual(out, s.after).or_else(|| usual(out, s.after - 1)).map(|u| gap - u)))
}

pub fn print(session: &Session, out: &Outcome, prompt_tokens: usize) {
    let process = session.clock.process_ms;
    let both = |ms: f64| format!("{ms:.0} ms from the start of main, {:.0} ms from process start", ms + process);
    let e = &session.engine;
    println!("prompt: {prompt_tokens} tokens, generated: {} (end: {})", out.tokens.len(), out.end);
    if let Some(first) = out.tokens.first() {
        println!("time to first token: {}", both(first.t_ms));
    }

    println!("tokens by the weights they were computed with (interval: median between such tokens):");
    let mut kinds: Vec<String> = Vec::new();
    for t in &out.tokens {
        if !kinds.contains(&kind(t)) {
            kinds.push(kind(t));
        }
    }
    for k in &kinds {
        let count = out.tokens.iter().filter(|t| &kind(t) == k).count();
        let mut line = format!("  {k:<16} {count:>5}");
        for (loading, label) in [(true, "while loading"), (false, "loader idle")] {
            let gaps: Vec<f64> = steady(out)
                .filter(|&(i, _)| &kind(&out.tokens[i]) == k && out.tokens[i].loading == loading)
                .map(|s| s.1)
                .collect();
            let n = gaps.len();
            if let Some(m) = median(gaps) {
                line += &format!("   {m:.2} ms {label} ({n} intervals)");
            }
        }
        println!("{line}");
    }

    let switches: Vec<&Switch> = out.switches.iter().filter(|s| s.from.0 != s.to.0).collect();
    if !switches.is_empty() {
        println!("switches:");
    }
    for s in switches {
        let what = if s.from.0 == 0 {
            format!("loaded {}", weights(s.to.0, s.to.1))
        } else {
            format!("{} -> {}", weights(s.from.0, s.from.1), weights(s.to.0, s.to.1))
        };
        let when = if s.after_end {
            "after the end".to_owned()
        } else if s.after == 0 {
            "before the first token".to_owned()
        } else {
            format!("after token {}", s.after)
        };
        let mut notes = Vec::new();
        if let Some((gap, extra)) = stall(out, s) {
            if let Some(extra) = extra {
                notes.push(format!("stall {extra:+.1} ms"));
            }
            notes.push(format!("gap {gap:.1} ms"));
        }
        if s.waited_ms >= 0.5 {
            notes.push(format!("waited {:.0} ms for the loader", s.waited_ms));
        }
        if let Some(ms) = s.rebuild_ms {
            notes.push(format!("rebuild {ms:.1} ms"));
        }
        let notes = if notes.is_empty() { String::new() } else { format!(": {}", notes.join(", ")) };
        println!("  {when}: {what}{notes}");
    }
    let swaps: Vec<&Switch> = out.switches.iter().filter(|s| s.from.0 == s.to.0 && !s.after_end).collect();
    if !swaps.is_empty() {
        let extra: Vec<f64> = swaps.iter().filter_map(|s| stall(out, s)?.1).collect();
        let worst = extra.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut line = format!("  units moved to 16-bit at {} boundaries", swaps.len());
        if let Some(m) = median(extra) {
            line += &format!(": extra delay median {m:.1} ms, largest {worst:.1} ms");
        }
        println!("{line}");
    }

    let last = session.options.last;
    match out.final_ms {
        Some(ms) => println!("time to {last}-bit: {}", both(ms)),
        None => println!("time to {last}-bit: not reached (the model is at {})",
                         weights(e.weights.bits(), e.weights.full_units())),
    }
    println!("total time: {}", both(out.total_ms));
    println!("device memory of weights and state: peak {:.2} GiB allocated, {:.2} GiB planned",
             gib(cuda::device_bytes().1), gib(session.planned_bytes));
    println!("{}", e.mem.report());
}
