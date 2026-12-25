"""Markdown tables from the runs of bench.py. Every number comes from the run files.

    python python/phase4/bench_report.py [--out results/phase4/bench]

A run that is invalid (spill, loader error) or a "cold" run that was not cold is listed as a warning
and left out of the numbers.
"""
import argparse
import json
import pathlib
import statistics
import sys

import numpy as np

from phase4.bench import CONDITIONS, ENGINE_CONFIGS, LLAMA_QUANTS, OUT, run_name
from phase4.common import MODELS

ORDER = ENGINE_CONFIGS + list(LLAMA_QUANTS)
ROUNDS = 5
# Below this many runs of a config, nothing is said about whether the spreads are apart.
ENOUGH = 3
GIB = 1 << 30


def spread(values):
    """median, min, max and interquartile range, or None if there is nothing."""
    v = [x for x in values if x is not None]
    if not v:
        return None
    q1, q3 = np.percentile(v, [25, 75])
    return {"median": statistics.median(v), "min": min(v), "max": max(v), "iqr": float(q3 - q1), "n": len(v)}


def cell(s, digits=0):
    if s is None:
        return "-"
    return f"{s['median']:.{digits}f} ({s['min']:.{digits}f}-{s['max']:.{digits}f}, IQR {s['iqr']:.{digits}f})"


def usable(run):
    return run["valid"] and not run["not_cold"]


def load(folder):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((folder / "runs").glob("*.json"))]


# name -> (heading, value of a run, digits)
MEASURES = {
    "ttft_main": ("First token, from main (ms)", lambda r: r.get("ttft_main_ms"), 0),
    "ttft_process": ("First token, from process start (ms)", lambda r: r.get("ttft_process_ms"), 0),
    "ttft_parent": ("First token, parent clock (ms)", lambda r: r.get("parent_first_byte_ms"), 0),
    "tokens": ("256 tokens, from process start (ms)", lambda r: r.get("tokens_process_ms"), 0),
    "final": ("Final precision, from process start (ms)", lambda r: r.get("final_process_ms"), 0),
    "vram": ("Peak dedicated VRAM (GiB)",
             lambda r: r["peak_dedicated_bytes"] / GIB if "peak_dedicated_bytes" in r else None, 2),
    "read": ("Read speed (GB/s)", lambda r: r.get("read_gbs"), 2),
}
# What a winner is named for. Across engines only the parent's clock measures both the same way.
CONTESTS = [
    ("First token (process start, from the log)", MEASURES["ttft_process"][1], False, False),
    ("First token (parent clock; includes llama.cpp)", MEASURES["ttft_parent"][1], True, False),
    ("256 tokens (our log; llama.cpp: last output byte by the parent clock)",
     lambda r: r.get("tokens_process_ms", r.get("parent_last_byte_ms")), True, False),
    ("Final precision", MEASURES["final"][1], False, True),
    ("Lowest peak VRAM", MEASURES["vram"][1], False, False),
]


def ordered(groups):
    return sorted(groups, key=lambda c: ORDER.index(c))


def measure_table(groups):
    names = [n for n in ordered(groups) if n not in LLAMA_QUANTS]
    if not names:
        return []
    out = ["| Config | Final | n | " + " | ".join(m[0] for m in MEASURES.values()) + " |",
           "|---|---|---|" + "---|" * len(MEASURES)]
    for name in names:
        runs = groups[name]
        cells = [cell(spread(get(r) for r in runs), digits) for _, get, digits in MEASURES.values()]
        out.append(f"| {name} | {runs[0]['final_bits']}-bit | {len(runs)} | " + " | ".join(cells) + " |")
    return out + [""]


def llama_table(groups):
    names = [n for n in ordered(groups) if n in LLAMA_QUANTS]
    if not names:
        return []
    columns = [("First output byte, parent (ms)", lambda r: r["parent_first_byte_ms"]),
               ("Last output byte, parent (ms)", lambda r: r["parent_last_byte_ms"]),
               ("Exit, parent (ms)", lambda r: r["parent_exit_ms"]),
               ("llama.cpp model load window (ms)", lambda r: r.get("model_load_ms"))]
    columns += [(f"llama.cpp {k.replace('_', ' ')} (ms)", lambda r, k=k: r["llama_timings"].get(f"{k}_ms"))
                for k in ("load", "prompt_eval", "eval", "total")]
    out = ["| llama.cpp config | n | " + " | ".join(c[0] for c in columns) + " |", "|---|---|" + "---|" * len(columns)]
    for name in names:
        runs = groups[name]
        out.append(f"| {name} | {len(runs)} | " + " | ".join(cell(spread(get(r) for r in runs)) for _, get in columns)
                   + " |")
    return out + [""]


def stage_table(groups):
    names = [n for n in ordered(groups) if n not in LLAMA_QUANTS]
    if not names:
        return []
    stages = ["2-bit", "4-bit", "8-bit", "mixed", "16-bit"]
    out = ["Median tokens computed at each stage:", "",
           f"| Config | {' | '.join(stages)} |", "|---|" + "---|" * len(stages)]
    for name in names:
        counts = [f"{statistics.median(r['tokens_per_stage'].get(s, 0) for r in groups[name]):g}" for s in stages]
        out.append(f"| {name} | " + " | ".join(counts) + " |")
    return out + [""]


def stall_table(groups):
    rows = []
    for name in ordered(groups):
        kinds = {}
        for r in groups[name]:
            for s in r.get("switches", []):
                if s["from_bits"] and not s["after_end"] and s["after"]:
                    kinds.setdefault(f"{s['from_bits']} -> {s['bits']}", []).append(s)
        for what, found in kinds.items():
            rows.append(f"| {name} | {what} | {len(found)} | {statistics.median(s['after'] for s in found):g} | "
                        f"{cell(spread(s['stall_ms'] for s in found), 1)} | "
                        f"{cell(spread(s['rebuild_ms'] for s in found), 1)} |")
        swaps = [r["unit_swaps"] for r in groups[name] if r.get("unit_swaps", {}).get("count")]
        if swaps:
            rows.append(f"| {name} | single units to 16-bit | {statistics.median(s['count'] for s in swaps):g} a run | "
                        f"- | largest per run: {cell(spread(s['max_stall_ms'] for s in swaps), 1)} | - |")
    if not rows:
        return []
    return ["Stall at each switch (time between the two tokens around it, less the usual time):", "",
            "| Config | Switch | Times | After token (median) | Stall (ms) | of which KV rebuild (ms) |",
            "|---|---|---|---|---|---|", *rows, ""]


def winner(groups, get, names):
    """The config with the lowest median, and whether its slowest run beat everyone's fastest."""
    found = {n: s for n in names if (s := spread(get(r) for r in groups[n]))}
    if not found:
        return None
    best = min(found, key=lambda n: found[n]["median"])
    others = [s["min"] for n, s in found.items() if n != best]
    if min(s["n"] for s in found.values()) < ENOUGH:
        return best, found[best], None
    return best, found[best], bool(others) and found[best]["max"] < min(others)


def verdicts(groups):
    """Who wins on each measure, and how direct 4-bit and 8-bit loading compare with progressive."""
    out = []
    for label, get, with_llama, same_final in CONTESTS:
        names = [n for n in ordered(groups) if with_llama or n not in LLAMA_QUANTS]
        if same_final:
            finals = {n: groups[n][0]["final_bits"] for n in names}
            top = max(finals.values(), default=0)
            names = [n for n in names if finals[n] == top]
            label = f"{label} ({top}-bit, among the configs that end there)"
        w = winner(groups, get, names)
        if w is None or len(names) < 2:
            continue
        best, s, clear = w
        note = {True: "every run beat every run of the others", False: "not clear of the spread of the others",
                None: "too few runs to judge the spread"}[clear]
        digits = 2 if "VRAM" in label else 0
        unit = "GiB" if "VRAM" in label else "ms"
        out.append(f"- {label}: **{best}**, median {s['median']:.{digits}f} {unit} ({note}).")

    progressive = [n for n in ordered(groups) if n.startswith("prog-")]
    for label, key in (("first token", "ttft_process"), ("256 tokens", "tokens")):
        get = MEASURES[key][1]
        best = winner(groups, get, progressive)
        if best is None:
            continue
        name, s, _ = best
        for direct in ("direct-4", "direct-8", "direct-16"):
            if direct not in groups or not (d := spread(get(r) for r in groups[direct])):
                continue
            gap = d["median"] - s["median"]
            apart = d["max"] < s["min"] or s["max"] < d["min"]
            if min(d["n"], s["n"]) < ENOUGH:
                note = "too few runs to judge the spread"
            else:
                note = "no overlap between their runs" if apart else "their runs overlap"
            verb = "BEATS" if gap < 0 else "loses to"
            out.append(f"- {label}: {direct} {verb} the best progressive config ({name}) by {abs(gap):.0f} ms "
                       f"({note}); it is at {direct.split('-')[1]}-bit from the first token, {name} ends at "
                       f"{groups[name][0]['final_bits']}-bit.")
    return out


def warnings(runs):
    out = []
    for r in runs:
        what = run_name(r["model"], r["config"], r["condition"], r["round"])
        if not r["valid"]:
            out.append(f"- INVALID (spill or error), left out: {what}")
        if r["not_cold"]:
            out.append(f"- NOT COLD ({r['read_gbs']:.2f} GB/s can only come from RAM), left out: {what}")
    return out


def report(runs, system=None, skipped=()):
    out = ["# Speed results", ""]
    if system:
        speed = system["read_speed"]
        out += [f"GPU {system['gpu']['name']}, driver {system['gpu']['driver']}. Weight files on "
                f"{system['drive_of_rrq_files']}, originals on {system['drive_of_models']}.",
                "Sequential read, unbuffered (GB/s): "
                + ", ".join(f"{k} {v:.2f}" for k, v in speed["unbuffered_gbs"].items()) + ".",
                f"From the file cache: {speed['buffered_cached_gbs']:.2f} GB/s. A cold run that read faster than "
                f"{speed['not_cold_above_gbs']:.2f} GB/s is marked not cold.", ""]
    out += ["Cells are median (min-max, IQR).", ""]
    bad = warnings(runs)
    out += ["## Warnings", "", *(bad or ["None: every run was valid, and every cold run was cold by the rule."])]
    out += [f"- left out of the plan: {s}" for s in skipped]
    models = sorted({r["model"] for r in runs}, key=lambda m: MODELS.index(m) if m in MODELS else len(MODELS))
    for model in models:
        for condition in CONDITIONS:
            here = [r for r in runs if r["model"] == model and r["condition"] == condition]
            if not here:
                continue
            groups = {}
            for r in filter(usable, here):
                groups.setdefault(r["config"], []).append(r)
            out += ["", f"## {model}, {condition}", ""]
            few = [f"{n} ({len(g)})" for n, g in groups.items() if len(g) < ROUNDS]
            if few:
                out += [f"Warning: fewer than {ROUNDS} usable runs: {', '.join(few)}.", ""]
            out += measure_table(groups) + llama_table(groups) + stage_table(groups) + stall_table(groups)
            found = verdicts(groups)
            if found:
                out += ["Which wins:", "", *found]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()
    runs = load(a.out)
    if not runs:
        raise SystemExit(f"no runs in {a.out / 'runs'}")
    read = lambda name, default: (json.loads((a.out / name).read_text(encoding="utf-8"))
                                  if (a.out / name).exists() else default)
    sys.stdout.reconfigure(encoding="utf-8")
    print(report(runs, read("system.json", None), read("skipped.json", [])), end="")


if __name__ == "__main__":
    main()
