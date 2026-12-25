"""GSM8K on the real engine (`dumbinfer eval`): makes the prompts, runs the configs, prints the tables.

    python python/phase4/gsm8k_eval.py run --model Qwen2.5-3B-Instruct
    python python/phase4/gsm8k_eval.py report

A config is named after what it does; F is the model's final stage (8 for the 7B, else 16):
  fixed-B               every token at B bits; fixed-F is the reference
  S-natural-KV          start at S bits, move up when stages arrive; KV is rebuild or keep
  S-nN-KV               start at S bits, move to F after N tokens (the Phase 0 configs)
  S-steps-KV            start at S bits, then 4-bit, 8-bit and F after the counts in STEPS
Every run resumes: questions already in its output file are not run again.
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys

from phase0.report import fmt, paired
from phase4.common import MODELS, MODELS_PATH, ROOT, binary, final_bits, rrq_path
from progq import gsm8k

QUESTIONS = 500                       # the first 500 test questions, as in Phase 0
OUT = ROOT / "results/phase4/eval"
STEPS = {4: 10, 8: 20, 16: 30}        # tokens emitted before each precision in the "steps" configs
DEFAULT_CONFIGS = ["fixed-F", "2-natural-rebuild", "4-natural-rebuild", "2-natural-keep", "2-n10-rebuild",
                   "2-steps-rebuild"]
STAGES = ["2-bit", "4-bit", "8-bit", "mixed", "16-bit"]


def engine_args(name, final):
    """The `dumbinfer eval` arguments of a config."""
    if m := re.fullmatch(r"fixed-(2|4|8|16|F)", name):
        return ["--bits", str(final if m[1] == "F" else int(m[1]))]
    m = re.fullmatch(r"(2|4|8)-(natural|steps|n\d+)-(rebuild|keep)", name)
    if not m or int(m[1]) >= final:
        raise SystemExit(f"unknown config {name!r} for a final stage of {final}-bit")
    start, how, kv = int(m[1]), m[2], m[3]
    args = ["--start", str(start), "--final", str(final), "--kv", kv]
    if how == "steps":
        script = [f"{b}:{n}" for b, n in STEPS.items() if start < b <= final]
        args += ["--switch-at", ",".join(script)]
    elif how != "natural":
        args += ["--switch-at", f"{final}:{how[1:]}"]
    return args


def prompts_path(model, questions):
    return ROOT / "data/phase4" / f"{model}-gsm8k-{questions}.jsonl"


def make_prompts(model, questions, models_path):
    path = prompts_path(model, questions)
    if not path.exists():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(pathlib.Path(models_path) / model)
        data = gsm8k.load(ROOT / "data/gsm8k_test.jsonl", questions)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for i, d in enumerate(data):
                f.write(json.dumps({"id": i, "ids": gsm8k.prompt_ids(tok, d["question"])}) + "\n")
        tmp.replace(path)
    return path


def load_records(path):
    """The last record of every question. A line cut off by a kill is left out."""
    records = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n"):
                r = json.loads(line)
                records[r["id"]] = r
    return records


def score(records, gold, decode):
    """id -> whether the answer is right."""
    return {i: gsm8k.correct(decode(r["tokens"]), gold[i]) for i, r in records.items()}


def stage_counts(record):
    """How many tokens of one answer each stage computed. "mixed" is some units already at 16-bit."""
    counts = dict.fromkeys(STAGES, 0)
    for bits, units in zip(record["bits"], record["units16"]):
        counts["mixed" if bits != 16 and units else f"{bits}-bit"] += 1
    return counts


def tables(runs, reference, gold, decode):
    """runs: name -> records. Markdown tables, every config compared with `reference` on the
    questions both have answered."""
    right = {name: score(r, gold, decode) for name, r in runs.items()}
    ref = right.get(reference)
    out = [f"| Config | Questions | Accuracy | Difference from {reference} (points, 95% interval) | "
           "Fixed / broken | Unfinished | Invalid |", "|---|---|---|---|---|---|---|"]
    for name, records in runs.items():
        ok = right[name]
        both = sorted(set(ok) & set(ref or {}))
        if name == reference:
            diff, moved = "reference", "-"
        elif both:
            a, b = [ok[i] for i in both], [ref[i] for i in both]
            diff = fmt(paired(a, b)) + ("" if len(both) == len(ok) else f" on {len(both)}")
            moved = f"{sum(x and not y for x, y in zip(a, b))} / {sum(y and not x for x, y in zip(a, b))}"
        else:
            diff, moved = "no reference", "-"
        unfinished = sum(r["end"] != "eos" for r in records.values())
        invalid = sum(not r["valid"] for r in records.values())
        out.append(f"| {name} | {len(ok)} | {100 * sum(ok.values()) / len(ok):.2f}% | {diff} | {moved} | "
                   f"{unfinished} | {invalid} |")
    out += ["", "Mean tokens per answer by the stage that computed them:", "",
            f"| Config | {' | '.join(STAGES)} | All |", "|---|" + "---|" * (len(STAGES) + 1)]
    for name, records in runs.items():
        counts = [stage_counts(r) for r in records.values()]
        means = [sum(c[s] for c in counts) / len(counts) for s in STAGES]
        out.append(f"| {name} | " + " | ".join(f"{m:.1f}" for m in means) + f" | {sum(means):.1f} |")
    return "\n".join(out)


def report(models, out, models_path):
    from transformers import AutoTokenizer
    gold = [d["gold"] for d in gsm8k.load(ROOT / "data/gsm8k_test.jsonl")]
    for model in models:
        files = sorted((out / model).glob("*.jsonl"))
        runs = {p.stem: load_records(p) for p in files}
        runs = {name: r for name, r in runs.items() if r}
        if not runs:
            continue
        tok = AutoTokenizer.from_pretrained(pathlib.Path(models_path) / model)
        decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
        reference = f"fixed-{final_bits(model)}"
        names = sorted(runs, key=lambda n: (n != reference, n))
        print(f"### {model}\n\n{tables({n: runs[n] for n in names}, reference, gold, decode)}\n")
        print("Settings of each config:\n")
        for n in names:
            side = out / model / f"{n}.jsonl.settings.json"
            print(f"- {n}: `{side.read_text(encoding='utf-8') if side.exists() else 'not recorded'}`")
        print()


def run(a):
    exe = binary("dumbinfer")
    failed = []
    for model in a.model:
        final = final_bits(model)
        prompts = make_prompts(model, a.questions, a.models_path)
        for name in a.configs:
            args = engine_args(name, final)
            label = f"fixed-{final}" if name == "fixed-F" else name
            if a.throttle and not name.startswith("fixed"):
                label += f"@{a.throttle:g}GBs"
                args += ["--throttle", str(a.throttle)]
            cmd = [str(exe), "eval", "--model", model, *args, "--max-new", str(a.max_new),
                   "--prompts", str(prompts), "--out", str(a.out / model / f"{label}.jsonl"),
                   "--rrq", str(rrq_path(model)), "--models-path", a.models_path]
            if a.stop_at_end:
                cmd.append("--stop-at-end")
            print(f"== {model} {label}", flush=True)
            if subprocess.run(cmd, cwd=ROOT).returncode:
                failed.append(f"{model} {label}")
    report(a.model, a.out, a.models_path)
    if failed:
        raise SystemExit("these stopped with an error; run again to go on: " + ", ".join(failed))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prompts", "run", "report"])
    ap.add_argument("--model", nargs="+", default=MODELS)
    ap.add_argument("--models-path", default=MODELS_PATH)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--questions", type=int, default=QUESTIONS)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--throttle", type=float, help="GB/s, for the configs that are not fixed")
    ap.add_argument("--stop-at-end", action="store_true",
                    help="give up loading when an answer ends (scripted configs always do); the tokens are the same")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()
    a.out = a.out.resolve()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.command == "prompts":
        for model in a.model:
            print(make_prompts(model, a.questions, a.models_path))
    elif a.command == "run":
        run(a)
    else:
        report(a.model, a.out, a.models_path)


if __name__ == "__main__":
    main()
