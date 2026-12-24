"""Turns saved runs into Markdown tables. Every number comes from the run files."""
import json
import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/phase0/runs"


def load(folder):
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in (RUNS / folder).glob("*.json")]

    def key(r):
        n = r["config"]
        if n.startswith("fixed"):
            return (0, -int(n.split("-")[1]))
        s, k, kv = n.split("-")
        return (1, int(s), int(k[1:]), kv != "rebuild")
    return {r["config"]: r for r in sorted(runs, key=key)}


def paired(a, b, draws=10000, seed=0):
    """Accuracy of a minus b in points, with a 95% bootstrap interval over questions."""
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return 100 * d.mean(), 100 * lo, 100 * hi


def fmt(t):
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


def table(folder, ref):
    """ref is a config in the same folder, or "other-folder/config" (cut to the same questions)."""
    runs = load(folder)
    if "/" in ref:
        other, ref = ref.split("/")
        full = load(other)[ref]
        n = len(next(iter(runs.values()))["correct"])
        ok = full["correct"][:n]
        cut = {**full, "correct": ok, "accuracy": sum(ok) / n, "unfinished": "-"}
        runs = {ref: cut, **runs}
    r = runs[ref]["correct"]
    out = [f"| Config | Accuracy | Difference from {ref} (points, 95% interval) | Fixed / broken | Unfinished |",
           "|---|---|---|---|---|"]
    for name, x in runs.items():
        c = x["correct"]
        assert len(c) == len(r)
        won, lost = sum(p and not q for p, q in zip(c, r)), sum(q and not p for p, q in zip(c, r))
        diff = "reference" if name == ref else fmt(paired(c, r))
        out.append(f"| {name} | {100 * x['accuracy']:.2f}% | {diff} | {won} / {lost} | {x['unfinished']} |")
    kv = [n for n in runs if n.endswith("-rebuild") and n.replace("rebuild", "keep") in runs]
    if kv:
        out += ["", "| Start and N | keep minus rebuild (points, 95% interval) |", "|---|---|"]
        for n in kv:
            other = runs[n.replace("rebuild", "keep")]["correct"]
            out.append(f"| {n.removesuffix('-rebuild')} | {fmt(paired(other, runs[n]['correct']))} |")
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for arg in sys.argv[1:]:
        folder, ref = arg.split("=")
        n = len(next(iter(load(folder).values()))["correct"])
        print(f"### {folder} ({n} questions)\n\n{table(folder, ref)}\n")
