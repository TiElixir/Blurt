"""The speed benchmark: every run is a new process, saved as one JSON file; finished runs are skipped,
so it can be stopped and started again. Runs are interleaved: round 1 of every config and condition,
then round 2, and so on.

    python python/phase4/bench.py --list      what would run, and what is left out and why
    python python/phase4/bench.py             5 rounds
    python python/phase4/bench_report.py      the tables

Disk conditions, which are about the weight files only (program, DLLs and tokenizer stay cached):
  cold     the weight files are dropped from the file cache first; our engine also reads unbuffered
  warm     the weight files are read into the cache first; our engine reads buffered
  t0.5, t0.125   unbuffered and throttled to that many GB/s (our engine only)

Times: "main" is from the top of the engine's main, "process" from the creation of the process (log),
"parent" from this script's clock just before it started the process to what arrived on its stdout.
"""
import argparse
import datetime
import json
import pathlib
import re
import statistics
import subprocess
import tempfile
import threading
import time

from phase4 import filecache, purge_standby
from phase4.common import MODELS, MODELS_PATH, ROOT, binary, final_bits, rrq_path, write_json

OUT = ROOT / "results/phase4/bench"
TOKENS = 256
CTX = 4096
# 107 tokens with the chat template around it (Qwen2.5).
PROMPT = ("You are helping a friend who has just moved into a flat with a small balcony that gets sun only in the "
          "morning. They would like to grow some herbs and a few vegetables there, but they have never gardened "
          "before. Explain which plants are likely to do well, what containers and soil they should buy, how often "
          "to water, and which mistakes beginners usually make in the first month.")
# What `dumbinfer run` wraps a prompt in (crates/engine/src/text.rs).
CHAT = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")
THROTTLES = {"t0.5": 0.5, "t0.125": 0.125}
CONDITIONS = ["cold", "warm", *THROTTLES]
ENGINE_CONFIGS = ["prog-2-rebuild", "prog-2-keep", "prog-4-rebuild", "direct-4", "direct-8", "direct-16"]
LLAMA_QUANTS = {"llama-F16": ["f16", "fp16"], "llama-Q8_0": ["q8_0"], "llama-Q4_K_M": ["q4_k_m"]}
COLD_MARGIN = 1.15
# A read pass at least this large is checked for speed on its own, besides the whole run.
BIG_PART = 256 << 20


# ---------------------------------------------------------------------------- what to run

def engine_args(config, model):
    """The `dumbinfer run` arguments of a config."""
    if config.startswith("direct-"):
        return ["--bits", config.split("-")[1]]
    _, start, kv = config.split("-")
    return ["--start", start, "--final", str(final_bits(model)), "--kv", kv]


def find_gguf(folder, model, config):
    keys = LLAMA_QUANTS[config]
    for p in sorted(pathlib.Path(folder).glob("*.gguf")):
        name = p.name.lower()
        if model.lower() in name and any(k in name for k in keys):
            return p
    return None


def make_plan(models, configs, conditions, gguf_dir, vram_bytes):
    """The (model, config, condition) triples of one round, and the reasons for what is left out."""
    plan, skipped = [], []
    for model in models:
        for config in ENGINE_CONFIGS:
            if configs and config not in configs:
                continue
            if config == "direct-16" and final_bits(model) != 16:
                skipped.append(f"{model} {config}: the 16-bit weights (15.2 GB) do not fit in 12 GB of VRAM")
                continue
            plan += [(model, config, c) for c in conditions]
        if not gguf_dir:
            continue
        for config in LLAMA_QUANTS:
            if configs and config not in configs:
                continue
            gguf = find_gguf(gguf_dir, model, config)
            if gguf is None:
                skipped.append(f"{model} {config}: no such .gguf file in {gguf_dir}")
            elif gguf.stat().st_size + (1 << 30) > vram_bytes:
                skipped.append(f"{model} {config}: {gguf.stat().st_size / 1e9:.1f} GB does not fit in VRAM "
                               "with all layers on the GPU")
            else:
                plan += [(model, config, c) for c in conditions if c not in THROTTLES]
                if any(c in THROTTLES for c in conditions):
                    skipped.append(f"{model} {config} throttled: llama.cpp has no read throttle, and limiting it "
                                   "from outside would not be the same limit on the same kind of read")
    return plan, skipped


def run_name(model, config, condition, round_):
    return f"{model}__{config}__{condition}__r{round_}.json"


def pending(plan, rounds, folder):
    """(model, config, condition, round) of the runs with no file yet, in the order to run them."""
    return [(*item, r) for r in range(1, rounds + 1) for item in plan
            if not (folder / run_name(*item, r)).exists()]


# ---------------------------------------------------------------------------- the machine

def nvidia_smi():
    fields = ["name", "driver_version", "memory.total", "memory.free", "memory.used", "utilization.gpu"]
    out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.splitlines()[0].split(", ")
    return {"name": out[0], "driver": out[1], "total_mib": int(out[2]), "free_mib": int(out[3]),
            "used_mib": int(out[4]), "util_percent": int(out[5])}


def wait_for_gpu(min_free_mib, max_util, retries, wait):
    """The GPU's state once it is idle enough, or None if it did not become so."""
    for attempt in range(retries + 1):
        gpu = nvidia_smi()
        if gpu["free_mib"] >= min_free_mib and gpu["util_percent"] <= max_util:
            return gpu
        print(f"  GPU busy or short of VRAM: {gpu['free_mib']} MiB free, {gpu['util_percent']}% in use"
              f"{f'; again in {wait} s' if attempt < retries else ''}", flush=True)
        if attempt < retries:
            time.sleep(wait)
    return None


def drive_model(path):
    letter = pathlib.Path(path).resolve().drive[0]
    command = f"(Get-Partition -DriveLetter {letter} | Get-Disk).FriendlyName"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True)
    return f"{letter}: {out.stdout.strip() or 'unknown'}"


def readspeed(path, stage, mode, repeat):
    cmd = [str(binary("readspeed")), str(path), "--stage", str(stage), "--mode", mode, "--repeat", str(repeat)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return [float(line.split(": ")[1].split()[0]) for line in out.splitlines() if line.startswith(mode)]


def cold_threshold(disk_gbs, cached_gbs):
    """Above this a "cold" read can only have come from RAM: 15% over the fastest read measured from
    the disk. The speed from the file cache has to be above it, or speed could show nothing."""
    threshold = COLD_MARGIN * disk_gbs
    if cached_gbs <= threshold:
        raise SystemExit(f"cached reads ({cached_gbs} GB/s) are not clearly faster than the disk ({disk_gbs} GB/s): "
                         "speed cannot tell a cold run from a warm one")
    return threshold


def measure_drive(models):
    """Sequential read speed with the readspeed binary: unbuffered for stages 0 and 2 of every file, and
    from the file cache for one of them."""
    disk, fastest = {}, 0
    for model in models:
        for stage in (0, 2):
            speeds = readspeed(rrq_path(model), stage, "unbuffered", 3)
            disk[f"{model} stage {stage}"] = statistics.median(speeds)
            fastest = max(fastest, *speeds)
    first = rrq_path(models[0])
    filecache.evict(first)
    buffered = readspeed(first, 2, "buffered", 4)
    cached = statistics.median(buffered[1:])
    return {"unbuffered_gbs": disk, "unbuffered_fastest_gbs": fastest,
            "buffered_after_eviction_gbs": buffered[0], "buffered_cached_gbs": cached,
            "not_cold_above_gbs": cold_threshold(fastest, cached)}


def system_info(folder, models, models_path):
    """Measured once per results folder; a later start only checks that the machine is the same."""
    path = folder / "system.json"
    gpu = nvidia_smi()
    if path.exists():
        info = json.loads(path.read_text(encoding="utf-8"))
        if (info["gpu"]["name"], info["gpu"]["driver"]) != (gpu["name"], gpu["driver"]):
            raise SystemExit(f"{path} is from another GPU or driver; use another --out")
        return info
    print("measuring the drive with readspeed ...", flush=True)
    info = {
        "measured_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "gpu": gpu,
        "drive_of_rrq_files": drive_model(ROOT / "data/rrq"),
        "drive_of_models": drive_model(models_path),
        "read_speed": measure_drive(models),
        "prompt": PROMPT,
        "tokens": TOKENS,
        "ctx": CTX,
    }
    write_json(path, info)
    return info


# ---------------------------------------------------------------------------- one run

def measure(cmd, errors, timeout):
    """Runs a program, timing with this process's clock what comes out of its stdout."""
    with open(errors, "wb") as err:
        start = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0, cwd=ROOT)
        timer = threading.Timer(timeout, p.kill)
        timer.start()
        first = last = None
        text = bytearray()
        try:
            while chunk := p.stdout.read(65536):
                last = time.perf_counter()
                first = first or last
                text += chunk
            p.wait()
            end = time.perf_counter()
        finally:
            timer.cancel()
            if p.poll() is None:
                p.kill()
    ms = lambda t: None if t is None else (t - start) * 1e3
    return {"code": p.returncode, "first_byte_ms": ms(first), "last_byte_ms": ms(last), "exit_ms": ms(end),
            "stdout": text.decode("utf-8", "replace"),
            "stderr": pathlib.Path(errors).read_text(encoding="utf-8", errors="replace")}


def kind(bits, units16):
    return "mixed" if bits != 16 and units16 else f"{bits}-bit"


def switch_stalls(times, kinds, events):
    """How much longer than usual the two tokens around each switch were apart, as summary.rs works it
    out: `events` are the switch and swap events; "usual" is the median of the 32 nearest intervals
    with the same weights and no switch in them."""
    busy = {e["after_tokens"] for e in events if not e["after_end"]}
    steady = [i for i in range(1, len(times)) if i not in busy]

    def usual(i):
        near = sorted((j for j in steady if kinds[j] == kinds[i]), key=lambda j: abs(j - i))[:32]
        return statistics.median(times[j] - times[j - 1] for j in near) if near else None

    out = []
    for e in events:
        n, gap, stall = e["after_tokens"], None, None
        if not e["after_end"] and 0 < n < len(times):
            gap = times[n] - times[n - 1]
            base = usual(n)
            if base is None:
                base = usual(n - 1)
            stall = None if base is None else gap - base
        out.append({"gap_ms": gap, "stall_ms": stall})
    return out


def parse_log(lines):
    """One run of `dumbinfer run --log` (docs/LOG.md) as a record."""
    events = [json.loads(line) for line in lines if line.strip()]
    named = lambda *n: [e for e in events if e["event"] in n]
    start, end = named("start")[0], named("end")[0]
    tokens = named("token")
    times = [e["t_ms"] for e in tokens]
    kinds = [kind(e["bits"], e["units16"]) for e in tokens]
    process = start["process_ms_at_main"]
    moves = named("switch", "swap")
    stalls = switch_stalls(times, kinds, moves)
    rebuilds = {e["after_tokens"]: e["ms"] for e in named("rebuild")}
    switches = [{"after": e["after_tokens"], "from_bits": e["from_bits"], "bits": e["bits"],
                 "after_end": e["after_end"], "waited_ms": e["waited_ms"],
                 "rebuild_ms": rebuilds.get(e["after_tokens"]), **s}
                for e, s in zip(moves, stalls) if e["event"] == "switch"]
    unit_extra = [s["stall_ms"] for e, s in zip(moves, stalls) if e["event"] == "swap" and s["stall_ms"] is not None]
    parts = [{"part": e.get("bits", f"unit {e.get('unit')}"), "file_bytes": e["file_bytes"], "io_ms": e["io_ms"],
              "read_ms": e["read_ms"], "ready_ms": e["t_ms"]} for e in named("stage_ready", "unit_ready")]
    final = named("final")
    final_ms = final[0]["t_ms"] if final else None
    plus = lambda ms: None if ms is None else ms + process
    return {
        "process_ms_at_main": process,
        "prompt_tokens": named("prompt")[0]["tokens"],
        "prompt_ready_ms": named("prompt")[0]["t_ms"],
        "token_ids": [e["id"] for e in tokens],
        "token_ms": times,
        "token_bits": [e["bits"] for e in tokens],
        "token_units16": [e["units16"] for e in tokens],
        "tokens_per_stage": {k: kinds.count(k) for k in dict.fromkeys(kinds)},
        "ttft_main_ms": times[0],
        "ttft_process_ms": plus(times[0]),
        "tokens_main_ms": times[-1],
        "tokens_process_ms": plus(times[-1]),
        "final_main_ms": final_ms,
        "final_process_ms": plus(final_ms),
        "end_main_ms": end["t_ms"],
        "switches": switches,
        "unit_swaps": {"count": len(unit_extra),
                       "median_stall_ms": statistics.median(unit_extra) if unit_extra else None,
                       "max_stall_ms": max(unit_extra, default=None)},
        "peak_dedicated_bytes": end["peak_dedicated_bytes"],
        "peak_allocated_bytes": end["peak_allocated_bytes"],
        "spill_bytes": end["spill_bytes"],
        "valid": end["valid"] and not named("error"),
        "file_bytes": end["file_bytes"],
        "io_ms": end["io_ms"],
        "read_gbs": end["file_bytes"] / end["io_ms"] / 1e6 if end["io_ms"] else None,
        "parts": parts,
    }


def not_cold(record, threshold_gbs):
    """A cold run whose reading was faster than the disk can be, as a whole or in one large pass."""
    # llama.cpp's read_gbs is only a lower bound, so for it this can only show that a run was not cold,
    # never that it was.
    speeds = [record["read_gbs"]] + [p["file_bytes"] / p["io_ms"] / 1e6 for p in record.get("parts", [])
                                     if p["file_bytes"] >= BIG_PART and p["io_ms"]]
    return any(s is not None and s > threshold_gbs for s in speeds)


def prepare_files(files, condition, purge):
    if condition == "warm":
        for f in files:
            filecache.warm(f)
    else:
        for f in files:
            filecache.evict(f)
        if purge and condition == "cold":
            purge_standby.request()


def run_engine(a, model, config, condition, tmp):
    models = pathlib.Path(a.models_path) / model
    # Whatever the config reads of these, the others are only extra pages in the cache.
    weights = [rrq_path(model)]
    if config == "direct-16" or (config.startswith("prog") and final_bits(model) == 16):
        weights += sorted(models.glob("*.safetensors"))
    log = tmp / "run.jsonl"
    log.unlink(missing_ok=True)
    cmd = [str(binary("dumbinfer")), "run", "--model", model, *engine_args(config, model),
           "--io", "buffered" if condition == "warm" else "unbuffered",
           "--max-new", str(TOKENS), "--ctx", str(CTX), "--ignore-eos", "--prompt", PROMPT, "--log", str(log),
           "--rrq", str(rrq_path(model)), "--models-path", a.models_path]
    if condition in THROTTLES:
        cmd += ["--throttle", str(THROTTLES[condition])]
    filecache.warm(models / "tokenizer.json")
    prepare_files(weights, condition, a.purge_helper)
    got = measure(cmd, tmp / "stderr.txt", a.timeout)
    if got["code"]:
        raise RuntimeError(f"exit code {got['code']}: {got['stderr'].strip()[-2000:]}")
    record = parse_log(log.read_text(encoding="utf-8").splitlines())
    if len(record["token_ms"]) != TOKENS:
        raise RuntimeError(f"{len(record['token_ms'])} tokens instead of {TOKENS}")
    record |= {"engine": "dumbinfer", "final_bits": int(config.split("-")[1]) if config.startswith("direct")
               else final_bits(model), "parent_first_byte_ms": got["first_byte_ms"], "parent_exit_ms": got["exit_ms"],
               "command": cmd[1:]}
    return record


# ---------------------------------------------------------------------------- llama.cpp (run against release b13709)

def llama_program(folder):
    """llama-completion is the plain completion tool in recent releases; before it, llama-cli."""
    for name in ("llama-completion.exe", "llama-cli.exe"):
        if (pathlib.Path(folder) / name).exists():
            return pathlib.Path(folder) / name
    raise SystemExit(f"no llama-completion.exe or llama-cli.exe in {folder}")


def llama_timings(stderr):
    """llama.cpp's own timing lines, in ms, with the number of tokens where it gives one."""
    out = {}
    for line in stderr.splitlines():
        for key, label in (("load", "load time"), ("prompt_eval", "prompt eval time"), ("eval", "eval time"),
                           ("total", "total time")):
            head, sep, tail = line.partition(f"{label} =")
            # "eval time" is also the end of "prompt eval time".
            if not sep or (key == "eval" and head.rstrip().endswith("prompt")):
                continue
            words = tail.split()
            out[f"{key}_ms"] = float(words[0])
            if len(words) > 3 and words[2] == "/":
                out[f"{key}_tokens"] = int(words[3])
    return out


def llama_load_ms(stderr):
    """The model load window in ms: from the "load the model" line to the "llama threadpool init" line, by
    the M.SS.mmm.uuu timestamps that start llama.cpp's lines; None if either is missing. (The "load time"
    of its timings no longer includes loading the model.)"""
    at = []
    for label in ("load the model", "llama threadpool init"):
        found = re.search(rf"^(\d+)\.(\d\d)\.(\d{{3}})\.(\d{{3}}) .*{label}", stderr, re.MULTILINE)
        if not found:
            return None
        minutes, seconds, ms, us = map(int, found.groups())
        at.append(((minutes * 60 + seconds) * 1000 + ms) * 1000 + us)
    return (at[1] - at[0]) / 1000


def run_llama(a, model, config, condition, tmp):
    gguf = find_gguf(a.gguf_dir, model, config)
    prompt = tmp / "prompt.txt"
    # -f drops one final newline.
    prompt.write_bytes((CHAT.format(PROMPT) + "\n").encode("utf-8"))
    cmd = [str(llama_program(a.llama_dir)), "-m", str(gguf), "-f", str(prompt), "-n", str(TOKENS), "-c", str(CTX),
           "-ngl", "999", "--ignore-eos", "--temp", "0", "--repeat-penalty", "1", "--seed", "0",
           "--no-display-prompt", "--no-warmup", "-no-cnv", *a.llama_args]
    prepare_files([gguf], condition, a.purge_helper)
    got = measure(cmd, tmp / "stderr.txt", a.timeout)
    if got["code"] or got["first_byte_ms"] is None:
        raise RuntimeError(f"exit code {got['code']}: {got['stderr'].strip()[-2000:]}")
    timings = llama_timings(got["stderr"])
    size = gguf.stat().st_size
    load = llama_load_ms(got["stderr"])
    return {"engine": "llama.cpp", "gguf": str(gguf), "file_bytes": size, "llama_timings": timings,
            "model_load_ms": load,
            "parent_first_byte_ms": got["first_byte_ms"], "parent_last_byte_ms": got["last_byte_ms"],
            "parent_exit_ms": got["exit_ms"],
            # The load window holds more than the read, so this is a lower bound on the read speed.
            "read_gbs": size / load / 1e6 if load else None,
            "valid": timings.get("eval_tokens") in (TOKENS - 1, TOKENS), "command": cmd[1:],
            "stderr_tail": got["stderr"][-4000:]}


# ---------------------------------------------------------------------------- the campaign

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--configs", nargs="+", help=f"default: all of {ENGINE_CONFIGS + list(LLAMA_QUANTS)}")
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    ap.add_argument("--models-path", default=MODELS_PATH)
    ap.add_argument("--llama-dir", help="folder with llama-completion.exe or llama-cli.exe")
    ap.add_argument("--gguf-dir", help="folder with the .gguf files, named with the model and F16, Q8_0, Q4_K_M")
    ap.add_argument("--llama-args", nargs=argparse.REMAINDER, default=[], help="more llama.cpp arguments; last")
    ap.add_argument("--purge-helper", action="store_true",
                    help="before a cold run, also have `purge_standby.py --watch` (administrator) empty the standby list")
    ap.add_argument("--min-free-mib", type=int, default=10000, help="free VRAM needed to start a run")
    ap.add_argument("--max-gpu-util", type=int, default=10, help="percent of GPU use by others at which to wait")
    ap.add_argument("--retries", type=int, default=10)
    ap.add_argument("--retry-wait", type=int, default=30)
    ap.add_argument("--pause", type=float, default=3, help="seconds between runs")
    ap.add_argument("--timeout", type=int, default=900, help="seconds for one run")
    ap.add_argument("--list", action="store_true", help="show what would run, and run nothing")
    a = ap.parse_args()
    if bool(a.llama_dir) != bool(a.gguf_dir):
        ap.error("--llama-dir and --gguf-dir go together")
    if a.llama_dir:
        llama_program(a.llama_dir)

    a.out = a.out.resolve()
    runs = a.out / "runs"
    plan, skipped = make_plan(a.models, a.configs, a.conditions, a.gguf_dir,
                              nvidia_smi()["total_mib"] << 20)
    todo = pending(plan, a.rounds, runs)
    print(f"{len(plan)} runs a round, {a.rounds} rounds, {len(todo)} to do")
    for reason in skipped:
        print(f"left out: {reason}")
    if a.list:
        for model, config, condition, r in todo:
            print(f"round {r}: {model} {config} {condition}")
        return
    if not todo:
        return
    info = system_info(a.out, a.models, a.models_path)
    write_json(a.out / "skipped.json", skipped)
    threshold = info["read_speed"]["not_cold_above_gbs"]

    failed = busy = 0
    with tempfile.TemporaryDirectory(prefix="dumbinfer-bench-") as tmp:
        for i, (model, config, condition, r) in enumerate(todo, 1):
            name = run_name(model, config, condition, r)
            time.sleep(a.pause)
            gpu = wait_for_gpu(a.min_free_mib, a.max_gpu_util, a.retries, a.retry_wait)
            if gpu is None:
                busy += 1
                print(f"{i}/{len(todo)} {name}: left for later, the GPU is busy", flush=True)
                continue
            began = datetime.datetime.now().isoformat(timespec="seconds")
            try:
                run = run_llama if config in LLAMA_QUANTS else run_engine
                record = run(a, model, config, condition, pathlib.Path(tmp))
            except (RuntimeError, OSError, ValueError, KeyError, IndexError) as error:
                failed += 1
                print(f"{i}/{len(todo)} {name}: FAILED, {error}", flush=True)
                a.out.mkdir(parents=True, exist_ok=True)
                with open(a.out / "failures.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"run": name, "at": began, "error": str(error)}) + "\n")
                continue
            record |= {"model": model, "config": config, "condition": condition, "round": r, "started_at": began,
                       "gpu_before": gpu, "purged_standby": a.purge_helper and condition == "cold",
                       "not_cold": condition == "cold" and not_cold(record, threshold)}
            write_json(runs / name, record)
            flags = ("" if record["valid"] else " INVALID") + (" NOT COLD" if record["not_cold"] else "")
            first = record.get("ttft_process_ms", record["parent_first_byte_ms"])
            speed = f", {record['read_gbs']:.2f} GB/s" if record["read_gbs"] else ""
            print(f"{i}/{len(todo)} {name}: first token {first:.0f} ms{speed}{flags}", flush=True)
    if failed or busy:
        raise SystemExit(f"{failed} runs failed and {busy} were left because the GPU was busy; run again to do them")


if __name__ == "__main__":
    main()
