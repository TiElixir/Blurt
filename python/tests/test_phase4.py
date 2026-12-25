import json

import pytest

from phase4 import bench, bench_report, gsm8k_eval


def test_eval_configs_map_to_engine_arguments():
    assert gsm8k_eval.engine_args("fixed-F", 8) == ["--bits", "8"]
    assert gsm8k_eval.engine_args("2-natural-keep", 16) == ["--start", "2", "--final", "16", "--kv", "keep"]
    assert gsm8k_eval.engine_args("2-n10-rebuild", 16)[-2:] == ["--switch-at", "16:10"]
    assert gsm8k_eval.engine_args("2-steps-rebuild", 16)[-2:] == ["--switch-at", "4:10,8:20,16:30"]
    assert gsm8k_eval.engine_args("2-steps-rebuild", 8)[-2:] == ["--switch-at", "4:10,8:20"]
    with pytest.raises(SystemExit):
        gsm8k_eval.engine_args("8-natural-rebuild", 8)


def answer(i, text, end="eos", bits=(16,), units=None, valid=True):
    # The "tokenizer" of these tests decodes a token to itself.
    return {"id": i, "tokens": [text], "end": end, "bits": list(bits), "units16": list(units or [0] * len(bits)),
            "valid": valid}


def test_scoring_and_tables(tmp_path):
    gold = [18.0, 3.0, 7.0]
    lines = [answer(0, "so \\boxed{18}"), answer(1, "it is 4", valid=False), answer(1, "it is 3"),
             answer(2, "no idea", end="max_new", bits=(2, 8, 16), units=(0, 5, 26))]
    path = tmp_path / "x.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in lines) + '{"id": 3, "tok', encoding="utf-8")
    records = gsm8k_eval.load_records(path)
    assert sorted(records) == [0, 1, 2] and records[1]["valid"], "the later line counts, the cut one does not"
    decode = lambda ids: ids[0]
    assert gsm8k_eval.score(records, gold, decode) == {0: True, 1: True, 2: False}
    assert gsm8k_eval.stage_counts(records[2]) == {"2-bit": 1, "4-bit": 0, "8-bit": 0, "mixed": 1, "16-bit": 1}

    reference = {i: answer(i, str(g)) for i, g in enumerate([18, 3, 7])}
    text = gsm8k_eval.tables({"fixed-16": reference, "low": records}, "fixed-16", gold, decode)
    assert "| fixed-16 | 3 | 100.00% | reference |" in text
    low = next(line for line in text.splitlines() if line.startswith("| low | 3 |"))
    assert "66.67%" in low and "-33.33 [" in low and "| 0 / 1 | 1 | 0 |" in low
    assert "| low | 0.3 | 0.0 | 0.0 | 0.3 | 1.0 | 1.7 |" in text


def test_finished_runs_are_skipped_and_rounds_are_interleaved(tmp_path):
    plan = [("m", "direct-4", "cold"), ("m", "prog-2-keep", "cold")]
    assert bench.pending(plan, 2, tmp_path) == [(*plan[0], 1), (*plan[1], 1), (*plan[0], 2), (*plan[1], 2)]
    bench.write_json(tmp_path / bench.run_name(*plan[1], 1), {})
    (tmp_path / (bench.run_name(*plan[0], 2) + ".tmp")).write_text("half written")
    assert bench.pending(plan, 2, tmp_path) == [(*plan[0], 1), (*plan[0], 2), (*plan[1], 2)]


def test_the_plan_leaves_out_what_cannot_run(tmp_path):
    models = ["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"]
    (tmp_path / "qwen2.5-3b-instruct-Q4_K_M.gguf").write_bytes(b"x")
    plan, skipped = bench.make_plan(models, None, bench.CONDITIONS, tmp_path, 12 << 30)
    assert (models[0], "direct-16", "cold") in plan and (models[1], "direct-16", "cold") not in plan
    assert [c for m, config, c in plan if config == "llama-Q4_K_M"] == ["cold", "warm"]
    assert any("7B" in s and "16-bit" in s for s in skipped) and any("no read throttle" in s for s in skipped)


def log(switch_at=3, gap=50.0):
    """Six tokens, 10 ms apart, with a switch from 2 to 16 bits after `switch_at` that takes `gap` ms."""
    events = [{"t_ms": 1, "event": "start", "process_ms_at_main": 7}, {"t_ms": 2, "event": "prompt", "tokens": 5},
              {"t_ms": 90, "event": "stage_ready", "bits": 2, "bytes": 1, "read_ms": 80, "file_bytes": 600_000_000,
               "io_ms": 100}]
    t = 100.0
    for n in range(1, 7):
        if n > 1:
            t += gap if n == switch_at + 1 else 10
        if n == switch_at + 1:
            events.append({"t_ms": t - 1, "event": "switch", "after_tokens": switch_at, "from_bits": 2, "bits": 16,
                           "units16": 3, "waited_ms": 0, "after_end": False})
            events.append({"t_ms": t - 1, "event": "rebuild", "after_tokens": switch_at, "tokens": 8, "bits": 16,
                           "ms": 30})
            events.append({"t_ms": t - 1, "event": "final", "bits": 16})
        events.append({"t_ms": t, "event": "token", "n": n, "id": n, "bits": 2 if n <= switch_at else 16,
                       "units16": 0 if n <= switch_at else 3, "loading": True})
    events.append({"t_ms": t + 1, "event": "end", "peak_dedicated_bytes": 2 << 30, "peak_allocated_bytes": 1,
                   "spill_bytes": 0, "valid": True, "file_bytes": 600_000_000, "io_ms": 100})
    return [json.dumps(e) for e in events]


def test_a_log_becomes_a_record():
    r = bench.parse_log(log())
    assert r["tokens_per_stage"] == {"2-bit": 3, "16-bit": 3}
    assert (r["ttft_main_ms"], r["ttft_process_ms"], r["tokens_main_ms"]) == (100, 107, 190)
    assert r["final_process_ms"] == r["token_ms"][3] - 1 + 7
    (switch,) = r["switches"]
    assert (switch["after"], switch["gap_ms"], switch["stall_ms"], switch["rebuild_ms"]) == (3, 50, 40, 30)
    assert r["read_gbs"] == 6.0


def test_the_cold_rule():
    threshold = bench.cold_threshold(7.0, 12.0)
    assert 7.0 < threshold < 9.0
    r = bench.parse_log(log())
    assert not bench.not_cold(r, threshold)
    assert bench.not_cold({**r, "read_gbs": 11.0}, threshold)
    # One large pass from the cache among slow ones.
    fast = {"file_bytes": 1 << 30, "io_ms": (1 << 30) / 12e6}
    assert bench.not_cold({**r, "parts": [fast]}, threshold)
    with pytest.raises(SystemExit):
        bench.cold_threshold(7.0, 8.0)
    one = {n: [run(n, 1, t, 16)] for n, t in (("prog-2-rebuild", 500), ("direct-4", 300))}
    assert all("too few runs" in line for line in bench_report.verdicts(one) if "first token:" in line.lower())


def test_llama_timings():
    text = """llama_perf_context_print:        load time =     812.50 ms
llama_perf_context_print: prompt eval time =      40.10 ms /   102 tokens (    0.39 ms per token)
llama_perf_context_print:        eval time =    2500.00 ms /   255 runs   (    9.80 ms per token)
llama_perf_context_print:       total time =    2600.00 ms /   357 tokens
"""
    assert bench.llama_timings(text) == {"load_ms": 812.5, "prompt_eval_ms": 40.1, "prompt_eval_tokens": 102,
                                         "eval_ms": 2500.0, "eval_tokens": 255, "total_ms": 2600.0,
                                         "total_tokens": 357}


def test_llama_load_window():
    load = "0.00.145.181 I llama_completion: load the model and apply lora adapter, if any\n"
    pool = "0.01.743.963 I cmn          init: llama threadpool init, n_threads = 8\n"
    other = ("0.00.463.150 W load: control-looking token: 128247 '</s>' was not control-type; ...\n"
             "0.05.459.238 I common_perf_print: prompt eval time =     183.43 ms /   107 tokens (...)\n")
    assert bench.llama_load_ms(load + other + pool) == 1598.782
    assert bench.llama_load_ms(load + other) is None
    assert bench.llama_load_ms(other + pool) is None
    # Over a minute rollover.
    assert bench.llama_load_ms(load.replace("0.00.145.181", "0.59.900.000")
                               + pool.replace("0.01.743.963", "1.00.100.500")) == 200.5


def run(config, round_, ttft, final_bits, **more):
    return {"model": "Qwen2.5-3B-Instruct", "config": config, "condition": "cold", "round": round_, "valid": True,
            "not_cold": False, "final_bits": final_bits, "ttft_main_ms": ttft, "ttft_process_ms": ttft + 100,
            "parent_first_byte_ms": ttft + 110, "tokens_process_ms": ttft + 3000, "final_process_ms": 2000,
            "peak_dedicated_bytes": 3 << 30, "read_gbs": 6.0, "tokens_per_stage": {"16-bit": 256}, "switches": [],
            "unit_swaps": {"count": 0}, **more}


def test_report_statistics_and_verdicts():
    s = bench_report.spread([1, 2, 3, 4, 100, None])
    assert (s["median"], s["min"], s["max"], s["iqr"], s["n"]) == (3, 1, 100, 2, 5)
    runs = [run("prog-2-rebuild", r, 500 + r, 16) for r in range(1, 6)]
    runs += [run("direct-4", r, 300 + r, 4) for r in range(1, 6)]
    runs += [run("direct-8", r, 900 + r, 8) for r in range(1, 6)]
    runs.append(run("direct-8", 6, 1, 8, not_cold=True, read_gbs=11.0))
    text = bench_report.report(runs)
    assert "direct-4 BEATS the best progressive config (prog-2-rebuild) by 200 ms" in text
    assert "direct-8 loses to the best progressive config (prog-2-rebuild) by 400 ms" in text
    assert "NOT COLD (11.00 GB/s" in text and "__r6.json" in text
    assert "| direct-8 | 8-bit | 5 | 903 (901-905, IQR 2) |" in text, "the run that was not cold is left out"
    assert "First token (process start, from the log): **direct-4**, median 403 ms" in text
