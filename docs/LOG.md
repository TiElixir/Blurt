# The run log

`dumbinfer run --log FILE.jsonl` writes one JSON object per line. Every object has:

| Field | Meaning |
|---|---|
| `t_ms` | milliseconds since the start of `main` |
| `event` | one of the names below |

All times come from one monotonic clock, `QueryPerformanceCounter`. To count from the creation of the process instead,
add `process_ms_at_main` of the `start` event. Windows records the creation in wall-clock time, so that offset is
coarser than the `t_ms` values (it can be off by a timer tick, up to about 16 ms).

Lines are in the order in which the generating thread handled them. `stage_ready`, `unit_ready` and `error` carry the
time at which the **loader** finished, which can be earlier than the line before them. Sort by `t_ms` if needed. A log
of a run that was killed may be cut off: it is buffered.

## Precision fields

`bits` is the precision of the staged weights in use (2, 4 or 8), or 16 once the whole model is at 16-bit. `units16`
counts the units already at 16-bit. There are `layers + 2` units: unit 0 is the embedding, units 1 to `layers` are the
layers, and the last is the final norm and, in an untied model, the head. `bits` below 16 with `units16` above 0 means
the model is mixed.

## Events

| `event` | Fields | When |
|---|---|---|
| `start` | `model`, `start`, `final`, `kv` (`rebuild`, `keep`), `io` (`unbuffered`, `buffered`), `throttle_gbs` (number or null), `scripted`, `switch_at` (list of `[bits, tokens]`), `stop_at_end`, `ctx`, `max_new`, `process_ms_at_main`, `planned_bytes` (peak of weights and state on the whole path) | after the VRAM check, before loading |
| `prompt` | `tokens` | the prompt is tokenised and generation begins |
| `stage_ready` | `bits` (2, 4, 8, or 16 for a direct 16-bit load), `bytes`, `read_ms`, `file_bytes`, `io_ms` | the loader has a stage on the GPU |
| `unit_ready` | `unit`, `bytes`, `read_ms`, `free_ms` (time the loader spent freeing old buffers before this read), `file_bytes`, `io_ms` | the loader has one unit's 16-bit weights on the GPU |
| `switch` | `after_tokens`, `from_bits`, `bits`, `units16`, `waited_ms`, `after_end` | `bits` changed at this token boundary |
| `swap` | the same | only `units16` changed at this boundary |
| `rebuild` | `after_tokens`, `tokens` (length of the rebuilt cache), `bits`, `ms` | the KV cache was recomputed |
| `token` | `n` (1 for the first), `id`, `bits`, `units16`, `loading` (the loader was reading) | a token was picked |
| `final` | `bits` | the model, and in rebuild mode its cache, is at the final precision |
| `generation_end` | `tokens`, `reason` (`eos`, `max_new`, `context`, `stopped`) | no more tokens |
| `error` | `message` | the loader failed; generation goes on at the precision it has |
| `end` | `tokens`, `bits`, `units16`, `peak_dedicated_bytes` (as Windows reports it, sampled), `peak_allocated_bytes` (our own device buffers, exact), `spill_bytes`, `valid`, `file_bytes`, `io_ms` (sums over the parts handed over) | the run is over |

`waited_ms` is time the generating thread spent waiting for the loader at that boundary. It is 0 in a run that switches
when stages arrive, except before the first token and after the last. A run with `--switch-at` waits whenever a stage
is not there yet (`scripted` is true in `start`).

`bytes` is what a part takes on the GPU. `file_bytes` is what was read from files for it (sector rounding and
gaps between tensors included), and `io_ms` the time from the first request to the last chunk of those reads,
including a throttle and any wait for the GPU; `file_bytes / io_ms` is the measured read speed. A read that is
cancelled is not counted.

`after_tokens` 0 is the boundary before the first token. `from_bits` 0 means nothing was loaded yet.
