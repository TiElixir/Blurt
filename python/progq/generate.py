"""Batched greedy decoding with one precision switch. Emitted tokens are never changed."""
import torch
from transformers import DynamicCache


def pad_left(seqs, pad):
    n = max(map(len, seqs))
    ids = torch.tensor([[pad] * (n - len(s)) + s for s in seqs], device="cuda")
    mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device="cuda")
    return ids, mask


def _forward(sm, ids, mask, cache):
    pos = (mask.cumsum(1) - 1).clamp_min(0)[:, -ids.shape[1]:]
    out = sm.model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache,
                   use_cache=True, logits_to_keep=1)
    return out.logits[:, -1]


@torch.inference_mode()
def greedy(sm, prompts, prefixes, total_new, pad, kv="rebuild", prefix_bits=None):
    """Continues each prompt + prefix at the model's current stage until EOS or total_new
    tokens (prefix included). Returns the full list of new tokens for each row.

    All prefixes in a batch have the same length. kv="keep" first builds the cache for
    everything but the last prefix token at prefix_bits, as incremental decoding at that
    stage would have left it, then switches. Either way the current stage computes the
    first new token.
    """
    bits = sm.stage[0]
    assert len({len(p) for p in prefixes}) == 1
    ids, mask = pad_left([p + q for p, q in zip(prompts, prefixes)], pad)
    cache = DynamicCache()
    if kv == "keep":
        assert prefixes[0], "keep needs at least one emitted token"
        sm.set_stage(prefix_bits)
        _forward(sm, ids[:, :-1], mask[:, :-1], cache)
        sm.set_stage(bits)
        logits = _forward(sm, ids[:, -1:], mask, cache)
    else:
        logits = _forward(sm, ids, mask, cache)

    out = [list(p) for p in prefixes]
    rows = torch.arange(len(prompts), device="cuda")
    eos = torch.tensor(sorted(sm.eos), device="cuda")
    done = torch.zeros(len(prompts), dtype=torch.bool, device="cuda")
    pending, n = [], len(prefixes[0])
    while True:
        tok = logits.argmax(-1)
        pending.append(torch.where(done, -1, tok))
        done = done | torch.isin(tok, eos)
        n += 1
        if n >= total_new or len(pending) == 16:      # sync with the GPU only now and then
            live = rows.tolist()
            for col in torch.stack(pending).tolist():
                for r, t in zip(live, col):
                    if t >= 0:
                        out[r].append(t)
            pending = []
            if n >= total_new or bool(done.all()):
                return out
            if int(done.sum()) * 4 >= len(live):      # drop finished rows
                keep = (~done).nonzero().squeeze(1)
                cache.batch_select_indices(keep)
                rows, mask, tok, done = rows[keep], mask[keep], tok[keep], done[keep]
        mask = torch.cat([mask, mask.new_ones(mask.shape[0], 1)], 1)
        logits = _forward(sm, tok[:, None], mask, cache)
