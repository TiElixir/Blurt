"""Calibration text written by the 16-bit model itself. No GSM8K content, no downloads."""
import torch
from .generate import _forward, pad_left
from transformers import DynamicCache

TOPICS = ["cooking", "train travel", "volcanoes", "personal finance", "gardening", "the Roman Empire",
          "bicycle repair", "photosynthesis", "chess", "house painting", "ocean currents", "sorting algorithms",
          "small business accounting", "jazz music", "vaccines", "mountain hiking", "electric motors",
          "medieval castles", "coffee farming", "weather forecasting", "knitting", "space telescopes",
          "school timetables", "football tactics"]
TEMPLATES = ["Explain {} to a curious beginner in several paragraphs.",
             "Write a short story that involves {}.",
             "Write a Python program related to {} and explain how it works.",
             "Invent a practical problem about {} that needs several steps of arithmetic, then solve it step by step.",
             "Give a numbered list of detailed tips about {}.",
             "Write a dialogue between two experts who disagree about {}."]


@torch.inference_mode()
def self_generated(sm, tok, rows=128, length=512, batch=48, seed=0):
    """Token ids [rows, length], sampled at temperature 1 from the model at its current stage."""
    assert sm.stage[0] == 16
    g = torch.Generator("cuda").manual_seed(seed)
    prompts = [tok(tok.apply_chat_template([{"role": "user", "content": t.format(x)}], tokenize=False,
                                           add_generation_prompt=True), add_special_tokens=False)["input_ids"]
               for x in TOPICS for t in TEMPLATES]
    eos = torch.tensor(sorted(sm.eos), device="cuda")
    stream = []
    for i in range(0, len(prompts), batch):
        part = prompts[i:i + batch]
        ids, mask = pad_left(part, tok.pad_token_id)
        cache, out, done = DynamicCache(), [], torch.zeros(len(part), dtype=torch.bool, device="cuda")
        logits = _forward(sm, ids, mask, cache)
        for _ in range(640):
            t = torch.multinomial(logits.float().softmax(-1), 1, generator=g).squeeze(1)
            out.append(torch.where(done, -1, t))
            done = done | torch.isin(t, eos)
            if bool(done.all()):
                break
            mask = torch.cat([mask, mask.new_ones(len(part), 1)], 1)
            logits = _forward(sm, t[:, None], mask, cache)
        for p, row in zip(part, torch.stack(out, 1).tolist()):
            stream += p + [t for t in row if t >= 0]
    have = len(stream) // length
    if have < rows:
        raise RuntimeError(f"only {have} calibration rows were generated, {rows} wanted")
    return torch.tensor(stream[:have * length]).reshape(have, length)[torch.randperm(have, generator=torch.Generator().manual_seed(seed))[:rows]]
