import json
import re

INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def load(path, limit=None):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return [{"question": r["question"], "gold": to_number(r["answer"].split("####")[-1])} for r in rows[:limit]]


def to_number(text):
    found = NUMBER.findall(text)
    return float(found[-1].replace(",", "")) if found else None


def extract(text):
    """The last \\boxed{...} if it holds a number, otherwise the last number in the text."""
    i = text.rfind("\\boxed{")
    if i >= 0:
        depth, j = 0, i + 6
        while j < len(text):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                break
            j += 1
        frac = re.search(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", text[i:j])
        if frac and int(frac[2]):
            return int(frac[1]) / int(frac[2])
        n = to_number(text[i + 7:j])
        if n is not None:
            return n
    return to_number(text)


def correct(text, gold):
    n = extract(text)
    return n is not None and abs(n - gold) < 1e-4


def prompt_ids(tok, question):
    text = tok.apply_chat_template([{"role": "user", "content": question + INSTRUCTION}],
                                   tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]
