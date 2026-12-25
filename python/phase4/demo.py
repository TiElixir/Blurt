"""Demo clip: one complete answer, each token coloured by the precision that computed it.

Replayed from the logs of two real runs in results/phase4/demo/ (format: docs/LOG.md).
Two steps, because Pillow is not in the project .venv (Git Bash, from the repo root):

    .venv/Scripts/python.exe python/phase4/demo.py decode
    UV_CACHE_DIR=D:/Tools/cache/uv uv run --no-project --with pillow python/phase4/demo.py render

`decode` writes the events and the text of every token to D:/Tools/tmp/demo_text.json (the
model directory is only read). `render` writes docs/demo.mp4, docs/demo.gif and
docs/demo.png (the last frame) with ffmpeg. No GPU is used.
"""

import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "phase4" / "demo"
MODEL = Path(r"D:\Research Paper\models\Qwen2.5-3B-Instruct")
TEXT_JSON = Path(r"D:\Tools\tmp\demo_text.json")
MP4 = ROOT / "docs" / "demo.mp4"
GIF = ROOT / "docs" / "demo.gif"
PNG = ROOT / "docs" / "demo.png"
MAIN, COMPARISON = "prog-2-r3", "direct-16-r3"

WIDTH, HEIGHT, FPS, SLOWDOWN, HOLD_S, AXIS_S = 1280, 720, 30, 3, 2.5, 6.5
HEADER = "An LLM that starts answering before it has finished loading"
SUBLINE = "Qwen2.5-3B, RTX 5070, NVMe SSD, files not cached. Shown at 1/3 speed."
QUESTION = ("Jill gets paid $20 per hour to teach and $30 to be a cheerleading coach. If she works 50 weeks a year, "
            "35 hours a week as a teacher and 15 hours a week as a coach, what's her annual salary?")
VERDICT = "Right answer: 57500. On 500 maths questions: 85% right, 16-bit only 88%."
FOOTER = "Replay of real logs. One example, picked because the answer is short and readable."

BG, PANEL, EDGE = (13, 17, 23), (22, 27, 34), (48, 54, 61)
FG, DIM = (230, 237, 243), (154, 164, 175)
LOADING = (92, 100, 112)
COLOURS = {2: (255, 92, 66), 4: (255, 214, 10), 8: (92, 160, 255), 16: (70, 208, 108)}


def read_log(name):
    """Events of a run, with `s` = seconds since the process was created."""
    events = [json.loads(line) for line in (RUNS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    offset = next(e["process_ms_at_main"] for e in events if e["event"] == "start")
    for event in events:
        event["s"] = (event["t_ms"] + offset) / 1000
    return events


def decode():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    runs = {}
    for name in (MAIN, COMPARISON):
        events = read_log(name)
        tokens = [e for e in events if e["event"] == "token"]
        ids = [e["id"] for e in tokens]
        # Whole prefixes, so a character split over several tokens decodes correctly.
        previous = ""
        for n, token in enumerate(tokens, 1):
            prefix = tokenizer.decode(ids[:n], skip_special_tokens=True).rstrip("\ufffd")
            if not prefix.startswith(previous):
                raise SystemExit(f"{name}: token {n} rewrites earlier text")
            token["text"] = prefix[len(previous):]
            previous = prefix
        runs[name] = {"events": events, "answer": tokenizer.decode(ids, skip_special_tokens=True)}
        if previous != runs[name]["answer"]:
            raise SystemExit(f"{name}: the token texts do not add up to the answer")
    TEXT_JSON.parent.mkdir(parents=True, exist_ok=True)
    TEXT_JSON.write_text(json.dumps(runs), encoding="utf-8")
    print(f"wrote {TEXT_JSON}")


# A character is (char, token number, bits, highlighted).

def substitute(chars, pattern, replacement=None, mark=False, flags=0):
    """Regex substitution on a character list that keeps each kept character's precision.

    The match becomes its group 1 if the pattern has one, and then `replacement` (which takes
    the token and bits of the match's last character).
    """
    text = "".join(c[0] for c in chars)
    out, done = [], 0
    for match in re.finditer(pattern, text, flags):
        out += chars[done:match.start()]
        if match.re.groups:
            kept = chars[match.start(1):match.end(1)]
            out += [(c, n, bits, True) for c, n, bits, _ in kept] if mark else kept
        if replacement:
            _, n, bits, high = chars[match.end() - 1]
            out += [(c, n, bits, high) for c in replacement]
        done = match.end()
    return out + chars[done:]


def clean(chars):
    """Markdown and LaTeX markup removed for display; words and numbers are untouched."""
    chars = substitute(chars, r"\*\*")
    chars = substitute(chars, r"\\times", "\u00d7")
    chars = substitute(chars, r"\\text\{([^{}]*)\}")
    chars = substitute(chars, r"\\,", " ")
    chars = substitute(chars, r"\\boxed\{([^{}]*)\}", mark=True)
    # A display equation goes on the line where it opens.
    chars = substitute(chars, r"\\\[\s*(.*?)\s*\\\]", flags=re.S)
    chars = substitute(chars, r"\\\(|\\\)")
    chars = substitute(chars, r"(?<=[^ \n])( ) +")
    chars = substitute(chars, r"[ \t]+(?=\n)")
    chars = substitute(chars, r"(\n\n)\n+")
    return chars


def check_clean(answer, chars):
    """The same cleanups done on the plain string must give the same words in the same order."""
    plain = answer.replace("**", "").replace("\\times", "\u00d7").replace("\\,", " ")
    plain = re.sub(r"\\(?:text|boxed)\{([^{}]*)\}", r"\1", plain)
    for mark in ("\\[", "\\]", "\\(", "\\)"):
        plain = plain.replace(mark, "")
    shown = "".join(c[0] for c in chars)
    if plain.split() != shown.split():
        raise SystemExit("the displayed text is not the answer after the listed cleanups")
    if "\\" in shown or "{" in shown:
        raise SystemExit("markup left in the displayed text")
    return len(shown.split())


def wrap(line, font, width):
    """Word-wrap a character list to a pixel width, indenting the continuation lines."""
    text = "".join(c[0] for c in line)
    indent = len(text) - len(text.lstrip(" "))
    rows, start, end = [], 0, 0
    for word in re.finditer(r"\S+", text):
        pad = indent + 2 if rows else 0
        if font.getlength(" " * pad + text[start:word.end()]) > width and end > start:
            rows.append((pad, line[start:end]))
            start = word.start()
        end = word.end()
    rows.append((indent + 2 if rows else 0, line[start:end]))
    out = []
    for pad, row in rows:
        out.append([(" ", row[0][1], row[0][2], False)] * pad + row)
        if font.getlength("".join(c[0] for c in out[-1])) > width:
            raise SystemExit("a word is wider than the column")
    return out


def lay_out(chars, make_font, width, height):
    """Two columns, broken between paragraphs, at the largest text size that fits both."""
    paragraphs, paragraph, line = [], [], []
    for c in chars + [("\n", 0, 0, False)]:
        if c[0] != "\n":
            line.append(c)
        elif line:
            paragraph.append(line)
            line = []
        elif paragraph:
            paragraphs.append(paragraph)
            paragraph = []
    if paragraph:
        paragraphs.append(paragraph)
    for size in range(22, 16, -1):
        font, step, gap = make_font(size), round(size * 1.27), 9
        wrapped = [[row for line in p for row in wrap(line, font, width)] for p in paragraphs]

        def tall(part):
            return sum(len(p) * step for p in part) + gap * max(0, len(part) - 1)

        split = min(range(1, len(wrapped)), key=lambda i: max(tall(wrapped[:i]), tall(wrapped[i:])))
        columns = [wrapped[:split], wrapped[split:]]
        if max(map(tall, columns)) <= height:
            rows = []
            for column, part in enumerate(columns):
                y = 0
                for p in part:
                    for row in p:
                        rows.append((column, y, row))
                        y += step
                    y += gap
            return font, size, rows
    raise SystemExit("the answer does not fit on screen at 17 px")


def render():
    from PIL import Image, ImageDraw, ImageFont

    fonts = Path(r"C:\Windows\Fonts")

    def font(name, size):
        return ImageFont.truetype(str(fonts / name), size)

    header = font("segoeuib.ttf", 30)
    small = font("segoeui.ttf", 18)
    tiny = font("segoeui.ttf", 17)
    bold = font("segoeuib.ttf", 18)
    chip = font("segoeuib.ttf", 21)
    status = font("segoeuib.ttf", 23)
    clock = font("consolab.ttf", 40)

    runs = json.loads(TEXT_JSON.read_text(encoding="utf-8"))
    main, other = runs[MAIN]["events"], runs[COMPARISON]["events"]

    def pick(events, name):
        return [e for e in events if e["event"] == name]

    tokens, other_tokens = pick(main, "token"), pick(other, "token")
    switches, swaps = pick(main, "switch"), pick(main, "swap")
    if [(s["after_tokens"], s["bits"]) for s in switches] != [(0, 2), (26, 4), (54, 8), (176, 16)]:
        raise SystemExit("unexpected switches in the log")
    for t in tokens:
        if t["bits"] != [s["bits"] for s in switches if s["after_tokens"] < t["n"]][-1]:
            raise SystemExit(f"token {t['n']} disagrees with the switch events")
    loaded = {e["bits"]: e["s"] for e in pick(main, "stage_ready")}
    loaded[16] = switches[-1]["s"]
    units = switches[-1]["units16"]

    raw = [(c, t["n"], t["bits"], False) for t in tokens for c in t["text"]]
    chars = clean(raw)
    words = check_clean(runs[MAIN]["answer"], chars)

    text_left, text_top, column_w, column_step = 42, 190, 590, 614
    answer_font, size, rows = lay_out(chars, lambda s: font("segoeui.ttf", s), column_w, 356)
    drawn = "".join(c[0] for _, _, row in rows for c in row)
    if "".join(drawn.split()) != "".join("".join(c[0] for c in chars).split()):
        raise SystemExit("layout lost text")

    # Question, wrapped to two lines.
    question, line = [], "Prompt:"
    for word in QUESTION.split():
        if small.getlength(f"{line} {word}") > 1232:
            question.append(line)
            line = word
        else:
            line = f"{line} {word}"
    question.append(line)

    bar_left, bar_right = 150, 1256

    def axis(s):
        return bar_left + (bar_right - bar_left) * s / AXIS_S

    # Timeline segments: (from, to, colour), from the switch events of the log.
    first, end = tokens[0]["s"], tokens[-1]["s"]
    other_first, other_end = other_tokens[0]["s"], other_tokens[-1]["s"]
    edges = [first] + [s["s"] for s in switches[1:]] + [end]
    bars = [
        ("2-bit start", first, end,
         [(0, first, LOADING)] + [(edges[i], edges[i + 1], COLOURS[b]) for i, b in enumerate((2, 4, 8, 16))]),
        ("16-bit only", other_first, other_end,
         [(0, other_first, LOADING), (other_first, other_end, COLOURS[16])]),
    ]

    widths = {
        "header": header.getlength(HEADER), "subline": small.getlength(SUBLINE),
        "verdict": status.getlength(VERDICT), "footer": tiny.getlength(FOOTER),
    }
    if len(question) > 2 or widths["header"] > 1040 or widths["subline"] > 1040 or widths["verdict"] > 1232:
        raise SystemExit(f"text too wide: {widths}, question lines {len(question)}")

    stop = max(end, other_end)

    def frame(t, final):
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        draw.text((24, 36), HEADER, font=header, fill=FG, anchor="ls")
        draw.text((24, 63), SUBLINE, font=small, fill=DIM, anchor="ls")
        draw.text((1256, 38), f"{min(t, stop):.2f} s", font=clock, fill=FG, anchor="rs")
        draw.text((1256, 63), "since process start", font=tiny, fill=DIM, anchor="rs")
        for i, text in enumerate(question):
            draw.text((24, 92 + i * 23), text, font=small, fill=DIM, anchor="ls")

        n = sum(token["s"] <= t for token in tokens)
        passed = [s for s in switches if s["s"] <= t]
        bits = passed[-1]["bits"] if passed else 0
        swapped = max([e["units16"] for e in swaps if e["s"] <= t], default=0)
        # Pulse for 0.2 s of real time (0.6 s of video) after a switch.
        pulse = max(0.0, 1 - (t - passed[-1]["s"]) / 0.2) if passed else 0.0

        # Precision ladder.
        for i, b in enumerate((2, 4, 8, 16)):
            x = 24 + i * 156
            box = (x, 135, x + 144, 173)
            lit = b == bits
            reached = 0 < b <= bits
            if lit and pulse:
                grow = round(2 + 5 * (1 - pulse))
                draw.rounded_rectangle((box[0] - grow, box[1] - grow, box[2] + grow, box[3] + grow),
                                       8 + grow, outline=COLOURS[b], width=3)
            draw.rounded_rectangle(box, 8, fill=COLOURS[b] if lit else PANEL,
                                   outline=COLOURS[b] if reached else EDGE, width=2)
            if b == 16 and bits == 8 and swapped:
                draw.rectangle((x + 4, 165, x + 4 + round(136 * swapped / units), 169), fill=COLOURS[16])
            label = f"{b}-bit"
            colour = BG if lit else (COLOURS[b] if reached else DIM)
            draw.text((x + 72, 153), label, font=chip, fill=colour, anchor="mm")

        if not bits:
            text = "loading 2-bit weights..."
        elif bits == 8 and swapped:
            text = f"8-bit, swapping layers to 16-bit: {swapped}/{units}"
        elif bits == 16:
            text = f"all 16-bit since {loaded[16]:.2f} s"
        else:
            text = f"{bits}-bit loaded at {loaded[bits]:.2f} s"
        draw.text((668, 154), text, font=status, fill=COLOURS[bits] if bits else DIM, anchor="lm")

        # Answer.
        draw.rounded_rectangle((24, 180, 1256, 554), 12, fill=PANEL,
                               outline=COLOURS[bits] if pulse else EDGE, width=3 if pulse else 2)
        draw.line((640, 192, 640, 542), fill=EDGE, width=1)
        if not n:
            draw.text((text_left, text_top), "no tokens yet", font=answer_font, fill=DIM)
        cursor = None
        for column, top, row in rows:
            x, y = text_left + column * column_step, text_top + top
            visible = [c for c in row if c[1] <= n]
            if not any(c[0] != " " for c in visible):
                continue
            line = "".join(c[0] for c in visible)
            start = 0
            while start < len(visible):
                stop_at = start + 1
                while stop_at < len(visible) and visible[stop_at][2:] == visible[start][2:]:
                    stop_at += 1
                left = x + answer_font.getlength(line[:start])
                colour = COLOURS[visible[start][2]]
                if visible[start][3]:
                    right = x + answer_font.getlength(line[:stop_at])
                    draw.rounded_rectangle((left - 3, y, right + 1, y + size + 7), 4,
                                           fill=(32, 84, 52), outline=colour, width=2)
                    colour = (255, 255, 255)
                draw.text((left, y), line[start:stop_at], font=answer_font, fill=colour)
                start = stop_at
            cursor = (x + answer_font.getlength(line), y)
        if cursor and n < len(tokens) - 1:
            draw.rectangle((cursor[0] + 3, cursor[1] + 4, cursor[0] + 11, cursor[1] + size + 4),
                           fill=COLOURS[bits])

        if final:
            draw.text((640, 572), VERDICT, font=status, fill=FG, anchor="mm")

        # Timelines.
        for k, (name, bar_first, bar_end, segments) in enumerate(bars):
            top = 614 + k * 42
            draw.text((24, top + 8), name, font=bold, fill=FG, anchor="lm")
            draw.rectangle((bar_left, top, bar_right, top + 16), fill=PANEL)
            for begin, finish, colour in segments:
                if t > begin:
                    draw.rectangle((axis(begin), top, axis(min(t, finish)), top + 16), fill=colour)
            if axis(min(t, segments[0][1])) - bar_left > tiny.getlength("loading") + 6:
                draw.text((bar_left + 5, top + 7), "loading", font=tiny, fill=FG, anchor="lm")
            if t >= bar_first:
                x = axis(bar_first)
                draw.line((x, top - 17, x, top + 16), fill=FG, width=2)
                draw.text((x + 6, top - 4), f"first token {bar_first:.2f} s", font=tiny, fill=FG, anchor="ls")
            if t >= bar_end:
                x = axis(bar_end)
                draw.line((x, top - 17, x, top + 16), fill=FG, width=2)
                draw.text((x - 6, top - 4), f"done {bar_end:.2f} s", font=tiny, fill=FG, anchor="rs")

        draw.text((640, 706), FOOTER, font=tiny, fill=DIM, anchor="mm")
        return image

    moving = math.ceil(stop * SLOWDOWN * FPS) + 1
    ffmpeg = ["ffmpeg", "-y", "-loglevel", "error", "-filter_threads", "4"]
    MP4.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        ffmpeg + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
                  "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow",
                  "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                  "-threads", "4", str(MP4)],
        stdin=subprocess.PIPE)
    for i in range(moving):
        encoder.stdin.write(frame(i / FPS / SLOWDOWN, False).tobytes())
    last = frame(stop, True)
    for _ in range(round(HOLD_S * FPS)):
        encoder.stdin.write(last.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("ffmpeg failed on the mp4")
    last.save(PNG, optimize=True)

    palette = ("fps=12,scale=960:-1:flags=lanczos,split[a][b];"
               "[a]palettegen=stats_mode=full[p];"
               "[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run(ffmpeg + ["-threads", "4", "-i", str(MP4), "-vf", palette,
                             "-loop", "0", "-threads", "4", str(GIF)], check=True)

    print(f"checks passed: {words} words shown, answer text {size} px, question on {len(question)} lines")
    for b in (2, 4, 8, 16):
        own = [c for c in chars if c[2] == b]
        span = sorted({c[1] for c in own})
        print(f"{b:>2}-bit: tokens {span[0]}-{span[-1]}, starts {''.join(c[0] for c in own)[:30]!r}")
    for name, _, _, segments in bars:
        print(name, "segment edges (s):", [round(segments[0][0], 3)] + [round(s[1], 3) for s in segments])
    print("switch events (s):", [round(s["s"], 3) for s in switches])
    print(f"frames {moving} + {round(HOLD_S * FPS)} hold = {(moving + round(HOLD_S * FPS)) / FPS:.2f} s")
    for path in (MP4, GIF, PNG):
        print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["decode", "render"])
    {"decode": decode, "render": render}[parser.parse_args().step]()
