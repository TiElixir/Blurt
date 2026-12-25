"""Demo clip: the same prompt answered side by side, by Blurt (2-bit up to 16-bit) and by plain 16-bit.

Replayed from the logs of two real runs in results/phase4/demo/ (format: docs/LOG.md), with both
clocks starting at process creation. Each character is coloured by the precision that computed it.
Two steps, because Pillow is not in the project .venv (Git Bash, from the repo root):

    HF_HUB_OFFLINE=1 .venv/Scripts/python.exe python/phase4/demo.py decode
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

WIDTH, HEIGHT, FPS, SLOWDOWN, HOLD_S = 1920, 1080, 30, 3, 3.0
MEMORY_SCALE_GIB = 12
HEADER = "Blurt: starts answering before it has finished loading"
SUBLINE = "Same prompt, same model (Qwen2.5-3B), RTX 5070, NVMe SSD, files not cached. Shown at 1/3 speed."
QUESTION = ("Jill gets paid $20 per hour to teach and $30 to be a cheerleading coach. If she works 50 weeks a year, "
            "35 hours a week as a teacher and 15 hours a week as a coach, what's her annual salary?")
VERDICT = "Both right: 57500. On 500 maths questions: Blurt 85%, plain 16-bit 88%."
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
    chars = substitute(chars, r"^#{1,6} +", flags=re.M)
    chars = substitute(chars, r"\\(?=\$)")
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
    plain = re.sub(r"(?m)^#{1,6} +", "", plain.replace("\\$", "$"))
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


def logical_lines(chars):
    """(starts a paragraph, line) for every non-empty line."""
    out, line, blank = [], [], True
    for c in chars + [("\n", 0, 0, False)]:
        if c[0] != "\n":
            line.append(c)
        elif line:
            out.append((blank, line))
            line, blank = [], False
        else:
            blank = True
    return out


def lay_out(answers, make_font, width, height):
    """Each answer in two columns, at the largest text size (the same for all) that fits them all.

    A column break falls between paragraphs where that fits, otherwise between lines.
    """
    for size in range(30, 22, -1):
        font, step, gap = make_font(size), round(size * 1.17), 6
        layouts = []
        for chars in answers:
            blocks = [(starts, wrap(line, font, width)) for starts, line in logical_lines(chars)]

            def tall(part):
                return sum(len(rows) * step + (gap if starts and i else 0) for i, (starts, rows) in enumerate(part))

            def worst(i):
                return max(tall(blocks[:i]), tall(blocks[i:]))

            for places in ([i for i in range(1, len(blocks)) if blocks[i][0]], range(1, len(blocks))):
                split = min(places, key=worst)
                if worst(split) <= height:
                    break
            else:
                break
            placed = []
            for column, part in enumerate((blocks[:split], blocks[split:])):
                y = 0
                for i, (starts, rows) in enumerate(part):
                    y += gap if starts and i else 0
                    for row in rows:
                        placed.append((column, y, row))
                        y += step
            layouts.append((placed, max(tall(blocks[:split]), tall(blocks[split:]))))
        if len(layouts) == len(answers):
            return font, size, layouts
    raise SystemExit("the answers do not fit on screen at 23 px")


def render():
    from PIL import Image, ImageDraw, ImageFont

    fonts = Path(r"C:\Windows\Fonts")

    def font(name, size):
        return ImageFont.truetype(str(fonts / name), size)

    header = font("segoeuib.ttf", 38)
    subline = font("segoeui.ttf", 21)
    prompt = font("segoeui.ttf", 19)
    small = font("segoeui.ttf", 18)
    title = font("segoeuib.ttf", 34)
    memory = font("segoeuib.ttf", 34)
    times = font("segoeuib.ttf", 23)
    chip = font("segoeuib.ttf", 21)
    status = font("segoeuib.ttf", 23)
    reached_font = font("segoeuib.ttf", 34)
    verdict = font("segoeuib.ttf", 28)
    clock = font("consolab.ttf", 50)

    runs = json.loads(TEXT_JSON.read_text(encoding="utf-8"))

    def pick(events, name):
        return [e for e in events if e["event"] == name]

    sides = []
    for name, label in ((MAIN, "Blurt"), (COMPARISON, "Plain 16-bit")):
        events = runs[name]["events"]
        tokens, switches = pick(events, "token"), pick(events, "switch")
        for t in tokens:
            if t["bits"] != [s["bits"] for s in switches if s["after_tokens"] < t["n"]][-1]:
                raise SystemExit(f"{name}: token {t['n']} disagrees with the switch events")
        chars = clean([(c, t["n"], t["bits"], False) for t in tokens for c in t["text"]])
        words = check_clean(runs[name]["answer"], chars)
        if any(c[2] != tokens[c[1] - 1]["bits"] for c in chars):
            raise SystemExit(f"{name}: a character lost the precision of its token")
        if "".join(c[0] for c in chars if c[3]) != "57500":
            raise SystemExit(f"{name}: the highlighted text is not the final answer")
        sides.append({
            "name": label, "tokens": tokens, "switches": switches, "swaps": pick(events, "swap"), "chars": chars,
            "words": words, "first": tokens[0]["s"], "done": tokens[-1]["s"],
            "peak": pick(events, "end")[0]["peak_dedicated_bytes"] / 2**30,
        })

    blurt, plain = sides
    if [(s["after_tokens"], s["bits"]) for s in blurt["switches"]] != [(0, 2), (26, 4), (54, 8), (176, 16)]:
        raise SystemExit("unexpected switches in the Blurt log")
    if [(s["after_tokens"], s["bits"]) for s in plain["switches"]] != [(0, 16)]:
        raise SystemExit("unexpected switches in the 16-bit log")
    colour_starts = [min(c[1] for c in blurt["chars"] if c[2] == b) for b in (2, 4, 8, 16)]
    if colour_starts != [s["after_tokens"] + 1 for s in blurt["switches"]]:
        raise SystemExit(f"colour changes at tokens {colour_starts}, not at the switches")
    loaded = {e["bits"]: e["s"] for e in pick(runs[MAIN]["events"], "stage_ready")}
    reached_at = blurt["switches"][-1]["s"]
    units = blurt["switches"][-1]["units16"]

    panel_w, panel_top, panel_bottom, pad = 936, 128, 1000, 18
    panel_x = (16, WIDTH - 16 - panel_w)
    text_top, column_gap = 292, 20
    column_w = (panel_w - 2 * pad - column_gap) // 2
    answer_font, size, layouts = lay_out([s["chars"] for s in sides], lambda s: font("segoeui.ttf", s),
                                         column_w, panel_bottom - 6 - text_top)
    for side, (rows, _) in zip(sides, layouts):
        drawn = " ".join("".join(c[0] for c in row) for _, _, row in rows)
        if drawn.split() != "".join(c[0] for c in side["chars"]).split():
            raise SystemExit("layout lost text")
        side["rows"] = rows

    widths = {
        "header": header.getlength(HEADER), "subline": subline.getlength(SUBLINE),
        "prompt": prompt.getlength(f"Prompt: {QUESTION}"), "verdict": verdict.getlength(VERDICT),
        "swap": status.getlength("8-bit, swapping layers to 16-bit: 38/38"),
        "reached": reached_font.getlength(f"16-bit reached at {reached_at:.2f} s"),
    }
    if (widths["header"] > 1550 or widths["subline"] > 1550 or widths["prompt"] > WIDTH - 32
            or widths["verdict"] > WIDTH - 32 or max(widths["swap"], widths["reached"]) > panel_w - 410 - pad):
        raise SystemExit(f"text too wide: {widths}")

    stop = max(blurt["done"], plain["done"])

    def answer(draw, side, left_edge, t):
        """The part of an answer that the run had produced by time t."""
        n = sum(token["s"] <= t for token in side["tokens"])
        cursor = None
        for column, top, row in side["rows"]:
            x, y = left_edge + pad + column * (column_w + column_gap), text_top + top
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
                    draw.rounded_rectangle((left - 3, y + 1, right + 3, y + size + 7), 4,
                                           fill=(32, 84, 52), outline=colour, width=2)
                    colour = (255, 255, 255)
                draw.text((left, y), line[start:stop_at], font=answer_font, fill=colour)
                start = stop_at
            cursor = (x + answer_font.getlength(line), y)
        if cursor and n < len(side["tokens"]):
            draw.rectangle((cursor[0] + 3, cursor[1] + 6, cursor[0] + 11, cursor[1] + size + 4),
                           fill=COLOURS[side["tokens"][n - 1]["bits"]])

    def frame(t, final):
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        draw.text((16, 48), HEADER, font=header, fill=FG, anchor="ls")
        draw.text((16, 80), SUBLINE, font=subline, fill=DIM, anchor="ls")
        draw.text((WIDTH - 16, 54), f"{min(t, stop):.2f} s", font=clock, fill=FG, anchor="rs")
        draw.text((WIDTH - 16, 80), "real time since process start", font=small, fill=DIM, anchor="rs")
        draw.text((16, 113), f"Prompt: {QUESTION}", font=prompt, fill=DIM, anchor="ls")

        passed = [s for s in blurt["switches"] if s["s"] <= t]
        bits = passed[-1]["bits"] if passed else 0
        swapped = max([e["units16"] for e in blurt["swaps"] if e["s"] <= t], default=0)
        # Pulse for 0.2 s of real time (0.6 s of video) after a switch.
        pulse = max(0.0, 1 - (t - passed[-1]["s"]) / 0.2) if passed else 0.0

        for side, x in zip(sides, panel_x):
            left, right = x + pad, x + panel_w - pad
            flash = side is blurt and pulse
            draw.rounded_rectangle((x, panel_top, x + panel_w, panel_bottom), 12, fill=PANEL,
                                   outline=COLOURS[bits] if flash else EDGE, width=3 if flash else 2)
            draw.text((left, 170), side["name"], font=title, fill=FG, anchor="ls")
            draw.text((right, 170), f"Peak GPU memory {side['peak']:.2f} GiB", font=memory, fill=FG, anchor="rs")
            # Static: the peak of the whole run.
            bar_end = right - 76
            draw.rectangle((left, 182, bar_end, 194), fill=BG, outline=EDGE)
            draw.rectangle((left, 182, left + (bar_end - left) * side["peak"] / MEMORY_SCALE_GIB, 194), fill=DIM)
            draw.text((right, 188), f"{MEMORY_SCALE_GIB} GiB", font=small, fill=DIM, anchor="rm")
            if t >= side["first"]:
                draw.text((left, 222), f"first token {side['first']:.2f} s", font=times, fill=FG, anchor="ls")
            if t >= side["done"]:
                draw.text((left + 260, 222), f"done {side['done']:.2f} s", font=times, fill=FG, anchor="ls")
            draw.line((left, 282, right, 282), fill=EDGE, width=1)
            draw.line((x + panel_w // 2, text_top + 6, x + panel_w // 2, panel_bottom - 12), fill=EDGE, width=1)
            answer(draw, side, x, t)

        # Precision ladder (left panel).
        x0 = panel_x[0] + pad
        for i, b in enumerate((2, 4, 8, 16)):
            x = x0 + i * 96
            box = (x, 236, x + 86, 272)
            lit = b == bits
            reached = 0 < b <= bits
            if lit and pulse:
                grow = round(2 + 5 * (1 - pulse))
                draw.rounded_rectangle((box[0] - grow, box[1] - grow, box[2] + grow, box[3] + grow),
                                       8 + grow, outline=COLOURS[b], width=3)
            draw.rounded_rectangle(box, 8, fill=COLOURS[b] if lit else PANEL,
                                   outline=COLOURS[b] if reached else EDGE, width=2)
            if b == 16 and bits == 8 and swapped:
                draw.rectangle((x + 4, 264, x + 4 + round(78 * swapped / units), 268), fill=COLOURS[16])
            colour = BG if lit else (COLOURS[b] if reached else DIM)
            draw.text((x + 43, 253), f"{b}-bit", font=chip, fill=colour, anchor="mm")

        where = (x0 + 392, 254)
        if not bits:
            draw.text(where, "loading 2-bit weights...", font=status, fill=DIM, anchor="lm")
        elif bits == 16:
            draw.text(where, f"16-bit reached at {reached_at:.2f} s", font=reached_font, fill=COLOURS[16], anchor="lm")
        else:
            text = (f"8-bit, swapping layers to 16-bit: {swapped}/{units}" if bits == 8 and swapped
                    else f"{bits}-bit loaded at {loaded[bits]:.2f} s")
            draw.text(where, text, font=status, fill=COLOURS[bits], anchor="lm")

        # Right panel status.
        where = (panel_x[1] + pad, 254)
        if t < plain["first"]:
            draw.text(where, "loading 16-bit weights...", font=status, fill=DIM, anchor="lm")
        else:
            text = "writing at 16-bit" if t < plain["done"] else "written at 16-bit"
            draw.text(where, text, font=status, fill=COLOURS[16], anchor="lm")

        if final:
            draw.text((WIDTH // 2, 1030), VERDICT, font=verdict, fill=FG, anchor="mm")
        draw.text((WIDTH // 2, 1063), FOOTER, font=small, fill=DIM, anchor="mm")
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

    palette = ("fps=12,scale=1200:-1:flags=lanczos,split[a][b];"
               "[a]palettegen=stats_mode=full[p];"
               "[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run(ffmpeg + ["-threads", "4", "-i", str(MP4), "-vf", palette,
                             "-loop", "0", "-threads", "4", str(GIF)], check=True)

    print(f"checks passed: answer text {size} px, column {column_w} px, "
          f"text heights {[h for _, h in layouts]} of {panel_bottom - 6 - text_top} px")
    for side in sides:
        print(f"{side['name']}: {side['words']} words, {len(side['tokens'])} tokens, first {side['first']:.3f} s, "
              f"done {side['done']:.3f} s, peak {side['peak']:.3f} GiB")
    for b in (2, 4, 8, 16):
        own = [c for c in blurt["chars"] if c[2] == b]
        span = sorted({c[1] for c in own})
        print(f"{b:>2}-bit: tokens {span[0]}-{span[-1]}, starts {''.join(c[0] for c in own)[:30]!r}")
    print("switch events (s):", [round(s["s"], 3) for s in blurt["switches"]])
    print(f"frames {moving} + {round(HOLD_S * FPS)} hold = {(moving + round(HOLD_S * FPS)) / FPS:.2f} s")
    for path in (MP4, GIF, PNG):
        print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["decode", "render"])
    {"decode": decode, "render": render}[parser.parse_args().step]()
