"""Side-by-side demo clip, replayed from the logged token times of two benchmark runs.

Two steps, because Pillow is not in the project .venv (Git Bash, from the repo root):

    .venv/Scripts/python.exe python/phase4/demo.py decode
    UV_CACHE_DIR=D:/Tools/cache/uv uv run --no-project --with pillow python/phase4/demo.py render

`decode` writes the text after every token to D:/Tools/tmp/demo_text.json (the model
directory is only read). `render` writes docs/demo.mp4 and docs/demo.gif with ffmpeg.
No GPU is used.
"""

import argparse
import bisect
import json
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "phase4" / "bench" / "runs"
MODEL = Path(r"D:\Research Paper\models\Qwen2.5-3B-Instruct")
TEXT_JSON = Path(r"D:\Tools\tmp\demo_text.json")
MP4 = ROOT / "docs" / "demo.mp4"
GIF = ROOT / "docs" / "demo.gif"
PANELS = [
    ("16-bit only", "Qwen2.5-3B-Instruct__direct-16__t0.5__r3.json"),
    ("2-bit start", "Qwen2.5-3B-Instruct__prog-2-rebuild__t0.5__r3.json"),
]

WIDTH, HEIGHT, FPS, HOLD_S = 1280, 720, 30, 1.5
HEADER = "Qwen2.5-3B on an RTX 5070, disk reads limited to 0.5 GB/s"
FOOTER = ("Replay of logged token times, real speed. The right side is all 2-bit. GSM8K maths at this disk speed: "
          "2-bit start 33 of 100 right, 16-bit 87 of 100.")
BG, PANEL, EDGE = (13, 17, 23), (22, 27, 34), (48, 54, 61)
FG, DIM = (230, 237, 243), (154, 164, 175)
WAIT, BUSY, DONE = (210, 153, 34), (88, 166, 255), (63, 185, 80)


def decode():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    panels = []
    for title, name in PANELS:
        run = json.loads((RUNS / name).read_text(encoding="utf-8"))
        ids = run["token_ids"]
        # Whole prefixes, so a character split over several tokens decodes correctly.
        prefixes = [tokenizer.decode(ids[:n], skip_special_tokens=True).rstrip("\ufffd")
                    for n in range(1, len(ids) + 1)]
        start = run["process_ms_at_main"]
        panels.append({
            "title": title,
            "seconds": [(ms + start) / 1000 for ms in run["token_ms"]],
            "bits": run["token_bits"],
            "ttft_s": run["ttft_process_ms"] / 1000,
            "total_s": run["tokens_process_ms"] / 1000,
            "text": prefixes,
        })
    TEXT_JSON.parent.mkdir(parents=True, exist_ok=True)
    TEXT_JSON.write_text(json.dumps(panels), encoding="utf-8")
    print(f"wrote {TEXT_JSON}")


def wrap(text, font, width):
    """Word-wrap to a pixel width, keeping newlines and breaking over-long words."""
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for i, word in enumerate(paragraph.split(" ")):
            candidate = f"{line} {word}" if i else word
            if font.getlength(candidate) <= width:
                line = candidate
                continue
            if line.strip():
                lines.append(line)
            line = word
            while font.getlength(line) > width:
                cut = len(line) - 1
                while cut > 1 and font.getlength(line[:cut]) > width:
                    cut -= 1
                lines.append(line[:cut])
                line = line[cut:]
        lines.append(line)
    return lines


def render():
    from PIL import Image, ImageDraw, ImageFont

    fonts = Path(r"C:\Windows\Fonts")

    def font(name, size):
        return ImageFont.truetype(str(fonts / name), size)

    header = font("segoeuib.ttf", 32)
    title = font("segoeuib.ttf", 28)
    clock = font("consolab.ttf", 40)
    state = font("segoeui.ttf", 22)
    body = font("segoeui.ttf", 19)
    footer = font("segoeui.ttf", 17)

    panels = json.loads(TEXT_JSON.read_text(encoding="utf-8"))
    pan_w, pan_top, pan_bottom = 604, 76, 676
    text_top, line_h, pad = 222, 26, 22
    max_lines = (pan_bottom - 14 - text_top) // line_h
    wrapped = {}

    end = max(panel["seconds"][-1] for panel in panels)

    def frame(t):
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        draw.text((WIDTH / 2, 38), HEADER, font=header, fill=FG, anchor="mm")
        for k, panel in enumerate(panels):
            left = 24 + k * (pan_w + 24)
            x, right = left + pad, left + pan_w - pad
            draw.rounded_rectangle((left, pan_top, left + pan_w, pan_bottom), 12,
                                   fill=PANEL, outline=EDGE, width=2)
            n = bisect.bisect_right(panel["seconds"], t)
            draw.text((x, 118), panel["title"], font=title, fill=FG, anchor="ls")
            draw.text((right, 118), f"{min(t, end):4.1f} s", font=clock, fill=FG, anchor="rs")
            if n == 0:
                label, colour = "loading weights...", WAIT
            elif n < len(panel["seconds"]):
                label, colour = f"writing at {panel['bits'][n - 1]}-bit", BUSY
            else:
                label, colour = f"{n} tokens in {panel['total_s']:.1f} s", DONE
            draw.text((x, 162), label, font=state, fill=colour, anchor="ls")
            if n:
                draw.text((right, 162), f"first token {panel['ttft_s']:.1f} s",
                          font=state, fill=DIM, anchor="rs")
            draw.line((x, 192, right, 192), fill=EDGE, width=1)
            if n:
                if (k, n) not in wrapped:
                    wrapped[k, n] = wrap(panel["text"][n - 1].rstrip(), body, pan_w - 2 * pad)
                for row, line in enumerate(wrapped[k, n][-max_lines:]):
                    draw.text((x, text_top + row * line_h), line, font=body, fill=FG)
        draw.text((WIDTH / 2, 699), FOOTER, font=footer, fill=DIM, anchor="mm")
        return image.tobytes()

    last = math.ceil(end * FPS)
    ffmpeg = ["ffmpeg", "-y", "-loglevel", "error", "-filter_threads", "4"]
    MP4.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        ffmpeg + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
                  "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow",
                  "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                  "-threads", "4", str(MP4)],
        stdin=subprocess.PIPE)
    for i in range(last + 1):
        data = frame(i / FPS)
        encoder.stdin.write(data)
    for _ in range(round(HOLD_S * FPS)):
        encoder.stdin.write(data)
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("ffmpeg failed on the mp4")

    palette = ("fps=12,scale=960:-1:flags=lanczos,split[a][b];"
               "[a]palettegen=stats_mode=diff[p];"
               "[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run(ffmpeg + ["-threads", "4", "-i", str(MP4), "-vf", palette,
                             "-loop", "0", "-threads", "4", str(GIF)], check=True)
    for path in (MP4, GIF):
        print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["decode", "render"])
    {"decode": decode, "render": render}[parser.parse_args().step]()
