"""Contact sheets and clips from rendered frames. System Python, PIL and ffmpeg.

python3 engine/ratchet_harness.py sheet --hero h.png --side90 s.png --macro34 m.png \
    --strip f38.png f44.png --title "01 Dawn Mist" --out sheet.png
python3 engine/ratchet_harness.py clip --frames renders/film --out film.mp4
"""

import argparse
from pathlib import Path
import re
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont

VIEWS = ("hero", "side90", "macro34")
PAPER, INK, MUTED, GAP = (14, 16, 18), (236, 236, 230), (150, 156, 156), 12


def _tile(path, width, label):
    image = Image.open(path).convert("RGB")
    image = image.resize((width, round(width * image.height / image.width)), Image.LANCZOS)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(max(11, width // 40))
    box = draw.textbbox((10, 8), label, font=font)
    draw.rectangle((box[0] - 5, box[1] - 4, box[2] + 5, box[3] + 4), fill=PAPER)
    draw.text((10, 8), label, font=font, fill=INK)
    return image


def _row(tiles):
    row = Image.new("RGB", (sum(t.width + GAP for t in tiles) - GAP, max(t.height for t in tiles)), PAPER)
    x = 0
    for tile in tiles:
        row.paste(tile, (x, 0))
        x += tile.width + GAP
    return row


def contact_sheet(views, out, strip=(), title="", width=1920, columns=6):
    """Held-out angles side by side, with an optional time strip underneath.

    `views` maps hero, side90 and macro34 to PNG paths. All three are required:
    a sheet without its held-out angles proves nothing about the shot.
    """
    missing = [name for name in VIEWS if name not in views]
    if missing:
        raise ValueError(f"Missing held-out views: {missing}")
    inner = width - 2 * GAP
    each = (inner - 2 * GAP) // 3
    rows = [_row([_tile(views[name], each, name) for name in VIEWS])]
    strip = [Path(p) for p in strip]
    across = min(columns, len(strip))
    for start in range(0, len(strip), columns):
        cell = (inner - (across - 1) * GAP) // across
        rows.append(_row([_tile(p, cell, p.stem) for p in strip[start : start + columns]]))
    header = 44 if title else 0
    sheet = Image.new("RGB", (width, header + GAP + sum(r.height + GAP for r in rows)), PAPER)
    if title:
        ImageDraw.Draw(sheet).text((GAP, 14), title, font=ImageFont.load_default(20), fill=MUTED)
    y = header + GAP
    for row in rows:
        sheet.paste(row, (GAP, y))
        y += row.height + GAP
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def frame_numbers(directory):
    """Sorted frame indices. A gap would silently change the film's timing."""
    found = sorted(
        int(m[1]) for p in Path(directory).iterdir() if (m := re.fullmatch(r"frame_(\d{4})\.png", p.name))
    )
    if not found:
        raise FileNotFoundError(f"No frame_####.png files in {directory}")
    gaps = sorted(set(range(found[0], found[-1] + 1)) - set(found))
    if gaps:
        raise ValueError(f"Missing frames {gaps} in {directory}")
    return found


def make_clip(directory, out, fps=24, crf=16):
    """Encode a complete frame sequence as a browser-ready H.264 MP4."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg was not found on PATH")
    first = frame_numbers(directory)[0]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    source = [
        "-framerate",
        str(fps),
        "-start_number",
        str(first),
        "-i",
        str(Path(directory) / "frame_%04d.png"),
    ]
    codec = ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p"]
    web = ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-movflags", "+faststart"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *source, *codec, *web, str(out)], check=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("sheet", help="hero | side90 | macro34, plus an optional frame strip")
    for name in VIEWS:
        sheet.add_argument(f"--{name}", type=Path, required=True)
    sheet.add_argument("--strip", type=Path, nargs="*", default=[])
    sheet.add_argument("--title", default="")
    sheet.add_argument("--out", type=Path, required=True)
    clip = commands.add_parser("clip", help="MP4 from a frame_####.png directory")
    clip.add_argument("--frames", type=Path, required=True)
    clip.add_argument("--fps", type=int, default=24)
    clip.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sheet":
        views = {name: getattr(args, name) for name in VIEWS}
        print(contact_sheet(views, args.out, args.strip, args.title))
    else:
        print(make_clip(args.frames, args.out, args.fps))


if __name__ == "__main__":
    main()
