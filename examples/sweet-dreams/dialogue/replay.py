"""Render the three approved portrait takes and build their synchronized review sheet."""
import argparse
import io
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


DIALOGUE = Path(__file__).resolve().parent
CASE = DIALOGUE.parent
MOTION = CASE.parents[1] / "scripts" / "motion"
TAKES = (CASE / "take.json", DIALOGUE / "round-2.json", DIALOGUE / "round-3.json")


def review_media(films, output):
    panel_width, panel_height, fps = 216, 288, 10
    args = ["ffmpeg", "-v", "error", "-nostdin"]
    filters = []
    for i, film in enumerate(films):
        args.extend(["-i", str(film)])
        filters.append(f"[{i}:v]fps={fps},scale={panel_width}:{panel_height}[p{i}]")
    filters.append("[p0][p1][p2]hstack=inputs=3:shortest=1[comparison]")
    raw = subprocess.check_output([*args, "-filter_complex", ";".join(filters), "-map", "[comparison]",
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    size = (panel_width * 3, panel_height)
    frame_bytes = size[0] * size[1] * 3
    if len(raw) != 5 * fps * frame_bytes:
        raise ValueError("Expected three synchronized five-second films")

    sheet = Image.new("RGB", (size[0], size[1] + 38), "#203438")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for i, label in enumerate(("01   First take", "02   Quick tilt", "03   Locked camera")):
        pen.text((panel_width * i + 12, 10), label, fill="#fff0d4", font=font)
    frames = []
    for start in range(0, len(raw), frame_bytes):
        frame = sheet.copy()
        pixels = Image.frombytes("RGB", size, raw[start:start + frame_bytes])
        frame.paste(pixels, (0, 38))
        frames.append(frame)
    frames[0].save(output / "comparison.webp", save_all=True, append_images=frames[1:],
                   loop=0, duration=1000 // fps, quality=82, method=4)
    png = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-ss", "4.5", "-i", str(films[-1]),
                                   "-frames:v", "1", "-c:v", "png", "-f", "image2pipe", "pipe:1"])
    with Image.open(io.BytesIO(png)) as cover:
        cover.save(output / "cover.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory, e.g. runs/portrait-review")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    films = []
    for number, take in enumerate(TAKES, 1):
        job = output / f"round-{number}"
        subprocess.run([MOTION, "make", "--kind", "human", "--svg", CASE / "contours.svg",
                        "--rig", CASE / "rig.json", "--take", take, "--job", job], check=True)
        subprocess.run([MOTION, "finish", "--job", job, "--approve"], check=True)
        films.append(job / "film.mp4")
    review_media(films, output)
    print(output / "comparison.webp")


if __name__ == "__main__":
    main()
