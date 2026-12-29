"""Render synchronized optical, weld and loaded carrier views from one completed run."""
import argparse
from pathlib import Path
import json
import gzip
import os
import shutil
import subprocess

from PIL import Image, ImageOps, ImageDraw, ImageFont


def font(size):
    if os.name == "nt":
        return ImageFont.truetype("malgunbd.ttf", size)
    path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    if not Path(path).exists():
        raise RuntimeError("Install Noto Sans CJK Bold to render Korean captions")
    return ImageFont.truetype(path, size, index=1)


def read_drive(report, data, shots):
    j, s = next((i, s) for i, s in enumerate(data["sequence"])
                if s["cycle"] == 3 and s["phase"] == "SUPPLY_TRANSPORT")
    with gzip.open(report.with_suffix(".ticks")/f"{j:04d}.jsonl.gz") as f:
        for tick, line in enumerate(f, s["begin"]+1):
            if tick in shots:
                r = json.loads(line)
                if r["phase"] != s["phase"] or abs(r["time_s"]-tick/120) > 1.e-6:
                    raise ValueError("wrong supply feedback")
                yield tick, r


def frames(report, data):
    """One frame per actual camera exposure in the measured overlap."""
    if (data["status"] != "PASSED_SIMULATED_PARALLEL_LINE" or data["errors"]
            or not data["capture"]["complete"]):
        raise ValueError("a successful capture is required")
    scan, weld = data["cycles"][:2]
    start = next(s["begin"] for s in data["sequence"] if s["cycle"] == 2 and s["group"] == "TRACE")
    first = next(s["begin"] for s in data["sequence"] if s["cycle"] == 1 and s["group"] == "VISION")
    window, = data["summary"]["triple_windows"]
    travel, = data["summary"]["triple_translation_windows"]
    shots = {first+t: k for k, t in enumerate(scan["scan"]["sample_ticks"][:-1])
             if window["begin"] < first+t <= window["end"]}
    if (not shots or [{"step": t, "sector": k} for t, k in shots.items()] != data["synchronized_views"]
            or any(b-a != 20 for a, b in zip(shots, list(shots)[1:]))):
        raise ValueError("inconsistent exposure times")
    drive = dict(read_drive(report, data, shots))
    if drive.keys() != shots.keys():
        raise ValueError("missing AMR feedback")
    gallery = report.with_suffix(".views")
    camera = report.with_suffix(".rgb")/"01"/"sensor"
    title, heading, caption, small = map(font, (28, 23, 20, 16))
    white, grey = "#f6fbff", "#afc5d9"
    for tick, sector in shots.items():
        step = weld["weld_samples"][tick-start-1]
        rail = drive[tick]["cradle_n"]
        if not step["arc"] or min(sum(rail[:2]), sum(rail[2:])) <= .01:
            raise ValueError("inactive torch or unloaded carrier")
        x, y = [a+b for a, b in zip(drive[tick]["cradle_m"][:2], data["stage_origin_m"])]
        straight = travel["begin"] < tick <= travel["end"]
        phase = "직선 운반" if straight else "방향 전환"
        files = [camera/f"{sector:05d}.png", gallery/f"weld_{sector:03d}.png", gallery/f"supply_{sector:03d}.png"]
        if files[1].read_bytes() == files[2].read_bytes():
            raise ValueError("duplicate scene views")
        c = Image.new("RGB", (1280, 720), "#091725")
        d = ImageDraw.Draw(c)
        d.text((20, 39), "FDW-OPS    /    파이프 병렬 생산", font=title, fill=white, anchor="lm")
        d.text((1260, 40), f"ISAAC SIM    /    {tick/120:.2f} s    /    #{tick:,}",
               font=caption, fill=grey, anchor="rm")
        info = [("01    비드 외관 검사", f"카메라   {sector+1} / 180    ·    {2*sector}°", "#4fe5bd"),
                ("02    원주 용접", f"아크 작동    ·    토치 간격   {step['gap_m']*1000:.2f} mm", "#ffbf56"),
                ("03    AMR B 공급", f"{phase}    ·    X {x:.2f}    Y {y:.2f} m", "#87c7ff")]
        for i, (path, (name, details, hue)) in enumerate(zip(files, info)):
            left = 19+i*418
            d.rounded_rectangle((left, 82, left+406, 529), 12, fill="#13273c")
            d.text((left+18, 122), name, font=heading, fill=hue, anchor="lm")
            with Image.open(path) as img:
                c.paste(ImageOps.fit(img.convert("RGB"), (406, 300), method=Image.Resampling.LANCZOS), (left, 162))
            d.text((left+18, 494), details, font=caption, fill=white, anchor="lm")
        begin, end = window["begin"], window["end"]
        d.text((20, 570), f"동시 작업   {(end-begin)/120:.1f}초    ·    직선 운반   "
               f"{(travel['end']-travel['begin'])/120:.1f}초", font=caption, fill=white, anchor="lm")
        d.text((1260, 570), "같은 물리 시점   /   1배속", font=caption, fill=grey, anchor="rm")
        def at(t):
            return 20+round(1240*(t-begin)/(end-begin))
        d.line((20, 615, 1260, 615), fill="#38506a", width=12)
        d.line((at(travel["begin"]), 615, at(travel["end"]), 615), fill="#87c7ff", width=12)
        d.line((at(tick), 598, at(tick), 632), fill=white, width=5)
        d.text((20, 664), "가상 시험관 250 g    ·    모의 비드와 원주 회전    ·    지정 경로 AMR",
               font=small, fill=grey, anchor="lm")
        yield c


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", type=Path)
    args = ap.parse_args()
    path = args.report
    data = json.loads(path.read_text(encoding="utf8"))
    count = len(data["synchronized_views"])
    if not count:
        raise ValueError("run with --capture")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        out = path.with_suffix(".mp4")
        command = [ffmpeg, "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
                   "-r", "6", "-i", "pipe:0", "-c:v", "libx264", "-crf", "17", "-r", "24",
                   "-pix_fmt", "yuv420p", str(out)]
    else:
        out = path.with_suffix(".webm")
        command = ["gst-launch-1.0", "-q", "fdsrc", "fd=0", "!", "rawvideoparse", "format=rgb",
                   "width=1280", "height=720", "framerate=6/1", "!", "videoconvert", "!",
                   "video/x-raw,format=I420", "!", "vp8enc", "deadline=1", "threads=4", "target-bitrate=3200000",
                   "!", "webmmux", "!", "filesink", "location="+str(out)]
    still = path.with_suffix(".jpg")
    if out.exists() or still.exists():
        raise FileExistsError("move the existing video and still before exporting again")
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for i, image in enumerate(frames(path, data)):
            if i == count//2:
                image.save(still, quality=95)
            writer.stdin.write(image.tobytes())
        writer.stdin.close()
        if writer.wait() or not out.stat().st_size:
            raise RuntimeError("video encoding failed")
    print(out)
    print(still)


if __name__ == "__main__":
    main()
