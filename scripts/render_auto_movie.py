"""Annotate Isaac schedule replay frames with both active stations and the dispatch log."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 900
WHITE, DIM, BLUE, MINT, GOLD, RED = "#f2f7fc", "#a4bbd0", "#7edfff", "#65e3b6", "#ffc16c", "#ff8e94"
DARK, PANEL = "#091725", "#122841"
CODE = dict(PASS=MINT, REWORK=GOLD, FAIL=RED)
STEPS = dict(INDEX="공급 위치 정렬", SUPPLY="자재 공급", LOAD="파지와 지그 안착",
             COUPLE="토치 장착", TRACE="토치 접근·복귀", RETURN="그리퍼 재장착",
             RELEASE="클램프 해제", DELIVER="검사대 인계", CLEAR="시야 확보", VISION="외관 검사",
             SORT="등급별 분류", RESET="다음 작업 준비", RELOAD="재용접품 회수", BACK="빈차 복귀")
PHASES = dict(WELD="원주 용접", BACK_LOADED="재용접 회송", TRANSPORT="검사대로 이송",
              SUPPLY_TRANSPORT="용접대로 공급", CLAMP_CLOSE="지그 고정", INFEED_EXTEND="파이프 공급",
              INFEED_LOWER="AMR에 적재", INFEED_RETRACT="포크 복귀", TO_AMR="AMR에 적재",
              TO_INSPECTION="검사대 안착", UNLOAD_LIFT="파이프 인양", SEEK_REWELD="재용접 랙 접근")
KINDS = dict(raw="신규 공급", delivery="검사 이송", repair="재용접 우선")


@lru_cache(None)
def font(size, bold=True):
    base = Path("/usr/share/fonts/opentype/noto")
    name = "NotoSansCJK-"+("Bold" if bold else "Regular")+".ttc"
    if (base/name).is_file():
        return ImageFont.truetype(str(base/name), size, index=1)
    return ImageFont.truetype("C:/Windows/Fonts/"+("malgunbd.ttf" if bold else "malgun.ttf"), size)


def label(s):
    if not s:
        return "대기"
    suffix = " 재작업" if s["attempt"] == 2 else ""
    action = PHASES.get(s["phase"], STEPS[s["group"]])
    return f"{s['part_id'][-2:]}번{suffix}  ·  {action}"


def clock(t):
    return f"{int(t//3600):02d}:{int(t//60%60):02d}:{int(t%60):02d}"


def annotate(report, shot, photo):
    if photo.size != (1280, 720):
        raise ValueError("expected 1280x720 viewport")
    im = Image.new("RGB", (W, H), DARK)
    im.paste(photo, (0, 78))
    d = ImageDraw.Draw(im)

    def text(x, y, value, size, color=WHITE, right=False, bold=True):
        d.text((x, y), value, font=font(size, bold), fill=color, anchor="rm" if right else "lm")

    t, n = shot["t"], report["n"]
    tick = round(t*report["hz"])
    stats = report["comparison"]["dynamic"]
    current = shot["focus"]
    color = GOLD if current.get("attempt") == 2 or current.get("phase") == "BACK_LOADED" else BLUE
    text(24, 37, "FDW-OPS", 29, MINT)
    text(191, 36, "무인 연속 생산", 27)
    text(455, 37, label(current) if current else "최종 분류 완료", 26, color)
    text(1248, 36, "Isaac Sim   /   기존 관절 기록과 새 배차 경로 재생", 20, DIM, True)
    text(1571, 36, clock(t), 31, WHITE, True)
    d.rectangle((1296, 78, 1581, 797), fill=PANEL)
    left = 1317
    text(left, 113, "공정 진행", 20, DIM)
    text(1559, 113, f"{shot['completed']} / {n}개", 23, MINT, True)
    for i, (key, name) in enumerate((("weld", "용접 로봇"), ("receiver", "검사 로봇"))):
        y = 180+i*106
        op = shot[key]
        text(left, y, name, 19, DIM)
        text(left, y+38, label(op), 18, GOLD if op.get("attempt") == 2 else WHITE)
        if op:
            d.rectangle((left, y+65, left+242, y+68), fill="#39516b")
            d.rectangle((left, y+65, left+int(242*op["u"]), y+68), fill=BLUE)
    for i, k in enumerate("AB"):
        y = 392+i*85
        op = next((s for s in report["sequence"] if s["begin"] <= tick < s["end"]
                   and s["carrier"] == k), None)
        text(left, y, "AMR "+k, 18, BLUE if k == "A" else "#c6b6ff")
        if not op:
            # A pipe can be aboard while held waiting for a route reservation.
            wait = next((s for s in report["sequence"] if s["phase"] == "TRANSPORT"
                         and s["carrier"] == k and s["begin"] > tick), None)
            if wait and any(s["phase"] == "AMR_CLEAR" and s["group"] == "DELIVER"
                            and s["cycle"] == wait["cycle"] and s["end"] <= tick
                            for s in report["sequence"]):
                text(left, y+33, wait["part_id"][-2:]+"번  ·  통로 대기", 18, GOLD)
            else:
                text(left, y+33, "정차", 18, DIM)
        else:
            text(left, y+33, label(op), 18)
    text(left, 571, "최근 검사 판정", 19, DIM)
    last = next((s for s in reversed(report["decisions"]) if s["tick"] <= tick), None)
    if last:
        verdict = last["decision"]["verdict"]
        text(left, 614, f"{last['part_id'][-2:]}번   {verdict}", 24, CODE[verdict])
    else:
        text(left, 614, "검사 전", 23)
    done = [s for s in stats["parts"] if s["lead_s"] <= t]
    for idx, (name, part, col) in enumerate((("출하", "PASS", MINT), ("격리", "FAIL", RED))):
        y = 688+idx*52
        text(left, y, name, 21, DIM)
        text(1559, y, f"{sum(s['verdict']==part for s in done)}개", 24, col, True)
    decision = next(s for s in reversed(report["dispatches"]) if s["tick"] <= tick)
    kind = decision["kind"]
    text(24, 838, "최근 배차", 20, DIM)
    text(145, 838, f"{decision['part_id'][-2:]}번  {KINDS[kind]}   →   AMR {decision['carrier']}",
         22, GOLD if kind == "repair" else MINT)
    text(532, 838, decision["reason"], 20, WHITE)
    text(1570, 838, "스케줄 모의 운전", 19, DIM, True)
    d.rectangle((25, 875, 1574, 881), fill="#25455e")
    d.rectangle((25, 875, 25+int(1549*t/stats["duration_s"]), 881), fill=MINT)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--fps", type=int, default=10, choices=range(1, 31))
    args = p.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    shots = json.loads((args.directory/"shots.json").read_text(encoding="utf-8"))
    if not shots or any(a["t"] >= b["t"] for a, b in zip(shots, shots[1:])):
        raise ValueError("expected time-ordered replay frames")
    fps = args.fps
    if shutil.which("ffmpeg"):
        out = args.directory/"FDW_Auto_3D.mp4"
        cmd = ["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1600x900", "-r", str(fps), "-i", "pipe:0", "-c:v", "libx264", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    else:
        out = args.directory/"FDW_Auto_3D.webm"
        cmd = ["gst-launch-1.0", "-q", "fdsrc", "fd=0", "!", "rawvideoparse", "format=rgb",
               "width=1600", "height=900", f"framerate={fps}/1", "!", "videoconvert", "!",
               "video/x-raw,format=I420", "!", "vp8enc", "deadline=1", "threads=6", "target-bitrate=4500000",
               "!", "webmmux", "!", "filesink", "location="+str(out)]
    if out.exists():
        raise FileExistsError(out)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, shot in enumerate(shots):
            with Image.open(args.directory/f"{i:05d}.png") as photo:
                proc.stdin.write(annotate(report, shot, photo).tobytes())
        proc.stdin.close()
        if proc.wait() or not out.stat().st_size:
            raise RuntimeError("replay encoding failed")
    print(out)


if __name__ == "__main__":
    main()
