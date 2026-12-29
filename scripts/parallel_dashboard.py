"""Create an offline Korean production dashboard from completed simulator reports.

The serial report is normalized to the parallel inspection service time.
Optional media are embedded in the HTML, which needs no server or CDN.
"""
import argparse
import base64
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fdw_sim.visualization import parallel_line
from fdw_sim.visualization import parallel_metrics as metrics
from fdw_sim.visualization.parallel_fleet import StagedSupply

HZ = metrics.HZ
NAMES = {
    "INDEX": "공급대 정렬", "SUPPLY": "AMR 적재", "LOAD": "용접 지그에 안착",
    "COUPLE": "클램핑 · 토치 결합", "TRACE": "용접 준비 · 후퇴",
    "RETURN": "그리퍼 재장착", "RELEASE": "클램프 해제",
    "DELIVER": "검사대 이송", "CLEAR": "검사 시야 확보", "VISION": "RGB 외관 검사",
    "SORT": "판정별 랙에 분류", "RESET": "재용접 랙 접근",
    "RELOAD": "재용접품 회수", "BACK": "용접대로 반송",
}
PHASES = {
    "WELD": "아크 용접", "SUPPLY_DOCK": "용접대 도킹",
    "SUPPLY_TRANSPORT": "용접대로 운반", "FINAL_APPROACH": "도크 진입",
    "TRANSPORT": "검사대로 운반",
}
STAGES = {
    "raw": "원자재 투입", "infeed": "자재 공급", "weld": "용접",
    "outbound": "검사대 이송", "inspection": "검사대 안착",
    "scan": "외관 검사", "sorting": "자동 분류", "rework": "재용접 재투입",
}


def traces(segments, stats):
    """Exclude empty returns from pipe histories and expand the third carrier's turns."""
    bars = {p["part_id"]: [] for p in stats["parts"]}
    for s in metrics._split_staged(segments):
        stage, _ = metrics._tasks(s)
        if stage is None or s["phase"] == "STAGED":
            continue
        group, phase = s["group"], s["phase"]
        part, attempt = s["part_id"], s["attempt"]
        a, b = s["begin"], s["end"]
        if part == "TUBE_03" and phase == "SUPPLY_TRANSPORT":
            for leg in StagedSupply().legs[:-1]:
                end = a + round(leg.duration * HZ)
                kind = "turn" if leg.start[:2] == leg.end[:2] else "drive"
                name = "AMR B 회전" if kind == "turn" else "AMR B 직선 운반"
                bars[part].append([a, end, kind, name, attempt])
                a = end
            if a != b:
                raise ValueError("unexpected pipe 03 staging route")
            continue
        name = PHASES.get(phase, NAMES[group])
        if phase in ("TRANSPORT", "SUPPLY_TRANSPORT", "FINAL_APPROACH", "BACK_LOADED"):
            name = f"AMR {s['carrier']} · {name}"
        if group == "DELIVER" and phase != "TRANSPORT":
            name = "검사대에 안착" if stage == "inspection" else "용접품 인계"
        kind = {"WELD": "arc", "RGB_SCAN": "scan"}.get(phase, "work")
        bars[part].append([a, b, kind, name, attempt])
    for q in stats["queue_intervals"]:
        name = "도크 앞 대기" if q["next_phase"] == "STAGED" else STAGES[q["stage"]] + " 대기"
        bars[q["part_id"]].append([q["begin"], q["end"], "wait", name, q["attempt"]])
    for part in stats["parts"]:
        merged = []
        tick = 0
        for row in sorted(bars[part["part_id"]]):
            if row[0] != tick:
                raise ValueError("pipe timeline is discontinuous")
            if merged and merged[-1][2:] == row[2:]:
                merged[-1][1] = row[1]
            else:
                merged.append(row)
            tick = row[1]
        if tick != round(part["lead_s"] * HZ):
            raise ValueError("incorrect final timestamp")
        bars[part["part_id"]] = merged
    return bars


def build(run, base):
    report, serial = (json.loads(path.read_text(encoding="utf-8")) for path in (run, base))
    if (report["status"] != "PASSED_SIMULATED_PARALLEL_LINE" or report["errors"] != []
            or report["dt_sec"] != 1 / HZ):
        raise ValueError("expected a completed parallel batch at 120 Hz")
    parallel_line.validate_results(report["cycles"], report["occupancy"])
    seq = report["sequence"]
    a = metrics.analyze(seq, report["cycles"])
    if a["steps"] != report["physics"]["completed_physics_steps"]:
        raise ValueError("missing or extra physics steps")
    if a != report["summary"]:
        raise ValueError("parallel summary differs from recorded intervals")
    b = metrics.analyze(metrics.serial_segments(serial), serial["cycles"])
    diff = metrics.compare(b, a)
    if (len(a["triple_translation_windows"]) != 1 or len(a["triple_windows"]) != 1
            or not any(q["next_phase"] == "STAGED" for q in a["queue_intervals"])):
        raise ValueError("expected a three-way overlap and staged third delivery")
    results = []
    for c in report["cycles"]:
        d = c["decision"]
        for v in (c["scan"]["gap_deg"], c["scan"]["coverage_deg"], d["score"]):
            if type(v) not in (int, float) or not math.isfinite(v):
                raise ValueError("invalid camera reading")
        results.append(dict(part=c["part_id"], attempt=c["attempt"], verdict=d["verdict"],
                            gap=c["scan"]["gap_deg"], coverage=c["scan"]["coverage_deg"],
                            score=d["score"], rack=c["slot"]))
    results.sort(key=lambda c: (c["part"], c["attempt"]))
    return dict(parallel=a, serial=b, diff=diff, hz=HZ, bars=traces(seq, a),
                results=results, stages=STAGES, source=run.name, baseline=base.name,
                unadjusted=serial["physics"]["completed_physics_steps"] / HZ)


def media(still, video):
    """Embed only locally supplied visual evidence."""
    markup = ""
    if video:
        content = video.read_bytes()
        if len(content) >= 16 and content[4:8] == b"ftyp":
            mime = "video/mp4"
        elif content.startswith(b"\x1a\x45\xdf\xa3") and b"webm" in content[:128]:
            mime = "video/webm"
        else:
            raise ValueError("expected an MP4 or WebM video of the simultaneous operations")
        source = f"data:{mime};base64," + base64.b64encode(content).decode("ascii")
        markup += ('<section class="capture"><h3>세 공정 동시 촬영 영상</h3>'
                   '<p class="sub">세 화면은 같은 시뮬레이션 시점에 촬영했습니다. 영상과 위 시간축은 개별 재생됩니다.</p>'
                   '<video controls playsinline preload="metadata" aria-label="세 공정 동시 촬영 영상" '
                   f'width="1600" height="900" src="{source}">'
                   '이 브라우저에서 동영상을 재생할 수 없습니다.</video></section>')
    if still:
        content = still.read_bytes()
        if not content.startswith(b"\xff\xd8\xff"):
            raise ValueError("expected a JPEG of the three synchronized views")
        jpeg = base64.b64encode(content).decode("ascii")
        markup += ('<details class="capture"><summary>세 공정의 동시 작업 화면 보기</summary>'
                   '<p class="sub">같은 시점에 촬영한 시뮬레이션 화면입니다. 시간축을 움직여도 촬영 시점은 고정됩니다.</p>'
                   '<img width="1600" height="900" alt="01번 외관 검사, 02번 용접과 03번 AMR 공급이 동시에 진행되는 화면" '
                   'src="data:image/jpeg;base64,' + jpeg + '"></details>')
    return markup


def render(data, still=None, video=None):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return HTML.replace("__MEDIA__", media(still, video)).replace("__PAYLOAD__", raw.replace("<", "\\u003c"))


def generate(report, baseline, out, *, still=None, video=None):
    for path in (report, baseline, still, video):
        if path is None:
            continue
        if out.resolve() == path.resolve() or (out.exists() and out.samefile(path)):
            raise ValueError(f"output would overwrite an input: {path}")
    if out.suffix.lower() not in (".html", ".htm"):
        raise ValueError("expected an HTML output path")
    html = render(build(report, baseline), still, video)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="completed parallel-line JSON report")
    parser.add_argument("--baseline", type=Path, required=True, help="completed serial multi-line JSON report")
    parser.add_argument("--still", type=Path, help="JPEG showing simultaneous operations")
    parser.add_argument("--video", type=Path, help="MP4 or WebM showing simultaneous operations")
    parser.add_argument("--out", type=Path, default=Path("FDW_Parallel.html"), help="output HTML file")
    args = parser.parse_args()
    try:
        generate(args.report, args.baseline, args.out, still=args.still, video=args.video)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        parser.error(str(exc))
    print(args.out.resolve())


HTML = r"""<!doctype html>
<html lang="ko"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>파이프 병렬 생산 분석 | FDW-OPS</title>
<style>
:root{color-scheme:light;--navy:#0a1c2c;--ink:#122c40;--dim:#50667b;--line:#dce4eb;--teal:#007965;--blue:#2762a5;--amber:#995716;--label:200px}
*{box-sizing:border-box}
body{margin:0;background:#f1f5f7;color:var(--ink);font:15px/1.55 "Malgun Gothic","Apple SD Gothic Neo",sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0}h1{font-size:clamp(26px,3vw,38px);letter-spacing:-.06em}h2{font-size:22px;letter-spacing:-.04em}h3{font-size:17px}small,.sub{font-size:13px;color:var(--dim)}
strong,b,.num{font-family:Arial,"Malgun Gothic",sans-serif}
.wrap{width:min(1200px,94%);margin:auto}
header{background:var(--navy);color:#f6fcff;padding:26px 0 34px}
header .sub{color:#b4cadd}.brand,.tag{font:bold 12px Arial,sans-serif;letter-spacing:.13em}.brand{color:#67e6c7;font-size:16px}
.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.top{border-bottom:1px solid #2a4156;padding-bottom:15px;margin-bottom:18px}.top .sub{letter-spacing:.01em}
.hero{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;margin:22px 0 26px;gap:12px}
.hero>div{border-left:1px solid #35485e;padding:0 0 0 22px}.hero>div:first-child{border:0;padding:0}
.big{font:bold clamp(28px,3vw,39px) Arial;letter-spacing:-.04em;margin:4px 0}
.unit{font:bold 15px "Malgun Gothic",sans-serif;letter-spacing:-.03em}
.plus{color:#6eeac7}.down{color:var(--teal)}.up{color:#a54a1d}.muted{color:var(--dim)}
.panel{border:1px solid var(--line);border-radius:14px;background:white;padding:25px;margin:18px auto;box-shadow:0 2px 5px #10314b05}
.timeline{padding:22px 26px 20px;background:#112b40;border:1px solid #294a61;border-radius:14px;--mint:#56e2be;--gold:#ffbf5b;--sky:#8dc8ff;--bar:#39627b}
.highlight{font:700 26px Arial;color:#74eaca}
.timeline h2{font-size:21px}.timeline p{margin-top:5px}
.controls{margin-top:16px;display:flex;flex-wrap:wrap;gap:7px;align-items:center}
button,select{cursor:pointer;font:700 13px/1.4 "Malgun Gothic",sans-serif;padding:8px 12px;border-radius:7px;border:1px solid #bacad6;color:#17364e;background:#fff}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #e1891d;outline-offset:3px}
button:hover{background:#e8f3f7}
.timeline button,.timeline select{border-color:#456078;color:#d5e9f7;background:#1d3c55}.timeline button:hover{background:#2e5674}
.timeline button[aria-pressed=true]{color:#112b40;background:#d3f8f1;border-color:#d3f8f1}
#time{font:700 22px Arial;min-width:110px;text-align:right;color:white}
.timeline input{width:100%;margin:0;display:block;cursor:ew-resize;accent-color:#65e5c4}
.plot{position:relative;margin:8px 0 10px var(--label);padding:24px 0 0;cursor:crosshair;touch-action:pan-y}
.track{position:relative;height:57px;display:flex;align-items:center;pointer-events:none}
.track:before{content:"";position:absolute;left:0;right:0;top:8px;height:41px;background:#0a2031;border-radius:5px}
.caption{position:absolute;width:var(--label);right:100%;padding-right:8px}.caption span{font-size:13px;display:block}
.caption b{font-size:15px;white-space:nowrap}
.bar{position:absolute;height:34px;line-height:34px;white-space:nowrap;text-align:center;overflow:hidden;font-size:13px;border-radius:3px;color:#eaf4ff;background:var(--bar);box-shadow:inset 1px 0 0 #0d273966}
.bar.scan,.bar.arc,.bar.drive,.bar.turn{font-weight:bold;color:#0b2537}
.bar.scan{background:var(--mint)}.bar.arc{background:var(--gold)}.bar.drive{background:var(--sky)}.bar.turn{background:#5fa3da}
.bar.wait{background:repeating-linear-gradient(135deg,#243d51,#243d51 5px,#2d495f 5px,#2d495f 8px);color:#d5e2ee}
.axis{position:absolute;top:0;bottom:0;border-left:1px solid #3d5267}
.tick{position:absolute;top:0;transform:translateX(-50%);white-space:nowrap;background:#112b40;color:#c6d7e9;font:13px Arial}
.marker{position:absolute;top:20px;bottom:0;border-left:2px solid #fff;pointer-events:none;filter:drop-shadow(0 1px 2px #000)}
.marker:before{content:'';display:block;position:absolute;left:-6px;width:0;height:0;border:5px solid transparent;border-top-color:white}
#selection{display:flex;gap:2px 20px;flex-wrap:wrap;margin:8px 0 0;color:#d6e7f3;font-size:13px}
#selection span{white-space:nowrap}
.capture{margin-top:16px;border-top:1px solid #446278;padding-top:14px}
.capture summary,.capture h3{color:#67e6c7;padding:0}
.capture img,.capture video{width:100%;height:auto;display:block;border-radius:9px;margin-top:12px;background:#0a1c2c}.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--dim)}
.key:before{content:"";display:inline-block;margin-right:5px;background:var(--c);width:.78em;height:.78em;border-radius:2px}
#slider{margin-left:var(--label);padding-top:2px}
.kicker{font:700 12px Arial;color:#007b68;margin-right:9px;vertical-align:4px}
.scroll{overflow:auto;margin-top:12px}
table{font-size:14px;border-collapse:collapse;width:100%;white-space:nowrap}
th,td{padding:11px 13px;border-bottom:1px solid #e5ebef;text-align:right}
th:first-child,td:first-child{text-align:left}
th{font-size:13px;font-weight:600;color:var(--dim);background:#f3f7fa}
td{font-family:Arial,"Malgun Gothic",sans-serif}td:first-child{font-weight:700}
tr:last-child td{border-bottom:none}tbody tr:hover{background:#f4fbfa}
.util{min-width:138px;width:26%}.stack{height:13px;display:flex;background:#e1eaf1;border-radius:3px;overflow:hidden}
.stack i{height:100%}
.insights{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;margin-top:16px}
.insights div{background:#f2f7f8;padding:16px 18px;border-radius:9px}.insights h3,.insights b{color:#006958}.insights p{font-size:14px;margin-top:5px;color:#324f61}
.note{margin:12px 0 0;color:var(--dim);font-size:13px}
.chip{display:inline-block;font:700 12px Arial;border-radius:4px;padding:5px 8px}.PASS{color:#006851;background:#def6ee}.FAIL{color:#a33038;background:#ffe7e6}.REWORK{color:#8e4c0a;background:#fff0d4}
summary{font-weight:bold;cursor:pointer;padding:9px 0}.method p{font-size:14px;color:#37566a;margin:12px 0}
footer{margin:20px 0 38px;font-size:12px;color:var(--dim);overflow-wrap:anywhere}
@media(max-width:820px){
:root{--label:124px}
.hero{grid-template-columns:1fr 1fr;gap:20px 8px}
.hero>div:nth-child(3){border:none;padding:0}
.hero>div{padding-left:15px}
.panel,.timeline{padding:16px}.insights{grid-template-columns:1fr;gap:8px}
.caption b{font-size:12px;white-space:normal;line-height:1.3;display:block}.caption span{font-size:12px}
.timeline .row{gap:4px}.tick{font-size:11px}
}
@media(max-width:520px){
:root{--label:90px}
body{font-size:14px}.top .sub{font-size:11px}.top{gap:3px}h2,.timeline h2{font-size:18px}
.big{font-size:28px}.unit{font-size:12px}.hero .sub{font-size:12px}.controls{gap:5px}
.timeline button,.timeline select{padding:7px 8px;font-size:12px}
#time{font-size:18px;min-width:0}.panel,.timeline{padding:14px 12px}
th,td{padding:10px}.caption span{font-size:11px}.plot{padding-top:19px}.tick{font-size:10px}
}
@media print{
@page{margin:9mm}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}body{font-size:12px;background:white}.wrap{width:100%}
header,.panel,.timeline{break-inside:avoid;padding:14px;margin:8px 0}header{padding:15px}
button,select,.controls,#slider{display:none}.hero{grid-template-columns:repeat(4,1fr)}
th,td{padding:7px 5px;font-size:11px}.util{min-width:75px;width:13%}.scroll{overflow:visible}.insights{gap:5px;grid-template-columns:repeat(3,1fr)}.insights div{padding:7px}.insights p{font-size:12px}
}
</style></head>
<body>
<header><div class="wrap">
<div class="row top"><span class="brand">FDW-OPS</span><span class="sub">Isaac Sim　 /　 병렬 생산 실험　 /　 120 Hz</span></div>
<h1>파이프 병렬 생산 분석</h1>
<p class="sub" id="headline"></p>
<div class="hero" id="hero"></div>
<section class="timeline">
<div class="row"><h2>검사 · 용접 · 자재 공급이 겹친 구간</h2><span class="highlight" id="overlap"></span></div>
<p class="sub" id="detail"></p>
<div class="row">
<div class="controls" id="views"><button data-view="focus">동시 작업</button><button data-view="all">전체 공정</button><button data-view="dock">도크 대기</button><button data-view="repair">재용접</button></div>
<div class="controls"><button id="play">▶ 재생</button><select id="speed" aria-label="재생 속도"><option value="1">1배속</option><option value="5">5배속</option><option value="20">20배속</option><option value="50">50배속</option></select><output id="time"></output></div>
</div>
<div class="plot" id="plot"></div>
<div id="slider"><input type="range" id="clock" step="1" aria-label="시뮬레이션 시점"></div>
<div id="selection"></div>
<p class="sub">시간축을 클릭하거나 슬라이더를 움직여 시점별 작업을 확인하세요. 사선은 파이프가 다음 작업을 기다리는 구간입니다.</p>
__MEDIA__
</section>
</div></header>
<main class="wrap">
<section class="panel">
<h2><span class="kicker">01</span>운영 방식과 생산량</h2>
<div class="insights" id="insights"></div>
<div class="scroll"><table id="comparison"></table></div>
<p class="note" id="basis"></p>
</section>
<section class="panel">
<div class="row"><h2><span class="kicker">02</span>설비별 가동률</h2>
<div class="legend"><span class="key" style="--c:#04846f">가동</span><span class="key" style="--c:#e5ac59">점유 중 정지</span><span class="key" style="--c:#e1eaf1">미배정</span></div></div>
<div class="scroll"><table id="equipment"></table></div>
<p class="note" id="toolnote"></p>
<details><summary>설비별 작업 시간 상세</summary><div class="scroll"><table id="breakdown"></table></div></details>
</section>
<section class="panel">
<div class="row"><h2><span class="kicker">03</span>공정별 대기시간</h2><small>단위　초</small></div>
<p class="sub">대기 없이 진행한 작업도 평균에 포함합니다. 설비의 정지시간과 파이프의 대기시간은 집계 기준이 다릅니다.</p>
<div class="scroll"><table id="queues"></table></div>
<p class="note" id="waitnote"></p>
<details><summary>대기 발생 시점과 소요 시간</summary><div class="scroll"><table id="gaps"></table></div></details>
</section>
<section class="panel">
<h2><span class="kicker">04</span>파이프별 처리 결과</h2>
<p class="sub" id="yield"></p>
<div class="scroll"><table id="pipes"></table></div>
<p class="note">세 파이프가 모두 준비된 0초부터 최종 분류가 끝날 때까지를 리드타임으로 계산합니다. 재용접 대기와 재검사를 포함합니다.</p>
<details open><summary>검사 카메라 판정 이력</summary><div class="scroll"><table id="optical"></table></div></details>
<p class="note">검사 점수는 합성 비드 영상의 연속성을 평가한 값입니다. 실제 용접부의 강도나 결함 확률을 뜻하지 않습니다.</p>
</section>
<section class="panel method">
<div class="row"><h2><span class="kicker">05</span>해석 범위와 계산 기준</h2><button id="download">분석 데이터 저장 (.json)</button></div>
<p><b>시간 기준</b>　시뮬레이션 물리 단계 120회가 1초입니다. 화면 렌더링 시간과 컴퓨터에서 실행하는 데 걸린 시간은 제외했습니다. 검사 시간은 RGB 촬영이 진행되는 전체 구간입니다.</p>
<p><b>가동률</b>　설비가 작업 명령을 수행한 시간의 합을 배치 소요 시간으로 나눴습니다. 로봇의 공구 교환과 복귀, AMR의 빈 차 이동과 회전을 포함합니다. 인계 중인 AMR, 도크 앞에서 대기하는 AMR, 촬영을 위해 멈춘 검사 로봇 등은 별도로 집계합니다. 아크는 용접 로봇의 작업에 포함되므로 두 행을 합산하지 않습니다.</p>
<p><b>대기시간</b>　이전 작업이 끝난 뒤 다음 작업을 시작할 때까지의 시간과 AMR이 도크 앞에서 순번을 기다린 시간을 합산했습니다. 파지 확인, 안착, 공구 교환 등 필수 동작은 공정 시간에 포함했습니다. 파이프별 대기 구간은 서로 겹칠 수 있습니다.</p>
<p><b>검증 범위</b>　가상 시편 3개로 진행한 단일 배치의 결과입니다. 최종 분류한 개수를 소요 시간으로 나눈 뒤 한 시간으로 환산했습니다. 양품 처리량에는 최종 합격한 파이프만 포함했습니다. 장시간 반복 운전, 실물 용접 품질, 실제 바퀴 동역학과 현장 안전성은 추가 검증이 필요합니다. 검사 영상에서는 비드와 광학 표식을 함께 회전시켰습니다. 파이프 자체의 물리 회전은 검증하지 않았습니다.</p>
</section>
<footer id="sources"></footer>
</main>
<script type="application/json" id="data">__PAYLOAD__</script>
<script>
"use strict";
const $=id=>document.getElementById(id), D=JSON.parse($("data").textContent);
const A=D.parallel, B=D.serial, G=D.diff, H=D.hz;
const n=(v,d=1)=>v.toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});
const sec=(v,d=1)=>n(v,d)+"초", pct=v=>n(v)+"%", short=p=>p.slice(-2)+"번";
const signed=(v,d=1)=>(v>0?"+":v<0?"−":"")+n(Math.abs(v),d);
const chip=v=>'<span class="chip '+v+'">'+v+'</span>';
const row=cells=>"<tr>"+cells.map(v=>"<td>"+v+"</td>").join("")+"</tr>";
function table(id,heads,rows){
  $(id).innerHTML="<thead><tr>"+heads.map(x=>"<th>"+x+"</th>").join("")+"</tr></thead><tbody>"+rows.map(row).join("")+"</tbody>";
}
function kpi(label,value,unit,caption){
  return '<div><span class="sub">'+label+'</span><div class="big">'+value+' <span class="unit">'+unit+'</span></div><span class="sub">'+caption+'</span></div>';
}
function diff(v,unit="",d=1,sign=1){
  return '<b class="'+(v===0?"muted":v*sign>0?"down":"up")+'">'+signed(v,d)+unit+'</b>';
}
$("headline").textContent="가상 시편 "+A.completed+"개　·　검사 "+A.inspections+"회　·　재용접 "+A.reworks+"회　·　최종 출하 대상 "+A.passed+"개　·　격리 "+A.failed+"개";
$("hero").innerHTML=kpi("배치 소요 시간",n(A.duration_s),"초",'직렬 기준 대비 <b class="plus">'+pct(G.duration_reduction_pct)+' 단축</b>')+
 kpi("최종 분류 처리량",n(A.throughput_per_hour,2),"개/시간",'직렬 기준 대비 <b class="plus">'+signed(G.throughput_gain_pct)+'%</b>')+
 kpi("양품 처리량",n(A.good_per_hour,2),"개/시간","최종 합격률 "+pct(A.final_yield*100))+
 kpi("평균 리드타임",n(A.mean_lead_s),"초","직렬 기준 대비 "+sec(G.mean_lead_saved_s)+" 단축");
const first=A.triple_windows[0], straight=A.triple_translation_windows[0];
const interval=w=>n(w.begin/H)+"~"+sec(w.end/H);
$("overlap").textContent=sec(A.triple_overlap_s);
$("detail").textContent=interval(first)+" 동안 01번 검사와 02번 아크 용접, 03번 적재 운행이 겹쳤습니다. AMR 회전을 제외한 직선 운반은 "+interval(straight)+"로 "+sec(A.triple_translation_s)+"입니다.";
const stage=A.queue_intervals.find(q=>q.next_phase==="STAGED"), prep=A.queue_intervals.find(q=>q.stage==="rework");
const prepStart=D.bars.TUBE_01.find(r=>r[4]===2)[0];
const views={
 focus:[Math.floor(first.begin/H/10-1)*10*H,Math.ceil(first.end/H/10+1)*10*H,(straight.begin+straight.end)/2,1],
 all:[0,A.steps,0,20],
 dock:[stage.begin-15*H,stage.end+15*H,(stage.begin+stage.end)/2,5],
 repair:[(prep?prep.end:prepStart)-12*H,A.steps,prep?prep.end:prepStart,20]
};
const colors=["#56e2be","#ffbf5b","#8dc8ff"];
const slider=$("clock"),plot=$("plot");
let lo,hi,tick,view,running=false,started,pivot,raf;
const position=t=>100*(t-lo)/(hi-lo)+"%";
function draw(){
  const tickCount=plot.clientWidth<380?3:plot.clientWidth<600?4:5;
  let markup="";
  for(let i=0;i<=tickCount;i++){
    const x=i/tickCount, mark=lo+x*(hi-lo);
    markup+='<div class="axis" style="left:'+x*100+'%"><span class="tick" style="transform:translateX('+(-100*x)+'%)">'+n(mark/H,mark%H===0?0:1)+'</span></div>';
  }
  for(const [i,p] of A.parts.entries()){
    const k=p.part_id;
    markup+='<div class="track"><div class="caption"><span style="color:'+colors[i]+'">파이프 '+k.slice(-2)+'</span><b id="state'+k+'"></b></div>';
    for(const [a,b,kind,label,attempt] of D.bars[k]){
      const left=Math.max(a,lo), right=Math.min(b,hi);
      if(right<=left)continue;
      const ratio=(right-left)/(hi-lo), w=ratio*plot.clientWidth;
      const name=label.replace("AMR B ","").replace("RGB 외관 검사","외관 검사");
      markup+='<div class="bar '+kind+'" style="left:'+position(left)+';width:'+100*ratio+'%">'+(w>14*name.length+10?name:"")+'</div>';
    }
    markup+='</div>';
  }
  plot.innerHTML=markup+'<div id="marker" class="marker"></div>';
}
function update(t){
  tick=Math.max(lo,Math.min(hi,Math.round(t)));
  slider.value=tick;
  $("marker").style.left=position(tick);
  $("time").textContent=sec(tick/H,2);
  let selected=[];
  for(const p of A.parts){
    const k=p.part_id;
    const item=D.bars[k].find(([b,e])=>b<=tick && tick<e);
    let state=item?(item[4]===2?"재작업 · ":"")+item[3]:"완료 · "+p.verdict;
    $("state"+k).textContent=state;
    if(item)selected.push("<span>"+short(k)+"　"+sec((item[1]-tick)/H)+" 후 전환</span>");
  }
  $("selection").innerHTML=selected.length?selected.join(""):"최종 분류를 마쳤습니다.";
}
function stop(){
  running=false;
  cancelAnimationFrame(raf);
  $("play").textContent="▶ 재생";
}
function frame(now){
  if(!running)return;
  update(pivot+(now-started)*H*Number($("speed").value)/1000);
  if(tick>=hi)stop();else raf=requestAnimationFrame(frame);
}
function go(){
  if(tick>=hi)update(lo);
  running=true;pivot=tick;started=performance.now();$("play").textContent="Ⅱ 정지";raf=requestAnimationFrame(frame);
}
function changeView(name){
  stop();view=name;
  const [a,b,t,speed]=views[name];
  lo=Math.max(0,a);hi=Math.min(A.steps,b);
  slider.min=lo;slider.max=hi;$("speed").value=speed;
  document.querySelectorAll("[data-view]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.view===name)));
  draw();update(t);
}
$("play").onclick=()=>running?stop():go();
$("speed").onchange=()=>{if(running){stop();go();}};
document.querySelectorAll("[data-view]").forEach(b=>b.onclick=()=>changeView(b.dataset.view));
slider.oninput=()=>{stop();update(+slider.value);};
function scrub(e){
  stop();
  const r=plot.getBoundingClientRect();
  update(lo+(hi-lo)*(e.clientX-r.left)/r.width);
}
plot.onpointerdown=e=>{if(e.button===0){plot.setPointerCapture(e.pointerId);scrub(e);}};
plot.onpointermove=e=>{if(plot.hasPointerCapture(e.pointerId))scrub(e);};
window.onresize=()=>{draw();update(tick);};
changeView("focus");

function insight(title,text){
  return "<div><h3>"+title+"</h3><p>"+text+"</p></div>";
}
const R=A.resources, waits=A.waits;
const cycle01=A.parts.find(p=>p.part_id==="TUBE_01"), old01=B.parts.find(p=>p.part_id==="TUBE_01");
$("insights").innerHTML=insight("AMR 두 대가 운반을 분담","A는 01번 공급, 검사대 이송과 재용접 반송을 맡고 B는 02·03번을 공급했습니다. 투입 전 평균 대기가 "+sec(B.waits.raw.mean_s)+"에서 <b>"+sec(waits.raw.mean_s)+"</b>로 줄었습니다.")+
 insight("공용 도크에 순차 진입","03번은 02번과 용접 도크를 공유합니다. B는 도크 앞에서 <b>"+sec((stage.end-stage.begin)/H)+"</b> 대기한 뒤 진입했습니다. 이 구간은 B의 가동 시간에서 제외했습니다.")+
 insight("신규 파이프를 먼저 처리","01번은 재용접 랙에서 <b>"+sec(waits.rework.total_s)+"</b> 기다렸습니다. 01번의 리드타임은 직렬 기준보다 "+sec(Math.abs(cycle01.lead_s-old01.lead_s))+(cycle01.lead_s>old01.lead_s?" 늘었습니다.":" 줄었습니다."));
table("comparison",["배치 지표","직렬 기준","병렬 실행","변화"],[
 ["소요 시간",sec(B.duration_s),sec(A.duration_s),diff(-G.duration_saved_s,"초",1,-1)],
 ["최종 분류 처리량",n(B.throughput_per_hour,2)+"개/시간",n(A.throughput_per_hour,2)+"개/시간",diff(G.throughput_gain_pct,"%")],
 ["양품 처리량",n(B.good_per_hour,2)+"개/시간",n(A.good_per_hour,2)+"개/시간",diff(G.good_per_hour_gain_pct,"%")],
 ["평균 리드타임",sec(B.mean_lead_s),sec(A.mean_lead_s),diff(-G.mean_lead_saved_s,"초",1,-1)],
 ["최종 분류 수량",B.completed+"개",A.completed+"개","동일"],
 ["최종 양품 수량",B.passed+"개",A.passed+"개","동일"]
]);
$("basis").textContent="이전 직렬 실행 기록은 "+sec(D.unadjusted)+"입니다. 검사 중에는 물리 시간이 멈췄으므로 검사 "+A.inspections+"회에 각 30초를 더해 직렬 비교 기준을 계산했습니다. 두 조건은 AMR 수, 작업 배치와 재용접 순서가 동시에 바뀌었습니다. 전체 차이를 한 요소의 효과로 해석하기 어렵습니다.";
const assets={weld_robot:"용접 로봇",inspection_robot:"검사 로봇",A:"AMR A",B:"AMR B",feeder:"공급 장치",camera:"검사 카메라",arc:"용접 아크"};
table("equipment",["설비","직렬 가동률","병렬 가동률","병렬 시간 구성","가동 (초)","점유 중 정지 (초)","미배정 (초)"],Object.keys(assets).map(k=>{
 const r=R[k], old=B.resources[k], active=r.utilization_pct, held=r.occupancy_pct-r.utilization_pct;
 const bar='<div class="stack"><i style="background:#04846f;width:'+active+'%"></i><i style="background:#e5ac59;width:'+held+'%"></i></div>';
 return [assets[k],old?pct(old.utilization_pct):"미사용","<b>"+pct(active)+"</b>",bar,n(r.busy_s),n(r.blocked_s),n(r.idle_s)];
}));
document.querySelectorAll("#equipment td:nth-child(4)").forEach(x=>x.className="util");
$("toolnote").textContent="용접 로봇의 공구 교환은 "+sec(R.weld_robot.details_s.tool_change)+"로 로봇 가동 시간의 "+pct(100*R.weld_robot.details_s.tool_change/R.weld_robot.busy_s)+"입니다. AMR은 주행과 회전을 가동으로, 인계·도킹·대기 구간을 점유 중 정지로 집계합니다. 미배정은 별도 작업이나 예약이 기록되지 않은 구간입니다.";
const tasks={empty:"빈 차 이동",loaded:"적재 이동",handoff:"인계",staged:"도크 앞 대기",supply_dock:"도킹",loading:"지그 적재",trace:"용접 경로 수행",tool_change:"공구 교환",dispatch:"용접품 인계",fixture_or_check:"지그·공구 확인",unload:"검사대 적재",wrist_clear:"손목 정렬",sorting:"분류",return:"복귀·재용접 랙 접근",rework_pickup:"재용접품 회수",scan_clearance:"카메라 시야 확보",index:"공급대 정렬",infeed:"포크 공급",scan:"RGB 촬영",arc_on:"아크 점등"};
const details=[];
for(const k of Object.keys(assets)){
 const r=R[k];
 for(const [state,obj] of [["가동",r.details_s],["점유 중 정지",r.blocked_details_s]]){
  for(const [op,duration] of Object.entries(obj))details.push([assets[k],state,tasks[op]||op,sec(duration)]);
 }
}
table("breakdown",["설비","분류","작업","누적 시간"],details);
table("queues",["공정","대상 횟수","직렬 평균","병렬 평균","병렬 최대","병렬 누적","누적 변화"],Object.entries(D.stages).map(([key,name])=>{
 const w=waits[key];
 return [name,w.count,n(B.waits[key].mean_s),"<b>"+n(w.mean_s)+"</b>",n(w.max_s),n(w.total_s),diff(-G.wait_saved_s[key],"",1,-1)];
}));
const wip=stats=>Object.entries(stats.waits).reduce((s,[k,w])=>s+(k==="raw"?0:w.total_s),0);
$("waitnote").textContent="원자재 투입 전 대기를 제외한 공정 내 누적 대기는 직렬 기준 "+sec(wip(B))+", 병렬 실행 "+sec(wip(A))+"입니다. 가장 긴 공정 내 대기는 재용접 순서를 기다린 01번에서 발생했습니다.";
table("gaps",["파이프","대기 구분","시작 (초)","종료 (초)","대기 (초)"],[...A.queue_intervals].sort((a,b)=>a.begin-b.begin).map(q=>[short(q.part_id),q.next_phase==="STAGED"?"도크 앞 대기":D.stages[q.stage],n(q.begin/H),n(q.end/H),n((q.end-q.begin)/H)]));
$("yield").textContent="첫 검사 합격률 "+pct(100*A.first_pass_yield)+"　·　재검사 포함 최종 합격률 "+pct(100*A.final_yield)+"　·　같은 파이프가 여러 번 검사를 받아도 최종 수량은 한 번만 셉니다.";
table("pipes",["파이프","판정 이력","첫 작업 (초)","직렬 리드타임 (초)","병렬 리드타임 (초)","변화 (초)"],A.parts.map(p=>{
 const hist=D.results.filter(r=>r.part===p.part_id).map(r=>chip(r.verdict)).join(" → ");
 const old=B.parts.find(r=>r.part_id===p.part_id).lead_s;
 return [short(p.part_id),hist,n(p.first_service_s),n(old),"<b>"+n(p.lead_s)+"</b>",diff(p.lead_s-old,"",1,-1)];
}));
const bins={SHIPPING:"출하 1",SHIPPING2:"출하 2",REWELD:"재용접 대기",REJECT:"불량 격리"};
table("optical",["파이프","검사 차수","관측 범위","비드 단절각","검사 점수","판정","분류 랙"],D.results.map(c=>[short(c.part),c.attempt+"차",n(c.coverage)+"°",n(c.gap)+"°",n(c.score,3),chip(c.verdict),bins[c.rack]]));
$("sources").textContent="병렬 실행 기록　"+D.source+"　　/　　직렬 비교 기록　"+D.baseline;
$("download").onclick=()=>{
 const link=document.createElement("a");
 link.href=URL.createObjectURL(new Blob([JSON.stringify(D,null,2)],{type:"application/json"}));
 link.download="FDW_Parallel_Analysis.json";
 link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000);
};
</script></body></html>"""


if __name__ == "__main__":
    main()
