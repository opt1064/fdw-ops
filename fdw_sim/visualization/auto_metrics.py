"""Matched finite-lot comparisons against the measured three-pipe schedule.

Time zero is the same release time for *every* order in both schedules.
The reference is an optimistic restart model, with no batch changeover cost.
"""
import csv
from pathlib import Path

from . import parallel_metrics as metrics


_FIRST, _SECOND, _THIRD = ("TUBE_01", "TUBE_02", "TUBE_03")
_PROFILE = {(_FIRST, 1): "REWORK", (_SECOND, 1): "PASS",
            (_THIRD, 1): "FAIL", (_FIRST, 2): "PASS"}


def _tail(template, size):
    """Project a shorter last batch, closing the unused slots before repair.

    The final outbound carrier stays at inspection for the return load. For
    a single pipe the receiver is already above the rework rack after sort.
    """
    if size == 3:
        return template
    last = (_FIRST, _SECOND)[size-1]
    cut = next(s["end"] for s in template if s["part_id"] == last and s["attempt"] == 1
               and s["group"] == "SORT" and s["phase"] == "RETRACT_OPEN")
    seek = "SEEK_REWELD" if size == 2 else "WRIST_RESTORE"
    start = next(s["begin"] for s in template if s["phase"] == seek
                 and s["group"] == ("RESET" if size == 2 else "RELOAD"))
    shorten = start-cut
    rows = []
    for s in template:
        if s["begin"] >= start:
            rows.append(dict(s, begin=s["begin"]-shorten, end=s["end"]-shorten))
        elif s["part_id"] <= last and s["end"] <= cut:
            if s["part_id"] != last or s["phase"] != "BACK_EMPTY":
                rows.append(s)
    return rows


def repeat_parallel(reference, n):
    """Concatenate full reference lots and an optional projected remainder."""
    if type(n) is not int or not 10 <= n <= 20:
        raise ValueError("expected 10 to 20 pipes")
    orders = metrics._orders(reference["decisions"])
    if orders != _PROFILE or reference["dt_sec"] != 1/metrics.HZ:
        raise ValueError("expected three reference profiles on a 120 Hz clock")
    # Resolve the original B/03 composite drive into drive, hold and approach
    # before changing the identifiers. Otherwise later holds become travel.
    template = list(metrics._split_staged(reference["sequence"]))
    segments, verdicts = [], {}
    offset = 0
    for base in range(0, n, 3):
        size = min(3, n-base)
        batch = _tail(template, size)
        names = {f"TUBE_{i:02d}": f"TUBE_{base+i:02d}" for i in range(1, size+1)}
        for (part, attempt), verdict in orders.items():
            if part in names:
                verdicts[names[part], attempt] = verdict
        for s in batch:
            index = size+1 if s["attempt"] == 2 else int(s["part_id"][-2:])
            segments.append(dict(s, part_id=names[s["part_id"]], cycle=4*(base//3)+index,
                                 begin=offset+s["begin"], end=offset+s["end"]))
        offset += max(s["end"] for s in batch)
    return segments, verdicts


def _exposures(rows):
    return {(s["part_id"], s["attempt"], s["phase"]): s["end"]-s["begin"]
            for s in rows if s["phase"] in ("WELD", "RGB_SCAN")}


def compare(reference, sequence, decisions, n):
    """Keep the established utilization, wait and completed-part definitions."""
    original = metrics.analyze(reference["sequence"], reference["decisions"])
    rows, verdicts = repeat_parallel(reference, n)
    baseline = metrics.analyze(rows, verdicts)
    sequence = list(sequence)
    dynamic = metrics.analyze(sequence, decisions)
    gains = metrics.compare(baseline, dynamic)
    if _exposures(rows) != _exposures(sequence):
        raise ValueError("different arc or scan times per inspection pass")
    notes = [
        f"기존 병렬은 3개 물리 시뮬레이션 기록을 {n//3}회 반복한 추산값이며 배치 간 초기화 시간은 0초입니다.",
        f"두 방식 모두 {n}개 전량을 0초에 주문한 조건으로 원자재 대기를 계산했습니다.",
        "재용접은 검사 횟수에 포함하며 생산량은 최종 분류한 고유 파이프 수입니다. 시간당 수치는 해당 물량 기준 환산값입니다.",
        "가동률은 공정 동작과 빈차 복귀를 포함합니다. 점유율에는 정지 상태의 인계와 예약도 포함합니다.",
        "공정별 평균 대기는 대기가 없는 건도 포함하며 재용접 대기는 재용접 대상만 집계합니다.",
    ]
    if n % 3:
        notes.append(f"마지막 {n%3}개는 남는 슬롯을 생략하고 최종 분류 후 바로 재용접 회송하는 조건으로 추산했습니다.")
    return dict(original=original, baseline=baseline, dynamic=dynamic, gains=gains, notes=notes)


_RESOURCES = dict(weld_robot="용접 로봇", inspection_robot="검사 로봇", feeder="공급 장치",
                  A="AMR A", B="AMR B", arc="용접 아크", camera="검사 카메라")
_STAGES = dict(raw="투입 전", infeed="공급·도킹", weld="용접", outbound="검사 이송",
               inspection="검사대 안착", scan="촬영", sorting="분류", rework="재용접 회송")


def write_csv(path, comparison):
    """Spreadsheet-friendly absolute values and signed dynamic minus baseline."""
    columns = [comparison[key] for key in ("original", "baseline", "dynamic")]
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["분류", "항목", "단위", "기존 병렬 3개", "병렬 반복 추산", "동적 연속 모의",
                         "동적 − 반복 (비율은 %p)"])

        def emit(category, label, unit, rows, name):
            first, base, new = (row[name] for row in rows)
            writer.writerow([category, label, unit, *[round(x, 6) for x in (first, base, new, new-base)]])

        for key, label, unit in [
            ("duration_s", "총 소요 시간", "초"), ("completed", "최종 분류", "개"),
            ("passed", "양품", "개"), ("failed", "불량", "개"), ("inspections", "검사", "회"),
            ("reworks", "재용접", "회"), ("throughput_per_hour", "총 처리량", "개/시간"),
            ("good_per_hour", "양품 생산량", "개/시간"), ("mean_lead_s", "평균 주문 완료 시간", "초"),
        ]:
            emit("생산", label, unit, columns, key)
        for name, category in _RESOURCES.items():
            data = [c["resources"][name] for c in columns]
            for key, label, unit in [
                ("utilization_pct", "가동률", "%"), ("occupancy_pct", "점유율", "%"),
                ("busy_s", "가동", "초"), ("blocked_s", "정지 예약", "초"), ("idle_s", "유휴", "초"),
            ]:
                emit(category, label, unit, data, key)
        for name, category in _STAGES.items():
            data = [c["waits"][name] for c in columns]
            for key, label, unit in [
                ("mean_s", "평균 대기", "초"), ("max_s", "최대 대기", "초"),
                ("total_s", "누적 대기", "초"), ("count", "집계 대상", "건"),
            ]:
                emit(category, label, unit, data, key)
        for note in comparison["notes"]:
            writer.writerow(["조건", note, "", "", "", "", ""])
