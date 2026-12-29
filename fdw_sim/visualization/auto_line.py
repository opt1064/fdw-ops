"""Finite-lot, two-carrier event simulation using observed 120 Hz services.

There is one welding berth, one receiver and a one-place repair rack. One
job can be in the receiver while the next one is on the welding jig. The
only observations available to the online dispatcher are completed scans.
"""
from dataclasses import asdict, dataclass
from itertools import product

from . import auto_fleet, auto_metrics, auto_reference, parallel_metrics

HZ = parallel_metrics.HZ


def ticks(seconds):
    return round(seconds * HZ)


@dataclass(frozen=True)
class Policy:
    # Penalty in seconds for using a weld slot later. At each decision compare
    # the predicted slot loss to this credit plus time already on the rack.
    repair_credit_s: int
    balance_s: int


@dataclass
class Job:
    number: int
    attempt: int
    cycle: int
    carrier: str
    load: int = 0
    cleared: int = 0
    scan: int = 0
    sorted_at: int = 0

    @property
    def part(self):
        return f"TUBE_{self.number:02}"


def other(carrier):
    return "B" if carrier == "A" else "A"


class Line:
    def __init__(self, reference, n, policy):
        if type(n) is not int or not 10 <= n <= 20:
            raise ValueError("expected 10 to 20 pipes")
        self.ref, self.n, self.policy = reference, n, policy
        self.seq, self.orders, self.dispatches = [], [], []
        self.stock, self.repair = 1, None
        self.work = dict(A=0, B=0)
        # Select un-staged durations. All phases in a group are kept in order.
        self.blocks = {}
        for row in reference["sequence"]:
            group, phase = row["group"], row["phase"]
            if group == "INDEX":
                if row["cycle"] != 2:
                    continue
            elif group == "BACK":
                if phase == "BACK_LOADED" or phase in self.blocks:
                    continue
                group = phase
            elif row["cycle"] != 1:
                continue
            elif group == "DELIVER":
                group = "PICK" if phase.startswith(("PICK_", "AMR_")) or phase == "TO_AMR" else (
                    "GO" if phase == "TRANSPORT" else "UNLOAD")
            elif group == "RESET" and phase == "SEEK_REWELD":
                group = "SEEK"
            self.blocks.setdefault(group, []).append((row["group"], phase, row["end"]-row["begin"]))
        route, approach = auto_fleet.repair_routes()
        for name, path, phase in (("BAY", route, "BACK_LOADED"), ("ENTER", approach, "BACK_LOADED"),
                                  ("BYPASS", auto_fleet.bypass_route(), "BYPASS_STOCK")):
            self.blocks[name] = [("BACK", phase, sum(ticks(leg.duration) for leg in path))]
        # Exclusive through the crossing, including the first westbound leg.
        self.cross = sum(ticks(leg.duration) for leg in route[:4])

    def length(self, *names):
        return sum(dt for key in names for _, _, dt in self.blocks[key])

    def emit(self, job, at, *names, carrier=None):
        for key in names:
            for group, phase, dt in self.blocks[key]:
                vehicle = None
                if group in ("BACK", "SUPPLY", "DELIVER", "LOAD", "RELOAD"):
                    vehicle = carrier or job.carrier
                self.seq.append(dict(cycle=job.cycle, part_id=job.part, attempt=job.attempt,
                                     begin=at, end=at+dt, group=group, phase=phase, carrier=vehicle))
                at += dt
        return at

    def assign(self, job, t, kind, reason, **details):
        self.dispatches.append(dict(part_id=job.part, attempt=job.attempt, tick=t,
                                    carrier=job.carrier, kind=kind, reason=reason, **details))

    def raw(self, cycle, carrier, now, available, dock, reason, **details):
        job = Job(self.stock, 1, cycle, carrier)
        self.stock += 1
        self.assign(job, now, "raw", reason, **details)
        start = max(now, available-self.length("INDEX"), dock-self.length("INDEX", "SUPPLY"))
        if job.number > 1:
            start = self.emit(job, start, "INDEX")
        job.load = self.emit(job, start, "SUPPLY")
        return job

    def observe(self, job):
        order = auto_reference.inspection((job.number-1) % 3, job.attempt, job.part, self.ref)
        if not order["valid"] or order["verdict"] not in ("REWORK", "FAIL", "PASS"):
            raise ValueError("stop on invalid optical decision")
        if order["verdict"] == "REWORK":
            if self.repair or job.attempt != 1:
                raise ValueError("repair rack occupied or repair limit exceeded")
            self.repair = job
        self.orders.append(dict(part_id=job.part, attempt=job.attempt, tick=job.scan, decision=order))

    def deliver(self, job, pick, depart, who, decision_at, reason):
        job.carrier = who
        self.assign(job, decision_at, "delivery", reason)
        self.work[who] += 1
        ready = self.emit(job, pick, "PICK")
        if ready > depart:
            raise ValueError("departure before safe release")
        job.cleared = self.emit(job, depart, "GO", "UNLOAD")
        job.scan = self.emit(job, job.cleared, "CLEAR", "VISION")
        job.sorted_at = self.emit(job, job.scan, "SORT")

    def repair_ready(self, prev):
        return prev.sorted_at + self.length("RELOAD") + (0 if self.repair is prev else self.length("SEEK"))

    def reload(self, prev, cycle, reason, **details):
        part = self.repair
        job = Job(part.number, 2, cycle, prev.carrier)
        self.assign(job, prev.scan, "repair", reason, **details)
        at = prev.sorted_at
        if part is not prev:
            at = self.emit(part, at, "SEEK")
        at = self.emit(part, at, "RELOAD", "BAY", "ENTER", carrier=prev.carrier)
        job.load = at
        self.repair = None
        return job

    def schedule(self):
        current = self.raw(1, "A", 0, 0, 0, "공급대에서 대기 중인 A에 첫 작업 배정")
        prev = None
        while current:
            if current.cycle > 2*self.n:
                raise ValueError("cycle guard")
            pick = self.emit(current, current.load, "LOAD", "COUPLE", "TRACE", "RETURN", "RELEASE")
            depart = pick + self.length("PICK")
            nxt = None
            if prev is None:
                self.deliver(current, pick, depart, "A", current.load, "용접 도크에 있는 A가 검사대로 이송")
                entered = self.emit(Job(2, 1, 2, "B"), ticks(50), "ENTER_STOCK")
                nxt = self.raw(2, "B", ticks(50), entered, depart+ticks(11),
                               "A는 검사 이송 예정 · B를 공급대로 호출")
            else:
                # Only this previous scan is known. The current pipe has no
                # disposition until the following iteration or final drain.
                self.observe(prev)
                when = prev.scan
                if (prev.carrier == current.carrier
                        or not current.load+self.length("LOAD") <= when <= pick):
                    raise ValueError("invalid handoff window")
                remaining = self.stock <= self.n
                options = self.bids(current, prev, pick)
                best = min(options, key=lambda o: (o["cost_s"], o["load_s"]))
                earliest = min(o["load_s"] for o in options)
                priority = False
                if self.repair:
                    ready = self.repair_ready(prev)
                    repair_slot = (ready+self.length("BAY", "ENTER"))/HZ
                    age = max(0, when-self.repair.sorted_at)/HZ
                    credit = self.policy.repair_credit_s+age
                    loss = round(max(0., repair_slot-earliest), 3)
                    priority = not remaining or loss <= credit
                if priority:
                    reason = ("신규 투입 완료 · 잔여 재용접 처리" if not remaining else
                              f"예상 지연 {loss:.1f}초 ≤ 재용접 우선 한도 {credit:.0f}초")
                    nxt = self.reload(prev, current.cycle+1, reason, bids=options,
                                      credit_s=credit, slot_loss_s=loss, age_s=age)
                    depart = max(depart, ready+self.cross)
                    self.deliver(current, pick, depart, current.carrier, pick,
                                 "회송차가 교차로를 통과하면 검사대로 출발")
                elif remaining:
                    self.emit(prev, prev.sorted_at, "RESET")
                    feed = best["carrier"]
                    if feed == current.carrier:
                        available = self.emit(current, when, "BACK_STOCK")
                        pick = max(pick, self.emit(prev, when, "BACK_EMPTY"))
                        depart = pick+self.length("PICK")
                        reason = "빈차 두 대를 동시 복귀시켜 다음 용접 대기 단축"
                    else:
                        available = self.emit(prev, when, "BYPASS")
                        reason = "용접 도크는 유지하고 검사대 빈차를 공급대로 배차"
                    if self.repair:
                        reason = f"신규 우선 · 재용접 지연 비용 {loss:.1f}초, 한도 {credit:.0f}초"
                    nxt = self.raw(current.cycle+1, feed, when, available, depart+ticks(11),
                                   reason, bids=options, deferred=self.repair.part if self.repair else None)
                    self.deliver(current, pick, depart, other(feed), pick,
                                 "공급 배정 차량을 제외한 도크 가용 차량")
                else:
                    self.emit(prev, prev.sorted_at, "RESET")
                    # Clear the receiver before the final handoff.
                    self.emit(prev, when, "BYPASS")
                    self.deliver(current, pick, depart, current.carrier, pick,
                                 "마지막 공정 이송 · 검사대 빈차 복귀")
            if not nxt:
                self.observe(current)
                if self.repair:
                    nxt = self.reload(current, current.cycle+1, "신규 투입 완료 · 마지막 재용접 회송")
                    # Single-pipe tail, no concurrent feed or receiver reset.
                    pick = self.emit(nxt, nxt.load, "LOAD", "COUPLE", "TRACE", "RETURN", "RELEASE")
                    self.deliver(nxt, pick, pick+self.length("PICK"), nxt.carrier, nxt.load,
                                 "재용접 완료 후 최종 검사")
                    self.observe(nxt)
                    nxt = None
            prev, current = current, nxt
        self.seq.sort(key=lambda s: s["begin"])
        self.dispatches.sort(key=lambda d: d["tick"])
        return self.seq, self.orders, self.dispatches

    def bids(self, job, prev, pick):
        """Bid both vehicles, accounting for the complementary outbound trip."""
        options = []
        for feed in "AB":
            send = other(feed)
            swap = feed == job.carrier
            source = prev.scan + self.length("BACK_STOCK" if swap else "BYPASS")
            grab = max(pick, prev.scan+self.length("BACK_EMPTY")) if swap else pick
            dock = grab+self.length("PICK")+ticks(11)
            load = max(dock, source+self.length("SUPPLY"))
            imbalance = abs(self.work[send]+1-self.work[feed])
            options.append(dict(carrier=feed, outbound=send, load_s=load/HZ,
                                cost_s=load/HZ+self.policy.balance_s*imbalance))
        return options


def check_flow(sequence, orders, dispatches, n):
    """Check individual handoffs, repair precedence, terminal counts and WIP."""
    stats = parallel_metrics.analyze(sequence, orders)
    if stats["completed"] != n or len(dispatches) != 2*len(orders):
        raise ValueError("incomplete lot or assignments")
    jobs = {(d["part_id"], d["attempt"]): d for d in orders}
    signals = {(d["part_id"], d["attempt"], d["kind"]): d for d in dispatches}
    if len(signals) != len(dispatches):
        raise ValueError("duplicate dispatch")
    for (part, attempt), order in jobs.items():
        events = [s for s in sequence if s["part_id"] == part and s["attempt"] == attempt]
        scan, = [s for s in events if s["group"] == "VISION"]
        pick, = [s for s in events if s["phase"] == "PICK_APPROACH" and s["group"] == "DELIVER"]
        sort = [s for s in events if s["group"] == "SORT"]
        if scan["end"] != order["tick"] or order["tick"] > sort[0]["begin"]:
            raise ValueError("scan must precede disposition")
        start = next(s for s in events if s["group"] in ("SUPPLY", "LOAD"))
        for kind, action, groups in (("raw" if attempt == 1 else "repair", start, ("SUPPLY", "LOAD")),
                                     ("delivery", pick, ("DELIVER",))):
            d = signals.get((part, attempt, kind))
            if (not d or not 0 <= d["tick"] <= action["begin"] or
                    any(s["carrier"] != d["carrier"] for s in events if s["group"] in groups)):
                raise ValueError("invalid dispatch")
        if order["decision"]["verdict"] == "REWORK":
            d = signals.get((part, 2, "repair"))
            reloads = [s for s in events if s["group"] == "RELOAD" or s["phase"] == "BACK_LOADED"]
            if (not d or not order["tick"] <= d["tick"] <= reloads[0]["begin"]
                    or any(s["carrier"] != d["carrier"] for s in reloads)):
                raise ValueError("premature rework or broken custody")
    return stats


def optimize(n=12, reference=None):
    """Search a finite policy grid, then rerun the selected feedback rule.

    The calibration cases are also the evaluation workload. Do not use this
    comparison as a prediction for an independently sampled production mix.
    """
    ref = auto_reference.load_reference() if reference is None else reference
    trials = []
    # The two AMR bids change only when their added workload penalty exceeds
    # the difference in earliest start time. Use seconds throughout.
    for credit, balance in product((0, 45, 60), (0, 15, 25)):
        policy = Policy(credit, balance)
        seq, orders, dispatches = Line(ref, n, policy).schedule()
        stats = check_flow(seq, orders, dispatches, n)
        fleet = auto_fleet.audit(seq, ref)
        trials.append(dict(policy=asdict(policy), duration_s=stats["duration_s"],
                           rework_wait_s=stats["waits"]["rework"]["mean_s"],
                           outbound_wait_s=stats["waits"]["outbound"]["mean_s"],
                           mean_lead_s=stats["mean_lead_s"],
                           min_distance_m=fleet["min_center_distance_m"]))
    best = min(trials, key=lambda t: (t["duration_s"], t["rework_wait_s"], t["mean_lead_s"]))
    seq, orders, dispatches = Line(ref, n, Policy(**best["policy"])).schedule()
    stats = check_flow(seq, orders, dispatches, n)
    fleet = auto_fleet.audit(seq, ref)
    comparison = auto_metrics.compare(ref, seq, orders, n)
    if stats != comparison["dynamic"] or stats["duration_s"] != best["duration_s"]:
        raise ValueError("selected schedule did not reproduce")
    comparison["notes"].extend([
        "기존 Isaac Sim 병렬 운전에서 기록한 동작 시간과 검사 폭을 사용한 이산사건 모의실험입니다.",
        "투입 장치는 주문 수량만큼 준비하며 출하·격리 랙은 자동으로 빈 칸을 제공합니다. 보충과 반출 중단은 모델에서 제외했습니다.",
        "동일한 가상 시편 구성에서 9개 정책을 평가했습니다. 연속 투입과 배차, 재용접 순서를 함께 변경한 효과입니다.",
    ])
    return dict(status="PASSED_SCHEDULED_LINE", n=n, hz=HZ, source=ref["source"],
                source_sha256=ref["sha256"], new_physics_verified=False, fresh_rgb=False,
                scope="discrete-event simulation with recorded optical profiles and planar AMR trajectories",
                trials=trials, selected=best["policy"], fleet=fleet, sequence=seq, decisions=orders,
                dispatches=dispatches, comparison=comparison)
