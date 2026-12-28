"""PoC-1 visualization: conservative AMR traffic and explicit motion evidence.

Default --motion-execution verified holds pickup because the shipped controllers
have no validated gripper/contact adapter. Robot USD loading or a heuristic pose
is not proof of physical grasp, reach, collision safety, or welding.

For a full, clearly labeled operations demo (logical placement/timers, no arm
commands or sparks), choose explicitly:
    "$ISAACSIM_PYTHON_EXE" scripts/run_poc1_level2_2.py --gui --real-robot \
        --realtime --keep-alive --motion-execution schematic

Motion backends auto/rmpflow/ik/heuristic remain available for model diagnostics.
Read docs/MOTION_COORDINATION_KO.md for limits and the pending Isaac GUI checks.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_poc1 import (
    build_simulation, load_config, print_report, submit_jobs, validate_dispositions,
)
from fdw_sim.utils.logging_setup import setup_logging


VALID_ROBOTS = ["fanuc_crx10ia", "franka_panda", "ur10", "franka_alt"]
VALID_MOTION_MODES = ["auto", "rmpflow", "ik", "heuristic"]

# Level 2.3 USD 자산 카탈로그 선택지
VALID_AMR_ASSETS = ["mir100", "nova_carter", "jetbot", "iw_hub", "iw_hub_static"]
VALID_SMART_RACKS = ["klt_bin", "cardboard_box"]
VALID_FORMING_ROBOTS = ["ur10", "ur10e", "ur5e", "ur16e"]


def save_handoff_geometry(sim, transfer_report=None):
    observations = getattr(sim.visualizer, "handoff_geometry_reports", [])
    if not observations:
        return None
    if transfer_report:
        from fdw_sim.visualization.handoff_reach import evaluate_handoff_candidate
        transfer = json.loads(transfer_report.read_text(encoding="utf-8"))
        for row in observations:
            candidate = evaluate_handoff_candidate(row, transfer)
            row["candidate"] = candidate
            row["transfer_report"] = transfer_report.name
            deck = row.get("amr_deck", {})
            if deck.get("payload_bottom_gap_m") is not None:
                print(f"[HANDOFF] {row['part_id']} {deck['source']} deck height "
                      f"{1000*deck['height_m']:.3f} mm, pipe bottom gap "
                      f"{1000*deck['payload_bottom_gap_m']:.3f} mm")
            jaws = candidate.get("jaw_alignment", {})
            if jaws.get("status") == "MEASURED_CANDIDATE":
                print(f"[HANDOFF] unloaded jaw screen: TCP height offset "
                      f"{1000*jaws['tcp_height_offset_m']:.2f} mm, sampled support clearance "
                      f"{1000*jaws['minimum_support_clearance_after_m']:.2f} mm")
            elif jaws.get("error"):
                print(f"[HANDOFF] unloaded jaw screen: {jaws['error']}")
            if candidate.get("direct_center_pick") == "EXCLUDED_BY_DISTANCE":
                row["blockers"].append("center_beyond_measured_tool_reach")
                print(f"[HANDOFF] {row['part_id']} center pick outside reach by at least "
                      f"{1000*candidate['minimum_center_pick_shortfall_m']:.1f} mm")
            scope = "vertical pipe pick" if "pipe_cradle" in row else "hypothetical staging support"
            print(f"[HANDOFF] {scope}: {candidate['status']}, "
                  f"{candidate.get('sample_count', 0)} samples. No physical handoff.")
    output = sim.config.log_dir / (time.strftime("handoff_geometry_%Y%m%d_%H%M%S_") + uuid4().hex[:8] + ".json")
    output.write_text(json.dumps(observations, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[HANDOFF] {len(observations)} dock observations saved: {output}", flush=True)
    return output


def main() -> int:
    p = argparse.ArgumentParser(
        description="PoC-1 workshop simulation and FANUC diagnostics")
    p.add_argument("--config", type=Path,
                   default=ROOT / "fdw_sim" / "config" / "poc1.yaml")
    p.add_argument("--transfer-report", type=Path,
                   help="Compare the loaded dock to this mounted block test after the run, without commands")
    p.add_argument("--follow-amr", metavar="ID", help="지정 차량을 따라가는 근접 카메라 (예: AMR_01)")
    p.add_argument("--pipe-handoff", action="store_true",
                   help="MiR100 V형 받침과 용접 셀 서쪽 인계 지점 사용 (운송 시연)")
    p.add_argument("--capture-amr", action="store_true", help="차량 근접 화면과 이동 상태를 초당 6회 저장")

    display = p.add_mutually_exclusive_group()
    display.add_argument("--gui", action="store_true",
                         help="모니터 직접 표시 (기본)")
    display.add_argument("--headless", action="store_true",
                         help="헤드리스로 실행")
    display.add_argument("--livestream", type=int, choices=[1, 2],
                         help="원격 스트리밍: 1=Native, 2=WebRTC")

    p.add_argument("--no-viz", action="store_true",
                   help="USD 시각화 비활성 (Isaac Sim만 실행)")
    p.add_argument("--realtime", action="store_true",
                   help="시뮬레이션을 실시간 속도로 재생")
    p.add_argument("--anim-duration", type=float, default=2.5,
                   help="셀 간 부품 이동 애니메이션 길이(초)")
    p.add_argument("--keep-alive", action="store_true",
                   help="모든 job 완료 후 자동 종료하지 않고 창을 계속 띄워둠 "
                        "(창을 직접 닫거나 터미널에서 Ctrl+C 할 때까지 유지)")
    p.add_argument("--single-amr-demo", action="store_true",
                   help="검증용 최소 시나리오: AMR 1대 + part 1개만 투입하고 "
                        "용접 셀 도착까지만 확인(route=[welding]만, inspection "
                        "구간 없음). 여러 AMR/job이 겹쳐서 원인 파악이 어려울 "
                        "때 AMR 이동 자체만 떼어서 보고 싶은 경우용.")

    # Level 2.1 플래그 (재사용)
    p.add_argument("--real-robot", action="store_true",
                   help="실 로봇팔 USD 로드 (CRX-10iA/Franka/UR10). 미지정 시 placeholder 박스")
    p.add_argument("--robot", choices=VALID_ROBOTS, default="fanuc_crx10ia",
                   help="로봇 모델 선택 (기본: fanuc_crx10ia — 용접 셀 실 기체)")
    p.add_argument("--no-ik", action="store_true",
                   help="모션 컨트롤러 전체 비활성 (홈 자세 고정)")
    p.add_argument("--robot-diagnostics", action="store_true",
                   help="작업 투입 없이 관절·TCP 후보·좌표 수집 (joint-feedback-test 제외 팔 명령 없음)")
    p.add_argument("--export-robot-model", action="store_true",
                   help="--robot-diagnostics와 함께 FANUC USD를 URDF로 내보내고 모델 대조 (팔 명령 없음)")
    p.add_argument("--validate-lula-model", action="store_true",
                   help="내보낸 모델의 FK 전용 Lula 설정 생성 및 여러 자세 USD/URDF/Lula 계산 대조")
    p.add_argument("--joint-feedback-test", action="store_true",
                   help="모델 검증 후 실제 시뮬레이션 관절을 ±1도씩 구동하고 피드백 대조")
    p.add_argument("--show-robot-motion", action="store_true",
                   help="FANUC 근접 화면에서 J1 ±5도 저속 시연 (진단·모델 검증 포함, 생산 작업 없음)")
    p.add_argument("--tool-diagnostics", action="store_true",
                   help="공구별 TCP·교환기·그리퍼·충돌/접촉 설정 수집 (팔/그리퍼 구동 없음)")
    p.add_argument("--tool-config", type=Path, default=ROOT / "fdw_sim" / "config" / "fanuc_tooling.yaml",
                   help="공구별 확인 항목 설정 파일")
    p.add_argument("--weld-offset", type=float, default=0.25,
                   help="용접 경로 길이의 절반 (m, 입력 버퍼 중심 ±값)")
    p.add_argument("--weld-height", type=float, default=0.05,
                   help="용접 경로의 부품 표면 위 높이 (m)")

    # ----------------------------------------------------- Level 2.2 신규 플래그
    p.add_argument("--motion-mode", choices=VALID_MOTION_MODES, default="auto",
                   help="모션 백엔드: auto(=rmpflow→ik→heuristic) | "
                        "rmpflow | ik | heuristic (기본: auto)")
    p.add_argument("--motion-execution", choices=["verified", "schematic"], default="verified",
                   help="verified: hold unless physical grasp validated; schematic: labeled logical operations demo")
    p.add_argument("--no-sparks", dest="enable_sparks",
                   action="store_false", default=True,
                   help="용접 스파크 파티클 비활성")
    p.add_argument("--spark-rate", type=float, default=30.0,
                   help="스파크 분사 비율 (sparks/sec, 기본 30)")
    p.add_argument("--spark-lifetime", type=float, default=0.4,
                   help="스파크 평균 수명 (s, ±20%% jitter, 기본 0.4)")
    p.add_argument("--no-rmpflow-obstacles", dest="rmpflow_register_obstacles",
                   action="store_false", default=True,
                   help="RMPflow에 작업대/부품 장애물 등록 비활성")

    # ----------------------------------------------------- Level 2.3 신규 플래그
    # 셀별 실 USD 자산 선택. MiR100 USD 미확보/404 시 nova_carter/jetbot/
    # iw_hub_static 으로 즉시 스왑 가능.
    p.add_argument("--amr-asset", choices=VALID_AMR_ASSETS, default="mir100",
                   help="AMR USD 자산: mir100(기본) | nova_carter | jetbot | "
                        "iw_hub | iw_hub_static. "
                        "mir100 USD 미확보 시 nova_carter/iw_hub_static 권장")
    p.add_argument("--no-real-amr", dest="use_real_amr",
                   action="store_false", default=True,
                   help="AMR을 USD 대신 placeholder 박스로 그림")
    p.add_argument("--smart-rack-asset", choices=VALID_SMART_RACKS,
                   default="klt_bin",
                   help="Material 셀 smart rack USD 자산 (기본 klt_bin)")
    p.add_argument("--no-real-smart-rack", dest="use_real_smart_rack",
                   action="store_false", default=True,
                   help="Smart rack을 USD 대신 placeholder 박스로 그림")
    p.add_argument("--forming-robot", choices=VALID_FORMING_ROBOTS,
                   default="ur10",
                   help="Forming 셀 로봇팔 (기본 ur10)")
    p.add_argument("--no-real-forming-arm", dest="use_real_forming_arm",
                   action="store_false", default=True,
                   help="Forming 셀 로봇팔을 placeholder 박스로 그림")
    p.add_argument("--no-real-inspection-cam", dest="use_real_inspection_cam",
                   action="store_false", default=True,
                   help="Inspection 셀 카메라를 USD 대신 placeholder로 그림")
    p.add_argument("--no-factory-walls", dest="show_factory_walls",
                   action="store_false", default=True,
                   help="작업장을 감싸는 4면 벽을 그리지 않음")
    p.add_argument("--no-ceiling-lights", dest="show_ceiling_lights",
                   action="store_false", default=True,
                   help="천장 조명 피팅을 그리지 않음")
    p.add_argument("--no-workshop-layout", dest="show_workshop_layout",
                   action="store_false", default=True,
                   help="FDW 배치도(1안) 구역/랙/펜스/미구현 셀 placeholder를 그리지 않음")

    # RTX / Denoiser 안정성 옵션 (AGX Thor Blackwell GPU 호환)
    p.add_argument("--render-mode", choices=["RaytracedLighting", "PathTracing"],
                   default="RaytracedLighting",
                   help="RTX 렌더 모드 (기본: RaytracedLighting — NRD denoiser 불필요)")
    p.add_argument("--enable-denoiser", action="store_true",
                   help="NRD denoiser 강제 활성 (Blackwell GPU에서는 권장하지 않음)")
    p.add_argument("--show-rtx-log", action="store_true",
                   help="rtx.denoising 로그를 그대로 출력 (디버깅용)")

    # GPU device-lost 회피용 안전 모드 (VkResult: ERROR_DEVICE_LOST 대응)
    p.add_argument("--safe-mode", action="store_true",
                   help="AGX Thor Blackwell GPU device-lost 회피 — "
                        "auto camera/Aftermath/NGX 등 가장 보수적인 설정 일괄 적용")
    p.add_argument("--skip-auto-camera", action="store_true",
                   help="WorkshopVisualizer 카메라 자동 framing 건너뜀")
    p.add_argument("--disable-aftermath", action="store_true", default=True,
                   help="NV Aftermath GPU crash dumper 비활성 (기본: ON)")
    p.add_argument("--enable-aftermath", dest="disable_aftermath",
                   action="store_false",
                   help="Aftermath 강제 활성 (디버깅용 — device-lost 위험↑)")
    p.add_argument("--force-lighting-mode",
                   choices=["camera", "stage", "rig"], default=None,
                   help="라이팅 메뉴 모드 강제 — SetLightingMenuModeCommand 회피")
    p.add_argument("--disable-viewport-switch", action="store_true",
                   help="카메라 prim은 만들되 viewport 활성 카메라는 바꾸지 않음 "
                        "(omni.kit.viewport.utility 호출이 GPU crash trigger인 경우)")

    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    args = p.parse_args()
    if args.tool_diagnostics:
        if args.show_robot_motion or args.joint_feedback_test:
            p.error("--tool-diagnostics is passive; omit motion-test options")
        if args.robot != "fanuc_crx10ia":
            p.error("--tool-diagnostics currently requires FANUC CRX-10iA")
        args.real_robot = True
        args.robot_diagnostics = True
    if args.show_robot_motion:
        if args.headless or args.livestream:
            p.error("--show-robot-motion requires the local GUI")
        args.real_robot = True
        args.robot_diagnostics = True
        args.export_robot_model = True
        args.validate_lula_model = True
        args.joint_feedback_test = True
        args.realtime = True
    if args.export_robot_model and not args.robot_diagnostics:
        p.error("--export-robot-model requires --robot-diagnostics")
    if args.validate_lula_model and not args.export_robot_model:
        p.error("--validate-lula-model requires --robot-diagnostics --export-robot-model")
    if args.joint_feedback_test and not args.validate_lula_model:
        p.error("--joint-feedback-test requires --validate-lula-model and diagnostic export flags")
    if args.joint_feedback_test and args.robot != "fanuc_crx10ia":
        p.error("--joint-feedback-test currently requires --robot fanuc_crx10ia")
    if args.robot_diagnostics and (not args.real_robot or args.no_viz or args.single_amr_demo):
        p.error("--robot-diagnostics requires --real-robot and visualization; omit --single-amr-demo")
    setup_logging(level=args.log_level)

    # RTX denoiser 환경변수 사전 설정 (SimulationApp 시작 전에 적용되어야 함)
    import os
    if args.capture_amr and not args.follow_amr:
        p.error("--capture-amr requires --follow-amr ID")
    if args.pipe_handoff and (not args.real_robot or args.robot != "fanuc_crx10ia" or not args.use_real_amr
                              or args.amr_asset != "mir100" or args.no_viz or args.robot_diagnostics
                              or not args.show_workshop_layout):
        p.error("--pipe-handoff requires the MiR100/FANUC workshop with --real-robot")
    if args.follow_amr and (args.headless or args.livestream or args.no_viz or args.safe_mode
                            or args.skip_auto_camera or args.disable_viewport_switch or args.robot_diagnostics
                            or os.environ.get("FDW_DISABLE_VIEWPORT_SWITCH") == "1"):
        p.error("--follow-amr requires a GUI workshop run with viewport switching enabled")
    if not args.enable_denoiser:
        os.environ.setdefault("RTX_RENDERMODE", args.render_mode)
        os.environ.setdefault("OMNI_KIT_ALLOW_ROOT", "1")

    cfg = load_config(args.config)

    if args.single_amr_demo:
        if cfg.get("validation", {}).get("expected_dispositions"):
            p.error("--single-amr-demo cannot replace jobs in a disposition validation config")
        # AMR 1대 + part 1개, route=[welding]만 — material→welding 이동
        # 하나만 떼어서 눈으로 확인하기 위한 최소 시나리오. 두 번째 AMR이나
        # inspection행 재이송이 겹쳐서 "몇 번째 AMR이 뭘 하는지" 헷갈리는
        # 문제를 원천 차단한다.
        cfg["cells"]["material"]["num_amrs"] = 1
        cfg["jobs"] = [{
            "job_id": "JOB_SINGLE_AMR",
            "part_id": "PART_SINGLE",
            "part_type": "tubular_frame_A",
            "process_route": ["welding"],
            "priority": "normal",
            "recipe_overrides": {
                "welding": {"speed": 0.10, "power": 1500.0, "path_length_mm": 220.0},
            },
        }]
        print("[INFO] --single-amr-demo: AMR 1대 + part 1개(PART_SINGLE)만 "
              "투입, route=[welding]만 (inspection 구간 없음)\n")

    # 기본은 GUI 모드
    headless_override = False
    livestream_override = None
    if args.headless:
        headless_override = True
    elif args.livestream:
        headless_override = True
        livestream_override = args.livestream

    # 시뮬레이션 빌드 (Isaac 모드 강제)
    sim = build_simulation(cfg, mode_override="isaac",
                           headless_override=headless_override,
                           livestream_override=livestream_override)

    # 시각화 + Level 2.1 옵션 적용
    sim.config.enable_visualization = not args.no_viz
    sim.config.transfer_anim_duration_sec = args.anim_duration
    sim.config.realtime = args.realtime
    sim.config.use_real_robot = args.real_robot
    sim.config.robot_name = args.robot
    sim.config.enable_ik = not (args.no_ik or args.robot_diagnostics or args.motion_execution == "schematic")
    sim.config.weld_path_offset_y = args.weld_offset
    sim.config.weld_path_height = args.weld_height

    # Level 2.2 옵션
    sim.config.motion_mode = args.motion_mode
    sim.config.motion_execution = args.motion_execution
    sim.config.enable_sparks = args.enable_sparks and not args.robot_diagnostics and args.motion_execution == "verified"
    sim.config.spark_rate = args.spark_rate
    sim.config.spark_lifetime_sec = args.spark_lifetime
    sim.config.rmpflow_register_obstacles = args.rmpflow_register_obstacles

    # Level 2.3 옵션 — 셀별 실 USD 자산 선택
    sim.config.use_real_amr = args.use_real_amr
    sim.config.amr_asset_name = args.amr_asset
    sim.config.pipe_handoff = args.pipe_handoff
    sim.config.use_real_smart_rack = args.use_real_smart_rack
    sim.config.smart_rack_asset_name = args.smart_rack_asset
    sim.config.use_real_forming_arm = args.use_real_forming_arm
    sim.config.forming_robot_name = args.forming_robot
    sim.config.use_real_inspection_cam = args.use_real_inspection_cam
    sim.config.show_factory_walls = args.show_factory_walls
    sim.config.show_ceiling_lights = args.show_ceiling_lights
    sim.config.show_workshop_layout = args.show_workshop_layout

    # RTX 안정성 옵션
    sim.config.render_mode = args.render_mode
    sim.config.disable_nrd_denoiser = not args.enable_denoiser
    sim.config.suppress_rtx_log_spam = not args.show_rtx_log

    # GPU device-lost 회피 옵션
    sim.config.safe_mode = args.safe_mode
    sim.config.skip_auto_camera = args.safe_mode or args.skip_auto_camera
    sim.config.disable_aftermath = args.disable_aftermath
    sim.config.force_lighting_mode = args.force_lighting_mode
    if args.disable_viewport_switch:
        os.environ["FDW_DISABLE_VIEWPORT_SWITCH"] = "1"

    print("=" * 70)
    print(" FDW-OPS PoC-1 Level 2.2 — 작업장 시뮬레이션")
    print("=" * 70)
    print(f" Mode             : isaac")
    print(f" Headless         : {sim.config.headless}")
    print(f" Livestream       : {sim.config.livestream}")
    print(f" Visualization    : {sim.config.enable_visualization}")
    print(f" Realtime         : {sim.config.realtime}")
    print(f" Anim duration    : {args.anim_duration:.1f}s")
    print(f" Real robot       : {sim.config.use_real_robot}")
    print(f" Robot model      : {sim.config.robot_name}")
    print(f" Motion enabled   : {sim.config.enable_ik}")
    print(f" Joint drive test : {args.joint_feedback_test} (separate diagnostic drive commands)")
    print(f" Motion mode      : {sim.config.motion_mode} "
          f"(auto=rmpflow→ik→heuristic)")
    print(f" Execution        : {sim.config.motion_execution} (schematic is not physical grasp/welding)")
    print(f" RMPflow obstacles: {sim.config.rmpflow_register_obstacles}")
    print(f" Sparks enabled   : {sim.config.enable_sparks}")
    print(f" Spark rate       : {sim.config.spark_rate:.1f} /s")
    print(f" Spark lifetime   : {sim.config.spark_lifetime_sec:.2f} s")
    print(f" Weld path offset : ±{sim.config.weld_path_offset_y:.2f} m")
    print(f" Weld path height : {sim.config.weld_path_height:.3f} m")
    print(f" --- Level 2.3 USD assets ---")
    print(f" Real AMR         : {sim.config.use_real_amr} "
          f"({sim.config.amr_asset_name})")
    print(f" Real smart rack  : {sim.config.use_real_smart_rack} "
          f"({sim.config.smart_rack_asset_name})")
    print(f" Real forming arm : {sim.config.use_real_forming_arm} "
          f"({sim.config.forming_robot_name})")
    print(f" Real inspect cam : {sim.config.use_real_inspection_cam}")
    print(f" Factory walls    : {sim.config.show_factory_walls}")
    print(f" Ceiling lights   : {sim.config.show_ceiling_lights}")
    print(f" Workshop layout  : {sim.config.show_workshop_layout} (배치도 1안)")
    print(f" Render mode      : {sim.config.render_mode}")
    print(f" NRD denoiser     : {'OFF (Blackwell-safe)' if sim.config.disable_nrd_denoiser else 'ON'}")
    print(f" RTX log spam     : {'suppressed' if sim.config.suppress_rtx_log_spam else 'visible'}")
    print(f" Safe mode        : {'ON' if sim.config.safe_mode else 'OFF'}")
    print(f" Skip auto camera : {sim.config.skip_auto_camera}")
    print(f" Disable Aftermath: {sim.config.disable_aftermath}")
    print(f" Force lighting   : {sim.config.force_lighting_mode or '(Kit default)'}")
    print(f" Viewport switch  : {'DISABLED' if os.environ.get('FDW_DISABLE_VIEWPORT_SWITCH') == '1' else 'enabled'}")
    print("=" * 70)
    if sim.config.use_real_robot:
        print(f" [Hint] {sim.config.robot_name} USD를 처음 로드하면")
        print("        셰이더 캐시가 만들어지며 1~3분이 추가로 소요될 수 있습니다.")
    if sim.config.enable_ik and sim.config.motion_mode in ("auto", "rmpflow"):
        print(" [Hint] RMPflow가 실패하면 자동으로 IK→heuristic으로 fallback 됩니다.")
        print("        실제 사용된 백엔드는 로그의 [VIS] 메시지에서 확인하세요.")
    print("=" * 70 + "\n")

    t0 = time.time()
    sim.start()
    boot_time = time.time() - t0
    print(f"\n[INFO] Isaac Sim boot 완료 ({boot_time:.1f}s)")
    if sim.config.livestream in (1, 2):
        # 실측(2026-09-28 DGX Spark): 이 자리에 고정 문자열 "<AGX_THOR_IP>"가
        # 그대로 찍혀서 사용자가 그 주소로 접속 시도 -> 당연히 실패 -> "프로그램이
        # 안 된다"로 오인한 사례가 있었음. 실제 접속 가능한 IP를 최대한 자동
        # 탐지해서 보여준다(실패 시에만 플레이스홀더로 폴백).
        host_ip = "<이 서버의 실제 IP>"
        try:
            import socket
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(("8.8.8.8", 80))
                host_ip = s.getsockname()[0]
            finally:
                s.close()
        except Exception:
            pass
        if sim.config.livestream == 2:
            print("[INFO] WebRTC 클라이언트 접속 URL:")
            print(f"       http://{host_ip}:8211/streaming/webrtc-client\n")
        else:
            print(f"[INFO] Native Streaming Client에서 {host_ip}로 접속\n")

    try:
        if args.robot_diagnostics:
            diagnostic_exit = 0
            from fdw_sim.visualization.robot_diagnostics import collect_robot_diagnostics
            from fdw_sim.visualization.robot_loader import ROBOT_CATALOG
            viz = sim.visualizer
            if viz is None or viz.scene is None:
                raise RuntimeError("robot diagnostics requires a built scene")
            cell_id = cfg["cells"]["welding"]["cell_id"]
            cell_root = viz.scene.get_cell_path(cell_id)
            robot = viz._robots.get(cell_id, {})
            # Only app rendering updates: do not step processes or issue arm commands.
            for _ in range(3):
                sim._isaac_app.update()
            report = collect_robot_diagnostics(
                viz.scene._stage, f"{cell_root}/RobotArm", ROBOT_CATALOG[args.robot],
                robot.get("articulation"))
            output = sim.config.log_dir / f"{time.strftime('robot_diagnostics_%Y%m%d_%H%M%S')}.json"
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            print(f"[ROBOT DIAGNOSTICS] saved: {output}")
            print(json.dumps(report, ensure_ascii=False, indent=2))
            if args.tool_diagnostics:
                from fdw_sim.visualization.tool_diagnostics import load_tool_configuration, collect_tool_diagnostics
                tool_output = sim.config.log_dir / (time.strftime("tool_diagnostics_%Y%m%d_%H%M%S_") + uuid4().hex[:8] + ".json")
                try:
                    tool_config = load_tool_configuration(args.tool_config)
                    tool_report = collect_tool_diagnostics(viz.scene._stage, f"{cell_root}/RobotArm",
                                                           ROBOT_CATALOG[args.robot], tool_config, report)
                except Exception as exc:
                    tool_report = {"status": "FAILED", "errors": [f"{type(exc).__name__}: {exc}"],
                                   "motion_commands_issued": False, "tcp_calibration_verified": False,
                                   "physical_grasp_verified": False}
                tool_report["configuration_path"] = str(args.tool_config)
                tool_output.write_text(json.dumps(tool_report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
                print(f"[TOOL DIAGNOSTICS] saved: {tool_output}")
                print(json.dumps(tool_report, ensure_ascii=False, indent=2))
                sim._isaac_world.pause()
                if tool_report["status"] == "FAILED":
                    diagnostic_exit = 2
            if args.export_robot_model:
                from fdw_sim.visualization.robot_model_export import export_robot_model
                model_dir = sim.config.log_dir / (time.strftime("fanuc_model_%Y%m%d_%H%M%S_") + uuid4().hex[:8])
                exported = export_robot_model(viz.scene._stage, f"{cell_root}/RobotArm",
                                              ROBOT_CATALOG[args.robot], report, model_dir)
                print(f"[ROBOT MODEL] URDF saved: {exported['urdf_path']}")
                print(f"[ROBOT MODEL] comparison saved: {model_dir / 'model_comparison.json'}")
                print(json.dumps(exported["comparison"], ensure_ascii=False, indent=2))
                if args.validate_lula_model:
                    from fdw_sim.visualization.lula_model_validation import prepare_and_validate_lula
                    validation = prepare_and_validate_lula(viz.scene._stage, f"{cell_root}/RobotArm", exported)
                    print(f"[LULA MODEL] report saved: {model_dir / 'lula_model_validation.json'}")
                    print(f"[LULA MODEL] status={validation['status']} checked={validation['checked_poses']} "
                          f"passed={validation['passed_poses']} (computed poses; no robot motion)")
                    print(json.dumps(validation["errors"], ensure_ascii=False))
                    if args.joint_feedback_test:
                        from fdw_sim.visualization.joint_feedback_test import test_live_robot_joints
                        result, test_path = test_live_robot_joints(sim, viz.scene._stage, f"{cell_root}/RobotArm",
                                                                   robot.get("articulation"), validation, output_dir=model_dir,
                                                                   show_motion=args.show_robot_motion)
                        print(f"[JOINT TEST] report saved: {test_path}")
                        print(json.dumps(result, ensure_ascii=False, indent=2))
                        if result["status"] != "PASSED_SIMULATED_JOINT_FEEDBACK":
                            diagnostic_exit = 2
            print("[ROBOT DIAGNOSTICS] No production jobs issued; TCP/grasp calibration remains unverified.")
            if not args.joint_feedback_test:
                print("[ROBOT DIAGNOSTICS] No arm commands issued.")
            if args.keep_alive:
                if diagnostic_exit or args.tool_diagnostics:
                    print("[ROBOT DIAGNOSTICS] viewer updates only; close window or Ctrl+C to exit.")
                    try:
                        while sim._isaac_app.is_running():
                            sim._isaac_app.update()
                    except KeyboardInterrupt:
                        pass
                else:
                    sim.keep_viewer_alive()
            return diagnostic_exit
        vehicle_view = None
        if args.follow_amr:
            from fdw_sim.visualization.amr_view import VehicleView
            directory = sim.config.log_dir / (time.strftime("amr_view_%Y%m%d_%H%M%S_") + uuid4().hex[:8] + ".frames")
            vehicle_view = VehicleView(sim, args.follow_amr, directory if args.capture_amr else None)
        submit_jobs(sim, cfg)
        print(f"[INFO] {len(cfg['jobs'])} jobs 투입 — {args.motion_execution}")
        if args.motion_execution == "schematic":
            print("[INFO] AMR 운송 및 공정 순서 시연 중입니다. 로봇 파지와 용접은 실행하지 않습니다.")
        sim.run_until_done(all_jobs_done=True, extra_idle_sec=3.0)
        print_report(sim)
        save_handoff_geometry(sim, args.transfer_report)
        if vehicle_view:
            vehicle_view.finish(sim._isaac_app)
        validate_dispositions(sim, cfg)
        if args.keep_alive:
            print("[INFO] --keep-alive: 창을 닫거나 터미널에서 Ctrl+C 할 때까지 "
                  "종료하지 않습니다.\n")
            sim.keep_viewer_alive()
    finally:
        sim.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
