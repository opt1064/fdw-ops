# PASS / FAIL / REWORK 분기 검증

`fdw_sim/config/poc1_quality_disposition.yaml`은 기존 품질 예측 모델과
AMR 운송 경로를 사용해 PASS 1건, FAIL 1건, REWORK 1건을 재현하는 설정이다.
판정을 강제로 주입하지 않는다. 부품 ID와 용접 레시피로 예측 점수를 만들고,
이 설정에서만 검사 측정 노이즈를 0으로 둔다. 기존 `poc1.yaml`은 변경하지 않는다.

예상 결과:

- `JOB_DEMO_PASS` / `PART_DEMO_PASS`: 점수 약 0.930, PASS, 논리 출하 완료.
- `JOB_DEMO_FAIL` / `PART_DEMO_FAIL`: 점수 약 0.239, FAIL, 논리 격리.
- `JOB_DEMO_REWORK` / `PART_DEMO_REWORK`: 점수 약 0.732, REWORK, 논리 격리.
- AMR 전달 6건, 출하 완료 1건, 격리 2건, 남은 작업 없음.

레시피는 surrogate 모델의 분기 검증 입력이다. 실제 용접 조건의 적합성이나
품질을 입증하지 않는다. 물리 출하 이송, 물리 격리 구역 이송, 자동 재작업은
이 시나리오에서 구현하지 않는다.

## CPU 검증

```bash
python scripts/run_poc1.py --mode discrete \
  --config fdw_sim/config/poc1_quality_disposition.yaml
```

## Isaac GUI 검증

검토 작업본의 미커밋 변경을 먼저 확인한다. 변경이 없고 브랜치가 예상과 같으면
작업 브랜치를 받아 아래 명령으로 실행한다.

```bash
git pull --ff-only origin fix/fdw-quality-disposition-base-pose

"$ISAACSIM_PYTHON_EXE" scripts/run_poc1_level2_2.py \
  --config fdw_sim/config/poc1_quality_disposition.yaml \
  --gui --real-robot --realtime --keep-alive \
  --motion-execution schematic
```

이 설정은 전체 3건 검증이므로 `--single-amr-demo`와 함께 쓰면 실행을 거부한다.
`verified` 모드는 검증된 물리 파지 어댑터가 없으면 픽업을 보류한다.

보고서의 `Completed jobs: 1`, `Quarantined jobs: 2`, `Active jobs: (none)`과
`[VALIDATION] PASSED logical disposition scenario`를 확인한다. 자동 검증은
부품·작업 ID, 검사까지의 이력, 출하·격리 사유, 남은 운송·셀 작업을 검사한다.
예상과 다르면 성공 메시지 대신 예외로 실행이 종료된다.

시작부터 보고서 출력까지 영상을 확보한다. 별도로 확인할 항목은 AMR 간 겹침,
랙·파이프·기둥 관통, 도크 대기 및 주차 복귀, 배치 완료 후 가공 시작 순서다.
기존처럼 전체 로그와 KPI JSONL은 `fdw_sim/logs/`에 기록된다.

CPU 통과는 GUI 충돌·물리 접촉·파지·용접 성공의 증거가 아니다.
`schematic`은 팔 명령과 스파크를 비활성화한 논리 데모다.

## DGX Spark에서 파지 시험과 작업장을 연속 시연하는 방법

기존 시험 창을 닫고 Ubuntu 터미널에서 `ISAACSIM_PYTHON_EXE`가 설정된 환경을 사용한다. 아래 명령은 검토 브랜치에 미커밋 파일이 없을 때만 갱신하고 실행한다.

```bash
cd ~/isaac_workspace/projects/fdw-ops-review &&
git status -sb &&
test "$(git branch --show-current)" = review/fdw-pr1 &&
test -z "$(git status --porcelain)" &&
git pull --ff-only origin fix/fdw-quality-disposition-base-pose &&
git log -1 --oneline &&
bash scripts/run_spark_review.sh --capture-transfer
```

1. 첫 창에서 FANUC에 장착한 Robotiq가 개폐 2회와 [50 g 블록 파지·이송 시험](GRASP_TRANSFER_TEST_KO.md)을 실행한다. 이번 실행에서 생성된 JSON의 12단계, 배치, 해제, 복귀와 녹화 완료를 모두 확인한다. 첫 창은 자동으로 닫힌다.
2. 두 번째 창에서 세 부품의 AMR 운송과 논리 판정을 시연한다. 작업장에서는 팔을 구동하지 않는다. PASS 출하 1건, FAIL과 REWORK 격리 2건, 도크 측정 3건을 확인한다. 최종 화면은 닫거나 Ctrl+C를 누를 때까지 유지된다.
3. `fdw_sim/logs/`의 `spark_transfer_*.log`, `spark_workshop_*.log`, `gripper_motion_*.json`, `handoff_geometry_*.json`을 함께 확인한다. 기존 파일로 검증을 대체하지 않는다. 녹화가 필요 없으면 `--capture-transfer`를 생략한다. 화면 없이 자동 종료하려면 `--headless`를 사용한다.

### 운송 차량을 따라가는 화면

두 번째 창에서 첫 차량을 가까이 보려면 위 실행 명령을 다음과 같이 바꾼다.

```bash
bash scripts/run_spark_review.sh --capture-transfer --follow-amr AMR_01 --capture-amr
```

`--follow-amr AMR_02`로 두 번째 차량을 볼 수 있다. `--capture-amr`을 생략하면 차량 화면은 저장하지 않는다. 차량 추적은 GUI에서 사용하며 카메라 전환을 끈 경우에는 실행할 수 없다. 기본 60 Hz 시뮬레이션에서 초당 6장씩 `amr_view_*.frames`에 저장한다. 같은 이름의 JSON에는 각 시점의 두 차량 위치, 운송 상태, 부품 ID, 주차점까지의 거리와 프레임 누락 여부가 남는다. 카메라는 이동 명령을 발행하지 않는다. KPI 원본과 요약은 마지막 창을 닫기 전에 기록한다.

## 용접 도크 측정과 중간 받침대 검토

운송 완료 직후 논리 배치 전에 USD에서 파이프 중심, 입력 위치, FANUC 베이스와 J1 회전 중심을 읽는다. 입력 받침대는 높이 100 mm이며 지름 105 mm 파이프의 반지름을 적용해 기존의 2.5 mm 겹침을 제거했다. `MEASURED`는 좌표 측정이 끝났다는 뜻이다. 형상이나 프레임을 확인할 수 없으면 `PARTIAL` 또는 `UNAVAILABLE`과 사유를 남긴다.

연속 시연 시 첫 시험의 관절 프레임과 플랜지에서 TCP 후보까지의 거리를 두 번째 실행에 전달한다. J1부터 플랜지까지 각 링크 길이의 합에 공구 길이를 더한 값은 최대 도달 거리의 상한이다. 고정 베이스에서 TCP 후보를 파이프 중심에 놓는 가정하에 그 거리를 초과할 때만 `EXCLUDED_BY_DISTANCE`로 기록한다. 상한 안에 들어와도 도달 여부는 미정이다.

DGX Spark Isaac Sim 6.1의 `handoff_geometry_20261228_202033_ae8f20a0.json`에서 세 번 모두 MiR100 상판은 차체 기준 353.995 mm, 지름 105 mm의 파이프 중심은 월드 (25.10, 8.70, 0.406495) m였다. 기존 고정 중심 높이 280 mm로 배치하면 파이프가 상판 아래로 약 126.495 mm 들어갔다. 이제 두 상판 메시를 확인한 뒤 측정한 부품 높이의 절반을 더한다. 간이 차량도 몸체 상단을 측정한다. 다른 기종은 기존 설정값을 사용한다. 이 측정은 상하 위치만 확인하며 구름 방지, 마찰, 실제 적재 접촉은 다루지 않는다.

같은 실행에서 파이프 중심까지 도달 거리가 최소 332.4 mm 부족했다. 첫 무부하 닫힘 중 양쪽 패드 사이가 105 mm를 지나는 두 자세로부터, 위에서 잡을 때 TCP 후보의 목표 높이를 파이프 중심보다 30.48 mm 높게 계산했다. 이때 평평한 받침대 위의 그리퍼 형상 여유가 표본 기준 −11.01 mm에서 +19.47 mm로 바뀌었다. 보정한 TCP 목표도 현재 도크에서는 최소 321.47 mm 벗어난다. 중간 받침대 가정 위치까지 AMR에서 수평 1.581 m와 수직 0.546 m를 이송하는 방법이 필요하다.

대안 검토용으로 입력 위치에서 월드 −Y 방향 600 mm 앞에 같은 높이의 받침대를 가정했다. 위에서 길이 방향이 Y인 파이프를 잡아 120 mm 상승하고, 수평 이동 후 하강하는 구간을 10 mm 간격으로 계산한다. 로컬 결과는 `IK_CANDIDATE_ONLY`로 85개 지점에서 관절 한계 안의 해를 찾았다. 이 결과는 새 받침대를 설치하거나 로봇을 구동하지 않는다. AMR에서 해당 받침대까지의 공급 방법, 접근·이탈 경로, 충돌, 파이프 물성과 접촉은 검증이 남아 있다. `physical_handoff_verified`는 계속 거짓이며 `verified` 모드의 보류 조건도 유지한다.
