# 공정 인계 재검증 실행

검토 작업본 루트에서 새 출력으로 실행한다. 원본 scripts/run_parallel_line.py는 보존했다. 전용 실행기는 같은 병렬 공정의 인계 직후, 다음 구간 명령을 보내기 전에 판정을 삽입했다. 범용 공장 제어기나 실제 장비 연결은 없다.

~~~bash
cd ~/isaac_workspace/projects/fdw-ops-review
bash experiments/plant_revalidation/run.sh both
~~~

두 정책은 순서대로 실행한다. LIVE만 실행하면 마지막 인자를 LIVE, 기존 수신 시점 검사만 실행하면 P, 교란을 넣지 않으면 clean으로 지정한다. 실행기가 fdw_sim/logs/plant_XXXXXXXX 아래 새 경로를 출력한다. 복사된 launch.sh의 두 핵심 호출은 다음과 같다.

~~~bash
bash launch.sh plant --policy LIVE --record
bash launch.sh baseline --policy P
~~~

- Spark용 환경은 Ubuntu 24.04.5, GB10, Isaac Sim 6.1.0-rc.26, 작업본 8265e004c97603c96e1553ffeaa53a12f8b8215f다. 기존 비디오 폴더 FDW-Parallel-fa156dc/robot_assets의 FANUC과 Robotiq USD, ~/isaac_assets/Robots/MiR/mir100/mir100.usd를 사용한다. 실험용 정적 지도는 inputs/survey.json이다. 중복 GPU 사용을 막는 잠금과 선행 프로세스 확인이 있다.
- 헤드리스 실행의 전경과 근접 시점은 plant/frames.csv 및 plant/frames에 저장한다. --record는 공정 외부 녹화만 제어한다. 검사 카메라는 두 정책에서 모두 동작한다. 별도 실행으로 캡처한 렌더링 색상과 측정 힘은 조금 달라질 수 있다. 화면 전환 직후 렌더링이 늦게 반영될 수 있으므로 실제 명령 시점과 이동은 gates.jsonl 및 구간별 물리 기록으로 판독한다.
- 정상 종료 시 각 폴더의 status는 0이고 plant.json과 parallel_line_*.json이 생성된다. summary는 기초 일정의 시간이다. 생산성 비교에는 보류 시간을 더한 revalidation.actual_seconds 및 plant.json에 기록한 실제 물리 스텝을 사용한다.
- 각 경계의 물리 단계에서 상대 시각 −30틱부터 수집한다. 정상 창은 최근 12회다. P는 적합한 증거를 확인하고 14틱 후에도 원 증거가 36틱 이내이면 허용한다. LIVE는 현재 틱과 연속된 11틱의 관측이 추가로 적합해야 한다. 같은 시도·작업·시각이 아니면 연속성을 인정하지 않는다. 480틱 이내에 회복되지 않으면 중단한다. 고정 실험에서 교란은 다른 운송이나 조작이 진행되지 않는 네 경계에서만 발생한다. 동시 작업 중 미해결 보류에는 오류 종료로 대응하며, 여러 설비가 독립적으로 계속 움직이게 하는 일반 복구 로직은 구현하지 않았다.
- 전체 기록을 끝낸 다음 아래 명령으로 두 개의 새 폴더에 판독한다. 로그 경로는 실행기가 출력한 실제 폴더로 지정한다.

~~~bash
python3 -B experiments/plant_revalidation/audit/verify.py "$OUT/plant" --out "$OUT/read_live"
python3 -B experiments/plant_revalidation/audit/verify.py "$OUT/baseline" --out "$OUT/read_p"
~~~

판독은 Pillow가 필요하다. 후속 동작, RGB 원본, 검사 폭, 지지력, 공구 상태와 완료 시각을 검사한다. 이 모듈은 이송·검사·재용접을 모두 포함한 3개 파이프의 병렬 도전 시나리오에 맞춰져 있다.


### 인계와 전체 구간 판정 구분

위 명령의 종료 코드 0은 작업 일정의 완료다. 이 검증에서는 기존 판독기의 연속 지지 기준을 별도로 적용해야 한다. OUT은 출력 경로다. 이 단계는 Isaac Sim을 다시 띄우지 않는다.

~~~bash
cd ~/isaac_workspace/projects/fdw-ops-review
OUT="$PWD/fdw_sim/logs/plant_aQ6UuDj7"
bash experiments/plant_revalidation/check_run.sh "$OUT/baseline"
bash experiments/plant_revalidation/check_run.sh "$OUT/plant"
~~~

매번 별도 read_ 폴더에 인계 기록과 strict.json을 만든다. 이 보관본은 기존 P가 통과하고 LIVE는 연속 지지 기준 미달로 종료 코드 1이 예상된다. 각 실행의 원본 로그에는 영향을 주지 않는다. 기본 Python은 ~/venv/pbb/bin/python이며 FDW_AUDIT_PYTHON으로 바꿀 수 있다. Pillow와 NumPy가 필요하다. 기존 기록의 실패를 재현할 때 기한이나 하중 조건을 바꾸지 않는다.

보관한 두 정책 실행 이후 AMR·랙에서 보류할 때 매 스텝 해당 지지력과 차량 위치를 새로 읽도록 보완했다. 교란 4건은 이 변경으로 영향을 받지 않는 토치 체결·용접 직전·검사 직후에 적용했다. 새 판독기는 전체 원본 수신 전 관측값 3,510개와 대조했다. 추가 물리 시험은 첫 AMR 도킹 1회다. 랙에서의 장시간 보류, 활성 아크 중 이상 대응, 동시 작업 중 개별 설비만 보류하는 동작은 검증하지 않았다. 두 배치 전체를 수정 후 다시 돌리지 않았다. 현 작업본의 단기 시험은 아래와 같다.

~~~bash
cd ~/isaac_workspace/projects/fdw-ops-review
bash experiments/plant_revalidation/run.sh dock
python3 -B experiments/plant_revalidation/audit_dock.py fdw_sim/logs/plant_Bl3FVV2t/dock
~~~

마지막 명령은 보관한 실행을 가리킨다. 새로 실행하면 방금 표시된 결과 경로의 dock을 사용한다. 이 시험의 PASSED_DOCK_CHECK_ONLY는 첫 도크 진입부터 이후 접근 60스텝까지만 의미한다. 두 배치 비교의 원 코드와 실행 명령은 fdw_sim/logs/plant_aQ6UuDj7 아래에 보존했다.
