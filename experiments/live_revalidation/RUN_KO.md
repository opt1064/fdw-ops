# FANUC 용접 준비와 실시간 상태 재검증

Ubuntu DGX Spark의 검토 작업본에서 실행하는 별도 물리 실험이다. 실제 장비 접속은 없고, 기존 공정 실행 파일의 기본 동작은 그대로다. 사용자가 실행하는 Isaac Sim Python과 기존 FANUC·Robotiq USD, tool_change, weld_trace, LineWeld를 사용한다. 120 Hz는 물리 스텝 기준이다.

프로젝트 루트에서 아래 중 하나를 실행한다. 각 실행은 새 로그 폴더에서 시작하고 GPU 잠금이 걸려 있으면 종료한다.

~~~bash
bash experiments/live_revalidation/run.sh pilot
bash experiments/live_revalidation/run.sh mid
bash experiments/live_revalidation/run.sh all
bash experiments/live_revalidation/run.sh extra
bash experiments/live_revalidation/run.sh seam
~~~

- pilot은 S4_006의 기존 방식과 새 제어를 순서대로 촬영한다. mid는 접근 도중 후방 지지력이 사라지는 장면을 촬영한다. 두 모드의 ticks.csv는 120 Hz이며 frames.csv는 20 Hz에 대응한다.
- all은 18쌍을 기존 P와 새 LIVE로 교차 순서 실행한다. extra는 정상·이동 중 지지 손실·시작 전 신호 소실·지지 미복구·이동 중 신호 소실을 비교한다.
- seam은 모의 용접 시작 직전에 1건을 주입한다. 지지가 없으면 모의 아크를 보류한다. 활성 아크 중에 조건을 잃으면 효과를 끄고 중단하도록 구현했으며, 활성 아크 도중의 고장 주입은 시험하지 않았다.
- 이 래퍼는 항상 --brake를 사용해 현재 관절각으로 보류한다. 초기 방식의 마지막 목표각 유지를 재현하려면 패키지 README를 참조한다.
- Isaac Sim 버전 6.1.0-rc.26과 8265e004c97603c96e1553ffeaa53a12f8b8215f, 사용자 비디오 폴더의 FDW-Parallel-fa156dc/robot_assets가 필요하다. 명령은 fdw_sim/logs 아래 새 경로를 출력한다. status가 0이고 complete.json이 있어야 종료가 정상이다. 성공 여부는 추가로 접촉 기록과 실제 TCP 움직임으로 판독한다.

CPU 회귀 검사는 이 폴더에서 python3 -B tests/test_live_guard.py 로 실행한다. 기존 로그를 덮어쓰지 않는다.
