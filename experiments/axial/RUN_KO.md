# FDW-OPS · 판재 성형과 길이 방향 맞대기 용접

이번 작업본의 실행 진입점은 `experiments/axial/run.sh`이다. 원주 경로를 쓰는 과거 실험과 그 출력은 그대로 두었다. 검토용 저장소의 기준 커밋은 `8265e004c97603c96e1553ffeaa53a12f8b8215f`다. 변경 코드는 이 커밋 위의 별도 작업본이다.

## Spark에서 다시 실행

```bash
cd ~/isaac_workspace/projects/fdw-ops-review
bash experiments/axial/run.sh demo
```

- demo는 세 시편과 재용접 1회를 포함하는 병렬 시나리오를 헤드리스로 돌려 이미지를 남긴다. 명령이 출력하는 Results 경로가 새 원시 자료의 위치다. 기존 실행은 덮어쓰지 않는다. clean은 센서 교란을 빼고 촬영한다. data는 외부 녹화 없이 같은 교란을 넣는다. 이 문서에 첨부한 실행은 demo이다.
- `launch.sh`가 Spark의 Isaac Sim Python을 지정한다. 정적 지도는 `inputs/survey.json`이다. 로봇 원본 자산은 `$(xdg-user-dir VIDEOS)/FDW-Parallel-fa156dc/robot_assets`와 `~/isaac_assets/Robots/MiR/mir100/mir100.usd`를 재사용한다. GPU 잠금을 획득하지 못하거나 다른 계산 작업이 있으면 시작하지 않는다.
- 실행 기록에는 12초 기하 성형, 최대 1회 재작업, 무게 0.25 kg의 가상 시편 3개, 물리 스텝 1/120초가 적용된다. 1번 22 mm, 2번 0 mm, 3번 65 mm는 눈으로 탐지할 시험용 비드 누락 설정이다. 판재 양끝의 용접 전 간격 2 mm와 다르다. 정상 공급 기회와 재작업 순서가 정해진 시험이다.

## 보관한 실행을 다시 판독

```bash
cd ~/isaac_workspace/projects/fdw-ops-review
OUT="$PWD/fdw_sim/logs/axial_wb1EYF9E/axial"
PYTHONPATH="$PWD" ~/venv/pbb/bin/python -B experiments/axial/audit_axial.py "$OUT"
```

새 실행은 OUT에 해당 Results 경로를 넣는다. 원본 로그에는 쓰지 않는다. 환경은 NumPy와 Pillow를 포함한다. 물리 스텝, 클램프와 공구, 45개 인계 경계, RGB 원본 20장, 랙 이력, 동시 작업을 대조한다. 검증 통과 시 `verified`가 true이고 종료 코드가 0이다. 이 검사는 시뮬레이터의 기록만 사용한다.

## 녹화 재생

```bash
cd "$(xdg-user-dir VIDEOS)/FDW-Axial-wb1EYF9E"
/usr/bin/python3 player.py --fullscreen
```

1은 전체 공정, 2는 성형과 용접 확대 영상이다. 스페이스바는 일시정지와 재생, 좌우 방향키는 5초 이동, Esc는 전체 화면 해제다. 녹화 재생은 시뮬레이터를 실행하지 않는다.
