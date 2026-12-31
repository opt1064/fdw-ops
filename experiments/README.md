# FDW-OPS 시뮬레이션 실험

판재를 성형하고 길이 방향으로 이음부를 용접한다. 검사 결과에 따라 출하, 격리 또는 재용접으로 보낸다. 이 폴더는 Isaac Sim과 CPU 기록 재생용이다. 실제 설비 연결은 포함하지 않는다.

## 구성

- `live_revalidation`과 `plant_revalidation`은 공정 인계 전에 관측의 시도, 시각, 물리 조건을 점검한다.
- `axial`, `rolling`, `formed`는 길이 방향 용접과 판재 성형, 원통 인계를 다룬다.
- `formed_parallel`은 판재 3장, `formed_auto`와 `formed_recovery`는 연속 운전 및 복구 조건을 구현한다.
- `formed_adaptive`는 복구 예측을 갱신하는 비교 정책이다. `formed_buffer`는 같은 구성에서 적재 회송과 포크 공급 시점만 조정한다.

## 이번 12장 실험

두 차량의 가감속과 속도 제한을 유지하면서 재용접 적재 차량이 검사대에서 서쪽 대기 차로까지 한 번에 후진한다. 첫 회전과 후진이 끝난 뒤 1.7초를 추가로 확보한다. 빈차는 기존 우회로를 유지한다. 두 번째 판재는 고정된 최초 공급 시각에서 성형 27.6초와 안착 2초를 역산한다.

이후 첫 검사에서 재용접으로 확인된 이력이 두 건 이상이면 이미 관측한 판재 번호의 평균 간격을 추정한다. 다음 회송과 충돌할 가능성이 있는 공급만 늦춘다. 예측은 배차 허가에 쓰지 않는다. 실제 검사 결과가 다른 경우를 단위 시험에 포함했다. 물리 실행은 사전에 경로 검사를 통과한 12장 시나리오로 한정된다. 관측이 검증된 경로를 벗어나면 추가 배차 전에 중단한다.

### CPU 시험

저장소 루트에서 Python 3.12, NumPy, Pillow 및 OpenUSD Python 모듈을 사용한다. 아래 첫 두 명령은 녹화 자료가 없어도 실행할 수 있다. 통합 재생은 3장 실험에서 저장한 원본 JSON이 필요하다. 전체 회귀에는 같은 이름의 .ticks 디렉터리와 FDW_RECOVERY_DIR에 지정한 복구 일정 10개가 필요하다.

```bash
export PYTHONPATH="$PWD"
python -B experiments/formed_buffer/test_buffer_policy.py
python -B experiments/formed_buffer/test_audit_buffer.py
export FDW_FORMED_REFERENCE=/path/to/formed_line_reference.json
python -B experiments/formed_buffer/test_buffer_replay.py "$FDW_FORMED_REFERENCE"
python -B experiments/formed_buffer/check_background.py --output background.json
```

### Spark 실행

원본 수집 환경은 aarch64, Isaac Sim 6.1.0-rc.26, GB10이다. 전체 Git 이력, 3장 기준 기록, run.sh의 미리 설치된 로봇 자산과 Python 환경을 사용한다. 기준 JSON의 SHA-256은 `a25bdde0516b99f89730b4c93c077df3da8c1b2169e904144d238b202c068dbc`다. 원시 결과, 동영상, 장비 자산과 비공개 초안은 이 저장소에 넣지 않는다. 포함된 좌표와 합성 입력은 실행 및 단위 검사용이다.

```bash
export REFERENCE="$FDW_FORMED_REFERENCE"
bash experiments/formed_buffer/run.sh 12
python -B experiments/formed_buffer/audit_buffer.py /path/to/result/run
```

실행기는 단일 GPU 잠금과 자산 검사를 거쳐 별도의 fdw_sim/logs/formed_buffer_XXXXXXXX/run 경로를 만든다. 실행 중 화면은 tools/monitor.py로 그 경로의 프레임과 이벤트를 읽는다. 최초 수집 당시 기준 코드의 SHA는 `8265e004c97603c96e1553ffeaa53a12f8b8215f`다. 후속 실험 커밋을 사용할 때 verify_base.sh가 기준 이력과 fdw_sim, scripts의 동일성을 검사한다. 측정에 사용한 파일은 실행별 source 및 env.txt에 따로 남는다.

## 해석 범위

- 120 Hz 시뮬레이션에서 성형 해석을 공유한다. 각 판재에 대해 별개의 성형 물성 추정이나 실물 용접을 수행하지 않는다.
- AMR은 명령된 경로를 따른다. 바퀴 접촉과 실장비 충돌 안전은 검증 범위 밖이다.
- 검사 영상은 합성 비드 조건이다. 단일 주문 배열에서 얻은 시드별 차이를 여러 독립 주문으로 해석하지 않는다.
- 성형 시작에서 최종 분류까지의 재공품과 투입 전 대기시간을 함께 보고한다. 재용접 횟수를 완제품 수에 더하지 않는다.
