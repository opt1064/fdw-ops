# 비교 실험 및 재생 도구

원시 데이터는 별도 실험 자료 폴더에 보관한다. 이 디렉터리의 tools와 player.py를 그 폴더로 복사해 사용한다. Git 작업본에 자료를 복사하지 않는다. 스크립트는 상위 디렉터리에서 input, experiments, raw, verification, analysis, media를 찾는다. experiments에는 실행 당시의 formed_parallel, formed_auto, formed_recovery, formed_adaptive, formed_buffer가 있어야 한다.

CPU 비교에는 NumPy와 아래 세 입력이 필요하다. 기준 파일별 해시는 tools/study.py가 확인한다.

- input/design.json에서 30개 시드와 고장 통지 조건을 읽는다.
- input/adaptive.json에 기존 적응형 시도별 검사값과 일정을 둔다.
- input/formed_line_20261230_233251_138443ae.json에서 공정 시간과 작업장 정보를 읽는다.

저장소 루트를 PYTHONPATH에 추가하고 실험 자료 폴더에서 실행한다. analysis와 comparison은 매번 비어 있는 새 경로여야 한다. 결과의 baseline 키는 기존 적응형, adaptive 키는 회송과 공급 시점을 변경한 정책이다. 450쌍은 단일 주문을 15개 조건에서 같은 30개 시드로 평가한 값이다.

```bash
python -B tools/study.py analysis
python -B tools/study.py comparison
```

실행 중에는 GTK 3, Pillow, Noto CJK가 있는 Spark 세션에서 `python3 tools/monitor.py raw`로 최신 확정 프레임을 연다. 원본 기록을 수정하지 않는다. 실행이 종료되면 비교와 별도로 raw에서 독립 판독기를 실행한다. 수집 시점의 코드 해시와 영상 원본을 별도로 보존한다.

```bash
python -B experiments/formed_buffer/audit_buffer.py raw > verification/audit.json
python -B tools/verify.py
python -B tools/film.py ffmpeg
ffmpeg -i media/FDW_Buffer.mp4 -an -c:v libvpx-vp9 -b:v 0 -crf 21 -g 24 media/FDW_Buffer.webm
python -B tools/check_media.py ffmpeg
python -B tools/viewer.py
node tools/edge.cjs --duration "$(python -c 'import json;print(json.load(open("verification/coverage.json"))["seconds"])')"
```

실행 대조 도구 verify.py와 압축 도구 package.py는 보관된 12장 자료 묶음용 회귀 검사다. 기준 실험 요약, 시험 로그, 원본 해시, 녹화 화면 및 독립 판독 결과를 함께 검사한다. 새 작업장이나 다른 수량에는 해당 실험의 검증 기준이 필요하다. Edge 검증은 Playwright를 사용한다. Spark에서 보관 영상은 GTK 3, GStreamer 및 gtksink로 `python3 player.py --fullscreen`을 실행해 연다.
