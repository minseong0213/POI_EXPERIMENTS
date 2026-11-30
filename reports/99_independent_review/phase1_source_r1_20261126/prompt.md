원 요구는 docs/experiments/2026-09-15_full_robustness_experiment_plan.md 및 02–07 단계 문서다. 최신 사용자 요구에 따라 기존 자료는 활용하지 않고 수집 원본에서 새 clean 표본을 만들어 정상 Table One부터 분포·임베딩·CCA/통계, 17지역 OvR 모델 비교, 선정 모델의 피처 ablation까지로 한정한다. 공격·방어와 최종 test는 이번 실행 범위 밖이다.

검수 범위는 restart/poi-restart-20261105-001/phase1_clean/의 PLAN.md, README.md, config.json, prepare.py, common.py, descriptive.py, benchmark.py, summarize.py, audit.py, smoke_test.py 및 validation/source_sha256.txt와 합성 validation 근거다. 이 범위와 원 요구 문서만 읽고, data 원천 CSV, 과거 실험/legacy, 실제 POI 레코드는 열지 않는다. 대상 파일을 수정하지 않는다.

각 항목의 기대·관측 cardinality·판정(PASS/PARTIAL/FAIL/NOT_RUN)·정확한 증거·한계를 표로 반환하라. 특히 새 지역별 표본·분할, 5개 피처와 train 전처리, TableOne 대조, 임베딩과 통계, 8모델×17지역×3 seeds, 확률·지표·곡선, 선정 규칙, 8개 고유 피처 구성과 POI 단위 paired 2,000 bootstrap, PNG 300dpi와 검증 강도를 원 코드에서 대조한다. 전 원천 파싱과 새 test 행 접근 한계를 구분한다. 이번 범위나 합성에서 실행하지 않은 항목은 실제 완료로 보지 않는다. 지적하는 문제에는 위치와 영향, 가능한 경우 작은 반례를 포함한다.

검수는 쓰기 없이 끝내고 표와 실행 정보가 포함된 Markdown을 최종 응답으로 반환한다.
