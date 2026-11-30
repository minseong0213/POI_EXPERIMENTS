원 요구 문서는 docs/experiments/2026-09-15_full_robustness_experiment_plan.md와 00, 02–07 단계 문서다. 사용자 변경 범위는 수집 원본의 새 표본으로 정상 Table One부터 지역분류 feature ablation까지다. 공격·방어 비교 및 최종 test 평가는 별도다. 과거 표본·코드·결과는 사용하지 않는다. 2,000 미만 후보 지역은 비복원으로 가능한 수를 포함하고 나머지 지역에 잔여 표본을 균등하게 배분하며 총 34,000과 전역 70/10/20 분할을 유지한다.

검수 대상은 restart/poi-restart-20261105-001/phase1_clean/의 PLAN.md, README.md, config.json, 신규 Python 코드, run/data/data_contract.json과 split manifest 및 train/validation 파일, run_r1/의 산출물과 실행 로그다. run/의 나머지 디렉터리는 다른 설정의 첫 실행 기록이며 현재 결과로 합치지 않는다. 표본과 검증 과정에서 집계만 내고 개별 POI 식별자나 좌표를 출력하지 않는다. 원천 mixed CSV와 과거 자료는 다시 열지 않는다.

현재 작업과 이전 검수의 결론을 전제로 하지 않고, 원 요건별 예상값·직접 센 값·판정(PASS/PARTIAL/FAIL/NOT_RUN)·근거 경로·한계를 반환한다. 17지역, 5개 피처, train-only 전처리·가중치, 표본/분할과 test 피처 반출 여부, tableone의 독립 수치 대조, 시각화 원표·PNG DPI, 통계검정·불확실성, 모델×지역×시드와 예측·지표 재계산, bootstrap·모델 선정 게이트·ablation을 직접 대조한다. 실제 실행과 합성 검증을 구분한다.

별도의 fresh-context Opus 검수로서 역할, 요청 모델·effort 및 범위를 기록한다. 파일을 수정하지 말고 판정을 Markdown으로 반환한다.
