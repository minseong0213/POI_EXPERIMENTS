# POI 정상 지역분류 재실험

이번 실험은 수집 원본 `data/source/poi_data_region.csv`에서 새 표본과 분할을 만든다.
[정상 지역분류 계획](restart/poi-restart-20261105-001/phase1_clean/PLAN.md)에 따라 Table One,
분포·임베딩·연관성 분석, 지역분류 비교, 피처 ablation까지 수행한다.

과거 표본, 코드, 결과는 R2의 `ml-experiments/legacy/poi/2026-11-26/`로 분리한다.
백업과 원본 정리 기록은 [이동 기록](restart/archive_receipts_20261126/)에 저장한다.
이전 결과는 새 실험의 입력 또는 성능 결과로 사용하지 않는다.

역할과 모델은 [AGENTS.md](AGENTS.md), 검수와 완료 판정은
[독립 검수 프로토콜](docs/experiments/independent_review_protocol.md)을 따른다.
현재 상태는 [정상 지역분류 작업 카드](https://app.notion.com/p/4244aaef7e5b81a08de7f7a75b45ae7d)에서 확인한다.
