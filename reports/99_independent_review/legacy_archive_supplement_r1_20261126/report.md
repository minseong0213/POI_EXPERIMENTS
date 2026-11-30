# 2026-11-26 POI legacy 이전 독립 검수 호출 기록

- 역할: `independent_experiment_audit`
- 요청 및 CLI가 기록한 모델: `claude-opus-5-5`
- 요청 추론 강도: `xhigh`
- 맥락: 새 Claude Code 프로세스, 세션 재개 없음
- 범위: 이전 로컬 코드·자료의 부재, R2 이전 경로와 보존 경로, 수집 원본 보존, 새 실험의 과거 입력 배제
- 상태: **NOT_RUN**. CLI는 모델 사용을 기록했으나 사용 한도 오류를 반환했고 독립 판정은 발행하지 않았다. CLI에 표시된 한도 초기화 시각은 2026-11-26 20:40 KST이다.

| 요구 | 기대 | 독립 관측 | 판정 | 증적 경로 | 제한 |
| --- | --- | --- | --- | --- | --- |
| 로컬 이전 자료·실험 코드 격리 | 이전 경로의 부재 및 보존본 존재 | 판정 미반환 | NOT_RUN | `restart/archive_receipts_20261126/local_move_plan.json`, `local_*_removed.json` | 작업자 직접 대조는 독립 검수를 대체하지 않는다. |
| R2 legacy 이전과 복구 가능성 | 기존 키·크기·해시 비교와 이전 경로 부재 | 판정 미반환 | NOT_RUN | `restart/archive_receipts_20261126/*_before.json`, `supplemental_r2/`, R2 `legacy/poi/2026-11-26/` | R2 보존 기록은 작업자 검증 범위를 나타낸다. |
| 수집 원본 보존 및 재실험 입력의 격리 | 원본 하나와 신규 분할 절차 | 판정 미반환 | NOT_RUN | `data/source/poi_data_region.csv`, `restart/poi-restart-20261105-001/phase1_clean/` | 신규 표본 생성과 과학적 타당성은 이 호출의 범위 밖이다. |

호출 요청과 원본 CLI 응답은 같은 디렉터리의 `prompt.md`, `opus.json`이다.
