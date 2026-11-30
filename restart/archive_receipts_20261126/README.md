# 이전 POI 작업의 R2 보존 기록

보존 위치는 `r2:ml-experiments/legacy/poi/2026-11-26/`이다.
이전 결과는 새 정상 지역분류 실험에서 사용하지 않는다. 기준 수집 원본
`data/source/poi_data_region.csv`와 대응 R2 원본은 기존 위치에 남겼다.

| 기존 R2 자료 | 보존 하위 경로 | 객체 수 |
| --- | --- | ---: |
| POI 실험 결과 | `r2_results/` | 13,137 |
| 이전 34,000행 표본 묶음 | `r2_generated_subset/` | 6 |
| 대표 설명 결과와 이력 | `r2_representative_archive/` | 5 |
| 이전 공격 자료 | `r2_attack_dataset/` | 1 |
| 이전 체크포인트 | `r2_checkpoints/` | 6 |
| 이전 실행 로그 | `r2_logs/` | 211 |
| 이전 운영 이력 | `r2_operational_history/` | 53 |

기존 R2 객체 13,419개의 보존 목록과 이전 위치 부재를 대조했다. 비교 기준은 키·크기·
MD5이고, 운영 이력의 2개 객체는 원래 기록 방식에 맞춰 다운로드 SHA-256을 대조했다.
각 목록과 삭제 범위는 이 디렉터리의 `*_before.json`, `*_removed.json` 및
`supplemental_r2/`에 있다.

로컬에서 이동할 경로는 `local_move_plan.json`에 기록했다. 로컬 파일은
R2 `local_workspace/`의 tar.gz로 보존한다. 각 묶음은 tar와 로컬 원본을 대조하고,
R2에서 내려받은 바이트의 SHA-256을 대조한 뒤 로컬 사본을 제거한다.
`local_*_verified.json`은 묶음별 검증 기록이고 `local_*_removed.json`은
로컬 사본 제거 기록이다. Git 저장소와 기존 읽기 전용 세션 기록은 보존한다.

마지막 직접 대조에서 기존 R2 경로의 이전 객체 0개, `local_workspace/`의 압축본 5개,
로컬 `legacy` 경로 부재, 수집 원본의 크기와 R2 MD5 일치를 확인했다. 세부 결과는
`final_crosscheck.json`에 있다. Claude Opus 5.5 독립 검수는 사용 한도 오류로 판정을
반환하지 못했다. 해당 검수 상태는 `NOT_RUN`이며 호출 기록은
`reports/99_independent_review/legacy_archive_supplement_r1_20261126/`에 있다.
