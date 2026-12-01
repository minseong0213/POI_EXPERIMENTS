# 컨트롤 워크트리 운영 문서

컨트롤 워크트리(`/home/mlops/orca/projects/poi`, 브랜치 `main`)의 에이전트가 읽는 문서다.
지금까지 사용자와 정한 결정, 그 이유, 진행 중인 작업을 기록한다. 결정이 바뀌면 이 문서를 고친다.

## 1. 역할

| 워크트리 | 경로 | 브랜치 | 책임 |
| --- | --- | --- | --- |
| 컨트롤 | `/home/mlops/orca/projects/poi` | `main` | 범위·우선순위 정리, 규칙 문서 관리, 워크트리·에이전트 생성과 인계, 진행 확인, PR·검수 진행, merge |
| phase1 실험 | `/home/mlops/orca/workspaces/poi/poi/phase1_clean` | `exp/phase1-clean/minseong` | phase1 실험 코드, 실행, GPU, 실행 기록 |
| 그래프 분석 | `/home/mlops/orca/workspaces/poi/poi/graph_anlysis` | `exp/graph-analysis/minseong` | 결과 해석 문서 |

컨트롤 에이전트는 Claude Opus 5.5(`claude-opus-5-5`) medium이다. 다음을 지킨다.

- 실험 코드 작성, 실행, 결과 분석을 직접 하지 않는다. 필요한 작업은 해당 워크트리 에이전트에게
  인계 문서와 함께 맡긴다. 직접 하면 그 작업의 생산자가 되어 반대 계열 검수 판단이 꼬인다.
- 완료 판정은 독립 검수 보고서의 PASS로만 한다. 결과를 보고 스스로 괜찮다고 판단하지 않는다.
- 다음은 사용자 확인 후에만 한다: push, merge, 브랜치 삭제, PR 게시·코멘트, GPU 예산 변경,
  R2 삭제, 새 데이터 도입.
- `main` checkout에는 규칙·운영 문서 커밋과 merge만 남긴다. 탐색 스크립트나 임시 파일을 만들지
  않는다(예: 실행 위치에 생기는 `catboost_info/`).
- 에이전트를 띄울 때는 `orca agent launch --agent <claude|codex> --worktree path:<경로> --model ...`
  을 쓰고, 지시에는 읽을 인계 문서 경로를 넣는다.

## 2. 정해진 규칙과 이유

| 규칙 | 이유 |
| --- | --- |
| 브랜치 `exp/<작업>/<이름>` 3단계, 작업자는 이름(`minseong`) | 서비스가 아니라 실험 저장소라 `main` + 짧은 작업 브랜치면 충분하다 |
| 실험 브랜치는 merge만(PR은 "Create a merge commit") | 실행 결과에 배포 커밋 해시가 기록된다. rebase·squash로 해시가 바뀌면 결과에서 코드를 추적할 수 없다 |
| 문서 브랜치는 rebase 허용 | 해시를 기록할 일이 없어 히스토리를 일자로 유지한다 |
| 재실행은 새 EXP_ID, 로컬에는 최신 회차만 | orchestrator가 EXP_ID 재사용을 막는다. 이전 회차는 R2 보존 확인 후 로컬에서 지운다 |
| 모든 실험 결과는 R2 보존 | 사용자 원칙. 로컬 삭제 전 R2 사본과 `rclone check`를 확인한다 |
| 반대 계열 검수 | 같은 계열이 같은 오류를 놓치는 일을 줄인다. Claude 작업 → Codex `gpt-6.2-astra` xhigh, Codex 작업 → Claude Opus xhigh |
| 검수 항목 13 설계 타당성, 14 주장 검증 | 계획을 그대로 따라도 생기는 문제(예: 계층 업종 코드)와 근거 없는 결론을 잡기 위해서다 |
| PR 검수 코멘트는 지도교수 코멘트 형식 | 판정표는 보고서 파일에, PR에는 고칠 것 중심의 지적을 남긴다. 게시는 사용자 승인 후 |

세부는 `AGENTS.md`와 `docs/experiments/independent_review_protocol.md`에 있다.

## 3. phase1 결정 기록

- **표본 설계:** 17개 시도 × 지역당 1,831건 균일(전체 31,127), 지역별 70/10/20.
  1,831은 원천의 세종 전체 건수다(원천 913,684건).
  - 이전 설계(지역당 2,000건 목표, 세종 부족분 169건을 다른 지역에 재배정)는 Table One에서 세종만
    다르고 나머지도 2,000건이 아니게 되는 구조라 바꿨다. 결과가 아니라 균일성 때문이다.
  - 표본을 늘리는 안(세종을 충남에 합치거나 빼고 지역당 4,200건)은 채택하지 않았다.
    CatBoost 학습 곡선(탐색)에서 train 2.4만→4.8만 건의 Macro F1 차이가 −0.001로 잡음 수준이었고,
    17개 시도 정의를 바꾸는 비용만 있었다. 지역당 4,200건 상한은 TabPFN 2.5의 학습 행 상한 때문이다.
- **TabPFN과 트리 모두 같은 GPU 서버에서 실행:** 모델 선택 규칙에 예측 시간이 들어가기 때문이다.
- **GPU:** gpu-orchestrator의 `launch_experiment.sh`에 `REF`를 지정하는 방식. 검색 조건은
  phase1 브랜치의 `gpu/vast.env`(VRAM ≥ 24GB, CUDA ≥ 13.0, ≤ $0.20/h). 중국 소재 서버는
  패키지 다운로드 실패 위험 때문에 machine ID로 제외한다.
- **이전 결과:** 1차 회차의 로컬 결과는 삭제했다. R2 보존 위치:
  `results/poi/poi-restart-20261105-001-phase1-r1-local/`, `results/poi/poi-phase1-clean-gpu-001/`.
- **보류:** AI Hub "국내 여행로그 데이터(2023)"는 지금 데이터를 대체하지 않는다. 지금 test는
  과거 연구에서 같은 원천을 써서 독립성을 주장할 수 없으므로, 4개 권역 POI Master를 받아
  컬럼·좌표계·세종 건수·기존 POI와의 중복을 확인한 뒤 **외부 검증 세트**로 쓸지 정한다.
- **해석상 주의(검수 13번 대상):** 업종 중·소분류가 상위 분류 안의 순번(계층 코드)으로 보인다
  (1차 train 기준 대-중 23개, 대-중-소 89개 조합). 05 단독 통계와 07 대분류 제거 해석에 영향이 있다.

## 4. 진행 중인 작업 (2026-12-01 기준)

| 작업 | 담당 | 상태 | 다음 |
| --- | --- | --- | --- |
| phase1 균일 표본 재실험 | phase1 에이전트(Claude) | 02–05 로컬 완료(자동 감사 PASS), 06·07 GPU `poi-phase1-clean-gpu-002` 실행 성공, R2 보존·GPU 반납 단계 | 실행 기록 커밋 확인 |
| phase1 PR과 검수 | 컨트롤 | 대기 | ① phase1 브랜치에 `main`을 merge로 받기 ② 사용자 승인 후 push, PR 열기 ③ Codex astra xhigh 새 세션으로 검수(만든 계열이 Claude이므로) ④ 판정을 `reports/99_independent_review/`에 저장, 교수 코멘트 초안을 사용자에게 보여 주고 승인 시 게시 ⑤ 모든 항목 PASS면 사용자 승인 후 merge commit으로 merge, 브랜치·워크트리 정리 |
| 그래프 분석 | 그래프 분석 에이전트 | 재실험 결과 대기 | 결과 수신 후 문서 재작성. 검수 후 `main` 반영 |
| 2023 여행로그 데이터 검토 | 사용자 | 신청 전 | 데이터 수신 후 POI Master 비교를 맡긴다 |
