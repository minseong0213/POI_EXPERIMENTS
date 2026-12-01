# POI experiment agent rules

These rules apply to the entire repository.

## 사용자가 허용한 실험자료 정리

- 사용자가 현재 요청한 실험 재시작 정리 범위에서 불필요한 로컬 파일과 R2 객체의
  삭제는 추가 확인을 묻지 않고 진행한다. 대상은 기존 runtime·work의 재실험에 필요하지
  않은 파일, 문헌과 연구 계획을 검토해 불필요하다고 판단한 기존 figure, 필수적이지 않은
  기존 실험결과 백업을 포함한다.
- 이번 정리 작업에 한해서 R2 storage의 조회와 삭제는 사용자에게 다시 묻지 않고
  진행한다. 이 권한을 다른 작업의 R2 조회·삭제에 일반화하지 않는다.
- 원자료와 분할 이력, 재실험에 필수적인 결과·근거는 보존하고, 삭제한 경로와 근거를
  기록한다. 전체 정리가 끝날 때까지 Table One 작업을 재개하지 않는다.
- 이 지침은 상위 시스템의 파일 접근·승인 제한을 변경하거나 우회하지 않는다. 기존
  읽기 전용 세션 기록은 수정하거나 삭제하지 않는다.

## 정상 지역분류 재시작 범위

- 보존한 수집 원본 `data/source/poi_data_region.csv`에서 새 표본과 분할을 만든다.
  과거 표본·실험 코드·계산 결과는 R2 `legacy`에 보관하고 분석에 다시 사용하지 않는다.
- 이번 범위는 정상 자료의 Table One, 분포·임베딩·연관성 분석, 지역분류 모델 비교와
  피처 ablation까지다. 강건성 비교와 최종 test 평가는 별도 단계로 둔다.

## 코드 상단 주석

- 새로 작성하거나 수정하는 모든 코드 파일의 상단에 해당 코드의 목적과 주요 역할을
  설명하는 한국어 주석을 작성한다.
- 주석은 해당 언어의 문법을 따르며, 실행에 필요한 shebang이나 인코딩 선언 등은
  올바른 위치에 유지한다.
- 주석을 지원하지 않는 형식은 문법을 깨뜨리지 않도록 해당 형식에 맞는 인접한
  문서에 한국어 설명을 기록한다.

## 워크트리 역할

- 작업 하나에 Orca 워크트리 하나를 두고, 그 워크트리 에이전트가 해당 작업만 맡는다.
- 컨트롤 워크트리(`main`)는 조정만 한다. 실험은 실험 워크트리, 해석 문서는 분석 워크트리가 맡는다.
- 다른 워크트리의 작업이 필요하면 직접 하지 않고 컨트롤을 거쳐 인계 문서로 넘긴다.
- 현재 워크트리 목록과 진행 상황은 `docs/operations/control.md`에 있다.

## Git 브랜치 전략

- `main`에는 독립 검수를 통과한 코드·문서·결과만 merge한다. `develop`·`release` 같은
  서비스용 브랜치는 두지 않는다.
- 작업 브랜치는 `main`에서 만들고 이름은 항상 3단계 `exp/<작업내용>/<작업자>`로 쓴다.
  예: `exp/clean-ablation/minseong`.
  - `<작업자>`는 GitHub 아이디(`minseong0213`)가 아니라 이름(`minseong`)만 쓴다.
  - 각 단계는 영문 소문자·숫자·하이픈(kebab-case)만 쓴다. 한글과 공백은 쓰지 않는다.
  - 앞에 `/`를 붙이지 않고, 2단계나 4단계 이름을 만들지 않는다. git은 `exp/a`와
    `exp/a/b`를 동시에 둘 수 없다.
  - 실행 회차(run-id)와 날짜는 브랜치가 아니라 결과 경로와 메타데이터에 기록한다.
- 실험 브랜치(실행 결과에 배포 커밋 해시가 기록되는 브랜치)는 rebase하지 않는다. `main`을
  받아올 때도, `main`에 넣을 때도 merge를 쓴다. GitHub PR은 **"Create a merge commit"**으로만
  넣고 "Squash and merge"와 "Rebase and merge"는 쓰지 않는다. 결과에 기록된 커밋 해시가
  `main` 히스토리에 그대로 남아야 재현성을 추적할 수 있다.
- 문서만 다루는 브랜치(해석 문서 등)는 rebase로 `main`을 받아와도 된다.
- 실험 브랜치는 PR로 `main`에 넣는다. PR의 독립 검수가 통과한 뒤에만 사용자가 merge한다
  (아래 "PR 검수" 참고).
- 재실행은 새 EXP_ID로 한다. 로컬에는 최신 회차 결과만 두고, 이전 회차는 R2 보존을 확인한
  뒤 로컬에서 지운다. 회차 이력은 R2 결과와 git의 실행 기록으로 남긴다.
- merge한 브랜치는 로컬과 원격에서 삭제한다. 커밋은 `main`의 merge 커밋을 통해 남는다.
- merge하지 않고 버리는 브랜치는 삭제 전에 `archive/<작업내용>-<YYYYMMDD>` 태그를 달아
  원격에 push해 커밋을 보존한다.
- 사용자 요청 없이 push, merge, 브랜치 삭제, force push를 하지 않는다.

## 커밋 메시지

- 형식은 `<type>(<scope>): <한국어 요약>`이고, 필요하면 빈 줄 뒤에 `-` 목록으로 변경
  내용을 적는다.
- type은 다음 중 하나를 쓴다.
  - `feat`: 새 실험 코드·기능
  - `fix`: 버그·오류 수정
  - `refactor`: 동작을 바꾸지 않는 구조 변경
  - `test`: 테스트 추가·수정
  - `docs`: 문서·계획·연구 노트
  - `chore`: 설정·의존성·정리 작업
  - `result`: 실험 결과물(표, 그림, 리포트, 검수 기록) 추가·갱신
- scope는 `attacks`, `phase1`, `review`처럼 실험 단계나 영역 이름을 쓴다.
- 작업자 이름은 커밋 메시지에 쓰지 않는다. git author 정보로 기록한다.
- 코드 변경과 `result` 커밋은 가능하면 나눈다. 대용량 산출물(parquet, 체크포인트 등)은
  커밋하지 않고 R2에 보존한다.

## Agent roles and models

- Top-level coordination is done by the **control agent**: Claude Opus 5.5 (`claude-opus-5-5`) at
  `medium`, running in the control worktree `/home/mlops/orca/projects/poi` on `main`. It only
  delegates, tracks, and runs PR/review/merge steps; it does not write experiment code, run
  experiments, or analyze results. Its working document is `docs/operations/control.md`.
- `.codex/config.toml` sets `gpt-6.2-astra` at `xhigh` as the default for new Codex sessions.
- The `poi_experiment_runner` coding and execution role uses `gpt-6.2-sol` at `high` (높음).
  Its configuration and instructions are in `.codex/agents/poi-experiment-runner.toml`.
  If the current tool still advertises an older fixed role, start a fresh Codex agent with
  the required model and effort and instruct it to load this role file.
- The `independent_experiment_audit` role is filled by the model family **opposite to the one
  that produced the work** (반대 계열 검수):
  - Work produced by a Claude agent → review with Codex `gpt-6.2-astra` at `xhigh`, configured in
    `.codex/agents/independent-experiment-audit.toml`.
  - Work produced by a Codex agent → review with Claude Opus 5.5 (`claude-opus-5-5`) at `xhigh`,
    configured in `.claude/agents/independent-experiment-audit.md`.
  - If both families contributed to the reviewed scope, run both reviewers. Record the producing
    family (from the execution records and commit trailers) in the review header.
- Do not override any role's model or reasoning effort at spawn time unless the user explicitly
  changes the role configuration.
- Start producing and reviewing roles as separate agents. Do not let the producing agent act as the
  sole reviewer.
- Start every independent review in a fresh process of the reviewer's CLI (`claude --print` or
  `codex exec --ephemeral`) with no resume, continue, or fork. The initial task must contain the
  original requirements and artifact paths, but not the producing agent's conclusions. Verify the
  actual model from the CLI output before relying on it.
- Every persisted review must record the producing family, requested and observed reviewer model,
  reasoning effort, role, and review scope.

## Mandatory independent review

An agent must not describe an experiment, stage, delivery bundle, or goal as complete until a
fresh-context review agent has independently checked it against the original experiment plan.

1. Give the reviewer the original requirement documents and artifact paths. Do not give it the
   producing agent's conclusion or ask it to confirm a claimed result.
2. The reviewer must not modify experiment code or evidence. It may write only inside a dedicated
   `reports/99_independent_review/` directory when explicitly asked to persist its verdict.
3. Existing `_SUCCESS.json`, `report.md`, audit output, and delivery manifests are evidence, not
   proof. The reviewer must inspect source tables, metadata, plots, and the code that generated them.
4. The review must report every requirement as `PASS`, `PARTIAL`, `FAIL`, or `NOT_RUN`, with exact
   paths, observed cardinalities, and limitations.
5. Required checks include data splits and leakage features; model, region, seed, condition, and
   metric cardinality; attack constraints and provenance; test isolation; PNG/SVG rules; and the
   requested regional and clean/adversarial coverage of SHAP and LIME.
   The review must also judge two items even when the plan was followed exactly:
   - **설계 타당성 (design validity):** whether the data structure (code systems such as nested
     category codes, coordinate system, sample allocation, class balance) fits the statistical
     methods, encodings, and ablations that were used.
   - **주장 검증 (claim verification):** whether every conclusion sentence in the reports and
     analysis documents cites a number, and whether that number actually supports the sentence
     (for example, a confidence interval excluding 0 must not be described as equivalence, and
     validation results must not be described as generalization performance).
6. A `PARTIAL`, `FAIL`, or `NOT_RUN` item must remain visible in status reports and delivery notes.
   The producing agent must not mark the containing scope complete unless the original plan
   explicitly allows that item to remain pending.
7. After a fix or rerun, use a new fresh-context reviewer. The producing agent must not review its
   own correction as the sole verifier.

Follow [the independent review protocol](docs/experiments/independent_review_protocol.md) for the
required review table and completion gate.

## PR 검수

- 실험 브랜치를 `main`에 넣을 때는 PR을 열고, 위 반대 계열 검수자가 PR을 검수한다.
- 결과 파일은 git에서 제외돼 PR diff에 보이지 않는다. 검수자는 이 서버에서 실행해 로컬 결과와
  R2를 직접 읽어야 하며, GitHub 화면의 코드 diff만으로 판정하지 않는다.
- 검수자는 판정표를 `reports/99_independent_review/<scope>_<YYYYMMDD>/`에 남기고, 사용자가 승인한
  경우 요약을 **지도교수 코멘트 형식**으로 PR에 남긴다(형식은 검수 프로토콜 참고).
- 모든 필수 항목이 PASS여야 merge한다. 수정 후 재검수는 새 검수 세션으로 한다.
