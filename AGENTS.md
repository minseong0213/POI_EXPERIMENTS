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

## Agent roles and models

- Top-level coordination uses `gpt-6.2-astra` at `xhigh` (매우 높음), configured in
  `.codex/config.toml` for new Codex sessions.
- The `poi_experiment_runner` coding and execution role uses `gpt-6.2-sol` at `high` (높음).
  Its configuration and instructions are in `.codex/agents/poi-experiment-runner.toml`.
  If the current tool still advertises an older fixed role, start a fresh Codex agent with
  the required model and effort and instruct it to load this role file.
- The `independent_experiment_audit` role uses Claude Opus 5.5 (`claude-opus-5-5`) at
  `xhigh` (매우 높음) through Claude Code. Its configuration is in
  `.claude/agents/independent-experiment-audit.md`.
- Do not override either role's model or reasoning effort at spawn time unless the user explicitly
  changes the role configuration.
- Start both roles as separate agents. Do not let the producing agent act as the sole reviewer.
- Start every independent review in a fresh Claude Code process with no resume, continue, or
  fork. The initial task must contain the original requirements and artifact paths, but not the
  producing agent's conclusions. Verify the actual model from the CLI result before relying on it.
- Every persisted review must record the requested model, reasoning effort, role, and review scope.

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
6. A `PARTIAL`, `FAIL`, or `NOT_RUN` item must remain visible in status reports and delivery notes.
   The producing agent must not mark the containing scope complete unless the original plan
   explicitly allows that item to remain pending.
7. After a fix or rerun, use a new fresh-context reviewer. The producing agent must not review its
   own correction as the sole verifier.

Follow [the independent review protocol](docs/experiments/independent_review_protocol.md) for the
required review table and completion gate.
