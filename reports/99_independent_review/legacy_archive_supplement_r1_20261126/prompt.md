사용자 원요구: 이전 POI 실험 데이터는 전부 새 실험에서 제외하고, 과거 코드와 산출물은 로컬 활성 경로와 기존 R2 실험 경로에서 정리하고 R2 legacy에 백업만 둔다. 저장소의 AGENTS.md에 따라 새 표본에 쓸 수집 원본, 분할 이력 및 독립 검수 규칙을 보존한다. 이전 결과나 분할을 새 실험에 재사용하지 않는다. 새 실험 실행과 학술 결론은 이 검수 범위 밖이다.

현 작업 디렉터리 /home/mlops/orca/projects/poi의 AGENTS.md와 docs/experiments/independent_review_protocol.md를 확인하라. 독립 확인할 경로:
- restart/archive_receipts_20261126/local_move_plan.json, local_*_verified.json, local_*_removed.json, r2_*_before.json, r2_*_removed.json, supplemental_r2/의 대상별 인벤토리와 원본 기록.
- R2 읽기 전용 `rclone --config /home/mlops/gpu-orchestrator/secrets/rclone.conf`. 대상 `r2:ml-experiments/legacy/poi/2026-11-26/`, 원격 기존 경로는 `results/poi/`, `datasets/poi/` 중 수집 원본 이외의 과거 CSV와 subset, `archive/poi-restart-20261105/`, `checkpoints/poi/`, `logs/poi/`, `poi/`. config 파일 내용은 열거나 노출하지 않는다. 인벤토리를 무제한으로 출력하지 말고 키·크기·해시 집합을 파이썬으로 대조하고 수량만 인용한다. 원격 archive가 크면 크기·목록을 직접 대조하고 SHA-256 다운로드 확인을 수행한 범위를 적는다. 이전 경로의 부재를 원격에서 직접 확인한다.
- 로컬 data/source/, legacy/, 그리고 move plan에 기재된 이전 경로. 새 정상 지역분류 준비 코드는 restart/poi-restart-20261105-001/phase1_clean/ 아래이며, 과거 표본과 결과를 입력으로 삼는지 설정과 코드를 확인하라. 원본 CSV 및 이전 표본 본문을 열지 말고, 메타데이터와 필요한 경우 스트리밍 체크섬만 확인하라. git status와 git ls-files는 확인 가능하나 수정하지 않는다.

어떤 파일이나 원격 객체도 쓰지 말고, 각 항목을 PASS/PARTIAL/FAIL/NOT_RUN으로 판정하여 요구·기대·관측·근거·제한 표와 결론을 한국어로 반환하라. 모든 실험 결과의 유효성이나 신규 실험 완료로 범위를 확장하지 않는다. 역할 independent_experiment_audit, 요청 모델 claude-opus-5-5, reasoning xhigh, fresh context, 검수 범위를 보고하라.
