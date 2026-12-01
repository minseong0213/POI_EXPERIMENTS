# 독립 검수 에이전트 운영 규칙

## 목적

실험 수행 에이전트의 설명과 실제 증적이 다를 때 완료 주장이 먼저 나가는 일을 막는다.
검수 에이전트는 새 컨텍스트에서 원 요구사항과 파일만 읽으며 수행 에이전트의 결론을
전제로 삼지 않는다. OpenAI 공식 모델 지침도 품질 향상을 위해 작업을 서브에이전트에
분담하도록 동작을 명시할 수 있다고 설명한다.

## 역할 분리

| 역할 | 프로젝트 설정 | 모델·추론 강도 | 책임 | 금지 사항 |
| --- | --- | --- | --- | --- |
| 컨트롤 에이전트 | `docs/operations/control.md` | `claude-opus-5-5`, `medium` | 범위 정리, 역할 배정, 진행 확인, PR·검수·merge 진행 | 실험·분석 직접 수행, 자체 판단으로 독립 검수 대체 |
| 실험 에이전트 | `.codex/agents/poi-experiment-runner.toml` | `gpt-6.2-sol`, `high` | 코드, 실험, 표, 그림, 보고서 생성 | 자기 결과만으로 최종 완료 선언 |
| 검수 에이전트(Claude 계열) | `.claude/agents/independent-experiment-audit.md` | `claude-opus-5-5`, `xhigh` | Codex가 만든 작업을 원 계획·원자료·코드와 독립 대조 | 실험 코드나 기존 증적 수정 |
| 검수 에이전트(Codex 계열) | `.codex/agents/independent-experiment-audit.toml` | `gpt-6.2-astra`, `xhigh` | Claude가 만든 작업을 원 계획·원자료·코드와 독립 대조 | 실험 코드나 기존 증적 수정 |
| 자동 감사 | 실행 스크립트 | 결정적 코드 | cardinality, split, 파일 형식 검사 | 보고서 존재만으로 의미적 요구 충족 판정 |

### 반대 계열 검수

검수자는 작업을 만든 에이전트와 **다른 모델 계열**로 정한다. 같은 계열이 서로의 판단 습관을
공유해 같은 오류를 놓치는 일을 줄이기 위해서다.

| 작업을 만든 계열 | 검수자 |
| --- | --- |
| Claude(Claude Code, Orca Claude 에이전트) | Codex `gpt-6.2-astra` xhigh |
| Codex(`poi_experiment_runner` 등) | Claude `claude-opus-5-5` xhigh |
| 두 계열이 함께 만든 범위 | 두 검수자 모두 |

만든 계열은 실행 기록, 인계 문서, 커밋 trailer(`Co-Authored-By`)로 판단하고 검수 보고서
머리말에 적는다. 최상위 조정 에이전트(astra)가 그 범위의 작업에 관여했다면 astra 검수 세션은
반드시 이전 대화 없이 새로 시작한다.

### 실행 방법

실험과 검수는 별도 에이전트로 실행한다. 검수는 앞선 대화를 이어받지 않는 새 프로세스로
시작한다. 원 요구사항 문서, artifact 경로와 검사 항목을 전달하고 각 요건을
PASS/PARTIAL/FAIL/NOT_RUN으로 판정하도록 한다. 수행 에이전트의 결론은 전달하지 않는다.

Claude 검수:

```bash
env -u CLAUDE_CODE_EFFORT_LEVEL claude --print \
  --agent independent_experiment_audit --model claude-opus-5-5 \
  --effort xhigh --permission-mode plan --no-session-persistence \
  --tools "Read,Grep,Glob,Bash" \
  --strict-mcp-config --mcp-config '{"mcpServers":{}}' --output-format json < review_prompt.md
```

Codex 검수(역할 파일을 프롬프트 첫머리에서 읽도록 지시한다):

```bash
codex exec --ephemeral -m gpt-6.2-astra -c model_reasoning_effort='"xhigh"' \
  -s workspace-write --json -o review_last_message.md - < review_prompt.md
```

부모 에이전트는 CLI 출력의 실행 모델을 확인하고 판정을 지정된 검수 경로에 그대로 보존한다.
모델 불일치나 호출 실패는 해당 검수의 NOT_RUN으로 기록한다.

최상위 모델 설정은 새 세션에 적용된다. 실험 역할 메뉴가 이전 설정을 표시하면
`gpt-6.2-sol`과 `high`를 명시한 새 에이전트에 역할 파일을 전달한다.

## 필수 판정표

검수 결과는 최소한 다음 열을 포함한다.

| 열 | 의미 |
| --- | --- |
| requirement | 원 계획의 구체적인 요구사항 |
| expected | 필요한 지역·조건·seed·행·파일 수 |
| observed | 원자료에서 직접 센 값 |
| verdict | PASS, PARTIAL, FAIL, NOT_RUN |
| evidence | 정확한 파일 경로와 필요한 경우 열 이름 |
| limitation | 해석 제한 또는 누락 범위 |

보고서 머리말에는 다음 실행 정보를 반드시 둔다.

```text
role: independent_reviewer
producing_family: <claude | codex | both>
requested_model: <claude-opus-5-5 | gpt-6.2-astra>
observed_model: <CLI 출력에서 확인한 모델>
reasoning_effort: xhigh
fork_context: none
review_scope: <plan, PR number and artifact paths>
```

## POI 실험 필수 검사

1. 입력은 좌표 2개와 업종 코드 3개이며 지역명·주소·식별자 누수가 없는가
2. data contract에 기록된 표본·분할 수(현재 phase1 설계: 17개 지역 × 1,831건, 지역별 70/10/20)가
   유지되고, 잠금 test가 학습·선택에 쓰이지 않았는가
3. 공격 데이터가 32조건·870,400행이며 train/validation만 포함하는가
4. 좌표 거리, 범주 L0, 유효 범주 조합과 label 보존 제약을 모든 행이 통과하는가
5. clean 모델 비교가 8모델×17지역×3seed인 408개 지표 행을 포함하는가
6. 공격 평가가 33조건×17지역×3seed인 1,683개 지표 행과 요청한 5개 지표를 포함하는가
7. SHAP beeswarm/dot이 17지역×clean/adversarial인 34개이며 bar chart로 대체되지 않았는가
8. LIME이 계획에 명시된 지역별 대표 사례를 모두 포함하는가
9. CCA, correlation, paired 검정, chi-square 계열 검정과 다중검정 보정이 실제 표에 있는가
10. 자체 방어 모델, URE-RF, 탐지 후 지역분류, 앙상블, sensitivity, stability와 ablation이
    문서 계획만 존재하는지 실제 결과까지 존재하는지 구분했는가
11. test가 모든 선택을 고정하기 전에 사용되지 않았는가
12. 모든 그림이 PNG 300dpi이고 SVG가 없는가
13. **설계 타당성:** 계획을 그대로 따랐더라도 데이터 구조와 방법이 맞는가.
    예: 상위 분류 안의 순번인 업종 코드를 독립 범주로 다뤄 chi-square·one-hot·ablation 해석이
    왜곡되지 않았는가, 좌표계와 거리 해석이 맞는가, 표본 배정과 클래스 균형이 비교 목적에 맞는가,
    고정 threshold를 다른 조건에 옮겨 써서 지표가 왜곡되지 않았는가
14. **주장 검증:** 보고서·분석 문서의 결론 문장마다 근거 수치가 있고 그 수치가 문장을 실제로
    뒷받침하는가. 예: 0을 포함하지 않는 차이 구간을 "동등"으로 쓰지 않았는가, validation에서
    고른 threshold·모델의 성능을 일반화 성능으로 쓰지 않았는가, 탐색 분석을 확증 결과로 쓰지
    않았는가

## PR 검수 코멘트 (지도교수 코멘트 형식)

실험 브랜치 PR의 검수 요약은 지도교수가 학생의 실험 보고를 읽고 남기는 코멘트처럼 쓴다.
판정표는 검수 보고서 파일에 두고, PR 코멘트는 연구자가 바로 고칠 수 있는 지적 위주로 쓴다.
사용자가 승인한 경우에만 `gh pr comment`로 게시한다.

작성 원칙:

- 한국어 존댓말로, 칭찬보다 판단 근거를 먼저 쓴다. 근거 없는 칭찬과 감정 표현은 쓰지 않는다.
- 지적마다 **근거(파일 경로·수치)**, **왜 문제인지**, **무엇을 하면 되는지**를 함께 쓴다.
- 지적을 무게에 따라 나눈다: 반드시 고칠 것(merge 차단), 고치면 좋은 것, 생각해 볼 질문.
- 숫자가 결론을 뒷받침하지 않는 문장은 원문을 인용해 바꿀 표현을 제안한다.
- 마지막에 merge 판단을 한 줄로 쓴다: 승인 / 수정 후 재검수 / 재실험 필요.

형식:

```markdown
## 검수 의견 — <범위> (<검수 모델>, 반대 계열 검수)

**총평**
<이 실험이 무엇을 보이려 했고, 현재 증거로 어디까지 말할 수 있는지 3–5문장.>

**반드시 고칠 것** (merge 전)
1. <지적> — 근거: `<경로>` <수치>. <왜 문제인지>. <무엇을 하면 되는지>.

**고치면 좋은 것**
1. ...

**생각해 볼 질문**
1. <설계나 해석에 대한 질문. 답이 논문 서술을 바꿀 수 있는 것.>

**판정 요약**: PASS n / PARTIAL n / FAIL n / NOT_RUN n (상세: `reports/99_independent_review/<경로>`)

**merge 판단**: <승인 | 수정 후 재검수 | 재실험 필요>
```

예시 문장(phase1 1차 결과 수치로 만든 가상의 지적):

> 06에서 catboost를 고른 근거로 "tabpfn_v3와 대등하다"고 쓰셨다면, paired bootstrap 차이가
> −0.0032(95% CI −0.0053 to −0.0012)로 0을 포함하지 않습니다. 대등한 것이 아니라 사전에 정한
> 0.5%p 허용폭 안에서 예측 시간을 우선했다는 것이 정확한 서술입니다. 문장을 그렇게 고쳐 주세요.

## 완료 게이트

수행 에이전트는 다음 세 조건을 모두 만족한 뒤에만 해당 범위를 완료로 기록한다.

1. 자동 감사가 성공한다.
2. 독립 검수의 해당 범위 항목이 모두 PASS다.
3. 보고서의 완료·미완료 표가 독립 검수 결과와 일치한다.

부분 완료 항목이 있으면 상위 단계도 부분 완료로 쓴다. 기존 성공 마커가 있더라도 독립
검수에서 누락이 확인되면 성공 마커의 검사 범위가 부족했다고 명시하고 새 검수가 통과할
때까지 최종 완료 근거로 사용하지 않는다.

## 현재 발견된 감사 규칙의 공백

기존 `scripts/audit_attack_scope.py`는 SHAP 34개와 17개 지역·2조건을 확인했지만 LIME의
지역 수와 조건 수는 확인하지 않았다. 그 결과 Seoul clean 대표 사례 하나만 존재하는데도
감사를 통과했다. 현재 전달본은 이 제한을 명시해야 하며, 지역별 LIME을 생성한 뒤 새
독립 검수를 수행해야 한다.
