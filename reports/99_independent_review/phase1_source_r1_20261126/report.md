# 독립 검수 보고서: POI 정상 지역분류 1차 범위(02–07 clean), 코드·합성 검증

```text
role: independent_reviewer (independent_experiment_audit)
requested_model: claude-opus-5-5
observed_model: claude-opus-5-5 (실행 중인 모델의 자기 보고 값이다. 부모가 CLI JSON의 model 필드로 확인해야 한다)
reasoning_effort: xhigh (요청값. 세션 안에서는 관측할 수 없다)
fork_context: none (이전 대화 없이 시작했다. 생산 에이전트의 결론은 받지 않았다. resume/continue/fork 여부는 부모가 호출 기록으로 확인해야 한다)
review_mode: read-only. 파일 쓰기와 수정은 없었다. 직접 띄운 재계산 프로세스 하나만 종료했다.
review_scope:
  요구 문서: docs/experiments/2026-09-15_full_robustness_experiment_plan.md, 00_protocol.md, 02–07 단계 문서,
             independent_review_protocol.md, AGENTS.md
  대상(P=restart/poi-restart-20261105-001/phase1_clean): PLAN.md, README.md, config.json, prepare.py, common.py,
             descriptive.py, benchmark.py, summarize.py, audit.py, smoke_test.py, validation/source_sha256.txt,
             validation/ 아래 합성 검증 근거 (V=$P/validation/smoke_02)
  열지 않은 것: data/source CSV, legacy·과거 실험, 실제 POI 레코드, checkpoint 바이너리 내용
snapshot: 2026-11-26 17:5x – 18:04:48 KST
```

## 0. 총평

- **실자료 02–07은 실행되지 않았다.** `$P/run/`이 없다. 새 표본, Table One, 그림, 408행 지표, 선정, ablation 모두 실제 완료 근거가 없다. 이번 범위의 실제 완료 판정은 전부 **NOT_RUN**이다.
- **현재 소스는 기록과 일치한다.** 대상 10개 파일의 SHA-256이 `validation/source_sha256.txt`와 10/10 일치한다. 단, `$P` 전체가 git에 등록되지 않았다(`git status`: `??`).
- **합성 검증은 축소 규모에서 대부분 재현됐다.**
  - 표본과 분할: 독립 재구현한 결과와 manifest가 동일하다.
  - Table One: 패키지 대조 1,920/1,920이 PASS다.
  - 8모델 baseline: 408행이 산출됐다.
  - 지표: sklearn 재계산과의 최대 오차가 1.1e-16이다.
  - bootstrap: 2,000회 draw를 독립 재계산한 값과 완전히 같다.
- **ablation은 합성에서도 완료되지 않았다.** `smoke_test.py`는 ablation을 호출하지 않는다. 검수 중 생산자가 합성 ablation을 시작했지만, 스냅샷 시점에는 `tabpfn_v3/drop_x`만 진행 중이었다.
- **검수 중 증거가 바뀌었다.** 생산자 프로세스(PID 1105392, 이어서 1107368)가 `$V/jobs_store_all8`, `baseline_all8`, `audit_all8_baseline.json`과 ablation job을 계속 기록했다. 이 보고서는 18:04:48까지의 상태만 판정한다.
- **원 계획과 어긋나는 설계가 있다.**
  - 모델 선정 규칙이 원 계획과 다르다: 0.5%p 이내면 추론 시간이 짧은 모델을 고르는 규칙이 빠졌다.
  - class weight를 쓰지 않는다.
  - 원 문서가 명시한 필수 산출물이 빠졌다: forest plot, missingness·class_balance 그림, 밀도·hexbin 그림, dendrogram bootstrap 안정성, CCA permutation/CI, ablation 막대그림, `model_selection.md`.

## 1. 요구사항별 판정표

"판정"은 실자료 기준의 실제 완료 여부다. 코드 설계와 합성 결과에 대한 평가는 "코드·합성" 열에 따로 둔다.

| # | 요구사항 | 기대 | 관측 | 판정 | 코드·합성 | 증거 | 한계·영향 |
|---|---|---|---|---|---|---|---|
| 1 | 실자료 실행 산출물 | `run/data`, 02–05 출력, `job_store`, `06_baseline`, `07_ablation`, `audit.json` | `$P/run/` 없음 | **NOT_RUN** | — | `ls $P` | 정리 게이트 해제 전이라 계획대로 미실행. 검수 시점에 `restart/archive_old_workspace_20261126.py`(remove-local, upload-local)가 실행 중이었다. |
| 2 | 소스 identity | 10개 파일 해시가 기록과 일치 | 10/10 일치. smoke_02 메타데이터의 source_sha256도 현재 코드와 같다. | **PASS** | PASS | `$P/validation/source_sha256.txt`, `$V/jobs_store_all8/metadata_baseline.json` | `$P`가 git 미추적이다(`git_dirty: true`). `smoke_01`은 이전 코드 해시라 근거로 쓸 수 없다. checkpoint 해시는 직접 재계산하지 않았다(범위 밖). |
| 3 | 코드 상단 한국어 주석 | .py 8개 | 8/8. config.json 설명은 README가 맡는다. | **PASS** | PASS | 각 파일 1행 | — |
| 4 | 새 지역별 표본 | 17×2,000=34,000. 지역별 reservoir, seed 20261126 | 실자료 0행. 합성은 17×20=340이고, 내가 독립 구현한 Algorithm R 결과와 manifest가 **동일**하다. | **NOT_RUN** | PASS | `prepare.py:46-79`, `$V/prepared/split_manifest.csv` | 원천의 지역별 2,000건 이상, 중복 ID 없음, 17개 label 외 값 없음은 미확인이다(위반 시 중단하도록 설계됨). 표본은 원천 행 순서에 의존한다(SHA로 고정). |
| 5 | 분할 70/10/20 | 지역별 1,400/200/400. 합계 23,800/3,400/6,800. split seed 20261127 | 합성: 지역별 14/2/4, 합계 238/34/68. train/validation CSV의 문자열이 원천과 정확히 같다(선행 0, `"None"` 보존). | **NOT_RUN** | PASS | `prepare.py:80-122`, `common.py:52-90`, `audit.py:32-56` | `load_inputs`는 split_manifest 해시를 확인하지 않는다(audit만 확인). contract 자체의 승인 해시 고정도 없다. |
| 6 | 5개 피처, 누수 피처 제외 | X/Y와 업종 3개만 입력. region/ID/split 제외 | `FEATURES` 고정. 트리는 `train[features]`, TabPFN은 `tabular_transform(features)`, 임베딩·CCA는 ColumnTransformer로 지정 열만 사용 | **NOT_RUN** | PASS | `common.py:21-36`, `benchmark.py:110-131`, `descriptive.py:266-319` | 좌표와 지역 정의가 직접 관련된다는 해석 제한은 PLAN에 적혀 있다. |
| 7 | train 전용 전처리 | imputer·scaler·OHE·범주 ID를 train에서만 fit. 미등록 범주 처리 | median impute, StandardScaler, OHE(ignore)를 train에서 fit. TabPFN 미등록 범주는 −1 (smoke assert) | **NOT_RUN** | PARTIAL | `common.py:93-104`, `benchmark.py:54-70`, `smoke_test.py:51-56` | 빈 문자열 정책이 단계마다 다르다. Table One은 결측으로 제외하지만 one-hot, TabPFN, chi²에서는 `""`가 하나의 범주다. 반례: 합성 Busan LCLASDC chi²의 dof가 2이다(`""`, `03`, `None` 세 수준). `categorical_maps.json`에도 `"": 0`이 있다. PLAN의 "빈 문자열은 선언 결측"과 의미가 다르다. |
| 8 | test 격리: 새 test 행 | test 피처 미반출. loader는 train/validation만 읽음 | `test.csv` 생성 경로 없음. manifest에는 ID/region/split만 있음. 합성 test ID 68개 중 0개가 반출 CSV에 나타남 | **NOT_RUN** | PASS | `prepare.py:94-111`, `common.py:60-61`, `audit.py:54-55` | 새 test의 독립성·미노출은 `NOT_PROVEN`이다(과거 표본과 겹칠 수 있음). |
| 9 | 전 원천 파싱 공개 | 두 번의 스캔에서 test 행이 어떻게 접근되는지 구분 | 두 스캔 모두 원천 **전 행의 15개 열**을 DictReader로 메모리에 디코딩한다. 여기에는 POI_NM, 주소, test 피처가 포함된다. 사용과 출력은 하지 않는다. 계약 문서의 `source_scan_disclosure`에 적혀 있다. | **NOT_RUN** | PARTIAL | `prepare.py:56-73`, `prepare.py:101-111` | "test 미접근"이 아니라 "test 피처 미사용·미출력"으로 표현해야 한다. 표본 선택은 ID/region/seed만 사용한다. |
| 10 | Table One과 tableone 0.9.5 대조 | 수치 108행. 대조 108×8 + 3×18×3 + 2×(비결측 범주 행) | 합성: 수치 108, 범주 493, 대조 **1,920/1,920 PASS**. Overall X의 n, mean, SD, median, IQR을 직접 재계산해 일치 | **NOT_RUN** | PASS | `descriptive.py:24-134`, `$V/tableone/tables/tableone_package_comparison.csv` | 수치 비교에서 패키지 열이 없어도 custom 값이 NaN이면 `equal_nan`으로 PASS된다. 합성에서 singleton 분기는 발생하지 않았다. |
| 11 | 02 부가 산출물 | `figures/missingness.*`, `figures/class_balance.*`, train/validation/test 분포, 고유값·이상값 | tableone 단계 PNG 0개(audit 기대값도 `[]`). `regional_counts.csv`는 train/validation/combined만 있고 test(400/지역)는 없다. | **FAIL** | FAIL | `descriptive.py:65-134`, `audit.py:118` | 02 문서가 명시한 그림 두 종류가 설계에서 빠졌다. normal/adversarial SMD는 범위 밖이다. |
| 12 | 03 분포 그림 | 지역·split별 box plot, 공통 bin histogram, scatter, 상관행렬, 전체 밀도(hexbin) 그림 | 합성 PNG 5개. 공통 bin과 sharey 사용. hexbin/밀도 그림 없음 | **NOT_RUN** | PARTIAL | `descriptive.py:137-200`, `$V/distribution/figures/` | 03 문서의 "표본 그림과 전체 밀도 그림 모두"를 충족하지 않는다. 그림에 n/seed 표기가 없다(00 보고 규칙). |
| 13 | 04 임베딩 | t-SNE: train에서 지역당 200개(3,400). UMAP: 같은 표본에 fit하고 validation 3,400에 transform. dendrogram: 17개 중심 | 합성 102/102/34, linkage 16행 | **NOT_RUN** | PARTIAL | `descriptive.py:315-358`, `$V/embedding/tables/` | 파라미터 JSON이 없다(perplexity=min(30,(n−1)/3) 동적 계산, learning_rate, UMAP min_dist/metric 미기록). dendrogram bootstrap 안정성, 지역별 UMAP 그림, 정량 보조지표도 없다. |
| 14 | 05 Welch·chi² 검정과 BH-FDR | Welch 34행, chi² 51행. family별 BH. Hedges g, CI, 기대빈도 | 합성 34/51. audit가 p, q, CI를 재계산해 일치 | **NOT_RUN** | PASS | `descriptive.py:203-255`, `$V/statistics/tables/` | Hedges g와 Cramér's V에는 CI가 없다. 분포 가정 기록도 없다. |
| 15 | 05 forest plot | "효과 크기와 q-value를 표와 forest plot으로" (05 문서의 필수 요구) | 통계 단계 PNG는 `cca_correlations.png` 1개뿐 | **FAIL** | FAIL | `descriptive.py:304-310`, `audit.py:201` | 필수 그림이 설계에서 빠졌다. |
| 16 | 05 CCA·상관 | canonical corr, loading, permutation p, bootstrap CI(전체·지역별). 유형별 연관 heatmap | clean 좌표 블록 대 범주 SVD 블록. train/validation 각 2성분(4행). rotation만 있음. Pearson/Spearman 4행 | **NOT_RUN** | PARTIAL | `descriptive.py:256-312` | permutation p, CI, 지역별 결과, 범주 간 연관 지표가 없다. 공격 전후 paired CCA는 범위 밖이다. |
| 17 | 06: 8모델×17지역×3 seeds | 24 job, 지표 408행, 예측 1,387,200행 | 실자료 0행. smoke_test(트리만): 255행, 예측 8,670행, PARTIAL로 정확히 판정됨. 생산자의 별도 합성 all8: **408행, 예측 13,872행(=24×17×34)**. 내 sklearn 재계산과 최대 차이 1.1e-16 | **NOT_RUN** | PASS(축소 규모) | `$V/jobs_store_all8/`, `$V/baseline_all8/metrics.json`, `$V/audit_all8_baseline.json` | 합성 TabPFN은 **CPU에서 n_estimators=1**로 돌렸다(운영 설정은 cuda, 8). 운영 설정 검증이 아니다. 로컬에는 CUDA가 없고 GPU 인스턴스도 0개다. |
| 18 | 확률·지표·곡선 | 양성 확률, 6개 지표, TN/FP/FN/TP, 행 정규화 혼동행렬, PR/ROC 좌표와 그림 | 확률 [0,1]·유한성 검사, 한 클래스만 있으면 실패, PR/ROC 좌표 저장, 모델당 PNG 3개(all8은 24개, 모두 300dpi) | **NOT_RUN** | PARTIAL | `benchmark.py:42-51,152-169`, `summarize.py:177-221` | 모델×지역 성능 heatmap, 모델별 전체 summary curve, 시간·메모리 요약표가 없다(원시 열만 있음). 파일명이 `all_predictions.parquet`가 아니다(열 구성은 충족). |
| 19 | class weight와 threshold | 00 문서: "학습 데이터에서만 class weight를 계산". threshold는 validation에서 고정 | sample weight 없음. threshold 0.5를 사전 고정 | **NOT_RUN** | PARTIAL (원 계획과 다름) | `PLAN.md` 06절, `benchmark.py:158` | 반례: 합성 all8에서 XGBoost F1 **0.000**(AUC 0.9975), LightGBM F1 **0.000**(AUC 0.987). 1:16 불균형에서 F1@0.5 선정이 판별력보다 보정 상태를 평가하게 된다. 장난감 하이퍼파라미터에서 나온 결과라는 단서가 있다. |
| 20 | 선정 규칙 | 00 문서: validation clean macro F1 최대. 차이가 0.5%p 이내면 추론 시간이 짧은 모델 | 코드는 F1 내림차순 → AP → AUC → 이름. 0.5%p 구간과 추론 시간 규칙이 없다. | **NOT_RUN** | **FAIL** | `summarize.py:105-125` | 반례: A F1 0.900(추론 10s), B F1 0.903(추론 100s)이면 원 규칙은 A, 코드는 B를 고른다. 합성에서는 0.5%p 안에 tabpfn_v3만 있어 두 규칙 결과가 같다. 07 문서의 robust F1(clean+adv)은 이번 범위에서 계산할 수 없다. 따라서 선정은 잠정이며, `model_selection.md`도 없다. |
| 21 | 선정 게이트 | 408행 전부 검증된 뒤에만 선정 | missing이 0이고 408행일 때만 `selection.json`을 쓴다. ablation은 `verify_selection`으로 재계산해 대조한다. 합성 255행에서는 미생성, all8에서는 `tabpfn_v3`로 생성 | **NOT_RUN** | PASS | `summarize.py:128-131,285-290`, `$V/baseline_all8/selection.json` | — |
| 22 | baseline paired bootstrap 2,000 | POI 단위 공통 재표집. 모델·지역·seed를 짝지음 | 내가 인덱스 재표집으로 독립 계산한 값이 트리 5개와 all8 8개 모델 **2,000 draw 전부와 일치**(최대 차이 0). CI도 동일 | **NOT_RUN** | PASS | `summarize.py:134-174`, `$V/baseline*/tables/paired_bootstrap_*` | Macro F1만 계산한다. 모델 간 차이 CI 표가 없다(00 문서 요구. replicate 파일로 계산은 가능). 양성과 예측이 모두 0인 재표본은 F1=0이 되어 작은 n에서 아래로 편향된다(실자료 200 양성에서는 무시할 수준). |
| 23 | 07의 8개 고유 피처 조건 | full, X 제거, Y 제거, 대·중·소 제거, 좌표만, 범주만(=XY 제거) | `ABLATIONS` 8개. 조건마다 전처리를 다시 fit. full은 baseline job을 재사용 | **NOT_RUN** | PASS(설계) | `common.py:27-36`, `summarize.py:24-27` | — |
| 24 | ablation 실행과 Δ bootstrap | 408행. full 대비 paired 2,000 ΔMacro F1과 95% CI | 실자료 0. smoke_test에 ablation 호출이 없다. 생산자 합성 ablation의 1차 시도(PID 1107195)는 로그 없이 종료됐고, 2차(PID 1107368)는 스냅샷 시점에 `tabpfn_v3/drop_x`만 진행 중이었다. | **NOT_RUN** | NOT_RUN | `$V/synthetic_ablation*.log`(0 byte), `$V/jobs_store_all8/jobs/tabpfn_v3/` | Δ 계산 코드(`values − results[model,"full"]`, 같은 가중치 사용)는 설계상 맞다. 그러나 한 번도 실행되지 않았다. |
| 25 | ablation 표·그림 | seed 평균·SD, 지역 heatmap, seed 간 Spearman, **막대 그림** | heatmap과 Spearman(3쌍)은 코드에 있다. 막대 그림은 없다. | **NOT_RUN** | PARTIAL | `summarize.py:224-244` | 07 문서의 "표·막대 그림·지역 heatmap" 중 막대 그림이 빠졌다. |
| 26 | PNG 300dpi, SVG 없음 | 모든 그림이 PNG이고 dpi 300 | 합성 smoke_02 25개와 baseline_all8 24개 모두 300dpi PNG. SVG 0개 | **NOT_RUN** | PASS | `common.py:158-163`, `audit.py:59-69,316` | — |
| 27 | 자동 감사 | 운영 모드(non-synthetic) 감사 성공 | 운영 모드는 미실행. 합성 결과: descriptive PASS, 트리 baseline PARTIAL, all8 baseline PASS, 07 NOT_RUN | **NOT_RUN** | PARTIAL | `$V/audit_*.json` | audit가 `summarize.collect/verify_selection`을 재사용하므로 생산 코드와 독립적이지 않다. bootstrap은 3개 draw만 표본 검사한다. |
| 28 | GPU 메타데이터 | instance ID, GPU, CUDA, 종료 확인 | 환경변수로만 instance ID를 기록한다. 인스턴스 삭제 확인 코드가 없다. | **NOT_RUN** | PARTIAL | `benchmark.py:124-126` | — |
| 29 | 정리 게이트 | 정리 완료 전 실자료 계산 금지 | `--cleanup-cleared`는 사용자가 직접 넘기는 플래그일 뿐, receipt를 검사하지 않는다. | **NOT_RUN** | PARTIAL | 모든 CLI `main()` | 플래그만 넘기면 게이트를 통과한다. 강제 수단이 없다. |
| 30 | 범위 밖 항목 | 공격·방어, SHAP/LIME, paired 공격 검정, 잠금 test | 미실행 | **NOT_RUN(범위 밖)** | — | `PLAN.md` | 상위 계획의 완료로 표시하면 안 된다. |

## 2. 검증 강도

**합성 검증이 다룬 것**
- 표본과 분할의 재현
- 입력 변조 탐지
- 미등록 범주 처리
- 02–05 단계 전체
- 트리 5종 baseline과 PARTIAL 게이트
- 기존 job 재사용
- 생산자가 따로 돌린 8모델 baseline과 선정(CPU, 1 estimator)

**다루지 못한 것**
- ablation 전 경로: benchmark, summarize, audit
- CUDA와 운영 TabPFN 설정(8 estimators)
- 실자료 규모의 메모리·시간: 고차원 dense one-hot, SVD, TabPFN의 23,800행 context
- 운영 audit 분기
- 다음 상황의 부정 테스트: SVG 존재, dpi 오류, `test.csv` 존재, selection 변조
- 표본 크기: 지역당 validation 2건이라 지표·CI의 통계적 의미는 없다.

## 3. 저위험 관찰

- **XGBoost 희소 입력:** ColumnTransformer는 밀도가 0.3 미만이면 CSR을 반환한다. XGBoost는 CSR에 저장되지 않은 0을 결측으로 처리한다. one-hot에는 영향이 없고, 표준화 좌표가 정확히 0인 경우에만 영향이 있다.
- **LightGBM 경고:** 경고 51건("X does not have valid feature names")은 LightGBM 4.6과 sklearn 1.6 조합에서 나오는 무해한 경고로 보인다.
- **TabPFN 입력 정밀도:** 좌표가 float32로 변환된다.
- **원천 해시 고정:** contract의 `source_sha256`을 외부 보존 해시(archive receipt)와 대조하는 단계가 없다.

## 4. 완료 게이트 결론

이번 범위(02–07 clean)는 실자료 기준으로 **NOT_RUN**이다. 실행하기 전에 원 계획과 어긋난 다음 항목을 수정하거나 사용자 승인을 받아야 한다.
- 선정 규칙(#20) **FAIL**
- 02 필수 그림(#11) **FAIL**
- forest plot(#15) **FAIL**
- class weight 생략(#19) **PARTIAL**

실행 후에는 새 fresh-context 검수가 필요하다. PARTIAL과 NOT_RUN 항목은 상태 보고에 그대로 남겨야 한다.
