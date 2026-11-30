# 정상 지역분류 실행 준비

`PLAN.md`가 이번 범위와 방법을 정의한다. JSON은 주석을 지원하지 않아 이 문서가 `config.json`의 한국어 설명을 겸한다. config는 세 seed, 고정 threshold, paired bootstrap 수, 트리 모델별 고정 hyperparameter, TabPFN 장치·공식 checkpoint와 임베딩 표본 수를 지정한다.

2026-11-26 환경 점검에서 로컬 CPU 4개와 CUDA 부재를 확인했다. `.venv`에는 numpy 2.0.2, pandas 2.3.3, scikit-learn 1.6.1, scipy 1.13.1, matplotlib 3.9.4, umap-learn 0.5.7, xgboost 2.1.4, lightgbm 4.6.0, catboost 1.2.8, tableone 0.9.5, pyarrow 21.0.0이 있다. `.venv-tabpfn`에는 Python 3.11.13, TabPFN 8.1.0, torch 2.14.0이 있으나 CUDA는 없다.

후속 사용자 지시에 따라 신규 benchmark.py는 독립 estimator·metric 구현을 사용하며 과거 src/scripts/vendor 및 옛 설정에 실행 의존하지 않는다. common.py는 새 추출·분할 후 작성한 data contract를 받아 물리적 train/validation 두 CSV만 해시 검증·로드한다. 새 범주 인코더는 문자열 코드를 train에서만 학습한다.

원천의 세종 후보는 1,831건이다. 초기 지역당 2,000건 요구는 이 한계로 중단되었다. 학습 및 실제 Table One 계산 전에 PLAN.md의 비복원 배정 규칙과 고정 분할 수를 적용했다. 새 계약과 Table One 지역 배정 표에서 실제 수를 확인할 수 있다.

실자료 실행은 정리 게이트 해제 후에만 허용된다. 합성 테스트는 실제 입력을 읽지 않는다. 실행 산출물은 새 output 디렉터리에 저장하고 source와 입력 identity를 고정한다. 보고서·자동 검수·독립 검수 전에는 완료로 표시하지 않는다.

## 공식 체크포인트

실행 설정은 Prior Labs의 기본 분류 체크포인트를 버전별 공식 revision과 파일 SHA-256으로 고정한다. 2026-11-26에 새로 내려받은 로컬 바이트와 공식 LFS SHA-256 세 건을 대조했다. 또한 `tabpfn` 8.1.0에서 체크포인트마다 모델 아키텍처와 최대 학습 행 수를 읽었다.

| 모델 | 체크포인트 | API에 기록된 학습 행 상한 | 공식 배포처 |
| --- | --- | ---: | --- |
| TabPFN 2.5 | `tabpfn-v2.5-classifier-v2.5_default.ckpt` | 50,000 | [Prior Labs](https://huggingface.co/Prior-Labs/tabpfn_2_5/tree/6c45f3a6d0d07c6c5f62572e04a0c2929de91b8b) |
| TabPFN 2.6 | `tabpfn-v2.6-classifier-v2.6_default.ckpt` | 100,000 | [Prior Labs](https://huggingface.co/Prior-Labs/tabpfn_2_6/tree/24148873a9a5992b429833d07363690dcffd02a8) |
| TabPFN 3 | `tabpfn-v3-classifier-v3_default.ckpt` | 1,000,000 | [Prior Labs](https://huggingface.co/Prior-Labs/tabpfn_3/tree/24a16a89d245878b846555110985634aa2e656d7) |

`/home/mlops/gpu-orchestrator/scripts/tools/gpu.sh list` 계정 조회의 인스턴스 수는 0개였다. 새 대여는 시작하지 않았다. 승인된 실행 환경에서 각 모델을 수행할 때 모델 파일과 해시를 다시 확인한다.

## 실행 명령

정리 완료 확인 후 프로젝트 루트에서 실행한다. 실행 로그와 새 산출물은 이 폴더 아래에 보존한다. 별도 CPU 환경에서 기술분석과 트리를 실행하고, 명시적으로 승인된 CUDA 환경에서 TabPFN을 같은 input·config·code hash로 실행할 수 있다. GPU 작업을 수행했다면 작업별 GPU 이름·CUDA·instance ID와 종료 상태를 보존한다.

```bash
phase=restart/poi-restart-20261105-001/phase1_clean
out="$phase/run"
mkdir -p "$out/logs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

.venv/bin/python "$phase/prepare.py" --source data/source/poi_data_region.csv \
  --output "$out/data" --cleanup-cleared
contract="$out/data/data_contract.json"

for spec in 02:tableone 03:distribution 04:embedding 05:statistics; do
  .venv/bin/python "$phase/descriptive.py" --data-contract "$contract" \
    --output "$out/${spec%%:*}_${spec#*:}" --stage "${spec#*:}" --cleanup-cleared
done

.venv/bin/python "$phase/benchmark.py" --data-contract "$contract" \
  --output "$out/job_store" --cleanup-cleared

# 승인된 CUDA 환경이 있을 때 실행한다.
.venv-tabpfn/bin/python "$phase/benchmark.py" --data-contract "$contract" \
  --output "$out/job_store" --models tabpfn_v2_5 tabpfn_v2_6 tabpfn_v3 --cleanup-cleared

.venv/bin/python "$phase/summarize.py" --data-contract "$contract" \
  --jobs "$out/job_store" --output "$out/06_baseline" --mode baseline --cleanup-cleared

# 408개 baseline 지표와 예측 검증 후 고정한 선택 파일을 사용한다.
selection="$out/06_baseline/selection.json"
.venv/bin/python "$phase/benchmark.py" --data-contract "$contract" \
  --output "$out/job_store" --mode ablation --selection "$selection" --cleanup-cleared
.venv/bin/python "$phase/summarize.py" --data-contract "$contract" \
  --jobs "$out/job_store" --output "$out/07_ablation" --mode ablation \
  --selection "$selection" --cleanup-cleared

.venv/bin/python "$phase/audit.py" --data-contract "$contract" \
  --tableone "$out/02_tableone" --distribution "$out/03_distribution" \
  --embedding "$out/04_embedding" --statistics "$out/05_statistics" \
  --jobs "$out/job_store" --baseline "$out/06_baseline" --ablation "$out/07_ablation" \
  --output "$out/audit.json" --cleanup-cleared
```

트리만 실행한 상태에서는 `summarize.py`가 관측 결과 진단을 출력하고, 최종 06 결과를 쓰기 전에 별도 임시 output을 사용한다. backbone이 TabPFN이면 07 적합에도 CUDA 실행 환경을 사용한다. 자동 감사는 미실행 단계에 해당하는 인수를 생략하면 `NOT_RUN`을 남기며 전체 성공 코드를 내지 않는다. 독립 검수는 실제 입력, 코드, 산출물 및 자동 감사 JSON을 대상으로 별도 프로세스에서 수행한다.

## 2026-11-26 실자료 실행 기록

새 원천 913,684건에서 17지역의 POI 34,000건을 중복 없이 추출했다. Train 23,800, validation 3,400, 잠금 test 6,800이다. 세종 원천 1,831건 전부를 사용했다. 세종의 세 분할은 1,281, 183, 367건이다. 나머지 지역은 2,010–2,011건이다. 데이터 계약, CSV 해시와 ID 분할은 [run/data](run/data/)에 있다. Test는 전체 원천 스캔 중 CSV 파싱되었으며, 분석에는 건수 검증용 ID·지역 manifest만 들어갔다. Test 피처를 출력하거나 모델링에 사용하지 않았다.

정리 후 최초 실행 경로인 `run/`에는 정수 지역당 2,000건 요구로 중단된 기록과 검수 의견 반영 전 결과가 남아 있다. 선정·보고에 쓰는 가중 결과는 `run_r1/`에 있다. R1은 R0에서 승인된 새 데이터 계약만 재사용했다. Table One과 분포 프로그램의 기록 해시는 이후 동일 파일에 임베딩·통계 함수를 추가하면서 최신 소스 해시와 달라졌으며, 실행 당시 해시는 단계별 metadata에 보존했다.

| 항목 | 자동 감사 | 증적 |
| --- | --- | --- |
| 분할 | PASS | [데이터 계약](run/data/data_contract.json) · [ID 분할](run/data/split_manifest.csv) |
| 02 Table One | PASS | [CSV/XLSX와 그림](run_r1/02_tableone/) · [지역별 실제 배정](run_r1/02_tableone/tables/regional_sample_allocation.csv) |
| 03 분포 | PASS | [분포·상관·hexbin](run_r1/03_distribution/) |
| 04 임베딩 | PASS | [t-SNE·UMAP·Ward와 clade 200회 재표집](run_r1/04_embedding/) |
| 05 통계 | PASS | [Welch 34행·chi-square 51행·CCA 72행과 그림](run_r1/05_statistics/) |
| 06 지역분류 | PARTIAL | [트리 5개×17지역×3 seed, 지표 255행·예측 867,000행](run_r1/06_tree_baseline/) |
| 07 backbone 및 ablation | NOT_RUN | [backbone 선정 상태와 미실행 목록](run_r1/06_tree_baseline/model_selection.md) |
| 최신 실자료 독립 검수 | NOT_RUN | [실자료 자동 감사](run_r1/audit.json) |

트리 5종의 validation Macro F1은 CatBoost 0.993448, XGBoost 0.993059, LightGBM 0.992258, Decision Tree 0.987985, Random Forest 0.982634였다. CatBoost의 POI paired bootstrap 2,000회 95% 구간은 0.990965–0.995500이었다. CatBoost와 XGBoost의 paired 차이와 그 구간은 [모델 비교 원표](run_r1/06_tree_baseline/tables/paired_bootstrap_model_differences.csv)에 있다. Threshold와 순위에 사용한 validation이 같고 좌표는 지역 정의와 직접 관련되므로, 이 점수는 동일 표본 설계의 선택용 결과다.

CCA validation 전체의 두 상관은 0.10331, 0.06586이다. 두 성분 모두 permutation p=0.001, BH q=0.018이다. 일부 Welch p·q는 부동소수점 표현 범위 아래여서 0으로 기록되었다. 좌표의 공식 CRS와 의미적 결측 코드 체계는 미확인이다. 범주 빈 문자열만 선언 결측으로 다뤘다. 같은 원천의 과거 데이터와의 중복 가능성이 있으므로 새 test의 완전한 독립 비노출은 확인되지 않았다.

R1 실자료는 로컬 CPU에서 실행했다. TabPFN 8.1.0 기본 CPU 경로는 1,000행 초과를 거절하며 현재 승인된 실행 환경 목록에는 GPU가 없다. 공식 체크포인트 2.5·2.6·3의 합성 CPU 예측과 이전 합성 8모델 결과는 [합성 증적 경로](validation/)에 있다. 운영 GPU 23,800행 입력과 8-estimator 설정은 미실행이다. TabPFN의 train class-prior 확률 보정은 트리의 train sample-weighted 학습과 구현이 다르다. 408개 전체 baseline 행이 없으므로 실자료 backbone, 8개 피처 ablation, 잠금 test 평가는 미실행이다.

R1을 재현할 때 위 명령의 새 output 경로를 사용하고, 이미 만든 실자료 표본을 다시 쓰는 경우 `contract="$phase/run/data/data_contract.json"`을 설정한다. 모델 comparison은 `--jobs "$out/job_store" --output "$out/06_tree_baseline" --mode baseline`로 실행한다. 현재 범위처럼 07 미실행이면 audit에서 `--ablation`을 생략한다. 실제 명령 인수는 단계별 metadata, 로그는 [run_r1/logs](run_r1/logs/), 데이터와 산출물 해시는 [R1 SHA-256 목록](run_r1/artifacts_sha256.txt)에 있다.

최신 합성 실행 `validation/smoke_04_r1`은 희소 지역 배정, 결측·threshold·선정 규칙의 초기 assertion, 02–05와 트리 적합 255개까지 진행했다. 프로세스 종료 코드가 143이어서 최신 합성 06 요약 및 종합 감사 JSON은 미생성이다. 실자료 결정 감사의 항목별 판정은 위 표와 같다.
