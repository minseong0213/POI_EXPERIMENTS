# 정상 데이터 지역분류 1차 실행 명세

2026-11-26 사용자 요청에 따라 이번 실행 범위는 원 마스터 계획의 02–07에서 정상 데이터에 해당하는 부분이다. Table One, 분포 그림, 임베딩, 연관 분석, 8개 지역분류 모델 비교와 선택 모델의 피처 ablation을 다룬다. 공격·방어·SHAP/LIME는 후속 단계에 남는다. 사용자의 후속 지시에 따라 이전 코드·표본·결과는 별도 보관하고 이번 실행은 원천 데이터에서 새로 시작한다. 전체 자료 정리 완료를 부모 에이전트가 확인하기 전에는 실자료 계산을 시작하지 않는다.

## 입력과 평가

- 새로운 원천 추출과 분할 뒤 생성한 data contract가 가리키는 train/validation 물리적 CSV 두 개만 사용한다. 목표는 지역당 2,000개에 가까운 비복원 표본 34,000행과 train/validation/test의 23,800/3,400/6,800 분할이다. 새 표본 seed 20261126, 분할 seed 20261127을 고정한다. 추출 때 과거 표본·manifest를 열거나 재사용하지 않는다. 분석 loader는 contract의 행 수·SHA-256을 확인하고 train/validation만 읽는다.
- 2026-11-26 원천 후보 집계에서 세종 1,831건을 확인했다. Table One과 모델 성능 확인 전에 표본 배정을 수정했다. 가용 건수가 지역당 목표를 밑돌면 전부 사용하고, 부족분은 가용 건수가 남은 지역 중 배정이 가장 적은 지역에 한 건씩 추가한다. 동률이면 지역명 사전순을 사용한다. Train은 지역별 표본의 70% 하한에 최대잔여법을 적용하고, validation은 train 배정 후 남은 표본의 1/3 하한에 최대잔여법을 적용한다. 두 단계의 동률은 지역명 사전순으로 해소하며 남은 표본은 test에 배정한다. 전체 분할 수를 유지하면서 지역별 비율에 가까운 값을 구하고 모든 split에 17개 지역을 포함한다.
- 17개 지역 각각의 OvR 문제를 학습한다. 입력은 X/Y와 대·중·소 업종 코드 5개다. ID·region·split은 입력에 포함하지 않는다. 범주 코드는 문자열을 보존한다.
- train으로만 인코더와 스케일러를 맞춘다. 빈 문자열을 선언 결측으로 처리하며 의미적 결측과 공식 CRS는 미확인 상태를 보고한다. 좌표의 원 숫자를 이용하고 미터 거리로 해석하지 않는다.
- 이전 연구의 test 노출 이력은 보존된다. 같은 원천 모집단에서 재추출하는 경우 과거 표본과 겹칠 수 있으며 새 test를 미노출 독립자료라고 주장할 수 없다. 이번 분석은 새 train/validation에서 수행하고 test는 모델·피처 고정 후 별도 평가 대상으로 보관한다.

## 02–05 정상 기술 분석

새 train/validation에서 Table One CSV/XLSX를 생성하고 tableone 0.9.5의 수치·범주 요약을 대조한다. 원문 범주 코드, 분모, 빈 문자열 결측 정책과 singleton SD 표시를 기록한다. 피처별 고유값·Tukey 이상값과 결측률을 보고한다. Test의 지역별 양성/음성 건수는 ID manifest에서 집계한다.

분포 그림은 split과 region을 표시한 X/Y box plot, histogram, seed 42의 지역당 최대 300개 좌표 scatter, 전체 좌표쌍 hexbin과 상관 행렬이다. 원표와 그림별 입력 행을 남기며 PNG 300dpi로 저장한다.

t-SNE는 train에서 지역당 최대 200개를 seed 42로 고정 추출한 후 PCA 최대 50성분에서 적합한다. UMAP은 같은 train 표본에 fit하고 validation에는 transform한다. t-SNE는 out-of-sample transform을 제공하지 않아 train 표본만 표시한다. 전처리는 전체 train에서만 fit한다. 선택된 POI ID, embedding 좌표, 실제 파라미터, trustworthiness와 지역 silhouette를 남긴다. Dendrogram은 동일 전처리 공간의 17개 train 지역 중심에 Euclidean Ward linkage를 적용하고 train의 지역 내 POI 재표집 200회에서 중심을 다시 구해 clade 지지도를 기록한다.

CCA는 정상 좌표 블록과 정상 범주 one-hot 블록 사이의 연관을 탐색한다. 범주 블록은 train SVD에서 비영 특이값 성분으로 축소한 뒤 train에서 CCA를 맞춘다. Validation 전체 및 17지역의 고정 투영 점수에 양측 permutation 999회와 POI paired bootstrap 1,000회를 적용한다. 해당 permutation p-value에 BH-FDR을 적용한다. Train의 투영 상관은 기술값이다. 공격 전후 CCA는 후속 범위다. Pearson/Spearman은 두 수치 피처에, Cramér's V는 범주 쌍에 계산한다.

17지역별 region-versus-rest 수치 비교는 Welch t-test와 평균 차이·Welch 95% CI, Hedges g와 정규 근사 95% CI를 기록한다. 표본이 상수인 퇴화 경우는 상태를 표시한다. 범주형 3개는 region-versus-rest chi-square와 Cramer's V 및 두 집단별 bootstrap 95% CI를 기록한다. 선언 결측은 해당 교차표에서 제외한다. 기대빈도 5 미만 셀 비율 및 최소 기대빈도를 기록하고 희소한 표의 asymptotic p-value를 탐색적 결과로 표시한다. BH-FDR은 수치 34개와 범주 51개를 각각 한 family로 적용한다. Forest plot에 효과, 구간, q-value를 표기한다. 이것은 clean 지역 연관 분석이며 paired 공격 검정은 후속 범위다.

## 06 비교와 선택

XGBoost, LightGBM, RF, CatBoost, DT, TabPFN 2.5/2.6/3에 동일 train/validation과 seeds 42/202/340을 적용한다. 8×17×3=408개 metric 행과 1,387,200개 validation OvR prediction 행을 요구한다. 트리만 실행하면 255개 metric 행이며 최종 backbone을 고정하지 않는다.

모든 모델은 사전 고정 hyperparameter 한 조합을 사용한다. 모든 train 행을 유지한다. 트리는 train 이진 클래스 수로부터 계산한 역빈도 가중치 N/(2N_class)를 fit의 sample_weight에 적용한다. TabPFN 8.1.0 fit은 sample_weight를 받지 않아 공식 balance_probabilities=True로 train 클래스 빈도에 따른 확률 보정을 적용하며, 트리의 학습 손실 가중과는 다른 구현이다. 트리는 train-only 수치 중앙값 대체·표준화와 범주 one-hot을 사용한다. 선언 범주 결측은 NaN으로 표시하고 통계의 교차표에서는 제외한다. TabPFN은 train-only 범주 ID 매핑과 categorical_features_indices를 사용하며 새 validation 코드에는 미등록 범주 -1을 사용한다. TabPFN 버전별 공식 checkpoint의 파일 경로·해시와 실제 API 버전을 기록한다.

Baseline의 모델·지역·seed마다 0.05부터 0.95까지 0.05 간격의 고정 grid를 validation에 적용해 F1이 가장 높은 threshold를 고정한다. 동률은 0.5에 가장 가까운 값, 이어 작은 값을 사용한다. Threshold를 정하고 성능을 요약한 동일 validation을 외부 일반화 성능으로 해석할 수 없다. 선택 지표는 17지역×3seed 평균 validation F1이다. 최고점에서 0.5%p 이내면 평균 predict_seconds가 짧은 모델을 선택한다. 예측 시간 동률은 평균 F1, AP, ROC-AUC 내림차순과 모델 이름의 사전순으로 해소한다. 장치·스레드가 다른 추론 시간은 운영 환경 의존 값이다. 전체 408개 행 검증 이후에만 모델을 선택한다.

각 job에서 6지표, TN/FP/FN/TP, fit/predict 시간과 process ru_maxrss를 기록한다. ru_maxrss는 프로세스 누적 최대 RSS(KiB)이며 단일 fit의 증가량으로 해석하지 않는다. CUDA가 있으면 peak allocated GPU memory를 별도로 기록한다. 예측과 PR/ROC 좌표를 보존하고 지역·모델별 confusion/curve PNG 및 모델 간 요약 curve와 성능 heatmap을 만든다. Seed 평균·표준편차와 동일 POI를 모든 seed에서 함께 추출하는 paired bootstrap 2,000회의 Macro F1 및 모델 간 차이 95% CI를 보고한다.

## 07 피처 ablation

전체 5피처, X 제거, Y 제거, 대분류 제거, 중분류 제거, 소분류 제거, 좌표만, 범주만의 8개 고유 조건을 평가한다. 범주만과 X/Y 모두 제거는 같은 조건으로 한 번만 학습한다. 선택한 모델과 hyperparameter, 기본 모델의 지역·seed별 threshold 및 3 seeds를 고정한다. 8×17×3=408개 metric 행을 요구하며 full 결과는 동일한 baseline job을 재사용한다. 제거 조건에서 전처리도 남은 train 피처에 다시 fit한다.

full 대비 POI 짝 bootstrap 2,000회로 ΔMacro F1과 95% CI를 계산한다. seed별 평균과 SD, 지역 heatmap 및 seed 간 조건 순위 Spearman을 기록한다. validation 기반 선택과 지역 좌표의 직접적인 정의 관계라는 해석 제한을 명시한다.

## 실행과 검수

작업은 fit 단위로 저장해 재실행 시 입력·설정·source identity를 확인하고 일치하는 기존 job만 재사용한다. 자동 cardinality·split·예측 재계산·PNG 검사 이후 새 맥락 독립 검수를 받는다. source와 생성물의 존재만으로 완료를 표시하지 않는다. pending 범위는 PARTIAL 또는 NOT_RUN으로 유지한다.
