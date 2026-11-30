# E. 정형 모델 벤치마크 · TabPFN 버전 · 수치 임베딩 · 선택적 분류 (사례 E1–E10)

> 작성일 2026-11-26. 각 논문의 수치와 그림·표 번호는 arXiv HTML, ar5iv, Europe PMC 전문 XML, 공식 저장소와 문서를 WebFetch로 텍스트 변환해 읽은 범위에서만 적었다. PDF 원본의 그림을 눈으로 대조하지는 않았다. 읽은 텍스트에 없던 항목은 `미확인`으로 표시했다. 원문 안에서 수치가 서로 어긋나는 경우에는 "원문 불일치"로 따로 표시했다. 기존 노트 `/home/mlops/orca/projects/poi/restart/opus_literature_result_20261105.json`는 단서로만 썼다. 그 노트의 Geifman 2017 수치(ImageNet top-5 위험 2%, 확률 99.9%, 커버리지 약 60%)와 McElfresh의 19개 알고리즘·176개 데이터셋은 이번에 원문에서 다시 확인했다.

## 핵심 질문 0: 10편 사례 분석 (E1–E10)

### Takeaway
TabPFN 계열은 버전마다 공식 한계가 크게 다르다. 행 수, 특징 수, 클래스 수(v2·2.5·2.6은 10개, v3은 160개)가 모두 달라서, 우리 데이터(34,000행, 17개 지역)에서는 버전에 따라 OvR이 필수인지 선택인지가 갈린다. 정형 벤치마크 논문들은 튜닝 예산을 맞추고, 분할을 반복하고, 데이터셋 간 집계(Elo, 정규화 점수, 순위)를 하는 것이 공정 비교의 핵심이라고 본다. 선택적 분류 문헌은 고정 작동점 하나만 보고하지 말고 위험–커버리지 전 구간을 평가하라고 권한다. 근거로 Traub 등의 AUGRC와 Geifman의 SR 기준선이 있다.

### Cited Findings

#### E1. TabPFN v2: Hollmann et al., "Accurate predictions on small data with a tabular foundation model" (Nature 2025)
- **서지:** 저자는 Noah Hollmann, Samuel Müller, Lennart Purucker, Arjun Krishnakumar, Max Körfer, Shi Bin Hoo, Robin Tibor Schirrmeister, Frank Hutter이다. *Nature* 637(8045):319–326, 2025년 1월. DOI 10.1038/s41586-024-08328-6. — [Nature](https://www.nature.com/articles/s41586-024-08328-6); 전문은 [Europe PMC XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)로 읽었다 ([PMC11711098](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)). nature.com은 로그인 리디렉션 때문에 직접 읽지 못했다.
- **데이터·벤치마크 설계:**
  - AutoML Benchmark와 OpenML-CTR23에서 샘플 10,000개, 특징 500개, 클래스 10개 이하인 데이터셋만 골랐다. 분류 29개, 회귀 28개다.
  - 데이터셋·방법마다 시드를 바꿔 10회 반복했고, 매번 학습 90%·테스트 10%로 분할했다.
  - 기준 모델은 5-fold CV 위에서 random search로 튜닝했고, 예산은 30초에서 4시간까지였다.
  - 추가로 Grinsztajn 벤치마크와 TabZilla 벤치마크(Extended Data Fig. 2), Kaggle Tabular Playground 5개 대회(Extended Data Table 6)에서도 평가했다.
  - 모든 방법에 CPU 8코어를 줬고, TabPFN에는 GPU(RTX 2080 Ti) 1장을 추가했다.
  - 근거: [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
- **비교 방법:** RF, XGBoost, CatBoost, LightGBM, 선형 모델, SVM, MLP를 비교했다. 앙상블 비교에는 AutoGluon 1.0을 썼다. — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
- **지표·집계:**
  - 분류는 ROC AUC(OvR)와 정확도, 회귀는 R²와 음의 RMSE로 평가했다.
  - 점수는 데이터셋마다 기준 모델 중 최고를 1, 최저를 0으로 정규화했다.
  - 95% 신뢰구간과 양측 Wilcoxon signed-rank 검정을 함께 보고했다.
  - 근거: [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
- **주요 그림·표와 결과:**
  - Fig. 4a, 분류 정규화 ROC AUC: TabPFN 기본값 0.939, CatBoost 기본값 0.752. 튜닝 후에는 TabPFN 0.952, CatBoost 0.822.
  - Fig. 4a, 회귀 정규화 RMSE: TabPFN 기본값 0.923, CatBoost 기본값 0.872. 튜닝 후에는 0.968과 0.875.
  - Fig. 4c: 기본 TabPFN의 소요 시간은 분류 2.8초, 회귀 4.8초다. 4시간 튜닝한 기준 모델보다 각각 5,140배, 3,000배 빠르다.
  - Fig. 4b: 데이터셋별로 보면 CatBoost가 이기는 경우도 있다.
  - Fig. 5c–d: 사후 앙상블(PHE)한 TabPFN이 0.971로 AutoGluon의 0.914보다 높았다.
  - Fig. 5a–b, Extended Data Fig. 1: 정보 없는 특징을 추가하거나 셀의 2%를 이상치로 바꿔도 TabPFN은 견고했고, MLP는 성능이 떨어졌다.
  - 근거: [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
- **입력 처리:**
  - 범주형은 정수로 매핑하고, 특징별로 z-정규화하며, 결측 지시자를 추가한다.
  - 앙상블 구성원마다 특징 순서 섞기, 레이블 순열, quantile 변환, 범주 섞기, SVD 특징, Yeo–Johnson 변환, one-hot 중 일부를 적용한다.
  - softmax 온도의 기본값은 T=0.9다.
  - 앙상블 구성원 수(n_estimators 기본값): 미확인
  - 근거: [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
- **문서화된 한계:**
  - 원문 인용: "the memory usage of TabPFN scales linearly with dataset size", "scalability to larger datasets requires further study"
  - 저자들은 결과가 "should not be taken as evidence that TabPFN scales well beyond the 10,000 samples and 500 features"라고 적었다.
  - 큰 데이터셋과 매우 매끄럽지 않은(non-smooth) 회귀 데이터에서는 CatBoost, XGBoost, AutoGluon이 앞설 가능성이 높다고 언급했다.
  - 이해상충: 저자들은 TabPFN 개발사인 Prior Labs 관계자다.
  - 근거: [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
- **POI 함의 (추론):**
  - 우리 학습 문맥(약 23,800행)과 17개 클래스는 v2의 검증 범위(10,000행, 10개 클래스)를 모두 벗어난다. v2를 후보로 넣으려면 서브샘플링과 OvR 분해가 필요하다. 이 경우 결과는 "v2를 범위 밖에서 쓴 결과"로 표시해야 한다.
  - 행정 경계는 좌표에 대해 끊기는 함수다. 원문의 "non-smooth" 경고가 바로 이런 경우에 해당한다.

#### E2. TabPFN 버전 차이: TabPFN-2.5 기술보고서 (arXiv 2511.08667)와 TabPFN-3 기술보고서 (arXiv 2605.13986), 2.6 공식 문서 포함
- **서지:**
  - TabPFN-2.5: Grinsztajn, L., Flöge, K., Key, O., 외 23명(Hollmann, N.; Hutter, F. 포함), "TabPFN-2.5: Advancing the State of the Art in Tabular Foundation Models". arXiv:2511.08667, v1 2025-11-11, v2 2026-02-05. — [arXiv](https://arxiv.org/abs/2511.08667)
  - TabPFN-3: Grinsztajn, L. 외 40명(Erickson, N.; LeCun, Y.; Müller, S.; Hollmann, N.; Hutter, F. 포함), "TabPFN-3: Technical Report". arXiv:2605.13986, v1 2026-05-13, v3 2026-11-03. — [arXiv](https://arxiv.org/abs/2605.13986)
  - 두 보고서 모두 동료심사를 거치지 않은 업체 기술보고서다.
  - TabPFN-2.6은 별도 기술보고서를 찾지 못했다. 그래서 [HF 모델 카드](https://huggingface.co/Prior-Labs/tabpfn_2_6)와 [공식 문서](https://docs.priorlabs.ai/models.md)로 대체했다.
- **버전별 공식 한계** (출처가 서로 다르면 함께 적음):

| 버전 | 행 | 특징 | 클래스 | 출처 |
|---|---|---|---|---|
| v2 | 10,000 | 500 | 10 | [docs](https://docs.priorlabs.ai/models.md); [2.5 보고서 Table 1](https://arxiv.org/html/2511.08667) |
| 2.5 | **50,000** (보고서 Table 1 "recommended maximum") / **100,000** (docs) | 2,000 | 10 (docs; 보고서에는 미기재) | [2.5 HTML](https://arxiv.org/html/2511.08667); [docs](https://docs.priorlabs.ai/models.md) |
| 2.6 | **≤50,000** (HF 카드 "Not tested for >50 000 samples") / **100,000** (docs) | 2,000 | 10 (docs) | [HF](https://huggingface.co/Prior-Labs/tabpfn_2_6); [docs](https://docs.priorlabs.ai/models.md) |
| 3 | 1M (Fig. 4: 200개 특징일 때 1M행, 2,000개일 때 100k행, 20,000개일 때 1k행) | 추정기당 기본 최대 200개 입력 특징(§3.2.3) / docs는 2,000 | **160 (Cmax=160, §2.2)** | [3 HTML](https://arxiv.org/html/2605.13986); [docs](https://docs.priorlabs.ai/models.md) |

  - 2.5와 2.6의 행 한계는 보고서·HF 카드(50k)와 docs(100k)가 서로 다르다. 3의 특징 수도 보고서와 docs가 다르다. 둘 다 출처 간 충돌이다.
  - GitHub README에 따르면 CPU에서는 TabPFN-3 이상이 5,000샘플, 이전 버전이 1,000샘플까지 허용된다. — [GitHub](https://github.com/PriorLabs/TabPFN)
- **설계 차이:**
  - 2.5: 층수가 12층에서 회귀 18층, 분류 24층으로 늘었다. feature group 크기는 2에서 3으로 바뀌었다(§3). 추정기마다 특징을 최대 500개까지 서브샘플링한다(§4.3). — [2.5 HTML](https://arxiv.org/html/2511.08667)
  - 2.6: TabPFNv2 방식의 alternating attention에 24층을 쓴다. — [HF](https://huggingface.co/Prior-Labs/tabpfn_2_6) docs는 2.6이 2.5와 아키텍처·데이터 제약을 공유하고 벤치마크 성능만 개선됐다고 설명한다. — [docs](https://docs.priorlabs.ai/models.md)
  - 3: 3단계 구조(열 단위 분포 임베딩 → 행 단위 특징 집계 → 행 간 in-context learning)를 쓴다. MLP 헤드를 클래스 수와 무관한 attention 기반 retrieval decoder로 바꿨다(§2.2). 이 밖에 RMSNorm, 명시적 NaN 지시자, 기본 **8 estimators**(§2.4.2), 행 청킹(ntrain+ntest>2048일 때, §2.4.1), MQA 기반 KV cache(§2.4.2)가 바뀌었다. 10만 행 초과 데이터에서는 Gini 중요도로 특징을 선택한다(§2.3). — [3 HTML](https://arxiv.org/html/2605.13986)
- **벤치마크 설계:**
  - 둘 다 TabArena(1,053개 후보 중 51개 데이터셋)를 쓴다.
  - 2.5는 TabArena-Lite(테스트 fold 1개)를 쓰고, 사내 벤치마크에서는 기준 모델을 1시간 random search로 튜닝했다(§4.1–4.2). — [2.5 HTML](https://arxiv.org/html/2511.08667)
  - 3은 AutoGluon 1.5 extreme(4시간), 8시간 튜닝한 GBDT(대규모 데이터, §3.2.1), 11시간 튜닝(다중 클래스 벤치마크, §3.2.2)과 비교했다. — [3 HTML](https://arxiv.org/html/2605.13986)
- **비교 방법:** CatBoost, LightGBM, XGBoost, RealMLP, TabM, ModernNCA, xRFM, TabICL, TabDPT, LimiX, Mitra, TabPFNv2, AutoGluon 1.4/1.5를 비교했다. — [2.5 HTML](https://arxiv.org/html/2511.08667); [3 HTML](https://arxiv.org/html/2605.13986)
- **지표·집계:**
  - 2.5: 승률, 정규화 성능(Appendix F). Elo와 improvability는 읽은 범위에서 언급이 없다. — [2.5 HTML](https://arxiv.org/html/2511.08667)
  - 3: Elo, Improvability(Fig. 2, App. E.2.1), 승률 행렬(Fig. 3, Fig. 12), ROC-AUC OvR(§3.2.2). — [3 HTML](https://arxiv.org/html/2605.13986)
- **주요 그림·표와 결과:**
  - 2.5: 기본값 TabPFN-2.5는 10,000행·500특징 이하 분류에서 기본값 XGBoost를 상대로 100% 이겼다. 더 큰 데이터(최대 100k행·2k특징)에서는 87%, 회귀에서는 85%였다(초록). — [arXiv](https://arxiv.org/abs/2511.08667)
  - 2.5 Fig. 3·4 캡션: TabPFN-2.5는 60개 랜덤 설정으로, 기준 모델은 200개 설정으로 튜닝했다. 튜닝 예산이 비대칭이다. — [2.5 HTML](https://arxiv.org/html/2511.08667)
  - 3 §3.1.1: TabPFN-3은 튜닝·앙상블한 Real-TabPFN-2.5보다 Elo가 72 높다. 튜닝한 CatBoost/LightGBM/XGBoost 상대 승률은 80%, AutoGluon 1.5 extreme 상대 승률은 56%다. — [3 HTML](https://arxiv.org/html/2605.13986)
  - 3 Fig. 17, 합성 다중 클래스 ROC-AUC OvR: TabPFN-3 1.00(정규화), TabICLv2 0.89, TabPFN-2.5 0.83. — [3 HTML](https://arxiv.org/html/2605.13986)
  - SHAP 계산은 최대 120배 빨라졌다(초록). — [arXiv](https://arxiv.org/abs/2605.13986)
- **문서화된 한계:**
  - 2.5: 행 한계는 "not strict"이고 탐색적으로 약 160k×500까지 돌려 봤다고 한다(각주 1). CPU와 MPS는 작은 데이터에만 적합하다(§5). 비상업 라이선스다(§6). — [2.5 HTML](https://arxiv.org/html/2511.08667)
  - 3: 행과 특징이 모두 클 때 "early compression of feature information can become a bottleneck"(§3.2.1). 같은 추정기 예산에서 특징이 많으면 Real-TabPFN-2.5가 약간 앞설 수 있다(§3.2.3). 청킹하지 않을 때의 최대 메모리는 2.5보다 크다(§2.4.1). RealCause에서는 2.5보다 약간 나쁘다(§3.5). 비상업·비생산용 라이선스다(§5). — [3 HTML](https://arxiv.org/html/2605.13986)
  - 원문 불일치: 3 보고서 §3.2.3 본문은 many-features 결과를 "Figure 19"로 인용하지만, 실제 캡션상 해당 그림은 Figure 18이다. — [3 HTML](https://arxiv.org/html/2605.13986)
- **POI 함의 (추론):**
  - 17개 클래스는 2.5와 2.6의 공식 클래스 한계(10개)를 넘는다. OvR이나 many-class 확장이 필수다. v3은 160개까지 지원하므로 네이티브 다중 클래스로 돌릴 수 있다.
  - 따라서 "v2.5/2.6은 OvR, v3은 네이티브"처럼 섞어 비교하면 버전 효과와 분해 방식 효과가 섞인다. 모든 버전을 같은 OvR 프로토콜로 돌리고, v3은 네이티브 다중 클래스를 추가 조건으로 넣어야 한다.
  - 우리 v3 설정(문맥 23,800행, n_estimators 8)은 보고서 기본값(8)과 같고, 행 한계 안에 있다.
  - 2.5와 2.6은 행 한계가 50k냐 100k냐는 출처 충돌이 있지만, 23,800행은 어느 쪽 기준으로도 범위 안이다.

#### E3. Grinsztajn, Oyallon, Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" (NeurIPS 2022 Datasets & Benchmarks)
- **서지:** NeurIPS 2022 Datasets and Benchmarks Track 게재. arXiv 제목에는 "typical"이 없다. — [proceedings PDF](https://papers.nips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf); [poster](https://neurips.cc/virtual/2022/poster/55627); 본문은 [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.08815)로 읽었다.
- **데이터·벤치마크 설계:**
  - 데이터셋 수는 초록 기준 45개다.
  - 선택 기준(§3.1): 열이 이질적일 것, d/n < 1/10, 특징 4개 이상, 샘플 3,000개 이상, 선형 모델로 너무 쉬운 데이터는 제외, 결정론적 데이터는 제외.
  - 학습셋은 10,000개(medium) 또는 50,000개(large)로 잘랐다.
  - 분류는 가장 빈도가 높은 두 클래스만 남겨 이진화했다. 20개 수준을 넘는 범주형 특징은 제거했다(§3.2).
  - 분할은 70% 학습, 나머지의 30% 검증·70% 테스트다. 테스트셋 크기에 따라 fold를 1–5개로 정했다(§3.3, A.3).
  - 근거: [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.08815)
  - 원문 불일치: 부록 표 기준 분류 15+7개·회귀 20+13개, 그림 캡션 기준 15/19/7/14개로 데이터셋 수가 서로 다르다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.08815)
- **튜닝 예산:**
  - 데이터셋·모델마다 기본 하이퍼파라미터에서 출발해 약 400회 random search를 했다.
  - 탐색 순서를 15번 섞어 평균을 냈다. 탐색 예산에 따른 곡선을 그리기 위해서다.
  - 총 컴퓨팅은 20,000시간이다.
  - 근거: [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.08815)
- **비교 방법:** RF, GBT(HistGradientBoosting), XGBoost, MLP, ResNet, FT-Transformer, SAINT. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.08815)
- **지표·집계:** 정확도와 R²를 쓴다. 최고 모델과 기준 분위(분류는 오차 10% 분위, 회귀는 50% 분위) 사이를 affine 정규화하고, 음수는 0으로 자른다(§3.4). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.08815)
- **주요 그림과 결과:**
  - Fig. 1–2: 모든 탐색 예산에서 트리 모델이 앞선다.
  - Fig. 3: 학습 타깃을 Gaussian kernel로 평활화하면 트리는 크게 나빠지고 신경망은 거의 변하지 않는다. 저자들은 이를 신경망의 smooth bias로 해석한다.
  - Fig. 4–5: 정보 없는 특징은 MLP 계열에 더 해롭다.
  - Fig. 6: 데이터를 무작위 회전하면 순위가 뒤집힌다. 회전 불변인 모델은 ResNet뿐이다.
  - 근거: [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.08815)
- **문서화된 한계:** 아주 작은 데이터와 아주 큰 데이터는 다루지 않았다. 학습셋이 클수록 격차가 줄어드는 것처럼 보이지만 엄밀하게 검증하지는 않았다(A.2.2). 결측과 고카디널리티 범주형 처리 문제는 남아 있다(§6). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.08815)
- **POI 함의 (추론):**
  - 지역 레이블은 좌표의 구간별 상수 함수다. 평활화에 약한 트리와 smooth bias가 있는 신경망이 경계 근처에서 서로 다른 오류 패턴을 보일 것이라는 가설을 세울 수 있다.
  - 행정 경계는 축에 평행하지 않으므로, 회전 실험(Fig. 6)은 "좌표 회전·투영 변환에 대한 모델 민감도"라는 보조 실험의 근거가 된다.
  - 이 논문은 다중 클래스를 이진화했으므로 17개 클래스 결과로 직접 일반화할 수는 없다.

#### E4. McElfresh et al., "When Do Neural Nets Outperform Boosted Trees on Tabular Data?" (TabZilla, NeurIPS 2023 Datasets & Benchmarks)
- **서지:** Duncan McElfresh, Sujay Khandagale, Jonathan Valverde, Vishak Prasad C, Benjamin Feuer, Chinmay Hegde, Ganesh Ramakrishnan, Micah Goldblum, Colin White. arXiv 2305.02997 comments 필드에 "NeurIPS Datasets and Benchmarks Track 2023"이라고 적혀 있다. — [arXiv](https://arxiv.org/abs/2305.02997); 본문은 [HTML v4](https://arxiv.org/html/2305.02997v4)로 읽었다.
- **데이터·벤치마크 설계:**
  - 19개 알고리즘을 176개 OpenML 분류 데이터셋에서 비교했다. 주 분석은 실패 사례를 뺀 98개 데이터셋(Table 1)이고, 1,250행 이하 57개 데이터셋은 Table 2에 따로 있다.
  - OpenML이 제공하는 학습/테스트 fold 10개를 쓰고, 학습 fold를 다시 학습과 검증으로 나눴다.
  - 튜닝 예산은 데이터셋 분할당 최대 10시간, 하이퍼파라미터 설정은 최대 30개(기본값 1개 + Optuna 랜덤 29개)다. 설정 하나당 V100에서 최대 2시간을 줬다.
  - 근거: [HTML v4](https://arxiv.org/html/2305.02997v4)
- **TabPFN 처리:** 런타임과 메모리가 학습 크기의 제곱에 비례하므로, 3,000행을 넘는 데이터에서는 랜덤 3,000개만으로 학습했다(TabPFN\*). 이것은 2023년의 v1 세대 이야기다. — [HTML v4](https://arxiv.org/html/2305.02997v4)
- **지표·집계:**
  - 정확도가 주 지표이고 log loss, F1, ROC AUC도 보고했다.
  - 정확도는 0–1 스케일링 후 최솟값까지의 평균 거리(ADTM)로 집계했다.
  - 통계 검정은 Friedman 검정(p<10⁻²⁰) 뒤에 Holm–Bonferroni 보정을 한 쌍별 Wilcoxon 검정을 했다. 정확도에 동점이 많아서 검정에는 log loss를 썼다.
  - 임계 차이 그림은 Fig. 3(log loss, 98개 데이터셋)과 Fig. 9(F1)이다.
  - 근거: [HTML v4](https://arxiv.org/html/2305.02997v4)
- **주요 결과:**
  - 98개 데이터셋 기준 평균 순위 1위는 CatBoost다. 원문 불일치: 본문은 순위를 5.06이라고 쓰고 Table 1에는 5.50으로 나온다.
  - 1,250행 이하에서는 TabPFN\*가 평균 순위 4.88로 1위다.
  - 데이터셋의 약 3분의 1에서는 CatBoost를 가볍게 튜닝하는 효과가 GBDT냐 신경망이냐를 고르는 효과보다 컸다.
  - 메타특징 분석(Table 3, PyMFE 965개): 인스턴스 수(log)가 클수록 GBDT가 유리했다(XGBoost −0.27~−0.18, LightGBM −0.36~−0.28, 정규화 log loss와의 상관). 왜도·첨도 같은 불규칙성도 GBDT에 유리했다(Fig. 5).
  - 근거: [HTML v4](https://arxiv.org/html/2305.02997v4)
- **TabZilla 36개 선정 기준(Table 4):** 기준 모델로 쉬운 데이터는 제외하고, 4위 모델이 1위보다 7% 이상 나쁜 데이터와 GBDT가 10% 이상 나쁜 데이터를 넣었다. — [HTML v4](https://arxiv.org/html/2305.02997v4)
- **문서화된 한계:** 분류만 다뤘고, 1.1M행 미만이며, 결측은 평균 대치했다. 선정 기준도 불완전하다. — [HTML v4](https://arxiv.org/html/2305.02997v4)
- **POI 함의 (추론):**
  - 34k행은 인스턴스 수가 큰 쪽이라 GBDT에 유리한 영역이다. 정확도와 F1은 상한 근처에서 동점이 많아 검정력이 떨어진다. 이 논문처럼 log loss로 검정하는 것이 우리 ceiling 상황(macro F1 0.997)에 맞는다.
  - "가벼운 튜닝이 모델 선택보다 중요하다"는 결과에 따라 GBDT 기본값과 튜닝값을 모두 보고해야 한다.

#### E5. Erickson et al., "TabArena: A Living Benchmark for Machine Learning on Tabular Data" (NeurIPS 2025 Datasets & Benchmarks)
- **서지:** Nick Erickson, Lennart Purucker, Andrej Tschalzev, David Holzmüller, Prateek Mutalik Desai, David Salinas, Frank Hutter. NeurIPS 2025 Datasets and Benchmarks Track 게재. — [proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1697e3fb412da11dc9488249f9e7bbc9-Abstract-Datasets_and_Benchmarks_Track.html); 본문은 arXiv 2506.16791 v4 [HTML](https://arxiv.org/html/2506.16791)로 읽었다. GitHub에 따르면 BibTeX 연도는 2026이다. — [GitHub](https://github.com/autogluon/tabarena) (검색 요약으로 확인)
- **데이터·벤치마크 설계:**
  - 14개 기존 벤치마크의 1,053개 데이터셋을 걸러 51개를 수작업으로 골랐다. 기준은 10가지이며 IID, 실제 데이터, 허용 라이선스, 학습 샘플 500–250,000개 등이 포함된다.
  - 외부 분할: 2,500샘플 미만 데이터는 3-fold를 10회 반복하고, 그 이상은 3회 반복한다. 분류는 층화 분할이다.
  - 내부 검증: 8-fold CV와 CV 앙상블.
  - 튜닝: 튜닝 가능한 모델마다 랜덤 설정 200개와 기본값을 쓴다. 설정 하나·학습 분할 하나당 1시간 제한이다.
  - 근거: [HTML](https://arxiv.org/html/2506.16791)
- **비교 방법:**
  - 16개 모델: RF, ExtraTrees, XGBoost, LightGBM, CatBoost, EBM, FastAI MLP, Torch MLP, RealMLP, TabM, ModernNCA, TabPFNv2, TabICL, TabDPT, 그리고 선형 모델과 KNN.
  - 기준 파이프라인은 AutoGluon 1.3(best_quality, 4시간)이다.
  - 파운데이션 모델은 CV 대신 refit한다. TabICL과 TabDPT는 기본값으로만 평가했다.
  - 근거: [HTML](https://arxiv.org/html/2506.16791)
- **지표·집계:**
  - 이진 분류는 ROC AUC, 다중 클래스는 log loss, 회귀는 RMSE다.
  - 주 집계는 Elo다. 기본 RF를 1000으로 고정하고, 400점 차이를 10:1 승률로 정의하며, 200회 bootstrap으로 95% CI를 낸다. 보조 지표로 improvability를 쓴다.
  - 근거: [HTML](https://arxiv.org/html/2506.16791)
- **주요 그림과 결과:**
  - Fig. 1: 튜닝만 하면 CatBoost가 1위다. 사후 앙상블까지 하면 TabM, LightGBM, RealMLP가 상위 3개가 되고 CatBoost는 4위가 된다. 수치 Elo는 읽은 텍스트에 없어 미확인.
  - Fig. 4: TabPFNv2는 학습 샘플 10,000개, 특징 500개, 클래스 10개 이하인 33개 데이터셋에서만 평가됐고, 그 부분집합에서 큰 차이로 1위였다. 한계를 넘는 데이터셋은 대치하지 않고 제외했다.
  - Fig. 6: holdout 검증은 모든 모델을 과소평가하고, 이미 앙상블을 쓰는 모델에 유리하다.
  - Fig. 7: 모든 모델의 앙상블이 개별 모델과 AutoGluon을 모두 앞선다.
  - 근거: [HTML](https://arxiv.org/html/2506.16791)
- **문서화된 한계:** 랜덤 설정 200개로 고정돼 있어 고급 HPO를 연구할 수 없다. 시간 제한 때문에 극단적인 경우 결과가 하드웨어에 따라 달라진다. 특징 공학은 하지 않았다. 오염 위험은 운영으로 대응한다. — [HTML](https://arxiv.org/html/2506.16791)
- **권고:** holdout 대신 내부 CV를 쓰고, 사후 앙상블로 최고 성능을 평가하며, 하드웨어를 기록할 것. 학술 연구에는 TabArena-Lite(외부 fold 1개)를 고려할 것. — [HTML](https://arxiv.org/html/2506.16791)
- **POI 함의 (추론):**
  - "기본값 / 튜닝 / 튜닝+앙상블" 세 층위를 모든 모델에 똑같이 적용하고, HPO 검증은 학습 데이터 안의 내부 CV로 해야 한다.
  - 데이터셋이 하나뿐이라 데이터셋 간 Elo는 쓸 수 없다. 대신 시드·분할 반복과 bootstrap CI로 불확실성을 보고해야 한다.
  - 다중 클래스 주 지표를 log loss로 두는 TabArena 관행은 F1이 포화된 우리 상황에 그대로 옮길 수 있다.

#### E6. Gorishniy, Rubachev, Babenko, "On Embeddings for Numerical Features in Tabular Deep Learning" (NeurIPS 2022)
- **서지:** 공식 저장소에 NeurIPS 2022로 명시돼 있다. arXiv 2203.05556. — [GitHub](https://github.com/yandex-research/rtdl-num-embeddings); 본문은 [arXiv HTML](https://arxiv.org/html/2203.05556)로 읽었다.
- **방법 정의:**
  - **PLE(Eq. 1, §3.2):** 구간 T개 각각에 대해 0 / 1 / 선형 보간 값을 이어 붙인다.
    - quantile 구간(§3.2.1)은 학습셋의 t/T 분위수로 정하고, 개수는 UniformInt[2,256]에서 튜닝한다(§E.8).
    - target-aware 구간(§3.2.2)은 특징 하나로 만든 결정트리로 정한다. 튜닝 범위는 max leaves [2,256], min items per leaf [1,128]이다(§E.8).
  - **Periodic(Eq. 2, §3.3):** f(x)=concat[sin(v), cos(v)], v=[2πc₁x,…,2πc_kx]이고 cᵢ~N(0,σ)로 초기화한다. 계수는 학습한다. k는 UniformInt[1,128]에서 튜닝한다(§E.8). σ는 "an important hyperparameter that should be tuned"이고 검증셋으로 튜닝한다.
  - 특징마다 따로 임베딩한다. 여러 특징을 섞는 원래 Fourier features 방식은 대부분의 데이터셋에서 일반 MLP보다 나빴다(Appendix D.2, Table 12; 예: GE 0.612 vs 0.632).
  - 근거: [arXiv HTML](https://arxiv.org/html/2203.05556)
- **변형 이름(Table 2):** L, LR, LRLR, Q, T, P, PL, PLR, AutoDis. — [arXiv HTML](https://arxiv.org/html/2203.05556)
- **데이터·프로토콜:**
  - 공개 데이터셋 11개(GE, CH, CA, HO, AD, OT, HI, FB, SA, CO, MI). 크기는 9,873–1,200,192개, 특징은 8–200개다.
  - Optuna TPE로 튜닝했다. 시행 횟수는 읽은 범위에서 미확인.
  - 튜닝한 설정마다 시드 15개로 돌렸다. 앙상블은 5개씩 3그룹으로 만들었다(Appendix E).
  - 근거: [arXiv HTML](https://arxiv.org/html/2203.05556)
- **지표·집계:** 정확도와 RMSE의 시드 15개 평균(Tables 3–5), 평균 순위 ± 표준편차(Table 6). — [arXiv HTML](https://arxiv.org/html/2203.05556)
- **주요 결과:**
  - MLP-PLR의 평균 순위는 3.0±2.4로 GBDT를 포함한 전체에서 가장 좋았다. 일반 MLP는 8.5±2.6이다(Table 6).
  - 저자들은 대부분의 backbone–데이터셋 조합에서 "proper embeddings are the only thing needed to close the gap with GBDT"라고 썼다.
  - CA(California Housing) RMSE: MLP 0.495, MLP-PLR 0.467(Table 5), MLP-T 0.447(Table 4), CatBoost 0.430(Table 18).
  - 근거: [arXiv HTML](https://arxiv.org/html/2203.05556)
- **실무 권고(공식 패키지 README):**
  - 원문 인용: "The `frequency_init_scale` hyperparameter is important"
  - 작은 값부터 시험하라고 권한다("Prioritize testing smaller values, because they are safer"). 최적값보다 큰 값은 성능을 크게 해칠 수 있다.
  - 최적값 분포: 과제의 약 25%는 0.03 미만, 50%는 0.05 미만, 75%는 0.5 미만이다.
  - TPE 50–100회일 때 탐색 범위는 `LogUniform[0.01, 1.0]`, 연구용은 `[0.01, 10.0]`이다. 시작점으로는 `lite=True`가 적당하다.
  - PLE 구간은 `compute_bins(X_train)`으로 분위수 기반으로 만들거나, y와 tree_kwargs를 넘겨 트리 기반으로 만든다(예: min_samples_leaf 64).
  - 임베딩은 연속형 특징에만 적용하고, 이진·범주형 특징에는 쓰지 말라고 한다.
  - 근거: [package README](https://github.com/yandex-research/rtdl-num-embeddings/blob/main/package/README.md)
- **문서화된 한계:** 파라미터가 크게 늘어난다(CH의 MLP-LR은 기본 MLP의 약 1931배, Table 7). 학습 시간은 약 1.5배로 덜 늘어난다. 벤치마크가 GBDT에 유리한 과제 쪽으로 치우쳐 있다(§4.5). 모든 특징에 같은 함수 변환 하나를 쓰는 것이 최적이 아닐 수 있다(§6). — [arXiv HTML](https://arxiv.org/html/2203.05556)
- **POI 함의 (추론):**
  - 우리 탐지기의 "다중 스케일 sinusoidal 좌표 인코딩"은 이 논문의 P/PLR 계열과 같은 부류다. 그런데 이 논문은 특징별 임베딩을 권하고, 특징을 섞는 Fourier features는 나빴다고 보고한다. 경도·위도를 섞는 2D 주파수 행렬을 쓰는 설계라면 특징별 P/PLR과 비교하는 ablation이 필요하다.
  - 행정 경계를 km 단위로 분해하려면 높은 주파수가 필요하다. README는 "작은 σ가 안전하다"고 하므로 둘이 충돌한다. 그래서 σ, 또는 고정 주파수 사다리의 최대 주파수를 검증셋에서 튜닝하고 민감도 곡선으로 보고해야 한다.
  - σ의 의미는 입력 스케일(도 단위 원좌표인지, 표준화했는지)에 달려 있으므로 전처리를 함께 명시해야 한다.
  - target-aware PLE는 축별 결정트리 구간이다. 그러므로 좌표 PLE는 GBDT의 축 정렬 분할을 흉내 내는 대조군으로 쓸 수 있다.

#### E7. Gorishniy, Rubachev, Khrulkov, Babenko, "Revisiting Deep Learning Models for Tabular Data" (FT-Transformer, NeurIPS 2021)
- **선택 근거:** Shwartz-Ziv & Armon 2022 대신 이 논문을 골랐다. 이유는 세 가지다. (1) 고정 분할, Optuna TPE 반복 수, 시드 15개, 앙상블 3×5, Wilcoxon 검정 등 재현 가능한 프로토콜을 자세히 공개했다. (2) Feature Tokenizer의 수치 임베딩 xⱼ·Wⱼ+bⱼ가 E6의 기준(L) 임베딩이 된다. (3) 좌표가 들어 있는 회귀 데이터인 CA가 포함돼 있다. 다만 CA에 위경도가 있다는 사실은 본문에서 확인하지 못했다. Shwartz-Ziv 논문은 이번에 읽지 않았다.
- **서지:** NeurIPS 2021 poster. arXiv v4 PDF에 35th NeurIPS(2021)로 표기돼 있다. — [NeurIPS poster](https://neurips.cc/virtual/2021/poster/26866); 본문은 [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.11959)로 읽었다.
- **데이터·설계:**
  - 데이터셋 11개(CA 20,640개, 분할 13,209/3,303/4,128 등). 모든 알고리즘이 고정 학습/검증/테스트 분할 하나를 공유한다(Table 1, Table 7).
  - 기본 전처리는 quantile transform이다.
  - Optuna TPE로 FT-Transformer는 데이터셋 A에서 100회, 데이터셋 B에서 50회 반복했다(Table 13). MLP와 ResNet은 100회다.
  - 시드 15개, 앙상블은 5개씩 3그룹, early stopping patience는 16이다.
  - 근거: [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.11959)
- **비교 방법:** MLP, ResNet, FT-Transformer, TabNet, SNN, AutoInt, GrowNet, DCN V2, NODE, XGBoost, CatBoost(기본값과 튜닝). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.11959)
- **지표·집계:** RMSE와 정확도, 평균 순위와 순위 표준편차(Table 2), 단측 Wilcoxon p=0.01(Supp. C). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.11959)
- **주요 결과:**
  - Table 2 평균 순위: FT-Transformer 1.8(1.2), ResNet 3.3(1.8), NODE 3.9.
  - Table 4: 튜닝한 GBDT가 CA, AD, YA에서 우세하다. 저자들의 결론은 "there is still no universally superior solution among GBDT and deep models"다(§4.5).
  - Fig. 3, 합성 실험: GBDT에 유리한 타깃으로 갈수록 ResNet은 나빠지고 FT-Transformer는 경쟁력을 유지한다.
  - 근거: [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.11959)
- **문서화된 한계:** 특징 수에 대해 비용이 제곱으로 늘어난다(self-attention). 학습 비용은 ResNet의 0.9–13.8배다(Supp. D.1, Table 10). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.11959)
- **POI 함의 (추론):** 특징이 5개뿐이라 제곱 비용은 문제가 되지 않는다. 신경망 기반 대조군(MLP, ResNet, FT-Transformer)을 넣는다면 이 논문의 "고정 분할 + 시드 15개 + 같은 HPO 반복 수" 프로토콜을 따르는 것이 최소 기준이다. 시드 3개는 이 기준에 크게 못 미친다.

#### E8. Geifman & El-Yaniv, "Selective Classification for Deep Neural Networks" (NeurIPS 2017)
- **서지:** Yonatan Geifman, Ran El-Yaniv(Technion). NIPS 2017 proceedings. — [NeurIPS PDF](https://papers.NeurIPS.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf) (검색 요약으로 확인); [arXiv](https://arxiv.org/abs/1705.08500); 본문은 [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.08500)로 읽었다.
- **정의(§2):**
  - 선택적 분류기는 (f,g)다. 커버리지 φ=E[g(x)], 선택적 위험 R=E[ℓ·g]/φ, 위험–커버리지 곡선은 커버리지에 따른 위험이다.
  - 목표는 Pr{R>r\*}<δ를 만족하면서 커버리지를 최대화하는 것이다(Eq. 2).
  - 근거: [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.08500)
- **SGR 알고리즘(Algorithm 1, Thm 3.2):**
  - κ로 정렬한 뒤 ⌈log₂m⌉회 이진 탐색한다. 반복마다 이항 꼬리 역함수 bound(Gascuel & Caraux, Lemma 3.1)를 δ/k 수준에서 계산한다.
  - 실험에서는 δ=0.001을 썼다.
  - 근거: [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.08500)
- **신뢰도 함수:** softmax response(SR, 최대 softmax)와 MC-dropout. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.08500)
- **데이터와 방법:** CIFAR-10, CIFAR-100, ImageNet. VGG-16을 쓰고 ImageNet에는 ResNet-50을 추가했다. CIFAR-10은 검증셋을 약 5,000/5,000으로 나눠 SGR 학습과 테스트에 썼다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.08500)
- **주요 표와 결과:**

| 표 | 설정 | 목표 r\* | 테스트 위험 | 커버리지 |
|---|---|---|---|---|
| Table 1 | CIFAR-10 | 0.01 | 0.0092 | 0.7856 |
| Table 4 | ImageNet VGG-16 top-5 | 0.02 | 0.0179 | 0.5351 |
| Table 6 | ImageNet ResNet-50 top-5 | 0.02 | 0.0189 | 0.5935 |

  - Fig. 2: CIFAR에서는 SR과 MC-dropout이 거의 같았다. ImageNet에서는 SR이 분명히 나았다(top-1, 커버리지 60%에서 SR 약 10%, MC-dropout 20% 초과).
  - 근거: [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.08500)
- **문서화된 한계:** i.i.d.를 가정한다. f와 g를 분리해 다룬다. κ가 이상적이지 않으면 bound가 r\*에서 멀어질 수 있다(각주 1). 0/1 손실만 다뤘다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.08500)
- **POI 함의 (추론):**
  - SR(고정 TabPFN v3의 최대 확률)은 따로 학습하지 않아도 되는 강한 기준선이다. 우리 탐지기 기반 거부와 같은 커버리지(예: 95%)에서 반드시 비교해야 한다.
  - SGR의 위험 보장은 i.i.d. 가정에 기대므로, 적대적 입력이 섞인 모집단에는 성립하지 않는다. 정상 데이터에서 보장한 상한을 공격 조건으로 그대로 옮겨 말하면 안 된다.

#### E9. Geifman & El-Yaniv, "SelectiveNet: A Deep Neural Network with an Integrated Reject Option" (ICML 2019)
- **선택 근거:** Chow 1970 대신 이 논문을 골랐다. (1) 목표 커버리지에 맞춰 임계값을 보정하는 절차와 커버리지 위반량을 실증적으로 다룬다. 이는 우리 "정상 95% 유지" 작동점의 보정 문제와 직접 맞닿는다. (2) Chow 규칙(사후확률 최댓값 임계)의 실용형은 E8의 SR로 이미 다룬다. Chow 1970 원문(IEEE)은 이번에 읽지 않았다.
- **서지:** Proceedings of the 36th ICML, PMLR 97:2151–2159, 2019. ICML 2019 Oral. — [PMLR](https://proceedings.mlr.press/v97/geifman19a.html); [ICML](https://icml.cc/virtual/2019/oral/4510); 본문은 [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.09192)로 읽었다.
- **방법:**
  - 예측 헤드 f, 선택 헤드 g(sigmoid), 보조 헤드 h(학습할 때만 사용)를 둔다.
  - 손실은 r̂+λΨ(c−φ̂), Ψ(a)=max(0,a)²이다. 전체 목적함수는 L=αL\_(f,g)+(1−α)L\_h이고, 모든 실험에서 λ=32, α=0.5를 썼다(§4.2, Eq. 2).
  - 저자들은 보조 헤드가 필수라고 본다. 보조 헤드가 없으면 학습셋 일부에 과적합한다.
  - 근거: [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.09192)
- **커버리지 보정(§5):** 비레이블 검증셋에서 g값의 100(1−c) 백분위를 임계값 τ로 정한다. Hoeffding으로 ε=√(ln(2/δ)/(2n))를 준다. Table 1(CIFAR-10)의 평균 커버리지 위반은 SelectiveNet 3.63%, SR 11.98%였다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.09192)
- **데이터·지표:** SVHN, CIFAR-10, Cats vs Dogs, UCI Concrete(회귀, 1,030개, 특징 8개)를 썼다. 목표 커버리지별 선택적 위험을 SR, MC-dropout과 비교했다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.09192)
- **주요 결과:**
  - CIFAR-10(Table 2): MC-dropout 대비 상대 개선이 커버리지 0.75에서 최대 26.86%였다. SR 대비로는 커버리지 0.95에서 8.56%였다.
  - SVHN(Table 3): 커버리지 0.95에서는 방법 간 차이가 통계적으로 구분되지 않았다.
  - Table 6: 커버리지 c로 학습한 모델을 근처 커버리지로 다시 보정해도 손실이 작았다.
  - 원문 불일치: 회귀 개선폭으로 본문은 "26.81%–30.48%"를 들지만, 이 값은 Table 5의 위험값이다.
  - 근거: [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.09192)
- **문서화된 한계:** 목표 커버리지마다 따로 학습해야 한다. 보정에 별도 검증셋이 필요하다. 선택 헤드 구조는 최적화하지 않았고, 앙상블은 다루지 않았다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.09192)
- **POI 함의 (추론):**
  - "95% 유지"는 보정 데이터에서 정한 백분위이므로, 테스트에서 실제로 얼마나 유지됐는지(커버리지 위반)를 CI와 함께 보고해야 한다.
  - 높은 커버리지(0.95)에서는 방법 간 차이가 통계적으로 구분되지 않을 수 있다(SVHN). 따라서 커버리지 여러 개에 걸친 곡선이 필요하다.
  - 우리 구조는 탐지기와 분류기가 분리된 post-hoc 방식이고, SelectiveNet은 통합 방식이다. 이 차이는 설계 선택지로 명시해 둔다.

#### E10. Traub et al., "Overcoming Common Flaws in the Evaluation of Selective Classification Systems" (NeurIPS 2024)
- **선택 근거:** Stutz et al.의 CCAT 대신 이 논문을 골랐다. 우리 질문이 "선택적 분류를 어떻게 평가하는가"이기 때문이다. 이 논문은 AURC의 결함을 형식적으로 지적하고 대체 지표(AUGRC)를 제안하며, 분포 이동 조건에서도 벤치마크했다. CCAT는 적대적 학습 방법론에 가까워 평가 지표 문제와는 거리가 있다. CCAT 원문은 이번에 읽지 않았다.
- **서지:** Jeremias Traub, Till J. Bungert, Carsten T. Lüth, Michael Baumgartner, Klaus H. Maier-Hein, Lena Maier-Hein, Paul F. Jaeger. NeurIPS 2024 spotlight, DOI 10.52202/079017-0076. — [NeurIPS poster](https://neurips.cc/virtual/2024/poster/96815); [MLAnthology](https://mlanthology.org/neurips/2024/traub2024neurips-overcoming); 본문은 [arXiv HTML](https://arxiv.org/html/2407.01032)로 읽었다.
- **요구조건(§2.3):** R1 과제 정렬(분류 성능과 신뢰도 순위를 함께 평가), R2 단조성, R3 순위 해석 가능성, R4 임의의 신뢰도 함수(CSF) 적용 가능, R5 임의의 오류 함수 적용 가능. 원문 불일치: §1에는 "six requirements"라고 적혀 있다. — [arXiv HTML](https://arxiv.org/html/2407.01032)
- **정의:**
  - 선택적 위험(Eq. 2)은 P(오류 | 수락)이다.
  - 일반화 위험(Eq. 3)은 (1/N)Σℓ·I[g≥τ], 즉 P(오류 ∧ 수락)이다.
  - AURC(Eq. 4)는 선택적 위험의 적분이다. AUGRC(Eq. 6)는 일반화 위험의 적분이고 [0, 1/2] 범위를 가진다.
  - 닫힌 형태(Eq. 7): AUGRC=(1−AUROC\_f)·acc·(1−acc)+½(1−acc)²
  - 근거: [arXiv HTML](https://arxiv.org/html/2407.01032)
- **지적한 결함:**
  - AURC는 거부된 사례를 무시하고 확신도 높은 오류에 지나친 가중치를 준다(Fig. 2a). R2와 R3을 위반하고(Fig. 2b–f), 0/1 오류에 묶여 있다.
  - AUROC\_f는 분류기 성능을 무시한다(R1, R2 위반).
  - NLL과 Brier는 순위와 보정을 섞는다.
  - 고정 작동점(예: 커버리지 70%에서의 위험)은 그 임계값 하나만 전달한다. 저자들은 이를 AUROC 대신 특정 특이도에서의 민감도만 보고하는 것에 비유한다.
  - 근거: [arXiv HTML](https://arxiv.org/html/2407.01032)
- **벤치마크:**
  - FD-Shifts 프레임워크, CSF 13개(MSR, MLS, PE, MCD 계열, ConfidNet, DG 계열, TEMP-MLS 등).
  - 데이터셋 6개: iWildCam, BREEDS-Entity-13, CAMELYON-17-Wilds, CIFAR-100, CIFAR-10, SVHN.
  - 분포 이동: 새 클래스, 하위 클래스, corruption(Table 3, Fig. 6).
  - 통계: bootstrap 500회 rank-then-aggregate, 단측 Wilcoxon, Holm 보정 5%.
  - 근거: [arXiv HTML](https://arxiv.org/html/2407.01032)
- **주요 결과:**
  - AUGRC로 바꾸면 6개 데이터셋 중 5개에서 상위 3개 CSF가 바뀐다(Fig. 3, Tables 3–4).
  - Fig. 4(CIFAR-10): AURC는 분류와 순위 모두에서 더 나은 DG-Res보다 MCD-PE를 선호한다. 몇 개의 고확신 오류 때문이며, 이 오류들은 레이블 모호성이나 레이블 오류인 경우가 많았다.
  - 근거: [arXiv HTML](https://arxiv.org/html/2407.01032)
- **권고:** 방법 개발과 벤치마크에는 AUGRC를 쓰고, 응용별 작동점 지표는 함께 유지한다. 특정 범위만 의미가 있으면 partial AUGRC를 쓴다. 순위만 보고 CSF를 고르지 말 것. 보정과 선택적 분류 평가의 관계는 후속 과제로 남겼다. — [arXiv HTML](https://arxiv.org/html/2407.01032)
- **POI 함의 (추론):**
  - 정상 데이터의 오류율이 약 0.3–1%인 상황에서 AURC는 소수의 고확신 오류(경계 근처 점, 레이블 오류 가능성)에 좌우될 위험이 크다. 주 지표는 AUGRC로 하고, 95% 작동점은 보조로 두는 것이 이 논문 권고와 맞다.
  - 일반화 위험 P(오류 ∧ 수락)는 정상과 적대적 입력이 섞인 모집단에 그대로 정의된다. 수락된 적대적 오분류를 실패로 셀 수 있으므로 공격 탐지와 선택적 분류를 한 지표로 묶을 수 있다.

### Inferences
- 10편을 종합하면 공정 비교의 최소 조건은 다섯 가지다.
  1. 모든 모델에 같은 튜닝 예산을 주고, 기본값과 튜닝값을 함께 보고한다.
  2. 튜닝 검증은 학습 데이터 안의 내부 CV로 한다.
  3. 분할이나 시드를 충분히 반복한다. 문헌 기준은 10–15회다.
  4. 포화되지 않는 확률 지표(log loss)를 쓴다.
  5. 쌍별 검정이나 bootstrap CI를 붙인다.
- 우리 이전 실험의 3시드와 macro F1 단일 지표는 이 기준에 못 미친다.
- 벤더 보고서인 E1과 E2는 튜닝 예산이 비대칭이다(2.5는 60개 대 200개 설정). 따라서 TabPFN의 우위 주장은 독립 벤치마크(E5)의 부분집합 결과와 구분해서 인용해야 한다.

### Gaps
- Chow 1970, Shwartz-Ziv & Armon 2022, Stutz et al. CCAT는 원문을 읽지 않았다. 대체 선택의 이유는 각 사례에 적었다.
- 모든 수치는 HTML이나 XML을 자동 요약해 추출했다. 최종 보고서에 인용할 수치는 PDF 원문과 다시 대조해야 한다.

## 핵심 질문 1: 공정한 정형 모델 비교 프로토콜은 무엇이고, 우리와 비슷한 데이터(34k행, 특징 5개, 17클래스 또는 OvR)에서 TabPFN과 GBDT는 어떻게 비교되는가?

### Takeaway
문헌이 공통으로 요구하는 것은 네 가지다. 같은 HPO 예산, 내부 CV 검증, 반복 분할이나 다중 시드, 그리고 bootstrap CI나 Wilcoxon 같은 통계적 집계다. 34k행은 TabPFN v2 검증 범위의 3배가 넘는다. 독립 벤치마크(TabArena)에서 TabPFNv2는 10k행 이하 부분집합에서만 평가됐다. 2.5와 3의 대규모 데이터 우위는 업체 보고서의 주장이다. 크기와 불규칙성에 관한 독립 분석은 GBDT에 유리한 방향을 가리킨다.

### Cited Findings
- **튜닝 예산 예시:**
  - TabArena: 랜덤 200개와 기본값, 설정당 1시간. — [TabArena](https://arxiv.org/html/2506.16791)
  - TabZilla: 최대 30개, 분할당 10시간. — [McElfresh](https://arxiv.org/html/2305.02997v4)
  - Grinsztajn: 약 400회 random search, 탐색 순서 15번 섞기. — [Grinsztajn](https://ar5iv.labs.arxiv.org/html/2207.08815)
  - Hollmann: 5-fold CV random search, 30초–4시간. — [Hollmann](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
  - Gorishniy 2021: Optuna TPE 50–100회. — [Gorishniy 2021](https://ar5iv.labs.arxiv.org/html/2106.11959)
- **반복·시드 예시:**
  - TabArena: 3-fold 외부 CV × 3회(2,500샘플 이상) 또는 × 10회(미만). — [TabArena](https://arxiv.org/html/2506.16791)
  - Hollmann: 10회 반복, 90/10 분할. — [Hollmann](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
  - Gorishniy 2021·2022: 시드 15개. — [Gorishniy 2021](https://ar5iv.labs.arxiv.org/html/2106.11959); [Gorishniy 2022](https://arxiv.org/html/2203.05556)
  - TabZilla: OpenML fold 10개. — [McElfresh](https://arxiv.org/html/2305.02997v4)
- **검증 방식:** holdout 검증은 모든 모델을 과소평가하고 앙상블 모델에 유리하다(Fig. 6). 그래서 TabArena는 8-fold 내부 CV를 쓴다. — [TabArena](https://arxiv.org/html/2506.16791)
- **집계 방식:**
  - TabArena: Elo(200회 bootstrap 95% CI), improvability. — [TabArena](https://arxiv.org/html/2506.16791)
  - Hollmann: 정규화 점수, 95% CI, Wilcoxon. — [Hollmann](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
  - TabZilla: Friedman 후 Holm 보정한 Wilcoxon(log loss 기준, 정확도 동점 문제 때문). — [McElfresh](https://arxiv.org/html/2305.02997v4)
  - Grinsztajn: 분위수 기준 affine 정규화. — [Grinsztajn](https://ar5iv.labs.arxiv.org/html/2207.08815)
- **세 층위 비교:** TabArena는 기본값, 튜닝, 튜닝+앙상블을 구분한다. 튜닝만 하면 CatBoost가 1위이고, 앙상블까지 하면 TabM, LightGBM, RealMLP가 상위 3개다. — [TabArena Fig. 1](https://arxiv.org/html/2506.16791)
- **TabPFNv2의 평가 범위:** 10,000행·500특징·10클래스 이하인 33개 데이터셋만 평가됐고(한계를 넘는 데이터셋은 제외), 그 안에서는 큰 차이로 1위였다. — [TabArena Fig. 4](https://arxiv.org/html/2506.16791)
- **데이터 크기와 불규칙성:** 인스턴스 수가 클수록 XGBoost와 LightGBM에 유리했고, 왜도·첨도 같은 불규칙성도 GBDT에 유리했다. — [McElfresh Table 3, Fig. 5](https://arxiv.org/html/2305.02997v4)
- **Hollmann의 경고:** 큰 데이터와 non-smooth 회귀에서는 CatBoost, XGB, AutoGluon이 TabPFN(v2)을 앞설 가능성이 있다. — [Hollmann](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
- **업체 보고서 주장:**
  - TabPFN-2.5는 100k행·2k특징까지 기본값 XGBoost 상대 승률 87%다. — [2.5 arXiv](https://arxiv.org/abs/2511.08667)
  - TabPFN-3는 튜닝한 GBDT 상대 승률 80%다. — [3 HTML](https://arxiv.org/html/2605.13986)
  - TabPFN-2.5 비교에서 TabPFN은 60개 설정, 기준 모델은 200개 설정으로 튜닝했다. — [2.5 HTML](https://arxiv.org/html/2511.08667)
- **트리 모델의 강점:** 트리는 타깃의 비평활성에 강하고, 회전에 따라 순위가 뒤집힌다. — [Grinsztajn Fig. 3, Fig. 6](https://ar5iv.labs.arxiv.org/html/2207.08815)

### Inferences
- **우리 프로토콜 제안 (추론):**
  1. 기존 분할은 보존하되 시드를 3개에서 10개 이상으로 늘린다. 가능하면 학습셋 안에서 반복 내부 CV를 추가한다.
  2. GBDT(XGBoost, LightGBM, CatBoost)와 DT/RF는 기본값과 같은 예산의 튜닝값(예: 랜덤 설정 N개, 내부 CV)을 모두 보고한다. TabPFN은 기본값과, 튜닝하는 경우 같은 N을 준다.
  3. 주 지표는 다중 클래스 log loss와 오류 개수로 하고, macro F1은 보조로 둔다. 쌍별 비교는 테스트 표본 bootstrap CI로 한다. 공간 블록 bootstrap도 고려한다(다른 담당 범위).
  4. v2.5/2.6과 v3은 같은 OvR 프로토콜로 비교하고, v3 네이티브 다중 클래스는 별도 조건으로 둔다.
- 좌표만으로 macro F1이 약 0.997이라는 것은 과제가 사실상 점이 어느 다각형 안에 있는지를 판정하는 문제라는 뜻이다. 모델 간 차이는 경계 근처 소수 표본에서만 생긴다. 따라서 "경계까지의 거리" 층화 분석이 모델 비교의 주된 해상도가 된다.
- 데이터셋 간 집계(Elo, 평균 순위)는 데이터셋이 하나뿐인 우리 설정에서 쓸 수 없다. 17개 OvR 과제를 독립 데이터셋처럼 순위 집계하면 안 된다. 같은 표본을 공유하므로 서로 독립이 아니다.

### Gaps
- 34k행, 특징 5개(좌표 2개와 범주형 3개)이면서 클래스가 많은 데이터에서 TabPFN-2.5/3와 튜닝 GBDT를 독립적으로 비교한 결과는 찾지 못했다. TabArena 데이터셋별 결과(Appendix F)는 읽지 않았다.
- TabArena의 수치 Elo 값은 읽은 텍스트에 없었다.

## 핵심 질문 2: TabPFN v2, 2.5, 2.6, 3의 문서화된 한계(최대 행·특징·클래스)는 무엇이고, 범주형 특징은 어떻게 다루라고 권장하는가?

### Takeaway
클래스 한계는 v2·2.5·2.6이 10개이고 v3은 네이티브 160개다. 행 한계는 v2 10k, 2.5·2.6 50k(보고서·HF 카드) 또는 100k(docs), v3 1M이다. 범주형은 one-hot이나 스케일링 없이 원형 그대로 넘기라는 것이 공식 권고다. 17개 지역 분류는 v2·2.5·2.6에서 OvR이나 many-class 확장이 반드시 필요하다.

### Cited Findings
- **docs 기준 한계표:** v2는 10,000행·500특징·10클래스, 2.5와 2.6은 100,000행·2,000특징·10클래스, 3은 1,000,000행·2,000특징·160클래스(네이티브), 3.5는 1,000,000행·20,000특징(권장 6,000 이하)·160클래스다. 160개를 넘으면 many-class 확장을 쓴다. — [docs](https://docs.priorlabs.ai/models.md)
- **docs와 다른 수치:**
  - TabPFN-2.5 보고서 Table 1의 "recommended maximum sizes"는 50,000행·2,000특징이다. 행 한계는 "not strict"이고 약 160k×500까지 탐색했다. — [2.5 HTML](https://arxiv.org/html/2511.08667)
  - TabPFN-2.6 HF 카드: "Regression and classification tasks with ≤50 000 samples and ≤2000 features", "Performance can degrade when applied to >50000 data points". — [HF](https://huggingface.co/Prior-Labs/tabpfn_2_6)
  - 위 두 출처는 docs의 100,000행과 충돌한다.
- **TabPFN-3 보고서:**
  - 클래스: "a hard ceiling Cmax=160"(§2.2), 다중 클래스 decoder는 "to support up to 160 classes"(§3.2.2).
  - 특징: 추정기당 기본 "at most 200 input features"(§3.2.3).
  - 추론: 기본 8 estimators(§2.4.2).
  - 근거: [3 HTML](https://arxiv.org/html/2605.13986)
- **v2 Nature 논문:** 평가 범위는 10,000샘플·500특징·10클래스 이하다. 저자들은 이 범위를 넘어 확장된다는 증거로 받아들이지 말라고 했다. — [Hollmann](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
- **v2 범주형 처리:** 정수 매핑 후 z-정규화한다. 앙상블 구성원 일부가 범주 섞기나 one-hot을 내부적으로 적용한다. — [Hollmann](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML)
- **공식 사용 권고:** "Do not apply data scaling or one-hot encoding when feeding data to the model." FAQ도 one-hot을 "Not effective"로 분류한다. — [GitHub README](https://github.com/PriorLabs/TabPFN)
- **TabPFN-3 범주형:** 오픈소스 TabPFN-3는 "only supports numerical and categorical variables"(§3.1.3)이다. SCM prior에서 범주형 처리를 "reworked"했다고 한다(§2.5). 구체적인 인코딩 방식은 본문에 없다. — [3 HTML](https://arxiv.org/html/2605.13986)
- **10클래스 초과:** TabPFN Extensions의 `many_class`로 다룬다. "Handle multi-class classification problems that exceed TabPFN's built-in class limit." — [GitHub README](https://github.com/PriorLabs/TabPFN)
- **라이선스:** 2.5, 2.6, 3, 3.5 가중치는 비상업 라이선스다. v2는 Prior Labs License(Apache 2.0에 attribution 추가)다. — [GitHub README](https://github.com/PriorLabs/TabPFN); [docs](https://docs.priorlabs.ai/models.md)
- **기타 운영 정보:**
  - CPU 샘플 한계: v3 이상 5,000개, 이전 버전 1,000개. — [GitHub README](https://github.com/PriorLabs/TabPFN)
  - 크기 한계를 넘기려면 `ignore_pretraining_limits=True`를 쓰거나 서브샘플링한다. — [GitHub README](https://github.com/PriorLabs/TabPFN)
- **최신 버전:** TabPFN-3.5는 2026년 9월 기술보고서로 발표됐고, 현재 기본 모델이다. — [docs](https://docs.priorlabs.ai/models.md); [GitHub README](https://github.com/PriorLabs/TabPFN)

### Inferences
- 우리 설정을 버전별로 보면 다음과 같다.
  - v2.5/2.6: 17개 클래스가 한계(10개)를 넘으므로 OvR 사용이 정당하다. 23,800행 문맥은 50k와 100k 어느 기준으로도 범위 안이다.
  - v3: 한계 안이며, 네이티브 17클래스가 가능하다.
  - v2(후보로 넣는다면): 행과 클래스 모두 범위 밖이다.
- 위계형 업종 코드 3개는 one-hot 없이 범주형으로 표시해 넘기는 것이 공식 권고와 맞다. 다만 하위 코드가 상위 코드를 함의하는 위계 구조를 TabPFN이 어떻게 활용하는지는 문서에 없다. 좌표만으로 F1 0.997이라는 결과를 보면, 범주형의 기여는 경계 근처 소수 표본에 한정될 것이다.
- 3.5가 나왔으므로 "최신 TabPFN"이라고 쓰려면 3.5의 포함 여부를 결정하고 그 결정을 기록해야 한다.

### Gaps
- TabPFN-2.6 기술보고서는 찾지 못했다. 2.5와의 정량 비교와 정확한 출시일은 확인하지 못했다(docs에는 "Apr 2026"만 있다).
- v2, 2.5, 2.6의 n_estimators 기본값은 미확인이다.
- `categorical_features_indices` 같은 범주형 지정 API 이름은 이번에 읽은 페이지에서 확인하지 못했다.
- OvR로 분해한 TabPFN 확률을 어떻게 보정하고 집계하는지에 대한 공식 권고는 찾지 못했다.

## 핵심 질문 3: 좌표에는 어떤 수치 임베딩(periodic, piecewise-linear)이 맞고, 스케일과 주파수는 어떻게 정하라고 권장하는가?

### Takeaway
Gorishniy 2022는 특징별로 따로 적용하는 periodic 임베딩(PLR)과 PLE(quantile 또는 target-aware 구간)가 가장 좋다고 보고했다. 특징을 섞는 Fourier features는 오히려 나빴다. 주파수 스케일 σ는 가장 중요한 하이퍼파라미터다. 공식 권고는 작은 값부터 탐색하는 것이다(TPE 50–100회 기준 LogUniform[0.01, 1.0], 과제의 75%에서 최적값 0.5 미만). 다만 이 권고는 좌표 데이터가 아닌 일반 벤치마크에서 나온 것이다.

### Cited Findings
- **Periodic(Eq. 2):** 계수 c~N(0,σ)를 학습한다. k는 UniformInt[1,128]에서 튜닝하고, σ는 검증셋에서 튜닝한다. — [Gorishniy 2022](https://arxiv.org/html/2203.05556)
- **PLE(Eq. 1):** quantile 구간은 [2,256]에서 튜닝한다. target-aware 구간은 단일 특징 결정트리로 정한다(max leaves [2,256]). — [Gorishniy 2022](https://arxiv.org/html/2203.05556)
- **성능:** MLP-PLR의 평균 순위는 3.0±2.4로, GBDT를 포함한 전체에서 가장 좋았다(Table 6). — [Gorishniy 2022](https://arxiv.org/html/2203.05556)
- **Fourier features:** 특징을 섞는 원래 방식은 대부분의 데이터셋에서 일반 MLP보다 나빴다(Appendix D.2, Table 12). — [Gorishniy 2022](https://arxiv.org/html/2203.05556)
- **σ 권고:** "Prioritize testing smaller values, because they are safer." 과제의 약 25%는 0.03 미만, 50%는 0.05 미만, 75%는 0.5 미만에서 최적이었다. 탐색 범위는 LogUniform[0.01, 1.0](TPE 50–100회) 또는 [0.01, 10.0](연구용)이다. — [README](https://github.com/yandex-research/rtdl-num-embeddings/blob/main/package/README.md)
- **적용 대상:** 임베딩은 연속형 특징에만 적용하고 범주형에는 쓰지 않는다. — [README](https://github.com/yandex-research/rtdl-num-embeddings/blob/main/package/README.md)
- **PLE 구간 계산:** 트리 기반 구간은 `compute_bins`에 y와 tree_kwargs를 넘겨 만든다(예: min_samples_leaf 64, min_impurity_decrease 1e-4). — [README](https://github.com/yandex-research/rtdl-num-embeddings/blob/main/package/README.md)
- **FT-Transformer의 수치 토큰:** T=b+x·W, 즉 선형 임베딩(L)이다. 기본 전처리는 quantile transform이다. — [Gorishniy 2021](https://ar5iv.labs.arxiv.org/html/2106.11959)
- **TabPFN 쪽 입력 처리:** TabPFN-3는 열 단위 분포 임베딩 단계를 내장하고 있다(§2.1). TabPFN-2.5는 앙상블 구성원마다 quantile, robust scaling, standard scaling 같은 변환을 섞는다(§3). — [3 HTML](https://arxiv.org/html/2605.13986); [2.5 HTML](https://arxiv.org/html/2511.08667)
- **신경망의 smooth bias:** 신경망은 매끄러운 해를 선호한다(Fig. 3). 이는 저주파 편향과 연결되며, 저자들은 spectral bias(Rahaman et al.)를 인용한다. — [Grinsztajn](https://ar5iv.labs.arxiv.org/html/2207.08815)

### Inferences
- 좌표 → 지역 판정은 고주파 성분이 필요한 과제다. 경계에서 값이 끊기기 때문이다. 이 점에서 Grinsztajn이 말한 smooth bias를 periodic 임베딩으로 보완한다는 논리가 성립한다. 반면 README의 "작은 σ가 안전" 권고는 일반 벤치마크의 경험칙이라 우리 과제에 맞지 않을 수 있다. 검증셋으로 σ(또는 최대 주파수)를 넓게(예: 연구용 [0.01, 10]) 탐색하고, σ–성능 곡선을 보고해야 한다.
- σ의 단위는 입력 전처리에 달려 있다. 원좌표 도 단위와 표준화 좌표에서는 같은 σ가 전혀 다른 물리적 파장을 뜻한다. 파장을 km로 환산해 함께 보고하면 해석이 쉬워진다.
- 특징별 P/PLR은 경도와 위도를 따로 인코딩하므로, 경계에 필요한 상호작용은 backbone이 학습해야 한다. 우리 탐지기의 다중 스케일 sinusoidal 인코딩이 두 좌표를 섞는 구조라면 다음 ablation이 필요하다. (a) 특징별 PLR, (b) 혼합 Fourier, (c) target-aware PLE, (d) 원좌표만.
- TabPFN은 내부에 자체 입력 변환과 임베딩이 있다. 그래서 외부 sinusoidal 특징을 추가하면 특징 수가 늘어난다. 이것이 TabPFN의 prior 분포와 맞는지는 문헌에서 확인할 수 없다. 원좌표 대비 개선 여부를 직접 검증해야 한다.

### Gaps
- 지리 좌표 전용 위치 인코딩(예: Space2Vec, sphere2vec 계열)은 이번 10편 범위 밖이라 읽지 않았다.
- Gorishniy 2022 부록 E의 σ 탐색 분포와 Optuna 시행 횟수는 읽은 텍스트에 없었다. 실무 범위는 README로 대체했다.
- periodic 임베딩이 위치·좌표형 특징에서 특히 도움이 되는지 보여 주는 정량 근거는 찾지 못했다. CA 데이터에 위경도가 있다는 사실은 본문에서 확인하지 못했다.

## 핵심 질문 4: 선택적 분류는 어떻게 평가해야 하고(위험–커버리지, AURC, 고정 커버리지 위험), 평가 논문이 지적한 결함은 무엇인가? 공격 거부와 어려운 정상 표본 거부는 어떻게 상호작용하는가?

### Takeaway
선택적 분류는 커버리지와 선택적 위험의 위험–커버리지 곡선으로 평가하는 것이 기본이다(Geifman 2017). Traub 2024는 AURC가 소수의 고확신 오류에 과도하게 좌우되고 단조성과 해석 가능성을 위반한다고 보였고, 대체 지표로 P(오류 ∧ 수락)를 적분한 AUGRC를 제안했다. 고정 작동점 하나만 보고하는 것은 불충분하다. 위험 보장(SGR)은 i.i.d.를 가정하므로 공격이 섞인 모집단에서는 성립하지 않는다.

### Cited Findings
- **기본 정의:** 커버리지 φ=E[g], 선택적 위험 R=E[ℓg]/φ, 위험–커버리지 곡선. SGR은 목표 위험 r\*와 신뢰도 δ로 임계값을 고르고 이항 bound를 쓴다. — [Geifman 2017](https://ar5iv.labs.arxiv.org/html/1705.08500)
- **SR의 강점:** ImageNet에서 SR이 MC-dropout보다 분명히 나았다(Fig. 2c). 저자들은 이후 실험에 SR을 썼다. — [Geifman 2017](https://ar5iv.labs.arxiv.org/html/1705.08500)
- **SGR의 가정:** i.i.d. 표본을 가정한다. κ가 이상적이지 않으면 bound가 목표에서 멀어진다. — [Geifman 2017](https://ar5iv.labs.arxiv.org/html/1705.08500)
- **커버리지 보정:** 검증셋 g값의 백분위로 임계값을 정하고, Hoeffding 구간을 붙인다. CIFAR-10의 평균 커버리지 위반은 SR 11.98%, SelectiveNet 3.63%였다(Table 1). — [SelectiveNet](https://ar5iv.labs.arxiv.org/html/1901.09192)
- **높은 커버리지에서의 구분력:** SVHN에서 커버리지 0.95일 때 방법 간 차이가 통계적으로 구분되지 않았다(Table 3). — [SelectiveNet](https://ar5iv.labs.arxiv.org/html/1901.09192)
- **AURC의 결함:**
  - 선택적 위험의 평균이라 거부된 사례를 무시하고, 확신도 높은 오류에 지나친 가중치를 준다(Fig. 2a). R2와 R3을 위반한다. — [Traub](https://arxiv.org/html/2407.01032)
  - AUROC\_f는 분류기 성능을 무시한다. — [Traub](https://arxiv.org/html/2407.01032)
  - 고정 작동점은 전체 성능을 평가하지 못한다. — [Traub](https://arxiv.org/html/2407.01032)
- **AUGRC:** 일반화 위험 P(오류 ∧ 수락)의 적분이다. 닫힌 형태는 (1−AUROC\_f)·acc·(1−acc)+½(1−acc)²이다. AURC 대신 쓰면 6개 데이터셋 중 5개에서 상위 3개 CSF가 바뀐다. — [Traub Eq. 6–7, Fig. 3](https://arxiv.org/html/2407.01032)
- **AURC를 왜곡하는 오류:** 몇 개의 고확신 오류가 AURC 순위를 바꿨고, 이 오류들은 레이블 모호성이나 레이블 오류인 경우가 많았다. — [Traub Fig. 4](https://arxiv.org/html/2407.01032)
- **Traub의 통계 처리:** bootstrap 500회, Wilcoxon, Holm 보정. 분포 이동(새 클래스, 하위 클래스, corruption) 조건에서도 평가했다. — [Traub](https://arxiv.org/html/2407.01032)

### Inferences
- **우리 평가 설계 제안 (추론):**
  1. **같은 커버리지에서 비교:** 정상 테스트에서 위험–커버리지 곡선을 그린다. 거부 점수는 (a) 우리 탐지기 점수, (b) 고정 TabPFN v3의 SR(최대 확률), (c) 무작위 거부, (d) 오라클(오분류만 거부)이다. 비교 지표는 AUGRC, 커버리지 0.90·0.95·0.99에서의 선택적 위험, 일반화 위험이다.
  2. **정상과 공격이 섞인 모집단:** 일반화 위험을 쓰면 "수락된 적대적 오분류"가 실패로 자연스럽게 들어간다. 그래서 공격 탐지와 선택적 분류를 한 축에서 평가할 수 있다.
  3. **거부 내역 분해:** 2×2(정상/공격 × 정분류/오분류) 표에 수락과 거부 건수를 나눠 보고한다.
- **"통과 표본 F1 0.886–0.900 대 탐지기 없음 0.9905" 해석 (추론):** 이 차이에는 두 가지 메커니즘이 섞여 있을 수 있다. (i) 정상 표본 중 정분류된 것을 과도하게 거부한 경우, (ii) 거부되지 않은 적대적 오분류가 통과 집합에 남은 경우다. 정상 오류율이 약 1% 미만이므로, 95% 유지 조건에서 오라클 거부는 정상 오류를 모두 제거할 수 있다. 무작위 거부는 오류율을 바꾸지 않는다. 탐지기가 무작위보다 나쁘다면, 탐지기 점수가 "분류가 쉬운 정상 표본"과 상관돼 있다는 신호다. 위 2×2 분해가 있어야 두 메커니즘을 구분할 수 있다.
- **공격 거부와 어려운 정상 표본 거부의 상호작용 (추론):** 공격 탐지기는 분포 밖 정도를 보고, SR은 분류 난이도를 본다. 둘은 서로 다른 신호다. 경계 근처의 정상 표본은 SR로는 거부돼야 하지만, 공격 탐지기에는 정상으로 보일 수 있다. 반대로 경계에서 먼 희귀 좌표(섬 지역 등)는 탐지기에는 이상으로 보이지만 분류는 쉽다. 그러므로 단일 점수 하나로 "95% 유지"를 맞추면 두 목적이 서로 거부 예산을 빼앗는다. 대안은 두 점수를 결합하거나 순차 규칙을 쓰는 것이고, 각 경우를 같은 커버리지에서 AUGRC로 비교해야 한다.
- SGR 방식의 위험 보장은 정상 i.i.d. 조건에서만 주장하고, 공격 조건에는 경험적 위험만 보고해야 한다.
- Traub이 지적한 "레이블 오류가 고확신 오류를 만든다"는 현상은, 우리 데이터에서 경계 근처의 좌표·레이블 불일치(행정코드 개편 등)가 AURC를 왜곡할 수 있다는 경고로 읽을 수 있다.

### Gaps
- 적대적 입력이 섞였을 때의 선택적 분류 평가(적응형 공격이 확신도 높은 오답을 노리는 경우)와 관련해서는 이번 범위에서 원문을 읽은 논문이 없다. CCAT 등은 읽지 않았다.
- Chow 1970의 최적 거부 규칙 원문은 읽지 않았다.
- AUGRC의 신뢰구간 계산법(표본 bootstrap 외에 다른 방법)이나 partial AUGRC의 정확한 정의식은 읽은 범위에서 세부를 확인하지 못했다.
- 이전 실험의 "통과 표본 F1"이 어떤 모집단(정상만인지, 정상+공격인지)에서 계산됐는지는 이 노트의 범위 밖이라 확인하지 않았다.
