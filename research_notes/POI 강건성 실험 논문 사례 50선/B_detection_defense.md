# B. 적대적 예제 탐지·방어 논문 사례 10선 (B1–B10): 탐지 주장은 어떻게 세워졌고 어떻게 깨졌나

작성일 2026-11-26. 이 노트의 모든 수치는 이번 세션에 실제로 열람한 1차 문헌 페이지(arXiv HTML, ar5iv, arXiv 초록, 저자 저장소)에서 확인한 것만 적었다. 열람 과정은 WebFetch의 자동 추출을 거쳤으므로, 논문 본문에 인용하기 전에 PDF 원문과 한 번 더 대조해야 한다. 확인하지 못한 항목은 `미확인`으로 표시했다. 각 사례의 "POI 함의"는 문헌에서 끌어낸 추론이며, 해당 질문 절의 Inferences에 B번호로 모아 두었다.

---

## 사례 B1–B10: 구조화된 사례 분석

### Takeaway
10편 모두에서 같은 결론이 나온다. 공격자가 탐지기를 모르는 조건(oblivious)에서 얻은 높은 AUC나 탐지율은, 탐지기를 아는 적응형 공격이 나오면 대부분 무너졌다(B2, B4, B5, B6). 정형·트리 계열 논문(B1, B8, B9, B10)은 처음부터 적응형 탐지 평가를 하지 않았다. 특히 우리가 기준선으로 쓰는 URE(B1)는 원래 **탐지기가 아니라 강건 분류 방법**이고, 원논문은 수치형 특징을 10개 구간으로 나눠 썼다.

### Cited Findings

#### B1. URE: Universal Robust Embeddings (우리 기준선)
- **서지:** "Transferable Adversarial Robustness for Categorical Data via Universal Robust Embeddings". 저자는 Klim Kireev, Maksym Andriushchenko, Carmela Troncoso, Nicolas Flammarion(EPFL)이고 NeurIPS 2023 본 트랙 논문이다. — [arXiv HTML](https://arxiv.org/html/2306.04064), [NeurIPS proceedings](https://papers.neurips.cc/paper_files/paper/2023/hash/22a25fc3da528794d52664dacc7bd470-Abstract-Conference.html)
  - **저자 정정:** 과제 설명에 적힌 "Kireev, Kulynych, Troncoso"는 NDSS 2023 비용 인지 논문의 저자 구성이다. URE 논문의 공저자는 Andriushchenko와 Flammarion이다. — [arXiv HTML](https://arxiv.org/html/2306.04064)
- **데이터셋:** 모두 범주형과 수치형이 섞여 있다. 랜덤 언더샘플링으로 클래스 균형을 맞췄고, **수치형 특징은 10개 구간으로 binning**했다. — [arXiv HTML](https://arxiv.org/html/2306.04064)
  - IEEECIS(사기 탐지, 약 60만 건)
  - BAF(계좌 개설 사기, 약 100만 건)
  - Credit(모의 카드 거래, 약 2천만 행)
- **위협 모델:** 범주형 특징마다 비용 행렬 C_i를 두고, 불가능한 변경은 비용 ∞로 처리한다. 비용은 특징 간에 더해지며, 공격자는 금전 예산 ε 안에서 한 클래스(사기 → 정상)만 노린다. 평가 공격은 Kireev et al.(2022)의 그래프 탐색 공격이며, 저자들은 모델에 독립적이라고 설명한다. **공격이 임베딩 방어에 적응하는지는 논문에 서술되지 않았다.** — [arXiv HTML](https://arxiv.org/html/2306.04064)
- **메커니즘:** 네 단계로 이루어진다. — [arXiv HTML](https://arxiv.org/html/2306.04064)
  1. Cat-PGD: one-hot의 볼록 껍질로 완화하고, Dykstra 투영을 쓴다.
  2. TabNet 첫 층 임베딩 Q를 이중수준 교대 최소화로 학습한다(Alg. 2, 내부 PGD 20 step).
  3. 거리가 가까운 임베딩을 백분위 임계값 τ로 군집화해 평균으로 병합한다(Alg. 3).
  4. 병합된 임베딩 위에서 RF, LightGBM, 부스팅 스텀프(GBS), CatBoost를 일반 학습한다.
- **탐지 여부:** 논문에 적대적 예제 **탐지는 없다.** 강건 분류만 다룬다. — [arXiv HTML](https://arxiv.org/html/2306.04064)
- **평가 지표:** clean accuracy, robust accuracy, 학습·병합 시간이다. 예측을 바꾸지 못한 공격을 어떻게 집계했는지는 서술되지 않았다. — [arXiv HTML](https://arxiv.org/html/2306.04064)
- **주요 그림·표:** — [arXiv HTML](https://arxiv.org/html/2306.04064)
  - Fig. 1: ε별 TabNet 비용 인지 적대 학습의 clean/robust 정확도. 본문에 정확한 값이 없어 `미확인`이다.
  - Table 1: 트리 모델별 URE 적용 여부와 기준선(Chen 2019, Wang 2020)에 따른 clean/robust 정확도.
  - Table 2: 학습 시간.
  - 부록 Table 4: 병합 임계값 τ의 효과. BAF·GBS에서 robust는 τ=0의 48.3에서 τ=0.15의 70.9로 오르고, clean은 74.9에서 71.6으로 떨어진다.
- **핵심 수치(Table 1):** — [arXiv HTML](https://arxiv.org/html/2306.04064)

  | 모델·데이터 | robust (URE 전 → 후) | clean (URE 전 → 후) |
  |---|---|---|
  | RF·IEEECIS | 48.0 → 81.0 | 83.6 → 81.0 |
  | RF·BAF | 42.8 → 65.8 | 72.3 → 65.8 |
  | RF·Credit | 55.2 → 66.7 | 78.0 → 73.4 |
  | LGBM·IEEECIS | 53.9 → 78.5 | 81.2 → 79.3 |

  - RF-R 같은 일부 항목은 clean과 robust 값이 같다(예: 81.0/81.0). 논문은 이를 설명하지 않는다.
- **저자가 밝힌 한계:** — [arXiv HTML](https://arxiv.org/html/2306.04064)
  - 비용 모델이 틀릴 가능성은 다루지 않는다.
  - 데이터가 아주 작거나 아주 크면 적용 범위 밖이다.
  - 큰 ε에서 catastrophic overfitting이 생겨 epoch 수를 줄였다.
- **후속 적응형 검증:** 이번 조사에서 찾지 못했다(`미확인`).

#### B2. Carlini & Wagner 2017: 탐지기 10종 우회
- **서지:** "Adversarial Examples Are Not Easily Detected: Bypassing Ten Detection Methods". 저자는 Nicholas Carlini, David Wagner이고 AISec'17(ACM CCS 워크숍)에 실렸다. DOI는 10.1145/3128572.3140444이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.07263)
- **데이터셋:** MNIST(CNN 99.4%)와 CIFAR-10(ResNet 91.5%). — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.07263)
- **위협 모델(§2.3):** 세 단계로 나누고, 앞 단계가 통과할 때만 다음 단계가 의미를 가진다(§2.7). — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.07263)
  - zero-knowledge: 탐지기의 존재를 모른다.
  - perfect-knowledge: 탐지기의 구조와 파라미터를 알고, 분류기와 탐지기를 동시에 회피한다.
  - limited-knowledge: 구조와 학습법은 알지만 학습된 탐지기는 모른다. 대리 모델로 전이 공격을 한다.
- **공격한 탐지기:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.07263)
  - 2차 분류기형: Grosse 재학습, Gong, Metzen
  - PCA형: Hendrycks & Gimpel, Bhagoji, Li
  - 분포형: Grosse MMD, Feinman KDE
  - 정규화형: Feinman dropout, Li mean blur
- **결합 공격:** Gong 탐지기에서는 탐지기 logit으로 N+1번째 클래스를 만든 결합 모델 G(x)를 C&W L2로 공격했다. Feinman dropout에서는 K개의 고정 dropout 네트워크에 대한 손실을 평균했다. KDE에서는 저우도에 벌점을 주는 항을 손실에 더했다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.07263)
- **핵심 수치:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.07263)

  | 탐지기 | zero-knowledge 결과 | perfect-knowledge 등 이후 결과 |
  |---|---|---|
  | Grosse(MNIST) | 탐지 98.5% | 공격 성공 100%, 평균 L2 왜곡 2.05 → 2.26 |
  | Gong(MNIST) | 탐지 98% | 성공 100%, 평균 왜곡 2.31 |
  | Grosse/Gong(CIFAR) | 70%를 탐지하려면 FPR 40% 필요 | — |
  | Metzen(CIFAR) | TPR 81% @ FPR 28% | 왜곡 0.169 → 0.227 |
  | Feinman KDE(CIFAR) | 적대 예제의 KDE 우도가 원본보다 높은 경우가 80% | — |
  | Feinman dropout(MNIST) | C&W 예제 75% 탐지(CIFAR는 95%) | 앙상블 손실로 성공 98%, 왜곡 2.05 → 3.68 |
  | Feinman dropout(CIFAR) | — | 왜곡 1.1(약 5배) |

  - 저자들은 Feinman dropout을 "the only defense we evaluate that is not completely broken"이라고 평가했다.
- **그림:** Fig. 1은 방어별 적대 예제 예시, Fig. 2는 MNIST PCA 성분 점수(테두리 픽셀 효과), Fig. 3은 PCA 차원 K에 따른 평균 왜곡이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.07263)
- **권고(§7.2):** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.07263)
  - 강한 공격을 쓴다.
  - 분류기와 탐지기를 결합한 미분 가능한 손실로 white-box 공격을 시도한다.
  - TPR과 FPR을 함께 보고하고, 최소한 **FPR 1%에서의 TPR**을 낸다. ROC 곡선이면 더 좋다.
  - MNIST 외의 데이터로도 평가한다.
  - 코드를 공개한다. 10편 중 7편은 공개하지 않았다.
- **성공 정의:** 표적 공격이므로, 지정한 표적 클래스로 분류되면서 동시에 탐지를 회피해야 성공이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.07263)

#### B3. Tramèr 2022: 탐지는 분류만큼 어렵다
- **서지:** "Detecting Adversarial Examples Is (Nearly) As Hard As Classifying Them". 저자는 Florian Tramèr이고 ICML 2022(Long Talk) 논문이다. arXiv 2107.11630이다. — [arXiv abs](https://arxiv.org/abs/2107.11630)
- **정리 4(탐지기 → 비효율 분류기):** 깨끗한 위험이 α이고 거리 ε에서 탐지 포함 강건 위험이 β인 탐지기가 있으면, 깨끗한 위험 ≤ α이고 ε/2에서 강건 위험 ≤ β인 분류기를 만들 수 있다. 구성 방식은 다음과 같다. — [arXiv HTML v2](https://arxiv.org/html/2107.11630v2)
  - 탐지기가 입력을 기각하면, ε/2 안에서 기각되지 않는 점을 찾아 그 레이블을 쓴다.
  - 그런 점이 없으면 무작위 레이블을 낸다.
- **정리 5(분류기 → 비효율 탐지기):** ε/2에서 강건 위험이 β인 분류기가 있으면, 깨끗한 위험 ≤ β이고 ε에서 탐지 포함 강건 위험 ≤ β인 탐지기를 만들 수 있다. ε/2 안에 다르게 분류되는 점이 하나라도 있으면 기각하는 방식이다. 이 탐지기의 깨끗한 정확도는 분류기의 강건 정확도와 같다. — [arXiv HTML v2](https://arxiv.org/html/2107.11630v2)
- **정의:** — [arXiv HTML v2](https://arxiv.org/html/2107.11630v2)
  - Def. 1: 깨끗한 입력을 기각하면 오류로 센다.
  - Def. 3(탐지 포함 강건 위험): 깨끗한 x는 정답으로 분류돼야 한다. 섭동된 x̂는 기각되거나 정답으로 분류되면 오류가 아니다.
  - Eq. (4): 고정 임계값에서 R_adv-det^ε ≤ FPR + FNR + R(f_det). 저자는 이 상한이 비관적이라고 밝힌다.
- **Table 1(기존 탐지 주장 점검):** 자동 추출 결과 16행이었다. Raghuram 2021과 Ma & Liu 2019가 두 번씩 나와 서로 다른 방어는 14개다. "주장된 1−R_adv-det"이 "ε/2에서 SOTA 분류기 강건 정확도"를 넘으면 의심 사례로 표시된다. — [arXiv HTML v2](https://arxiv.org/html/2107.11630v2)

  | 방어 | 데이터 | 노름·ε | 주장 하한 | SOTA (ε/2) |
  |---|---|---|---|---|
  | Grosse 2017 | MNIST | ℓ∞ 0.5 | ≥98% | 94% |
  | Ma et al. 2018 (LID) | MNIST | ℓ2 4.2 | ≥99% | 72% |
  | Feinman 2017 | CIFAR-10 | ℓ2 2.7 | ≥43% | 36% |
  | Lee et al. 2018 | CIFAR-10 | ℓ∞ 20/255 | ≥81% | 59% |
  | Xu et al. 2018 | ImageNet | ℓ2 1.0 | ≥67% | 54% |
  | Roth 2019 | CIFAR-10 | ℓ∞ 8/255 | ≥66% | 79% (비의심) |
  | Jha 2019 | ImageNet | ℓ∞ 2/255 | ≥30% | 55% (비의심) |

- **개수 불일치:** 초록은 "13개 탐지 방어 중 11개"라고 적는다. 반면 HTML v2 표를 자동으로 세면 14개 중 12개가 의심 사례로 나온다. PDF 대조가 필요하다. — [arXiv abs](https://arxiv.org/abs/2107.11630); [arXiv HTML v2](https://arxiv.org/html/2107.11630v2)
- **Table 2(인증 결과로 본 정합성):** CIFAR-10에서 Zhang et al.(2020a)의 인증 강건 정확도는 4/255에서 39%다. 정리 5에 따르면 이는 8/255에서 39%인 탐지기를 함의한다. 실제로 Sheikholeslami et al.(2021)의 인증 탐지기는 37%였다. — [arXiv HTML v2](https://arxiv.org/html/2107.11630v2)
- **권고:** — [arXiv HTML v2](https://arxiv.org/html/2107.11630v2)
  - R_adv-det^ε를 보고해서 강건 분류기와 직접 비교할 수 있게 한다.
  - **AUC 하나만으로는 유용한 강건 위험 상한을 얻을 수 없다.** FPR/FNR 쌍이나 ROC를 보고한다.
  - 특정 ε을 명시한다.
  - 적응형 공격으로 평가한다. 약한 적응형 공격도 오해를 낳는다.
- **"무해한 섭동":** 본문에서 따로 논의하지 않는다. 다만 Def. 3에 따르면, 예측을 바꾸지 않는 섭동 입력은 기각되든 통과하든 오류가 아니다. — [arXiv HTML v2](https://arxiv.org/html/2107.11630v2)

#### B4. MagNet (Meng & Chen, CCS 2017)과 이를 깬 Carlini & Wagner(arXiv 1711.08478)
- **서지 1:** "MagNet: a Two-Pronged Defense against Adversarial Examples". 저자는 Dongyu Meng, Hao Chen이고 ACM CCS '17이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.09064)
- **서지 2:** "MagNet and 'Efficient Defenses Against Adversarial Attacks' are Not Robust to Adversarial Examples". 저자는 Carlini, Wagner이고 arXiv 1711.08478(short paper)이다. 열람한 페이지에 게재처는 표기되지 않았다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1711.08478)
- **데이터셋:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.09064)
  - MNIST: 학습 55,000 / 검증 5,000 / 테스트 1,000, 분류기 99.4%
  - CIFAR-10: 학습 45,000 / 검증 5,000 / 테스트 10,000, 분류기 90.6%
- **위협 모델(MagNet):** 공격자는 항상 분류기를 안다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.09064)
  - blackbox: 방어 파라미터를 모른다.
  - graybox: 방어의 구조·하이퍼파라미터·학습 데이터는 알지만 파라미터는 모른다.
  - whitebox: 방어 파라미터까지 안다.
  - 저자들은 whitebox 방어를 제시하지 않았다. whitebox에서 성능이 "degraded sharply"였다고 스스로 적었다.
- **메커니즘:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.09064)
  - 탐지기 1: 오토인코더 **재구성 오차**. MNIST는 L1과 L2 두 개, CIFAR는 L1을 쓴다.
  - 탐지기 2: 입력과 재구성 입력에 대한 softmax의 Jensen-Shannon 발산. 온도 T=10과 40을 쓴다.
  - reformer: 오토인코더로 입력을 매니폴드 쪽으로 끌어당긴다.
  - graybox 대비: 오토인코더 8개를 다양성 정규화(α=0.2)로 학습하고, 시험 시 무작위로 하나를 고른다.
- **임계값:** 정상 검증셋의 FPR 목표로 정한다. MNIST는 0.001 이하, CIFAR는 재구성 0.005, 발산 0.01이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.09064)
- **평가 방식:** 전체 파이프라인의 분류 정확도를 본다. 정상 입력에서 MNIST는 99.4 → 99.1, CIFAR는 90.6 → 86.8로 떨어졌다. 탐지율은 따로 보고하지 않았다. 탐지된 예제를 정확도에서 어떻게 집계했는지는 `미확인`이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.09064)
- **주요 표(방어 없음 → 방어 적용 정확도):** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1705.09064)
  - Table 6a(MNIST): FGSM ε=0.005에서 96.8% → 100.0%, Carlini L2에서 0.0% → 99.5%, L0에서 0.0% → 92.0%.
  - Table 6b(CIFAR): Carlini L2에서 0.0% → 93.7%, L∞에서 0.0% → 83.0%, Iterative L2 ε=0.25에서 18.4% → 76.3%.
  - Table 7(CIFAR graybox): 공격에 쓴 오토인코더와 시험에 쓴 오토인코더가 같으면(대각) 0.0–0.1%, 다르면 약 90.5–94.1%, 무작위 선택이면 80.3–81.7%.
  - Fig. 5: CIFAR에서 Carlini L2의 confidence를 바꿔 보면, 중간 confidence에서 정확도가 "dip"한다.
- **우회 결과(1711.08478):** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1711.08478)
  - graybox 조건에서, 공격자가 자체 오토인코더 32개를 대리 모델로 학습했다(방어자는 16개).
  - 목적함수는 ‖x′−x‖² + c·ℓ_c + d·ℓ_d로, reformer 손실과 detector 손실을 모두 더했다.
  - 공격자 쪽 탐지 임계값을 검증셋 1%로 방어자(0.1%)보다 엄격하게 잡았고, κ=1, 반복 10,000회를 썼다.
  - 결과(Table 1): MNIST 성공 99%(L2 1.64 → 2.25), CIFAR-10 성공 100%(0.30 → 0.45).
  - APE-GAN의 경우, 생성기가 원본에서 오히려 더 멀어지게 만들었다. 원본과 재구성의 평균 거리 5.8이 원본과 적대 예제의 거리 4.3보다 컸다.
- **교훈:** 재구성 기반 탐지기와 reformer는 우회될 수 있고, 입력을 원본에서 더 멀어지게 할 수도 있다. graybox 주장을 하려면 방어의 로컬 사본으로 공격을 생성해야 한다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1711.08478)

#### B5. Feature Squeezing (Xu, Evans, Qi, NDSS 2018)
- **서지:** "Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks". 저자는 Weilin Xu, David Evans, Yanjun Qi이고 NDSS 2018이다. — [arXiv abs](https://arxiv.org/abs/1704.01155); [저장소 인용](https://github.com/mzweilin/EvadeML-Zoo)
- **본문 열람 실패:** ar5iv 변환본은 비어 있었고, NDSS·arXiv PDF는 텍스트를 추출할 수 없었다. 따라서 본문의 표·그림 번호와 데이터셋별 탐지율, ROC-AUC는 `미확인`이다. 아래는 초록, 공식 재현 문서, 후속 논문으로 확인한 내용이다.
- **메커니즘:** 색 비트 깊이 축소와 공간 평활화로 입력을 "압축"한 뒤, 원본 예측과 압축본 예측을 비교한다. 여러 squeezer는 joint detection framework로 결합한다. — [arXiv abs](https://arxiv.org/abs/1704.01155)
  - 결합 규칙은 여러 squeezer의 L1 차이 중 최댓값이다. — [Sharma & Chen](https://ar5iv.labs.arxiv.org/html/1803.09868)
  - MNIST: 1-bit 깊이 + 2×2 median.
  - CIFAR-10: 5-bit 깊이 + 2×2 median + non-local means(13×13 창, 3×3 패치, 대역폭 2).
- **임계값:** 정상 입력의 FPR이 5% 이하가 되도록 정한다. — [Sharma & Chen](https://ar5iv.labs.arxiv.org/html/1803.09868)
  - 공식 재현 문서의 탐지 명령도 MNIST, CIFAR, ImageNet 모두 `fpr=0.05`다. — [Reproduce_FeatureSqueezing.md](https://github.com/mzweilin/EvadeML-Zoo/blob/master/Reproduce_FeatureSqueezing.md)
- **적응형 공격 실험:** 재현 문서 Section 9에 MNIST 적응형 공격 설정이 있다(`detector_threshold=0.002915`). 이 실험의 수치 결과는 `미확인`이다. — [Reproduce_FeatureSqueezing.md](https://github.com/mzweilin/EvadeML-Zoo/blob/master/Reproduce_FeatureSqueezing.md)
- **Tramèr 2022의 점검:** Table 1에서 "Xu et al. (2018)"은 ImageNet ℓ2 ε=1.0에서 주장 하한 ≥67%, ε/2에서 SOTA 54%로 의심 사례에 해당한다. — [Tramèr HTML v2](https://arxiv.org/html/2107.11630v2)
- **후속 우회 1: Sharma & Chen 2018.** "Bypassing Feature Squeezing by Increasing Adversary Strength"(arXiv 1803.09868). 원 논문과 같은 설정·임계값을 재현한 뒤 공격 강도만 높였다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1803.09868)
  - MNIST에서 C&W는 κ=10일 때 비표적 성공률 0%였지만, κ=40에서 비표적/Next/LL 87%/97%/100%가 됐다. EAD는 κ=40에서 97%/100%/100%였다.
  - CIFAR-10에서는 C&W와 EAD 모두 κ=70에서 100%/100%/100%였고, I-FGSM은 100%였다.
  - 공격은 분류기를 대상으로 생성했다. 공격자가 squeezer를 알고 설계했는지는 페이지에 명시되지 않았다.
- **후속 우회 2: He et al. 2017.** "Adversarial Example Defenses: Ensembles of Weak Defenses are not Strong"(arXiv 1706.04701). 저자는 He, Wei, Chen, Carlini, Song이다. 결합형 방어 3종의 각 구성요소와 결합체 모두에서, 적응형 공격자가 낮은 왜곡의 적대 예제를 만들었다고 초록에 적었다. — [arXiv abs](https://arxiv.org/abs/1706.04701)
  - 초록에는 Feature Squeezing이라는 이름과 수치가 나오지 않는다. 이 논문이 Feature Squeezing을 다루는지, 결과가 몇인지는 `미확인`이다.

#### B6. LID (Ma et al., ICLR 2018)와 이후 비판
- **서지:** "Characterizing Adversarial Subspaces Using Local Intrinsic Dimensionality". 저자는 Xingjun Ma, Bo Li, Yisen Wang, Sarah M. Erfani, Sudanthi Wijewickrema, Grant Schoenebeck, Dawn Song, Michael E. Houle, James Bailey이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1801.02613)
  - ICLR 2018 게재 여부는 Athalye et al.이 이 논문을 "ICLR 2018 accepted defenses"로 분석한 것으로 간접 확인했다. — [Athalye ar5iv](https://ar5iv.labs.arxiv.org/html/1802.00420)
- **데이터셋과 모델:** MNIST(99.29%), CIFAR-10(84.56%), SVHN(92.18%). 모델은 일부러 튜닝하지 않았다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1801.02613)
- **메커니즘:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1801.02613)
  - 정상 미니배치(크기 100)에서 k-NN MLE로 층별 LID를 추정한다. k는 MNIST와 CIFAR에서 20, SVHN에서 30이다.
  - 층별 LID를 특징으로 로지스틱 회귀 탐지기를 학습한다.
  - 학습 데이터에서 **같은 크기의 노이즈를 더한 예제는 음성(정상)**으로 둔다.
- **필터링:** 오분류된 정상 이미지는 제외하고, 남은 것을 80/20으로 나눴다. 실패한 공격을 걸렀는지는 서술되지 않았다. Table 4를 보면 Opt 공격 후 MNIST 정확도가 3.92%로, 실패한 예제가 일부 남아 있었다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1801.02613)
- **평가 방식:** 탐지 AUC를 쓰고, 공격별로 탐지기를 학습했다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1801.02613)
  - Table 1: LID는 15개 셀 모두에서 KD, BU, KD+BU보다 AUC가 높았다. 예를 들어 Opt 공격에서 MNIST 99.24, CIFAR 98.94, SVHN 97.60이었다.
  - Table 2(CIFAR, FGM으로 학습 → 다른 공격으로 시험): LID는 BIM-b 91.61, Opt 93.32였다. BU는 BIM-b에서 2.65로 무너졌다.
  - Table 4: Opt MNIST의 평균 L2 섭동은 4.21이었다. Tramèr Table 1의 Ma et al. ε=4.2와 수치가 일치한다.
- **저자 자체 적응형 공격(Table 3):** 거리 + α(분류 손실 + LID 손실)을 최소화했다. 실패율은 다음과 같았다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1801.02613)
  - 전 층 LID를 쓸 때: 세 데이터셋 모두 100%
  - softmax 직전 층만 쓸 때: MNIST 100%, CIFAR 95.7%, SVHN 97.2%
- **후속 비판 1: Athalye, Carlini, Wagner 2018.** "Obfuscated Gradients Give a False Sense of Security". 저자들은 위 적응형 공격의 실패를 경사하강이 막힌 탓으로 해석했다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1802.00420)
  - 탐지기를 모르는 고신뢰 C&W(ℓ∞, ε=0.015)로 공격하자 정확도는 약 2%가 됐다.
  - 이때 **LID는 적대 예제의 97%를 정상으로 판정**했고, 정상 테스트 데이터는 98%를 정상으로 판정했다.
  - Table 1의 Ma et al. 항목은 CIFAR-10, ℓ∞ 0.031, 정확도 5%다.
- **후속 비판 2: Lu, Chen, Yu 2018.** "On the Limitation of Local Intrinsic Dimensionality for Characterizing the Subspaces of Adversarial Examples"(arXiv 1803.09638). 같은 공격과 같은 confidence로 학습한 경우에도 결과가 나빴다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1803.09638)
  - CIFAR C&W에서 κ=0일 때 AUC 99.05%, 탐지율 89.17%였지만, κ=20에서 AUC 83.24%, 탐지율 43.18%로 떨어졌다.
  - EAD(EN)에서는 κ=0에서도 AUC 82.22%, 탐지율 42.92%였다.
  - 여러 κ를 섞어 학습하면 오히려 나빠졌다. 탐지율은 45% 미만, AUC는 85% 미만이었다.
  - 전이 공격에서 CIFAR C&W 탐지율은 1.01%(κ=0)에서 17.70%(κ=40) 사이였다.

#### B7. Mahalanobis (Lee et al., NeurIPS 2018)
- **서지:** "A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks". 저자는 Kimin Lee, Kibok Lee, Honglak Lee, Jinwoo Shin이고 NeurIPS(NIPS) 2018이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1807.03888)
- **데이터셋과 모델:** 적대 탐지는 CIFAR-10, CIFAR-100, SVHN에서 DenseNet-100과 ResNet-34로 했다. 부록에 ImageNet ResNet 실험이 있다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1807.03888)
- **메커니즘:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1807.03888)
  - 층별 특징에 공분산을 공유하는 클래스 조건부 가우시안을 맞춘다. 점수는 M(x) = max_c −(f−μ_c)ᵀΣ⁻¹(f−μ_c)이다.
  - 점수를 높이는 방향으로 입력에 작은 전처리 섭동을 준다.
  - 층별 점수는 로지스틱 회귀 가중치로 앙상블한다.
- **탐지기 학습:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1807.03888)
  - **테스트 샘플의 10%를 무작위로 골라** 로지스틱 회귀를 학습하고, 나머지로 평가했다.
  - 학습 데이터는 적대 예제, 정상 입력, 노이즈 입력(음성)으로 구성했다.
  - "unknown attack" 설정에서는 FGSM으로 학습하고 BIM, DeepFool, CW로 시험했다.
  - 성공한 적대 예제만 남겼는지는 `미확인`이다.
- **평가 지표:** TNR@TPR95%, AUROC, 탐지 정확도, AUPR. 적대 탐지 표는 AUROC를 쓴다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1807.03888)
- **주요 표:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1807.03888)
  - Table 3(known, DenseNet CIFAR-10, FGSM/BIM/DeepFool/CW 순): 제안법 99.94/99.78/83.41/87.31, LID 98.20/99.74/85.14/80.05, KD+PU 85.96/96.80/68.05/58.72. DeepFool에서는 LID(85.14)가 제안법(83.41)보다 높았다.
  - Table 3(unknown, FGSM으로 학습): 제안법 BIM/DeepFool/CW 99.51/83.42/87.95, LID 94.55/70.86/71.50.
  - Table 1(OOD 절제 실험): 기본 Mahalanobis의 TNR은 54.51이었고, 특징 앙상블과 전처리를 더하면 96.42가 됐다.
- **적응형 평가:** 부록 E의 "garbage image" white-box 공격은 Mahalanobis 항만 겨냥한다. 전처리와 앙상블을 포함한 전체 파이프라인을 겨냥한 적응형 공격은 없다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1807.03888)
- **후속 점검:**
  - Tramèr 2022 Table 1의 "Lee et al. (2018)"은 CIFAR-10 ℓ∞ 20/255에서 주장 하한 ≥81%, SOTA 59%로 의심 사례다. 이 항목이 Mahalanobis 논문이라는 것은 저자명과 연도로 추정했다. — [Tramèr HTML v2](https://arxiv.org/html/2107.11630v2)
  - Joe et al.(arXiv 2012.03483) Table 2는 Mahalanobis 탐지기([43]=Lee et al. 2018)에 적응형 white-box PGD를 적용했다. CIFAR-10 ℓ∞ 0.03 표적 공격에서 ASR 0.98, EROC 0.06이었고, worst case에서는 ASR 1.00, EROC 0.00이었다. 다만 원표가 깨져 있어 열 대응은 근사치다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2012.03483)
  - **인용 주의:** 같은 논문 §4.1의 "Mahalanobis distance based detector is still vulnerable in adaptive whitebox attack model"([66]=Tramèr et al. 2020, "On adaptive attacks")은 [57], 즉 **Pang et al. 2020(Max-Mahalanobis center loss)을 가리킨다.** Lee et al. 2018을 깬 근거로 인용하면 안 된다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2012.03483)

#### B8. Kantchelian, Tygar, Joseph: 트리 앙상블 회피와 강화
- **서지:** "Evasion and Hardening of Tree Ensemble Classifiers". 저자는 Alex Kantchelian, J. D. Tygar, Anthony D. Joseph(UC Berkeley)이고 arXiv 1509.07892이다. ICML 2016이라는 게재처는 과제 설명에 따른 것이며, 열람 페이지에는 표기되지 않았다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1509.07892)
- **데이터셋:** MNIST "2 vs 6" 이진 과제(학습 11,876 / 테스트 1,990, 784 특징). 평가는 모든 모델이 정분류한 테스트 100개로 했다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1509.07892)
- **공격:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1509.07892)
  - 최적(정확) 회피: 혼합정수선형계획(MILP)으로 L0(특징별 비용 포함), L1, L2, L∞를 다룬다. **상호배타적 이진 특징 같은 추가 제약도 인코딩할 수 있다.**
  - 근사 회피: symbolic prediction과 좌표하강을 결합한 L0 전용 방법이다.
  - 트리 앙상블 회피 문제는 NP-complete다(3-SAT 환원).
- **강화(adversarial boosting):** 매 라운드 학습 예제 전체의 L0 예산(B=28) 적대 버전을 추가했다. 최대 깊이는 4에서 6으로 늘렸다(BDT-R). — [ar5iv](https://ar5iv.labs.arxiv.org/html/1509.07892)
- **결과:** 본문에 거리 수치는 없고, Fig. 3에만 그래프로 나온다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1509.07892)
  - BDT와 RF는 "systematically rank at the bottom for robustness across all metrics"였고, "negligible L1 or L2 perturbations suffice"였다.
  - BDT-R은 L0에서는 RBF-SVM보다 강건해졌지만, L1, L2, L∞에서는 원래 BDT보다 **유의하게 낮은** 점수를 보였다. 한 노름에 맞춘 강화가 다른 노름에서의 취약성을 키웠다.
  - Table 1 테스트 오류: BDT 0.25%, RF 0.20%, BDT-R 0.20%.
- **탐지와 범주형:** 탐지는 다루지 않는다. 이진 특징에서는 L1과 L2가 L0로 환원된다고 설명한다. 범주형 특징은 다루지 않는다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1509.07892)
- **후속 활용:** Chen et al. 2019(B9)와 Devos et al.(B10)이 이 MILP를 정확 최소 왜곡 평가의 기준으로 썼다. — [Chen ar5iv](https://ar5iv.labs.arxiv.org/html/1902.10660); [Devos ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083)

#### B9. Chen et al. 2019: 강건 결정트리 (GROOT 대신 선택)
- **선택 이유:** Kantchelian MILP로 정확한 최소 왜곡을 측정한 1차 문헌이고, URE Table 1의 기준선("-C")으로도 쓰였다. GROOT는 B10에서 강건 RF 학습기로 등장한다. — [URE](https://arxiv.org/html/2306.04064); [Devos](https://ar5iv.labs.arxiv.org/html/2206.13083)
- **서지:** "Robust Decision Trees Against Adversarial Examples". 저자는 Hongge Chen, Huan Zhang, Duane Boning, Cho-Jui Hsieh이고 arXiv 1902.10660이다. ICML 2019라는 게재처는 열람 페이지에 표기되지 않았다(과제 설명 기준). — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.10660)
- **위협 모델:** 비표적 공격이다. 특징을 [0,1]로 정규화하고 ℓ∞ 반경 ε 안에서 섭동한다. 정분류된 입력만 공격한다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.10660)
- **메커니즘:** 분할 임계값 η±ε 안의 모호한 점 집합에 대해 최악의 경우 이득을 최대화한다(max-min). GBDT에서는 4가지 경우의 최솟값으로 근사한다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.10660)
- **평가 방식:** **평균 최소 적대 왜곡**(Cheng 하드레이블 공격, Papernot, Kantchelian MILP)과 clean 정확도로 평가한다. robust accuracy는 보고하지 않는다. 샘플 수는 100–5,000개다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.10660)
- **핵심 수치:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.10660)
  - Table 3(GBDT, Cheng ℓ∞, robust vs natural): 개선 폭은 1.15배(ijcnn1)에서 5.18배(MNIST, 0.373 vs 0.072)까지였다.
  - 정확도가 떨어진 경우도 있었다: cod-rna 0.965 → 0.880, HIGGS 0.760 → 0.709, covtype 0.877 → 0.847.
  - Kantchelian ℓ∞: MNIST 2v6에서 0.315 vs 0.064(4.92배).
  - Table 6(RF, Kantchelian): breast-cancer 0.396 vs 0.244, diabetes 0.154 vs 0.072.
- **한계:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.10660)
  - 분할 근사가 휴리스틱이다.
  - 큰 데이터(HIGGS, webspam)에서는 MILP가 시간을 초과했다.
  - **범주형 특징은 다루지 않는다.**
  - 탐지는 다루지 않는다.

#### B10. 정형 데이터 탐지 사례: Devos, Meert, Davis, "Adversarial Example Detection in Deployed Tree Ensembles"
- **선택 근거:** 다음 네 가지를 모두 갖춘 1차 문헌이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083)
  - 정형 데이터 8종에서 트리 앙상블(XGBoost, RF, GROOT)을 대상으로 배포 후 탐지를 직접 다룬다.
  - 경쟁 탐지기 4종과 비교한다.
  - **같은 노름의 무작위 섭동 대조군**(Fig. 8)을 둔다.
  - 우리 선택적 분류와 같은 형식인 **coverage 대 detection-rate 곡선**을 쓴다.
  - 제약 공격 논문들은 다른 연구자 담당이라 제외했다.
- **서지:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083)
  - arXiv 2206.13083 v1은 Laurens Devos, Wannes Meert, Jesse Davis(KU Leuven)의 논문이다.
  - 게재판은 "Detecting Evasion Attacks in Deployed Tree Ensembles"(ECML PKDD 2023, Lorenzo Perini 추가)이며, 검색 결과와 DOI 10.1007/978-3-031-43424-2_8로만 확인했다. Springer 본문은 접근이 막혀 열람하지 못했다. — [DOI](https://doi.org/10.1007/978-3-031-43424-2_8)
- **데이터셋(Table 1):** min-max 정규화를 했고, 특징 유형(범주형 여부)은 서술되지 않았다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083)
  - phoneme(5 특징, 5.4k), spambase(57, 4.6k), covtype(54, 581k), higgs(33, 250k), ijcnn1(22, 142k), mnist2v4, fmnist2v4, webspam(254, 350k)
- **메커니즘(OC-score):** 별도의 탐지 모델을 학습하지 않는다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083)
  - 출력 구성(OC)은 트리마다 도달한 잎의 순서 집합이다.
  - OC-score는 정분류된 학습 예제 가운데 예측 레이블이 같은 것들의 OC까지의 **최소 Hamming 거리**다.
  - 점수가 임계값을 넘으면 모델이 판정을 보류(abstain)한다.
- **경쟁 탐지기:** ambiguity(Grosse et al. 2018), LOF, Isolation Forest, ML-LOO. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083)
- **공격:** Veritas(ℓ∞)로 정분류 테스트 예제 500개에서 적대 집합 세 종류를 만든다. 적대 예제는 정답에서 예측이 바뀐 경우로 정의한다. **탐지기를 아는 적응형 공격은 없다.** — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083)
  - closest: 최소 섭동
  - x2: 섭동 중앙값 δ_med의 2배 예산
  - x5: δ_med의 5배 예산
- **평가 방식:** 5-fold CV에서 각 적대 집합과 정상 2,500개를 섞어 평가한다. 지표는 다음과 같다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083)
  - ROC-AUC(Fig. 2, 5)
  - coverage 대 detection rate(Fig. 3, 6, 12)
  - 예제당 시간(Table 2)
  - PR-AUC와 고정 FPR 지표는 없다.
- **주요 그림·표:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083)
  - Fig. 2: 섭동 크기별 AUC
  - Fig. 3: coverage–detection 곡선
  - Fig. 4: 참조 집합 크기 효과
  - **Fig. 8: 적대 섭동과, 같은 ℓ∞·ℓ0 크기 무작위 섭동의 Hamming 거리 밀도 비교**
  - Fig. 9: 정상 대 적대 비율에 따른 AUC
- **핵심 결과:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083)
  - OC-score는 세 앙상블과 세 적대 집합 전반에서 "consistently performs the best overall"이었다. 정확한 AUC 값은 그림에만 있어 `미확인`이다.
  - ambiguity는 closest 집합에서는 잘 작동했다. 그러나 phoneme의 큰 섭동에서 AUC가 0.5 아래로 떨어졌다. 평균 ambiguity는 정상 0.017, closest 0.68, x5 0.008이었다.
  - iForest와 LOF는 대체로 성능이 낮았다.
  - Table 3 정확도(XGB/RF/GROOT): 예를 들어 covtype 0.89/0.76/0.69.
- **저자가 밝힌 한계:** — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083)
  - 실제 운영에서 임계값을 정하기 어렵다.
  - 허용 가능한 성능 수준은 용도에 따라 다르다.
  - 이 방법이 새로운 공격 전략을 촉발할 수 있다.
  - 적응형 공격자는 평가하지 않았다.
- **후속 적응형 검증:** 이번 조사에서 OC-score를 깬 논문은 찾지 못했다(`미확인`).

### Inferences
아래는 사례별로 우리 POI 탐지기 비교에 주는 함의다. 모두 문헌에서 끌어낸 추론이다.

- **B1 (URE):**
  - URE+RF를 "탐지기"로 쓰는 것은 우리가 변형한 용법이다. 원논문에는 탐지 성능 근거가 없으므로 "URE 기준선의 탐지 성능"은 우리 실험이 처음 만든 주장이다.
  - 원논문은 수치형 특징을 10개 구간으로 나눴다. 우리 구현이 좌표를 비슷하게 거칠게 나눴다면, 10–1000 m 이동은 구간이 거의 바뀌지 않는다. 그러면 입력 표현 자체가 같아지므로 AUC 0.500은 **구조적으로 당연한 결과**일 수 있다. 우리 URE 구현의 좌표 해상도를 먼저 점검해야 한다.
  - 병합(Alg. 3)은 가까운 범주를 하나로 합친다. 같은 군집 안에서 범주를 바꾸는 공격은 URE+RF 입장에서 보이지 않는다.
- **B2 (C&W 2017):** zero-knowledge에서 98%대였던 탐지가 perfect-knowledge에서 왜곡 약 10% 증가만으로 무너졌다. 그러니 우리 범주형·혼합 공격의 AUC 0.95–0.999가 탐지기를 모르는 공격에서 나온 것이라면, 이는 강건성의 증거가 아니라 "공격이 탐지기를 신경 쓰지 않았다"는 증거에 가깝다. 두 탐지기 각각에 대해, 그 탐지기를 목적함수에 넣은 perfect-knowledge 공격을 따로 만들어야 한다.
- **B3 (Tramèr 2022):** 좌표 공간은 2차원이다. 그래서 Tramèr의 "비효율" 구성들이 실제로 계산 가능하다. ε/2 반경 원판을 격자로 탐색하면 정리 5의 탐지기를 직접 기준선으로 만들 수 있다. 이 기준선은 "좌표 공격 탐지 성능의 원리적 상한·하한"을 보여 준다. 다만 경계 근처 POI를 기각하므로, 95% 보존율 조건을 만족하는지 별도로 확인해야 한다.
- **B4 (MagNet):** 우리 탐지기의 특징별 corruption head(다른 특징으로 재구성한 값과 비교)는 MagNet의 재구성 오차 탐지기와 같은 계열이다. Carlini & Wagner의 MagNet 공격처럼, 분류 손실과 탐지 점수를 함께 최소화하는 공격을 넣어야 한다. 또 MagNet Table 7을 보면, 공격자 모델과 방어 모델이 같을 때 정확도가 0%였다. 시드마다 학습한 탐지기 사본을 공격자가 갖는 graybox 설정을 따로 평가할 가치가 있다.
- **B5 (Feature Squeezing):** 5% FPR 고정 임계값은 우리의 95% clean 보존율과 정확히 같은 운영점이다. Sharma & Chen의 결과(κ를 높이자 0%에서 87–100%)는 **공격 강도 곡선**(confidence와 예산)을 그리지 않은 탐지 주장이 쉽게 뒤집힘을 보여 준다. 범주형 공격도 비용 예산과 반복 수를 늘려 가며 탐지율 곡선을 보고해야 한다.
- **B6 (LID):** 저자 자체 적응형 공격의 실패(100% 실패율)는 증거가 되지 못했다. Athalye는 오히려 탐지기를 모르는 고신뢰 공격으로 LID를 우회했다. 우리도 "적응형 공격이 실패했다"를 결론으로 쓰기 전에 다른 전략을 시도해야 한다. 경사 없는 탐색, 고신뢰, 탐지기 점수가 0에 가까운 조합의 열거 등이다. 또 LID와 Mahalanobis가 **같은 크기의 노이즈 예제를 음성으로 둔 설계**는 우리에게 그대로 적용할 수 있다. 좌표 공격과 같은 거리의 무작위 지터(GPS 오차 수준)를 음성 대조군으로 넣어야 한다.
- **B7 (Mahalanobis):** 우리 운영점(95% clean 보존)은 Mahalanobis 계열의 TNR@TPR95와 정의상 같다. 이 지표로 통일하면 OOD 문헌과 비교할 수 있다. 또 탐지기 학습에 **테스트 샘플 10%**를 쓴 설계는 우리 테스트 격리 규칙(AGENTS.md)과 충돌하는 나쁜 선례다. 탐지기 학습과 보정은 테스트와 분리된 검증 분할에서만 해야 한다.
- **B8 (Kantchelian):** RF와 GBDT 기준선은 무시할 만한 L1·L2 섭동으로도 회피된다. MILP는 상호배타 one-hot 제약을 인코딩할 수 있으므로, 우리 기준선에 대한 **정확 최소 회피 거리(미터)와 최소 범주 변경 비용**을 계산할 수 있다. L0 강화가 다른 노름의 취약성을 키운 사례를 보면, 범주형 공격에 맞춘 강화나 탐지가 좌표 공격 취약성을 키우는지도 함께 보고해야 한다.
- **B9 (Chen 2019):** "평균 최소 적대 왜곡"을 미터 단위로 바꾸면, 좌표에서는 "예측 경계까지의 거리"가 된다. 실제 행정 경계까지의 거리와 함께 그리면, 공격 성공이 모델의 약점인지 경계 근접성 때문인지 구분할 수 있다. 정분류 입력만 공격한다는 규칙도 우리 프로토콜에 명시해야 한다.
- **B10 (Devos):** OC-score는 트리 기준선에 별도 학습 없이 붙일 수 있는 일관성 기반 탐지기다. 제3의 탐지기 기준선으로 쓸 수 있다. Fig. 8처럼 같은 크기의 무작위 섭동과 점수 분포를 비교하는 대조군이 있으면, AUC 0.5가 "탐지 불가"인지 "섭동 자체가 무작위와 구분되지 않음"인지 해석할 수 있다. coverage 대 detection-rate 곡선은 우리 95% 보존 운영점을 곡선 위의 한 점으로 보여 주는 표준 그림으로 쓸 수 있다.

### Gaps
- B5(Feature Squeezing) 본문을 열람하지 못했다. ar5iv 변환본은 비어 있었고 PDF 텍스트 추출 도구가 없었다. 데이터셋별 탐지율, ROC-AUC, 성공/실패 적대 예제(SAE/FAE)를 따로 보고했는지, 적응형 공격 결과 수치는 모두 `미확인`이다.
- He et al. 2017이 Feature Squeezing을 공격 대상으로 포함하는지, 어떤 수치를 냈는지 `미확인`이다(초록에 이름이 없다). WOOT 2017 게재 여부도 확인하지 못했다.
- Lee et al. 2018(Mahalanobis)을 직접 깬 표준 1차 논문은 찾지 못했다. Joe et al.의 표는 깨진 상태로 추출돼 수치가 근사치다.
- Kantchelian(ICML 2016), Chen 2019(ICML 2019), Athalye 2018(ICML 2018)의 게재처는 열람한 페이지에 표기되지 않았다.
- Devos et al. 게재판(ECML PKDD 2023)의 본문 차이는 확인하지 못했다(Springer 접근 차단).
- 이번 세션의 수치는 모두 WebFetch 자동 추출을 거쳤다. 논문에 인용할 표 값은 PDF 원문과 대조해야 한다.

---

## 탐지 주장의 신뢰성을 만드는 것: 적응형 공격, 고정 FPR 운영점, 전체 파이프라인 강건 정확도, clean 보존과 공격 기각의 동시 보고

### Takeaway
살아남은 기준은 셋이다. (1) 탐지기를 아는 적응형 공격으로 평가한다. (2) 고정 FPR(= clean 보존) 운영점에서 TPR을 보고한다. (3) 기각을 포함한 파이프라인 전체의 강건 위험 R_adv-det을 특정 ε에서 보고한다. AUC 하나만 보고한 주장은 Tramèr의 점검에서 쓸모 있는 상한을 주지 못한다.

### Cited Findings
- C&W는 TPR과 FPR을 모두 보고하고, 최소한 FPR 1%에서의 TPR을, 가능하면 ROC를 보고하라고 권했다. 또 분류기와 탐지기를 결합한 미분 가능한 손실로 white-box 공격을 하라고 권했다. — [C&W 2017](https://ar5iv.labs.arxiv.org/html/1705.07263)
- Athalye et al. §6의 요구사항: — [Athalye 2018](https://ar5iv.labs.arxiv.org/html/1802.00420)
  - 위협 모델을 구체적으로 명시한다.
  - 공격 반복 수를 수천 회 미만으로 제한하지 않는다.
  - 정확도, 섭동 한계, 접근 수준을 담은 검증 가능한 주장을 한다.
  - 방어를 완전히 명시한 뒤 적응형 공격을 한다.
  - 이미지별로 가장 강한 공격을 골라 그 결과의 평균을 보고한다.
  - 방어를 수정했다면 다시 적응형 공격을 한다.
- Tramèr는 R_adv-det^ε를 보고하라고 권했다. 단일 AUC로는 유용한 상한을 얻을 수 없고, FPR/FNR 쌍이 있으면 Eq.(4)로 상한을 계산할 수 있다. — [Tramèr 2022](https://arxiv.org/html/2107.11630v2)
- 고정 FPR 운영점을 쓴 사례: — [MagNet](https://ar5iv.labs.arxiv.org/html/1705.09064); [Sharma & Chen](https://ar5iv.labs.arxiv.org/html/1803.09868); [Mahalanobis](https://ar5iv.labs.arxiv.org/html/1807.03888)
  - MagNet: FPR 0.001(MNIST), 0.005/0.01(CIFAR)
  - Feature Squeezing: FPR 5%
  - Mahalanobis: TNR@TPR95
- 전체 파이프라인 정확도를 보고한 사례는 MagNet(Table 6)이다. 그러나 graybox·whitebox 공격에서 무너졌다(MNIST 99%, CIFAR 100% 성공). — [MagNet](https://ar5iv.labs.arxiv.org/html/1705.09064); [C&W 1711.08478](https://ar5iv.labs.arxiv.org/html/1711.08478)
- clean 보존(coverage)과 탐지율을 한 곡선에 보고한 정형 데이터 사례는 Devos et al.(Fig. 3, 6, 12)이다. 적응형 공격은 없다. — [Devos](https://ar5iv.labs.arxiv.org/html/2206.13083)
- 저자 스스로 적응형 공격을 했어도 그 공격이 약하면 증거가 되지 못했다. LID의 자체 적응형 공격은 100% 실패했지만, Athalye는 탐지기를 모르는 고신뢰 공격으로 LID를 우회했다(적대 예제의 97%를 정상으로 판정). — [LID](https://ar5iv.labs.arxiv.org/html/1801.02613); [Athalye](https://ar5iv.labs.arxiv.org/html/1802.00420)
- 같은 공격으로 학습하고 시험해도 공격 confidence를 바꾸면 탐지가 무너졌다. LID의 CIFAR C&W 탐지율은 κ=0에서 89.17%였지만 κ=20에서 43.18%였다. — [Lu et al.](https://ar5iv.labs.arxiv.org/html/1803.09638)

### Inferences
- 우리 결과표의 최소 구성은 다음과 같다.
  1. 95% clean 보존(FPR 5%)과 99% 보존(FPR 1%)에서의 TPR
  2. 같은 운영점에서의 파이프라인 R_adv-det(= 1 − [clean은 정분류이고, 공격은 기각 또는 정분류된 비율])
  3. 공격 예산과 반복 수에 따른 곡선
  4. 탐지기별 적응형 공격 결과
  5. 시드 단위 쌍대 비교의 신뢰구간
- 좌표 공격 AUC 0.500에서는 FPR 5%일 때 TPR이 약 5%다. 따라서 Eq.(4)의 상한(FPR + FNR + 깨끗한 오류)은 1에 가까워진다. "좌표 공격 방어"라는 주장은 성립하지 않는다.

### Gaps
- 열람한 10편 가운데 범주형·정형 데이터에서 **적응형 공격으로 탐지기를 평가한** 1차 논문은 없었다. B10은 적응형 공격이 없다.

---

## "무해한" 공격(예측을 바꾸지 않는 섭동)을 양성으로 셌는가

### Takeaway
논문마다 다르고, 대부분은 아예 명시하지 않았다. 가장 엄밀한 기준은 Tramèr의 Def. 3이다. 예측을 바꾸지 않는 섭동은 기각되든 통과하든 오류가 아니다. 깨끗한 입력을 기각하는 것만 오류다. 트리·정형 논문은 정분류된 깨끗한 입력에서 출발해 "예측이 바뀐 것"만 적대 예제로 정의했다.

### Cited Findings
- Tramèr Def. 3: 섭동 입력은 기각되거나 정답으로 분류되면 오류가 아니다. 깨끗한 입력의 기각은 오류다. 논문 본문은 무해한 섭동을 따로 논의하지 않는다. — [Tramèr 2022](https://arxiv.org/html/2107.11630v2)
- Devos: 적대 예제를 정답에서 예측이 바뀐 경우로 정의하고, 정분류 테스트 예제 500개에서 생성했다. — [Devos](https://ar5iv.labs.arxiv.org/html/2206.13083)
- Chen 2019는 정분류된 입력만 공격했고, Kantchelian은 모든 모델이 정분류한 100개로 평가했다. Lu et al.은 정분류 이미지 1,000개를 썼다. — [Chen](https://ar5iv.labs.arxiv.org/html/1902.10660); [Kantchelian](https://ar5iv.labs.arxiv.org/html/1509.07892); [Lu et al.](https://ar5iv.labs.arxiv.org/html/1803.09638)
- C&W 2017은 표적 공격이다. 표적 클래스로 분류되면서 탐지를 회피해야 성공이다. — [C&W 2017](https://ar5iv.labs.arxiv.org/html/1705.07263)
- LID는 오분류된 깨끗한 입력을 제외했지만, 실패한 공격을 걸렀는지는 서술하지 않았다. Opt MNIST의 공격 후 정확도가 3.92%라서, 일부 무해한 예제가 남았다고 볼 수 있다. Mahalanobis도 필터링 규칙을 서술하지 않았다. — [LID](https://ar5iv.labs.arxiv.org/html/1801.02613); [Mahalanobis](https://ar5iv.labs.arxiv.org/html/1807.03888)
- MagNet Table 6에는 방어가 없어도 대부분 실패하는 공격이 포함돼 있다(FGSM ε=0.005에서 방어 없는 정확도 96.8%). 즉 무해한 예제가 평가에 섞여 있다. 방어 후에는 파이프라인 정확도로 집계했다. — [MagNet](https://ar5iv.labs.arxiv.org/html/1705.09064)
- LID와 Mahalanobis는 같은 크기의 무작위 노이즈 예제를 음성(정상)으로 학습에 넣었다. — [LID](https://ar5iv.labs.arxiv.org/html/1801.02613); [Mahalanobis](https://ar5iv.labs.arxiv.org/html/1807.03888)
- Devos Fig. 8은 적대 섭동과 같은 크기의 무작위 섭동에서 Hamming 거리 분포를 비교한다. — [Devos](https://ar5iv.labs.arxiv.org/html/2206.13083)

### Inferences
- 우리 탐지 AUC가 "모든 섭동 입력 = 양성"으로 계산됐다면, 예측을 바꾸지 못한 좌표 이동도 양성에 섞여 있다. 그러면 AUC가 0.5 쪽으로 끌려간다. AUC를 세 가지로 나눠 보고해야 한다.
  - (a) 전체 섭동 입력 기준
  - (b) 성공한 공격(예측 변경)만
  - (c) 같은 크기의 무작위 이동을 음성으로 두었을 때
  
  여기에 Def. 3 기반의 파이프라인 R_adv-det을 함께 보고한다.
- POI에서는 1000 m 이동이 실제 행정 경계를 넘어 **정답 레이블 자체가 바뀔** 수 있다. 이는 Tramèr가 전제한 "ε-볼 안에서 레이블 불변"을 깨뜨린다. 정답 레이블이 바뀐 사례는 적대 예제도, 무해한 섭동도 아닌 별도 범주로 빼야 한다.

### Gaps
- Feature Squeezing이 성공/실패 적대 예제를 따로 보고했는지 확인하지 못했다(본문 미열람).

---

## 재구성·일관성 기반 탐지기(우리 특징별 재구성 head와 같은 계열)는 어떻게 실패했나

### Takeaway
세 가지 방식으로 실패했다. (1) 공격 목적함수에 재구성 오차나 일관성 점수를 넣으면 작은 왜곡 증가만으로 우회됐다. (2) 공격 confidence나 예산을 키우면, 탐지기를 모르는 공격으로도 우회됐다. (3) 재구성 자체가 입력을 원본에서 더 멀리 보내기도 했다.

### Cited Findings
- MagNet의 재구성 오차와 JS 발산 탐지기는, 대리 오토인코더 32개로 탐지 손실까지 넣은 graybox 전이 공격에 우회됐다. MNIST 성공 99%(L2 1.64 → 2.25), CIFAR 100%(0.30 → 0.45)였다. — [C&W 1711.08478](https://ar5iv.labs.arxiv.org/html/1711.08478)
- MagNet 저자들 스스로 whitebox에서 성능이 "degraded sharply"였다고 밝혔다. 공격자 오토인코더와 방어 오토인코더가 같을 때 정확도는 0.0–0.1%였다(Table 7 대각). — [MagNet](https://ar5iv.labs.arxiv.org/html/1705.09064)
- APE-GAN의 재구성은 원본에서 평균 5.8만큼 떨어졌다. 적대 예제는 원본에서 4.3이었다. 즉 재구성이 오히려 원본에서 더 멀어졌다. — [C&W 1711.08478](https://ar5iv.labs.arxiv.org/html/1711.08478)
- Feature Squeezing(원본과 압축본 예측의 일관성)은 공격 confidence만 올려도 우회됐다. MNIST κ=40에서 87–100%, CIFAR κ=70에서 100%였다. — [Sharma & Chen](https://ar5iv.labs.arxiv.org/html/1803.09868)
- KDE 같은 분포 기반 탐지는 CIFAR에서 적대 예제의 우도가 원본보다 높은 경우가 80%였다. MNIST에서도 perfect-knowledge 공격에 왜곡 2.05 → 3.81로 우회됐다. — [C&W 2017](https://ar5iv.labs.arxiv.org/html/1705.07263)
- Devos의 OC-score(학습 데이터와의 내부 잎 구성 일관성)는 비적응형 공격에서는 경쟁 탐지기보다 나았다. 그러나 저자들 스스로 이 방법이 새로운 공격 전략을 촉발할 수 있다고 썼다. — [Devos](https://ar5iv.labs.arxiv.org/html/2206.13083)

### Inferences
- **좌표 공격:** 우리 corruption head는 "다른 특징으로 재구성한 값과의 차이"를 본다. 업종 코드 세 개로는 좌표를 몇 km 수준으로 재구성할 수 없다. 그렇다면 10–1000 m 이동은 재구성 오차의 자연 분산 안에 묻힌다. 이것이 AUC 0.500을 설명하는 가장 간단한 가설이다. 우리 데이터에서 좌표 재구성 오차의 기준 분포(정상 POI의 오차 분위수)를 먼저 측정하면 반증할 수 있다.
- **범주형 공격:** 계층형 업종 코드는 상·하위 코드가 서로를 강하게 예측한다. 그래서 계층과 맞지 않는 무작위 변경은 쉽게 잡힌다(AUC 0.95–0.999). 그러나 적응형 공격자는 **계층과 맞는 일관된 조합**으로 바꿀 것이다. 상위 코드 안에서 하위 코드만 바꾸거나, 세 단계를 함께 바꾸는 방식이다. MagNet 공격처럼 탐지 점수를 목적함수에 넣고, 3개 범주의 조합을 열거·탐색하는 공격으로 검증해야 한다. 범주 조합 공간이 작으면 전수 열거도 가능하다.
- 우리 탐지기의 "작은 우위가 시드에 좌우됐다"는 관찰은 MagNet Table 7과 같은 구조다. 탐지기 사본마다 결정 영역이 달라진다. 시드 간 분산을 탐지기 강건성으로 해석하면 안 된다. 시드마다 해당 시드 탐지기에 대한 적응형 공격을 따로 수행해야 한다.

### Gaps
- 계층형 범주 코드 사이의 일관성을 이용한 탐지기를 적응형으로 공격한 1차 문헌은 이번 조사에서 찾지 못했다.

---

## Tramèr 2022는 "탐지기 A가 B보다 강하다"는 주장에 무엇을 요구하나

### Takeaway
Tramèr의 환원에 따르면 ε에서 강건한 탐지는 ε/2에서 강건한 (비효율) 분류와 사실상 같은 문제다. 따라서 "A가 B보다 강하다"는 다음 조건을 모두 갖춰야 성립한다.
- 같은 ε에서, 각 탐지기에 맞춘 적응형 공격 아래의 R_adv-det로 비교한다.
- 그 값이 "ε/2에서 달성 가능한 최선의 강건 분류" 범위를 넘으면 의심부터 해야 한다.
- AUC나 비적응형 탐지율의 차이는 이 비교를 대신할 수 없다.

### Cited Findings
- 정리 4와 5: ε에서 탐지 포함 강건 위험이 β인 탐지기는 ε/2에서 강건 위험 ≤ β인 분류기를 함의한다. 역으로 ε/2에서 강건한 분류기는 ε에서 강건한 탐지기를 함의한다. 이 환원은 실용적인 분류기를 만드는 도구가 아니라 탐지 주장의 sanity check로 제시됐다. — [Tramèr 2022](https://arxiv.org/html/2107.11630v2); [arXiv abs](https://arxiv.org/abs/2107.11630)
- 기존 탐지 주장 대부분은 ε/2에서 SOTA를 크게 넘는 분류기를 함의했다. 초록은 13개 중 11개, HTML 표를 자동으로 세면 14개 중 12개다. 저자는 이런 재평가들이 "complete breaks"로 이어졌다고 쓰고, C&W 2017과 Tramèr et al. 2020을 인용한다. — [Tramèr 2022](https://arxiv.org/html/2107.11630v2)
- 인증된 탐지기(Sheikholeslami 2021, 37%)는 인증된 분류기의 함의값(39%)과 ±2% 안에서 일치했다. 엄밀하게 검증된 탐지 결과는 환원과 모순되지 않았다. — [Tramèr 2022](https://arxiv.org/html/2107.11630v2)
- 탐지 주장이 큰 분류 성능 향상을 함의한다면 그 향상을 명시적으로 주장하라고 권한다. 그래야 그에 걸맞은 검증을 받기 때문이다. — [Tramèr 2022](https://arxiv.org/html/2107.11630v2)

### Inferences
- **비교 절차:**
  1. 두 탐지기를 같은 ε(미터, 범주 비용)과 같은 clean 보존(95%)에 둔다.
  2. 탐지기마다 그 탐지기를 목적함수에 넣은 공격을 따로 수행한다.
  3. R_adv-det과 시드 간 쌍대 차이의 신뢰구간으로 비교한다.
  4. 비적응형 AUC의 우위는 부록의 보조 지표로만 쓴다.
- **좌표에 대한 sanity check:** "좌표 공격을 ε에서 탐지한다"는 주장은 ε/2에서 강건한 17개 지역 분류기를 함의한다. 그런데 행정 경계에서 ε/2 안에 있는 POI는 원리적으로 강건 분류가 불가능하다. 레이블이 그 거리 안에서 바뀌기 때문이다. 따라서 경계 근처 POI 비율이 좌표 공격 탐지 성능의 상한을 정한다. 2차원이므로 정리 5의 탐지기를 실제로 계산해 이 상한을 실측할 수 있다.
- **범주형 공격의 AUC 0.95–0.999:** 이 수치가 적응형 공격에서도 유지된다고 주장하려면, 같은 범주 비용 예산의 절반에서 강건한 지역 분류기가 존재해야 한다. TabPFN 분류기의 범주형 강건 정확도(ε/2)를 측정해 함께 보고하면 이 주장을 점검할 수 있다.
- 지난 실험에서 우리 탐지기의 우위는 시드에 좌우됐고 비적응형 조건에서만 나왔다. Tramèr의 기준으로 보면 "A > B"를 지지하는 증거가 아니다.

### Gaps
- Tramèr 2022 Table 1의 "Lee et al. (2018)"이 Mahalanobis 논문인지, 그리고 각 방어가 어떤 후속 논문에 깨졌는지 짝을 짓는 정보는 본문에서 확인하지 못했다.
- 환원이 범주형(이산) 비용 거리에서도 그대로 성립하는지는 논문에서 확인하지 못했다. 저자는 패치 공격처럼 거리 함수(metric)가 정의되지 않는 경우 환원이 직접 적용되지 않는다고만 썼다.
