# 50개 선례가 POI 강건성 실험을 다시 세운다

50개 사례를 종합하면, 과거 POI 실험의 핵심 결과 대부분은 강건성의 증거가 아니라 측정 설계가 미리 정해 둔 산출물이다. 좌표 공격 탐지 AUC 0.500은 최단 주기 130–190 km 인코딩에서 0.7–3.6 m 변위가 만드는 위상 변화가 10⁻⁵–10⁻⁴ rad 수준에 그친다는 계산(C5–C7)으로 예견되고, 범주형·혼합 공격의 AUC 0.95–0.999는 탐지기를 모르는 공격에서 얻은 값이라 적응형 공격 앞에서 98% 탐지가 100% 우회로 뒤집힌 탐지 주장들(B2, B4, B6, D2)과 같은 범주에 속한다. 기준선 URE는 원래 탐지기가 아니라 수치형 특징을 10개 구간으로 binning한 강건 분류 방법이므로(B1), "URE embedding + RF의 탐지 성능"은 우리 실험이 처음 만드는 주장이다. 50편 어디에도 미터 단위 공격 예산, 공격 후 정답 지역을 다시 판정하는 label oracle, 업종 계층 제약, 정형 데이터 탐지기의 적응형 평가, 경계 거리별 성공률 분해를 갖춘 선례는 없어서, 이 다섯 가지는 우리가 정의하고 검증해야 할 고유 구성요소다. 재설계는 노출된 과거 test를 test snooping으로 공개하고 공간 블록 분할로 새 확증용 test를 잠그는 일에서 출발해(D7, D8, C9), p-value 없이 분할별 N·결측·분모를 밝힌 Table One(D9), 같은 튜닝 예산·10회 이상 반복·log loss·paired bootstrap을 쓴 clean 비교(E4, E5, D10), 미터 예산·정답 오라클·같은 예산 무작위 이동 기준선·sanity check를 갖춘 모델별 직접 공격(A1–A10, C1, C10, D1, D4), 탐지기마다 그 탐지기를 목적함수에 넣은 적응형 공격과 FPR 1%·5%의 TPR·R_adv-det 보고(B3, D2), AUGRC와 수락·기각 2×2 분해로 평가하는 선택적 분류(E8–E10)로 이어져야 한다. 이 순서를 건너뛰면 "자체 TabPFN 구조 모델이 URE embedding + RF보다 낫다"는 결론은 Tramèr(B3)의 기준에서 성립하지 않는다.

## 50편이 함께 비워 둔 다섯 칸이 곧 우리 실험의 검증 부담이다

이 보고서의 근거 수준부터 밝힌다. 다섯 노트는 모두 arXiv HTML, ar5iv, PMC·Europe PMC 전문, 공식 저장소를 WebFetch로 텍스트 변환해 읽은 범위에서만 수치를 적었고, **그림 이미지는 한 장도 직접 보지 않았다**. 그림 번호와 내용은 캡션과 본문 서술에 의존하므로, 논문 설계 문서에 넣을 수치는 PDF 원문과 다시 대조해야 한다. 노트가 `미확인`으로 남긴 항목은 이 보고서에서도 미확인으로 두었고, 같은 논문 안의 수치 불일치와 판본 차이는 각 사례와 마지막 절의 표에 그대로 적었다. 후보를 바꾼 사례도 있다. A군은 10편 모두 원래 후보를 읽었고, B9는 GROOT 대신 Chen et al. 2019, B10은 정형 데이터 탐지 사례로 Devos et al.을 택했다. C군은 Crowd-GPS-Sec 대신 Narain et al.(C2), POI 좌표 교란 공격 1차 논문이 없어 Cai et al.(C4), Sphere2Vec 대신 Rußwurm et al.(C6), 본문에 접근하지 못한 Roberts et al. 2017 대신 Meyer & Pebesma(C8)를 썼고, C10은 점-폴리곤 오배정을 직접 시뮬레이션한 Strickland et al.이다. E군은 Shwartz-Ziv & Armon 대신 FT-Transformer(E7), Chow 1970 대신 SelectiveNet(E9), CCAT 대신 Traub et al.(E10)을 골랐다.

50편을 겹쳐 보면 다섯 개의 빈칸이 선명하다. 첫째, **미터 예산의 선례가 없다.** A군 10편은 예산을 정규화 특징 공간의 L2(A1, A2, A3, A7, A10), 바뀐 특징 수 L0(A5, A8), 달러 비용(A4)으로 정의했고, 원래 단위 예산은 A4 하나뿐이다. C군은 좌표 교란을 미터로 정의하지만 표형 분류기에 대한 적대 공격 논문은 아니다. 둘째, **정답 레이블 오라클이 없다.** 10편의 제약 공격 논문은 범위·변경 불가 특징·자료형·특징 간 관계라는 실행 가능성만 다루고, 공격 후에도 정답이 그대로인지 확인하는 장치는 없다. A4는 의미 보존을 요구하지 않는다고 명시했고, Tramèr의 Def. 3(B3)은 ε-볼 안에서 레이블이 바뀌지 않는다고 전제하는데, 1000 m 이동이 시도 경계를 넘으면 이 전제가 깨진다. 셋째, **범주 계층 제약을 다룬 논문이 없다.** A5는 특징마다 독립인 범주 분포를 쓰고 A4는 변경 가능 특징을 서로 독립으로 가정하며, 다중 클래스 공격 목적함수를 명시한 것도 A1 부록 B.1뿐이다(A1–A3, A10은 이진 critical class 전제). 넷째, **정형 데이터 탐지기를 적응형 공격으로 평가한 논문이 없다.** B10은 적응형 공격이 없고, B1은 탐지기가 아니며, D1–D6 어느 것도 정형·트리 모델의 적응형 공격 절차나 탐지기 신뢰구간 산출법을 구체적으로 주지 않는다. 다섯째, **경계까지 거리로 공격 성공이나 오배정을 분해한 연구가 없다.** C10은 무작위 변위 → 점-폴리곤 재배정률을 측정했지만 경계 거리별 분석은 하지 않았다. 이 다섯 칸은 약점이자 기여점이다. 재설계 문서는 각 구성요소를 "선례가 없어 우리가 처음 정의한다"고 명시하고, 그 정의를 sanity check와 무작위 기준선으로 검증해야 한다.

아래 표는 50개 사례가 재설계에서 맡는 역할을 한눈에 보여 준다. 각 사례의 데이터, 위협모델, 공격·방어, 평가지표, 주요 그림·표, 시사점은 이어지는 다섯 절에 사례별로 정리했다.

| 사례 | 논문(약칭) | 게재·판본 | 재설계에서의 역할 |
|---|---|---|---|
| A1 | MoEvA2 / C-PGD, *A Unified Framework for Adversarial Attack and Defense in Constrained Feature Space* | IJCAI 2022 | C/M/C&M 분해, 집합 소속 제약 문법, 세대 수 민감도 |
| A2 | CAPGD / CAA, *Constrained Adaptive Attack* (+ 프리프린트 2311.04503) | NeurIPS 2024 | 정답 필터·무효=강건 규칙, cascade, 위협 지식 사다리 A–E |
| A3 | *TabularBench* | NeurIPS 2024 D&B | 허용 오차 제약 검사기, 제약 반영/미반영 비교 |
| A4 | Kireev·Kulynych·Troncoso, *Adversarial Robustness for Tabular Data through Cost and Utility Awareness* | NDSS 2023 | 원래 단위 예산(달러 → 미터·계층 비용) |
| A5 | PCAA, *Probabilistic Categorical Adversarial Attack and Adversarial Training* | ICML 2023 | 범주 L0 예산, 전수 열거와 비교할 기준선 |
| A6 | LowProFool, *Imperceptible Adversarial Attacks on Tabular Data* | NeurIPS 2019 Workshop | 섭동 크기 대 최근접 이웃 거리 |
| A7 | FENCE | ACM TOPS 2022 | A군 유일의 무작위 섭동 기준선, feature family 갱신 |
| A8 | Mathov et al., *Not All Datasets Are Born Equal* | KBS 2022 | 신경망 대리 → 트리 전이의 낮은 성공률 |
| A9 | Cartella et al., *Adversarial Attacks for Tabular Data: Application to Fraud Detection and Imbalanced Data* | SafeAI 2021 | 결정 규칙·자료형 보정·비현실적 값 비율 |
| A10 | Djilani et al., *On the Robustness of Tabular Foundation Models* | SaTML 2026 | TabPFN 직접 공격, context 의존 전이 |
| B1 | URE, *Transferable Adversarial Robustness for Categorical Data via Universal Robust Embeddings* | NeurIPS 2023 | 기준선의 원래 용도(강건 분류) 확인 |
| B2 | Carlini & Wagner, *Adversarial Examples Are Not Easily Detected* | AISec 2017 | 지식 3단계, FPR 1%의 TPR |
| B3 | Tramèr, *Detecting Adversarial Examples Is (Nearly) As Hard As Classifying Them* | ICML 2022 | R_adv-det, ε/2 sanity check |
| B4 | MagNet + Carlini & Wagner 1711.08478 | CCS 2017 + arXiv | 재구성 탐지기 우회, 시드별 탐지기 사본 |
| B5 | Feature Squeezing | NDSS 2018 | FPR 5% 운영점, 공격 강도 곡선 |
| B6 | LID | ICLR 2018 | 자체 적응형 공격 실패의 함정, 노이즈 음성 |
| B7 | Mahalanobis, *A Simple Unified Framework for Detecting OOD Samples and Adversarial Attacks* | NeurIPS 2018 | TNR@TPR95, test 10% 학습이라는 반례 |
| B8 | Kantchelian et al., *Evasion and Hardening of Tree Ensemble Classifiers* | arXiv 1509.07892 (ICML 2016 표기는 미확인) | MILP 정확 최소 회피 |
| B9 | Chen et al., *Robust Decision Trees Against Adversarial Examples* | arXiv 1902.10660 (ICML 2019 표기는 미확인) | 평균 최소 왜곡, 정분류만 공격 |
| B10 | Devos et al., *Adversarial Example Detection in Deployed Tree Ensembles* | arXiv v1 / ECML PKDD 2023 | OC-score, coverage–detection, 무작위 대조 |
| C1 | *Geo-Indistinguishability* | CCS 2013 | Planar Laplace 미터 기준선 |
| C2 | Narain et al., *Security of GPS/INS based On-road Location Tracking Systems* | S&P 2019 | 자연 오차 분위수 임계값 |
| C3 | Liu et al., *Practical Adversarial Attacks on Spatiotemporal Traffic Forecasting Models* | NeurIPS 2022 | 정규화 예산의 반례, 무작위 기준선 |
| C4 | Cai et al., *Where Have You Been?* | KDD 2024 | 저FPR TPR, 400 m Geo-Ind |
| C5 | Space2Vec | ICLR 2020 | λ_min 50 m 다중 스케일 인코딩 |
| C6 | Rußwurm et al., spherical harmonics + SIREN | ICLR 2024 | 전 지구 인코더의 도 단위 해상도 |
| C7 | Tancik et al., Fourier features | NeurIPS 2020 | spectral bias, σ 스윕 |
| C8 | Meyer & Pebesma, area of applicability | MEE 2021 | DI·AOA, 군집 표본에서 random CV의 낙관 |
| C9 | Ploton et al., spatial validation | Nat Commun 2020 | random 대 spatial CV, 좌표 암기 |
| C10 | Strickland et al., geocode location error | Environ Health 2007 | 미터 변위 → 점-폴리곤 재배정 Monte Carlo |
| D1 | Carlini et al., *On Evaluating Adversarial Robustness* | arXiv living document | sanity check 체크리스트 |
| D2 | Tramèr et al., *On Adaptive Attacks to Adversarial Example Defenses* | NeurIPS 2020 | 적응형 공격 원칙 T0–T6 |
| D3 | Croce & Hein, AutoAttack (+ RobustBench) | ICML 2020 (+ NeurIPS 2021 D&B) | 다계열 공격 앙상블, 예시별 최악 |
| D4 | Athalye et al., *Obfuscated Gradients Give a False Sense of Security* | ICML 2018 | 경고 징후 5종 |
| D5 | Apruzzese et al., *"Real Attackers Don't Compute Gradients"* | SaTML 2023 | 비용 기반 위협모델 |
| D6 | Pierazzi et al., *Intriguing Properties of Adversarial ML Attacks in the Problem Space* | S&P 2020 (+ 확장판) | 𝒯/Υ/Π/Λ 특징 정책 |
| D7 | Arp et al., *Dos and Don'ts of Machine Learning in Computer Security* | USENIX Security 2022 | test snooping, 저FPR 지표 |
| D8 | Kapoor & Narayanan, leakage (+ REFORMS) | Patterns 2023 (+ Sci Adv 2024) | 누수 분류 L1–L3, model info sheet |
| D9 | Pollard et al. *tableone* + Hayes-Larson et al. | JAMIA Open 2018 + J Clin Epidemiol 2019 | Table One 작성 규칙 |
| D10 | Bouthillier et al. (+ Demšar) | MLSys 2021 (+ JMLR 2006) | 데이터 표본 분산, P(A>B) |
| E1 | Hollmann et al., TabPFN v2 | Nature 2025 | v2 검증 범위(10k행, 10클래스) |
| E2 | TabPFN-2.5·3 기술보고서 + 2.6 문서 | arXiv 2025–2026 (비심사) | 버전별 한계와 OvR 필요성 |
| E3 | Grinsztajn et al. | NeurIPS 2022 D&B | 트리의 비평활 강점, 회전 민감도 |
| E4 | McElfresh et al., TabZilla | NeurIPS 2023 D&B | log loss 검정, 튜닝 효과 |
| E5 | TabArena | NeurIPS 2025 D&B | 세 층위 비교, 내부 CV |
| E6 | Gorishniy et al., numerical embeddings | NeurIPS 2022 | PLE·PLR, σ 권고 |
| E7 | Gorishniy et al., FT-Transformer | NeurIPS 2021 | 고정 분할 + 시드 15개 프로토콜 |
| E8 | Geifman & El-Yaniv, selective classification | NeurIPS 2017 | 위험–커버리지, SR 기준선 |
| E9 | SelectiveNet | ICML 2019 | 커버리지 보정과 위반 |
| E10 | Traub et al., selective classification flaws | NeurIPS 2024 | AUGRC |


## 제약 공격 10선은 정규화 L2와 이진 critical class에 머물렀다

A군 10편은 예산을 정규화 L2, L0, 달러 비용으로만 정의했고 지리·미터 예산은 한 편도 없다. 최근 벤치마크(A2, A3)는 정상 입력에서 맞게 분류한 critical class만 공격하고 제약을 어긴 예시는 강건으로 센다. 무작위 섭동 기준선은 A7에만 있다(A군 한정. B10, C3, C10, D1에도 무작위 대조가 있다). 신경망 대리 모델에서 트리로 전이하면 성공률이 **94–99%에서 14–38%로** 떨어졌고(A8), TabPFNv2는 context 조건만 바꿔도 전이 후 robust accuracy가 **9.2%와 46.0%로** 갈렸다(A10). 과거 설계의 "MLP 대리 모델 → TabPFN·트리 전이"는 이 두 결과 때문에 강건성의 근거가 될 수 없다.

#### A1. MoEvA2 / C-PGD (IJCAI 2022)

**데이터·위협모델.** *A Unified Framework for Adversarial Attack and Defense in Constrained Feature Space*(IJCAI-22, pp. 1313–1319)는 LCLD(학습 915K/테스트 305K, 특징 47개, 경계 94개·관계 제약 10개, 변경 불가 19개, 공격 대상 4,000건), CTU-13(143K/55K, 봇넷 0.74%, 특징 756개 중 432개 변경 가능, 관계 제약 360개, 389건), Malware(17,584건, 특징 24,222개, 1,308건), URL(11,430건, 제약 14개, 1,129건)을 썼다. 공격자는 분류기·특징·제약을 모두 알고(본문은 C-PGD를 white-box, MoEvA2를 grey-box로 부름), 예산은 입력을 [0,1]^n으로 정규화한 공간의 L2다(LCLD ε=0.2, CTU-13 ε=4.0, 방어 ε는 공격 ε의 1/4) ([A1 ar5iv](https://ar5iv.labs.arxiv.org/html/2112.01156); [IJCAI](https://www.ijcai.org/proceedings/2022/183)). **공격·방어.** C-PGD는 제약식을 볼록 페널티로 바꿔 손실에서 빼고 매 단계 repair와 투영을 한다. MoEvA2는 분류 점수, 거리, 제약 페널티 합을 R-NSGA-III로 동시에 최소화한다. 방어는 적대적 재학습과, XOR 이진 특징을 만들어 "원래 정의를 유지해야 한다"는 제약을 추가하는 제약 증강이다. **지표.** 제약 만족(C), 오분류(M), 둘 다(C&M)를 원본 대비 %로 보고한다. 공격 실험에서 정답 필터를 걸었는지는 "classified in class 1"이라는 문구 때문에 불명확하고, 무작위 기준선은 없다. **그림·표.** Table 2(C/M/C&M), Table 5(세대 수 민감도), Table 6(C-PGD 반복 수), Fig. 2(ε별 C&M). MoEvA2는 LCLD NN에서 C&M **97.48%**, CTU-13에서 100%였지만, C-PGD는 CTU-13에서 반복 500·1000·2000회 모두 0%였다. CTU-13의 MoEvA2는 100세대 **12.92%**에서 1000세대 **100%**로 뛰었다. 방어 조합 결과는 Table 3이 77.43%, 본문과 Table 7이 77.23%로 **본문 내 불일치**다. Fig. 2의 ε 목록 "[0.025, 0.5, 0.1, 0.2, 0.4]"에서 0.5는 0.05의 오기로 보이지만, PDF 대조 전까지는 추론이다. 재현 저장소 URL은 미확인이다.

**시사점.** C/M/C&M 분해를 그대로 가져와 제약 위반으로 걸러진 비율을 드러낸다. 업종 계층은 A1 문법의 집합 소속 제약(소분류 ∈ children(중분류) ∧ 중분류 ∈ children(대분류))으로 쓴다. 세대·반복 수 민감도 표도 필수다. 12.92%와 100%의 차이는 탐색 예산이 부족한 공격이 강건성을 과대평가한다는 직접 증거다. 반면 [0,1] 정규화 공간의 ε은 좌표에 쓰지 않는다. 정규화 폭(bounding box)에 따라 ε=0.1이 수 km도, 수십 km도 될 수 있기 때문이다.

#### A2. CAPGD / CAA (NeurIPS 2024) + 프리프린트 2311.04503

**데이터·위협모델.** *Constrained Adaptive Attack: Effective Adversarial Attack Against Deep Neural Networks for Tabular Data*는 arXiv 2406.00775 v1 HTML을 기준으로 읽었다. NeurIPS 카메라레디 PDF와의 차이는 미확인이다. 데이터는 URL(11,430건, 특징 63개), LCLD(1,220,092건), CTU-13(198,128건, 756개), WiDS(91,713건, 186개)다. LCLD 특징 수는 Table 5가 28개, 부록이 47개로 **본문 내 불일치**다. 공격은 untargeted white-box이고, 모든 데이터에 L2 ε=0.5를 쓴다. 특징 정규화 여부는 본문에서 찾지 못해 미확인이다 ([A2 arXiv](https://arxiv.org/html/2406.00775); [NeurIPS](https://papers.nips.cc/paper_files/paper/2024/hash/3106a1387b24c33bf66682e7ff393d56-Abstract-Conference.html)). **공격·방어.** CAPGD는 2ε에서 시작하는 적응형 step, momentum 0.75, 매 반복 repair를 쓴다(10회). CAA는 이미 오분류된 예시를 뺀 뒤 CAPGD를 돌리고, 실패한 예시에만 MOEVA를 돌리는 cascade다. 모델은 TabTransformer, TabNet, RLN, STG, VIME이고 방어는 Madry 적대적 학습이다. **지표.** 정상 입력에서 맞게 분류한 critical class만 공격하고, 제약 위반이나 ε 초과 예시는 정답으로 센다. **그림·표.** Table 1(공격별 범주·이산·관계 제약 지원 범위), Fig. 1–2(공격 간 Venn), Table 3(robust accuracy와 실행 시간), Fig. 3(ε·반복 수 민감도). URL/TabTransformer에서 clean 93.6%는 CAPGD 10.9%, MOEVA 18.2%, **CAA 8.9%**로 떨어졌다. 실행 시간은 CAPGD 11초, MOEVA 75초, CAA 17초였다. CTU에서는 gradient 공격 세 종이 clean과 같은 95.3%에 머물렀고, 본문은 "gradient attacks are ineffective on the CTU dataset"이라고 적었다. **본문 내 불일치**는 네 건이다. (1) 승리 횟수가 초록은 20개 설정 중 17개, 5.2절은 "한 개 빼고 전부"다. (2) 서론의 "MOEVA보다 75배 빠르다"가 Table 3의 최대 비율과 맞지 않는다. (3) ε 영향을 본문은 "little impact"라 했지만 부록 B.2는 20개 중 16개 조합에서 하락을 보고한다. (4) MOEVA 대비 격차가 본문 21.7%p, 초록 21.9다. 선행 프리프린트 2311.04503은 제목과 내용이 다른 별개 문서다(이전 메모는 2406.00775만 기록했다). 이 문서는 white-box(A), 질의 기반(B), 대리 모델 3종(C–E)에 제약 도메인 지식 유무를 곱한 10개 시나리오를 정의한다. 전이 결과는 정확도가 아니라 순위로 보고하며, 도메인 지식이 없는 공격자에게는 모델이 "completely robust in transfer attacks"였다고 적는다 ([A2b ar5iv](https://ar5iv.labs.arxiv.org/html/2311.04503)).

**시사점.** 다섯 가지를 표준 절차로 삼는다. 정답 필터와 "무효=강건" 규칙, gradient → 탐색 cascade, Venn diagram, ε·gradient 반복·탐색 반복 세 축의 민감도, 실행 시간 표다. 2311.04503의 A–E 사다리는 위협모델 표의 "지식" 축으로 그대로 쓴다. 과거의 MLP 대리 → TabPFN·트리 전이는 시나리오 C로 명시하고, 직접 공격(A)과 분리해 보고한다. 정규화 기준조차 미확인인 ε=0.5는 빌려 오지 않는다.

#### A3. TabularBench (NeurIPS 2024 Datasets and Benchmarks)

**데이터·위협모델.** *TabularBench: Benchmarking Adversarial Robustness for Tabular Deep Learning in Real-world Use-cases*는 다섯 데이터를 쓴다. CTU(198,128건, 선형 제약 360개), LCLD(1,220,092건, 특징 28개, 제약 9개), Malware(17,584건, 특징 24,222개), URL(11,430건, 제약 14개), WIDS(91,713건, 제약 31개)다. 그런데 부록은 LCLD를 특징 47·제약 10·변경 불가 19로, WIDS를 제약 30으로 적어 **본문 내 불일치**가 있다. 예산은 L2 ε=0.5이고, 정규화 공간에서 정의했는지는 미확인이다. 민감도는 ε {0.25, 1, 5}, gradient 반복 {5, 20, 100}, 탐색 반복 {50, 200, 1000}으로 본다 ([A3](https://arxiv.org/html/2408.07579); [NeurIPS](https://neurips.cc/virtual/2024/poster/97710)). **공격·방어.** 공격은 CAPGD(10회)와 MOEVA(100세대)를 묶은 CAA다. 방어는 CAA 적대적 학습과 증강 6종(CTGAN, TableGAN, TVAE, WGAN, GOGGLE, Cutmix)이다. 데이터셋당 모델은 70개이고, 전체 모델 수는 본문이 "over 200", 부록이 270이라고 적었다. 제약은 파이썬 표현식으로 정의한다. `ConstraintChecker`가 허용 오차를 두고 만족 여부를 판정하고, 위반 예시는 원래 입력으로 되돌린다. **지표.** 맞게 분류한 critical class만 공격한다. 5개 시드의 표준편차를 보고하지만 신뢰구간은 없다. **그림·표.** Table 3(구조별 ID·robust accuracy), Fig. 2(ID–robust 산점도), Fig. 3(제약을 반영한 ADV+CTR 대 반영하지 않은 ADV), Fig. 4(URL 예산 영향). LCLD의 TabTransformer robust accuracy는 표준 학습 **7.9%**에서 적대적 학습 후 **70.3%**로 올랐다. 반면 WIDS의 STG는 50.3%에서 45.2%로 오히려 떨어졌다. ID–robust Pearson 상관은 적대적 학습 후 0.15에서 0.76으로 올랐다. 서론의 "Disregarding domain constraints overstimates robustness"(원문 철자)가 Fig. 3에서 어느 방향으로 나타나는지는 그림을 보지 못해 미확인이다. 저자들은 L2만 다뤘고 이진 분류만 다뤘다는 한계를 밝혔다.

**시사점.** 허용 오차 기반 제약 검사기를 정상 행과 공격 행에 같은 직렬화, 같은 허용 오차로 적용한다. 그러면 과거 float32 대 소수점 9자리 형식 문제를 구조적으로 막을 수 있다. 제약 반영/미반영 산점도와 ID–robust 산점도는 부록 표준 그림으로 둔다. 이진 critical class 가정은 17개 지역 one-vs-rest 과제에 맞지 않는다. 공격 대상 클래스를 어떻게 정할지(모든 지역 비표적인지, 인접 지역 표적인지) 먼저 고정해야 한다.

#### A4. Kireev, Kulynych, Troncoso (NDSS 2023)

**데이터·위협모델.** *Adversarial Robustness for Tabular Data through Cost and Utility Awareness*는 세 데이터의 특징마다 달러 비용을 매겼다. TwitterBot(계정 3,400여 개, 수치 특징 19개), IEEE-CIS(거래 약 60만 건, 예: card_type $20), HomeCredit(약 30만 명, 특징 33개 중 28개 변경 가능, 예: 위조·영구 변경 $1,000)다. 공격자는 점수를 받는 black-box다. 예산은 Lp 거리가 아니라 비용 상한 ε이고, 효용 상한(UB) 공격자는 이득에서 비용을 뺀 값이 τ 이상일 때만 공격한다. 변경 가능 특징은 서로 독립이라고 가정하며, 의미 보존은 요구하지 않는다. arXiv v2 확장판을 읽었고 NDSS 게재본과의 차이는 미확인이다 ([A4 ar5iv](https://ar5iv.labs.arxiv.org/html/2208.13058); [NDSS](https://www.ndss-symposium.org/ndss-paper/adversarial-robustness-for-tabular-data-through-cost-and-utility-awareness/)). **공격·방어.** 실행 가능한 예시를 노드로 둔 그래프 탐색(Universal Greedy 등)으로 공격한다. PGD 기준선은 미분 가능한 TabNet에만 돌렸다. 방어는 비용 상한(CB)과 효용 상한(UB) 적대적 학습이다. **지표.** 성공률의 분모는 테스트 전체이고, "정상 입력에서 맞게 분류됐고 공격이 성공한" 경우만 분자에 넣는다. 비용과 효용은 성공한 공격에서만 평균한다. 기준 정확도표는 clean / robust(변경 가능 특징을 지운 모델) / random을 보고한다(TwitterBot 0.775/0.773/0.566 등). 이 값이 어느 모델의 정확도인지는 미확인이다. **그림·표.** Fig. 1(UG·PGD·UCS 비교), Fig. 2–4(CB 공격, CB·UB 학습), Table 8(beam 크기). IEEE-CIS 성공률은 비용 상한 10에서 **45.32%**, 상한이 없을 때 **68.20%**였다. UG가 찾은 예시의 비용은 최소 비용 대비 TabNet에서 약 1.03배, 전체 평균 1.80배였다. HomeCredit에서 UB 학습은 정확도 손실 없이 성공률을 약 40% 줄였다. 반대로 CB 학습(ε=4000)은 UB 공격자의 효용을 오히려 올리기도 했다. Table 1의 IEEE-CIS 열 머리글은 추출 과정에서 깨졌다.

**시사점.** 원래 단위 예산의 유일한 선례다. 좌표는 미터로, 범주는 계층 수준별 변경 비용(예: 소분류만 바꾸면 1, 중분류까지 2, 대분류까지 3)으로 예산을 정의하는 근거가 된다. "변경 가능 특징을 지운 모델"은 우리 데이터에서 "범주만 쓴 모델"과 "좌표만 쓴 모델"이 된다. 두 모델을 비교하면 지역 정보가 어느 특징에서 오는지 분해할 수 있다. CB 학습의 역효과는 방어자와 공격자의 위협모델이 어긋나면 방어가 해가 될 수 있음을 보여 준다. 그래서 탐지기 학습에 쓰는 공격과 평가에 쓰는 공격을 분리한다. 계층 코드는 서로 독립이 아니므로 특징 독립 가정은 버린다.

#### A5. PCAA (ICML 2023)

**데이터·위협모델.** *Probabilistic Categorical Adversarial Attack and Adversarial Training*(PMLR 202:38428–38442. arXiv 판 제목은 "and" 대신 "&")은 네 데이터를 썼다. IPS(242,467건, 특징 20개 × 범주 1,103개, 레이블 3개), Splice(3,190건, 특징 60개, 범주 5개), AG's News, IMDB이고, 모든 특징이 범주형이다. 예산은 바뀐 특징 수 L0 ε=1–5다. gradient를 쓰므로 white-box를 전제하지만 본문은 그 용어를 쓰지 않는다. 범주 간 계층 제약은 찾지 못했다(미확인) ([A5 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.09364); [PMLR](https://proceedings.mlr.press/v202/xu23e.html)). **공격·방어.** 특징마다 독립인 범주 분포를 Gumbel-Softmax로 재매개화해 최적화하고 표본을 뽑는다. 방어는 그 분포에서 뽑은 예시로 하는 적대적 학습 PAdvT다. 하이퍼파라미터 C, τ, n_g, I, λ, γ는 미확인이다. **지표.** ζ마다 표본 100개를 뽑아 하나라도 성공하면 성공으로 센다. 분모는 명시되지 않았다. 5회 실행의 95% 신뢰구간과 실행 시간을 보고한다. **그림·표.** Table 2(ε별 SR과 시간), Fig. 2(1−SR 대 시간). IPS에서 PCAA의 SR은 ε=1의 67.56%에서 ε=5의 96.63%로 올랐다. 전수 탐색 SA는 ε=2에서 **81.24%**로 PCAA(**80.51%**)보다 약간 높았지만 2,028초가 걸렸고, ε≥3에서는 10시간을 넘겼다. PCAA는 12–20초였다. ICML 판과 arXiv v3의 차이는 미확인이다.

**시사점.** PCAA의 장점은 특징과 범주가 많을 때의 속도인데, 우리 범주 특징은 3개뿐이다. 계층상 유효한 (대, 중, 소) 조합을 L0 ≤ 3 안에서 전부 열거하면 범주 공격의 정확한 최악값을 얻는다. 따라서 PCAA는 전수 열거와 대조하는 기준선으로만 둔다. 특징을 서로 독립인 분포로 다루면 계층을 어긴 코드가 나오므로 유효성 필터를 반드시 붙인다.

#### A6. LowProFool (NeurIPS 2019 Workshop on Robust AI in Financial Services)

**데이터·위협모델.** *Imperceptible Adversarial Attacks on Tabular Data*는 German Credit, Australian Credit, Default Credit Card, Lending Club 네 금융 데이터를 쓴다(표본·특징 수는 미확인). 순서 없는 범주형은 제거했고, 테스트 250건·검증 50건으로 나눴다. 공격자는 white-box이고, 각 특징과 타깃의 |Pearson 상관|으로 가중한 L2를 지각 척도로 쓴다. 가중치 스케일링 서술과 수식이 서로 달라 **본문 내 불일치**가 있다 ([A6 ar5iv](https://ar5iv.labs.arxiv.org/html/1911.03274)). **공격.** 손실 + λ‖v⊙r‖을 gradient descent로 줄이고, 관찰된 [min, max] 범위로 clip한다(λ, N 미기재). 방어는 평가하지 않았다. **지표.** 성공률의 분모가 테스트 전체이고 정답 필터는 없다. 섭동 크기는 각 원본에서 최근접 이웃까지의 평균 거리(MD_O, WMD_O)와 비교한다. **그림·표.** Table 1(SR, 노름, MD_O), Fig. 2(섭동 대 최근접 이웃 거리 비율). German에서 SR은 LowProFool 0.94, DeepFool 1.0, FGSM 0.192였다. 대부분 데이터에서 평균 섭동은 이웃 거리보다 약 60%, 가중 섭동은 약 77% 작았다. Australian만 가중 섭동이 이웃 거리의 약 4배였다. 한편 A2의 Table 2에서 LowProFool은 제약이 있는 LCLD/TabTransformer 정확도를 69.5%에서 69.2%로만 낮췄다 ([A2](https://arxiv.org/html/2406.00775)).

**시사점.** MD_O 개념은 "과거 0.7–3.6 m 이동이 의미 있는 크기였나"를 판정하는 기준이 된다. 달성 이동 거리를 최근접 POI 거리와 시도 경계 거리 분포 위에 겹쳐 그린다. 반면 세 가지는 따르지 않는다. 범주형 제거, 테스트 전체 분모(오분류 표본이 성공률을 부풀린다), Pearson 가중(17개 클래스에서 좌표와 레이블의 선형 상관은 의미가 없다)이다.

#### A7. FENCE (ACM Transactions on Privacy and Security 2022)

**데이터·위협모델.** Chernikova·Oprea의 *FENCE: Feasible Evasion Attacks on Neural Networks in Constrained Environments*(dblp 기준 TOPS 25(4) 34:1–34:34. DOI 10.1145/3544746은 집계 사이트에서만 확인)는 두 데이터를 썼다. 하나는 CTU-13 Neris 시나리오 1·2·9다(원시 3,712,935건, 1분 집계 공학 특징 756개, 학습 악성 3,869·정상 194,259). 다른 하나는 비공개 MADE다(특징 89개, 도메인 227,033개, 테스트 악성·정상 각 500건). MADE의 변경 가능 특징 수는 본문이 31개, Table 6 행 수가 38개로 **본문 내 불일치**다. 주 설정은 테스트 시점 white-box 회피이고, 전이 설정의 공격자는 특징 표현만 안다. 예산은 L2 d_max 2–20이며, 특징을 스케일링한 뒤 거리를 쟀는지는 미확인이다 ([A7 ar5iv](https://ar5iv.labs.arxiv.org/html/1909.10480); [dblp](https://dblp1.uni-trier.de/rec/journals/tissec/ChernikovaO22.html)). **공격·방어.** gradient가 큰 변경 가능 특징을 고르고, feature family의 대표 특징을 바꾼 뒤 의존 특징을 함께 갱신하고 투영한다. 네트워크 공격자는 트래픽을 "추가만" 할 수 있다. 방어는 거리 20 Projected 공격으로 한 적대적 학습이다(AUC 89%, 거리 20 성공률 16.5%). **지표.** MADE의 분모는 FFNN이 맞게 분류한 악성 412건이다. 네트워크 실험의 분모가 407건인지 397건인지는 명시되지 않았다. 공격받은 상태의 ROC와 AUC도 보고한다. **그림·표.** Fig. 4(성공률, ROC, 갱신된 포트 수), Fig. 8(Projected, Penalty, C&W, 사후 투영 비교), Table 16–17(전이). A군에서 유일하게 무작위 기준선이 있다. MADE 거리 20에서 FENCE **98.3%**, Baseline 1(무작위 특징 선택) **91.7%**, Baseline 2(+N(0,1) 크기) 57%였다. 원시 네트워크 거리 2에서는 FENCE 100%, Baseline 2 73%였다. 제약 없는 C&W를 사후 투영하면 412건 중 **2건**만 성공했다(본문에는 "0.005%"라는 다른 표기도 있다). FFNN → LR/RF 전이는 불균형 비율 1에서 40%/51.7%, 비율 50에서 98.2%/94.8%였다. 이 열 대응은 캡션 순서로 추정한 것이다.

**시사점.** "같은 거리 무작위 이동"과 "무작위 유효 범주 교체" 기준선의 직접 선례다. Baseline 1이 91.7%까지 나온 것은 경계 근처 표본이 많으면 무작위로도 대부분 뒤집힌다는 뜻이다. 이 기준선이 없으면 적대적 취약성과 경계 근접성을 구분할 수 없다. 사후 투영의 2/412 실패는 지역 보존·좌표 범위 제약을 최적화 루프 안에 넣어야 한다는 근거다. family 갱신은 대·중·소분류를 함께 갱신하는 방식의 모형이 된다.

#### A8. Mathov et al. (Knowledge-Based Systems 2022)

**데이터·위협모델.** 세 데이터를 썼다. HCDR(약 30만 건, 특징 52개, 변경 불가 2개), ICU(약 9.1만 건, 126개, 변경 불가 81개), Airbnb(약 5.7만 건 가격 회귀, 157개, 변경 불가 48개)다. 범주는 연속 정수로 인코딩했다. 공격자는 학습 데이터를 갖고, triplet loss embedding 대리 모델에서 만든 예시를 DT, RF, LightGBM으로 전이한다. 예산은 L0다 ([A8 ar5iv](https://ar5iv.labs.arxiv.org/html/2010.03180)). 저널판(KBS 242, 108377) 제목은 *Not all datasets are born equal: On heterogeneous tabular data and adversarial examples*이고, arXiv 판은 "Heterogeneous Data"로 다르다. 저널판 본문은 읽지 못했다 ([researchr](https://researchr.org/publication/MathovLKSE22/bibtex)). **공격.** L0 JSMA 변형(트리 대상은 정보 이득 기준)으로 특징을 고르고, Adam step 뒤 일관 집합으로 Project한다. 결합 확률 기준인 ε-consistency를 정의했지만 실험에서 강제하지 않았다. 방어는 평가하지 않았다. **지표.** 과제별 500건 공격 집합 기준 성공률과 전이율을 보고한다. 괄호 안 "adjusted attack" 값의 정의는 미확인이다. 무작위 기준선과 유효성 지표는 없다. **그림·표.** Fig. 2(L0 히스토그램, 대부분 특징 1–2개만 바꿈), Table 3(대리 모델 성공률), Table 4(전이율). 대리 모델 성공률은 HCDR 98.20%, ICU 94.40%, Airbnb 99.80%였다. 그러나 트리 전이율은 HCDR **35.85–38.29%**, ICU **20.40–27.00%**, Airbnb **14.42–21.36%**에 그쳤다.

**시사점.** 과거 설계(신경망 대리 → 트리·TabPFN 전이)와 구조가 가장 가까운 선례이며, 전이 성공률만으로 트리 강건성을 주장하면 안 된다는 직접 근거다. 트리에는 탐색 기반 직접 공격을 병행한다. ε-consistency는 "공격 후 (좌표, 업종 코드) 조합이 그 지역에 실제로 있을 법한가"를 보는 결합 타당성 검사로 옮겨 온다. 범주를 연속 정수로 인코딩하면 범주 사이에 가짜 순서가 생기므로 피한다.

#### A9. Cartella et al. (SafeAI 2021, AAAI 공동 개최 워크숍)

**데이터·위협모델.** *Adversarial Attacks for Tabular Data: Application to Fraud Detection and Imbalanced Data*는 German Credit 1,000건을 주 데이터로 썼다(승인 700, 거절 300을 사기로 간주. 특징 20개를 one-hot으로 펼쳐 61개. 학습 70/테스트 30). 편집 불가 특징 4개와 심사자가 확인하는 필드 10개를 가정했다. IEEE-CIS도 썼지만 상세 결과는 보고하지 않았다. 대리 모델 시나리오를 가정했으나 실험은 XGBoost에 직접 공격했고, 질의 예산은 미기재다 ([A9 ar5iv](https://ar5iv.labs.arxiv.org/html/2101.08030)). **공격.** ART의 ZOO, Boundary, HopSkipJump에 네 가지를 하나씩 넣었다. 사용자 정의 임계값 τ, 자료형별 현실적 값 보정(Table 1), 편집 가능 마스크, 확인 여부·중요도 가중 노름이다. 방어는 평가하지 않았다. **지표.** 맞게 탐지된 사기만 공격한다(건수 미기재). 성공률 외에 비현실적 값 비율, 바뀐 확인 필드 수, 바뀐 편집 불가 필드 수를 보고한다. **그림·표.** Table 2(구성 5단계 ablation), Tables 3–5(공격별 결과), Table 6(예시). 성공률은 수정하지 않은 ART에서 **0%**였고, 임계값 τ=0.192를 넣자 세 공격 모두 **100%**가 됐다. 비현실적 값 비율은 Boundary 47.6%, HopSkipJump **87.0%**, ZOO 1.6%였다가 보정 후 0%가 됐다. 실서비스에 제출한 44건 가운데 35건(약 80%)의 위험 점수가 낮아졌고, 6건(13.6%)이 사람 심사 없이 자동 승인됐다.

**시사점.** 결정 규칙을 공격 목적함수에 명시해야 한다. 17-class에서 argmax를 쓰는지, OvR 클래스별 임계값을 쓰는지가 성공률을 0%와 100%로 가를 수 있다. 자료형 보정을 루프 안에 넣고 비현실적 값 비율을 지표로 보고하면 float32 대 소수점 9자리 문제가 바로 이 지표에 잡힌다. 제약을 하나씩 켜는 ablation 표 형식도 가져온다.

#### A10. Djilani et al. (IEEE SaTML 2026)

**데이터·위협모델.** *On the Robustness of Tabular Foundation Models: Test-Time Attacks and In-Context Defenses*(arXiv 2506.02978 v2)는 TabPFNv2와 TabICL을 TabularBench 모델, XGBoost, RF와 비교했다(MLP는 없다). 데이터는 LCLD(특징 28, 비선형 제약 9), URL(63, 14), WIDS(186, 선형 31)다. Malware와 CTU는 FM의 특징 수 한계(약 500개) 때문에 제외했고, context는 최대 10k로 제한했다. **범주형 특징은 다루지 않는다.** 공격자는 가중치와 context에 모두 접근하는 white-box다. 다만 테스트 입력만 섭동하고 context는 오염시키지 않는다. 공격 ε=0.5, 방어 ε=0.3이며, 노름 종류(L2/L∞)·정규화 여부와 FM을 통과하는 gradient 계산 방식은 미확인이다 ([A10 HTML](https://arxiv.org/html/2506.02978)). **공격·방어.** 공격은 CAPGD(10회. XGB와 RF에는 적용하지 않음)와 CAA(MOEVA 100회)다. 방어는 가중치를 갱신하는 AFT와, 가중치는 고정하고 context만 적대 예시로 바꾸는 AICL이다. **지표.** 양성 클래스 robust accuracy(이진 과제에서는 recall과 같다), clean MCC, 시드 5개다. 정답 필터를 걸었는지와 제약 위반을 어떻게 셌는지는 미확인이다. **그림·표.** Table I(clean/CAPGD/CAA), Fig. 1–4(ε, CAPGD 반복 수, MOEVA 반복 수, context 크기), Table II(전이 행렬), Table III(context 조건별 FM 간 전이), Table IV(AFT 대 AICL). LCLD에서 TabPFNv2는 59.7/22.4/**9.0**, RF는 64.6/N/A/27.5였다. AICL은 LCLD/TabPFNv2의 robust accuracy를 9.0%에서 **41.2%**로 올렸지만 AFT는 12.0%였다. FM 간 전이는 context가 10% 부분집합이면 46.0, 같은 분포면 32.6, 정확히 같은 context면 9.2로 갈렸다. 서론은 LCLD/TabPFNv2의 CAA 결과를 8.5%로, Table I은 9.0%로 적어 **본문 내 불일치**다. 저자들은 CAPGD만 쓰는 평가가 "false sense of security"를 줄 수 있다고 경고했다.

**시사점.** TabPFN은 미분 가능하고 우리 특징은 5개뿐이므로, 대리 모델을 거치지 않고 직접 white-box 공격을 한다. 전이를 보조 결과로 넣을 때는 대상 TabPFN의 context가 대리 모델의 학습 데이터와 같은지 반드시 기록한다. 이 논문은 범주형을 다루지 않았다. 따라서 "범주 코드 공격이 TabPFN에 미치는 영향"은 선행 근거가 없는 우리 고유의 검증 항목이다.

## 탐지 10선에서는 98% 탐지가 적응형 공격 앞에서 100% 우회로 뒤집혔다

B군의 결론은 한 문장이다. 공격자가 탐지기를 모르는 조건에서 얻은 높은 탐지율은, 탐지기를 아는 적응형 공격이 나오면 대부분 무너졌다(B2, B4, B5, B6). 정형·트리 계열(B1, B8, B9, B10)은 처음부터 적응형 탐지 평가를 하지 않았고, 우리가 기준선으로 쓰는 URE는 탐지기가 아니다. 살아남은 평가 기준은 세 가지다. 탐지기를 목적함수에 넣은 적응형 공격, 고정 FPR(= clean 보존) 운영점의 TPR, 기각을 포함한 파이프라인 강건 위험 R_adv-det이다.

#### B1. URE: Universal Robust Embeddings (NeurIPS 2023)

**데이터·위협모델.** *Transferable Adversarial Robustness for Categorical Data via Universal Robust Embeddings*(Kireev, Andriushchenko, Troncoso, Flammarion)는 IEEECIS(약 60만 건), BAF(약 100만 건), Credit(약 2천만 행)를 랜덤 언더샘플링으로 균형화하고, **수치형 특징을 10개 구간으로 binning**했다. 과제 설명에 적힌 "Kireev, Kulynych, Troncoso"는 NDSS 2023 비용 인지 논문(A4)의 저자 구성이므로 바로잡는다. 위협모델은 범주 특징별 비용 행렬(불가능한 변경은 비용 ∞)의 합을 금전 예산 ε 안에 둔다. 공격자는 사기 → 정상 한 방향만 노리며, 평가 공격은 Kireev et al.(2022)의 그래프 탐색이다. 그 공격이 임베딩 방어에 적응하는지는 서술되지 않았다 ([B1 arXiv](https://arxiv.org/html/2306.04064); [NeurIPS](https://papers.neurips.cc/paper_files/paper/2023/hash/22a25fc3da528794d52664dacc7bd470-Abstract-Conference.html)). **방어.** 네 단계다. (1) Cat-PGD(one-hot 볼록 껍질 완화와 Dykstra 투영), (2) TabNet 첫 층 임베딩의 이중수준 학습, (3) 백분위 임계값 τ로 가까운 임베딩 병합, (4) 병합된 임베딩 위에서 RF, LightGBM, 부스팅 스텀프, CatBoost를 일반 학습한다. **논문에 적대적 예제 탐지는 없다.** **지표.** clean·robust accuracy와 학습·병합 시간이다. 예측을 바꾸지 못한 공격을 어떻게 집계했는지는 서술되지 않았다. **그림·표.** Fig. 1(ε별 TabNet 결과, 정확한 값 미확인), Table 1(URE 적용 전후), Table 2(학습 시간), 부록 Table 4(τ 효과). RF·IEEECIS에서 robust는 **48.0 → 81.0**, clean은 83.6 → 81.0이었고, LGBM·IEEECIS의 robust는 53.9 → 78.5였다. BAF·GBS에서 τ를 0에서 0.15로 올리면 robust는 48.3 → 70.9, clean은 74.9 → 71.6이었다. RF-R 같은 항목은 clean과 robust 값이 같은데(81.0/81.0), 논문은 이를 설명하지 않는다. 후속 적응형 검증 논문은 찾지 못했다(미확인).

**시사점.** URE embedding + RF를 탐지기로 쓰는 것은 우리가 만든 변형 용법이고, 그 탐지 성능은 우리 실험이 처음 내는 주장이다. 원논문처럼 좌표도 10개 구간 수준으로 거칠게 나눴다면 10–1000 m 이동은 구간을 거의 바꾸지 못한다. 그러면 입력 표현이 같아지므로 좌표 공격 AUC 0.500은 **구조적으로 당연한 결과**일 수 있다. URE 구현의 좌표 해상도를 먼저 점검한다. 또 병합된 군집 안에서 범주를 바꾸는 공격은 URE+RF에 보이지 않는다는 점도 위협 목록에 넣는다.

#### B2. Carlini & Wagner 2017: 탐지기 10종 우회 (AISec'17)

**데이터·위협모델.** *Adversarial Examples Are Not Easily Detected: Bypassing Ten Detection Methods*는 MNIST(CNN 99.4%)와 CIFAR-10(ResNet 91.5%)에서 공격자 지식을 세 단계로 정의했다. zero-knowledge는 탐지기의 존재를 모른다. perfect-knowledge는 탐지기 구조와 파라미터를 알고 분류기와 탐지기를 동시에 회피한다. limited-knowledge는 학습된 탐지기는 모르고 대리 모델로 전이한다 ([B2 ar5iv](https://ar5iv.labs.arxiv.org/html/1705.07263)). **공격.** 대상은 2차 분류기형(Grosse, Gong, Metzen), PCA형, 분포형(MMD, KDE), 정규화형(dropout, mean blur) 탐지기 10종이다. 탐지기 logit을 N+1번째 클래스로 붙인 결합 모델 G(x)에 C&W L2를 쓰거나, dropout 네트워크 K개의 손실을 평균하거나, 저우도에 벌점을 주는 식으로 결합 손실을 만들었다. **지표.** 표적 공격이므로 표적 클래스로 분류되면서 탐지를 피해야 성공이다. **그림·표.** Fig. 1(방어별 예시), Fig. 3(PCA 차원별 왜곡), 본문 수치. Grosse 탐지기는 zero-knowledge에서 **98.5%**를 탐지했지만 perfect-knowledge에서는 공격 성공 **100%**였고, 평균 L2 왜곡은 2.05에서 2.26으로만 늘었다. Metzen은 CIFAR에서 FPR 28%일 때 TPR 81%였다. KDE는 CIFAR에서 적대 예제의 우도가 원본보다 높은 경우가 80%였다. 저자들이 "the only defense we evaluate that is not completely broken"이라 평한 Feinman dropout도 공격 성공 98%, 왜곡 2.05 → 3.68이었다. 권고는 다섯 가지다. 강한 공격, 결합 손실 white-box, **FPR 1%에서의 TPR**과 ROC 보고, MNIST 외 데이터로 평가, 코드 공개(10편 중 7편 미공개)다.

**시사점.** 범주·혼합 공격 AUC 0.95–0.999가 탐지기를 모르는 공격에서 나왔다면, 그것은 강건성의 증거가 아니라 "공격이 탐지기를 신경 쓰지 않았다"는 증거에 가깝다. 두 탐지기 각각에 대해 그 탐지기를 목적함수에 넣은 perfect-knowledge 공격을 따로 만들고, 지식 3단계를 위협모델 표에 명시한다.

#### B3. Tramèr 2022: 탐지는 분류만큼 어렵다 (ICML 2022)

**이론과 평가 방식.** *Detecting Adversarial Examples Is (Nearly) As Hard As Classifying Them*의 정리 4·5는 두 방향의 함의를 보인다. 거리 ε에서 탐지 포함 강건 위험이 β인 탐지기가 있으면, ε/2에서 강건 위험이 β 이하인 (비효율) 분류기를 만들 수 있다. 역으로 ε/2에서 강건한 분류기가 있으면 ε에서 강건한 탐지기를 만들 수 있다. Def. 3에 따르면 섭동 입력은 기각되거나 정답으로 분류되면 오류가 아니고, 깨끗한 입력을 기각하면 오류다. 고정 임계값에서는 R_adv-det ≤ FPR + FNR + R(f_det)라는 비관적 상한(Eq. 4)이 성립한다 ([B3 HTML v2](https://arxiv.org/html/2107.11630v2)). 새 데이터 실험은 없고, 기존 탐지 논문의 주장값을 ε/2의 SOTA 분류기 강건 정확도와 대조한다. **그림·표.** Table 1은 의심 사례를 표시한다. 예를 들어 Grosse 2017(MNIST, 주장 ≥98% 대 SOTA 94%), Ma et al. 2018 LID(MNIST ℓ2 4.2, ≥99% 대 72%), Lee et al. 2018(CIFAR-10 ℓ∞ 20/255, ≥81% 대 59%)이다. 의심 사례 수는 **개수 불일치**가 있다. 초록은 "13개 중 11개"인데, HTML v2 표를 자동으로 세면 서로 다른 방어 14개 중 12개다 ([abs](https://arxiv.org/abs/2107.11630)). Table 2에서 인증 분류기(CIFAR-10, 4/255에서 39%)가 함의하는 탐지기와 실제 인증 탐지기(37%)는 ±2% 안에서 일치했다. **권고.** R_adv-det을 특정 ε에서 보고한다. AUC 하나로는 쓸모 있는 상한을 얻을 수 없으므로 FPR/FNR 쌍이나 ROC를 보고한다. 적응형 공격으로 평가한다. 예측을 바꾸지 않는 "무해한 섭동"은 따로 논의하지 않는다.

**시사점.** 좌표는 2차원이라 ε/2 반경 원판을 격자로 탐색하는 정리 5의 탐지기를 실제로 계산할 수 있다. 이것을 좌표 공격 탐지의 원리적 기준선으로 둔다. 행정 경계에서 ε/2 안에 있는 POI는 그 거리 안에서 레이블이 바뀌므로 원리적으로 강건 분류가 불가능하다. 따라서 경계 근처 POI 비율이 좌표 공격 탐지 성능의 상한을 정한다. 좌표 공격 AUC 0.500에서 FPR 5%이면 TPR도 약 5%이므로 Eq. 4의 상한이 1에 가까워진다. "좌표 공격 방어"라는 주장은 성립하지 않는다. 범주형 AUC 주장을 유지하려면 같은 범주 비용 예산의 절반에서 강건한 지역 분류기가 존재해야 하므로, TabPFN의 범주형 강건 정확도(ε/2)를 함께 측정한다. 1000 m 이동이 경계를 넘어 정답이 바뀌는 경우는 Tramèr가 전제한 "ε-볼 안 레이블 불변"을 깨므로 별도 범주로 뺀다.

#### B4. MagNet (CCS 2017)과 Carlini & Wagner의 우회 (arXiv 1711.08478)

**데이터·위협모델.** *MagNet: a Two-Pronged Defense against Adversarial Examples*는 MNIST(학습 55,000/검증 5,000/테스트 1,000, 분류기 99.4%)와 CIFAR-10(45,000/5,000/10,000, 90.6%)을 썼다. 공격자는 분류기를 항상 안다고 보고, 지식을 세 단계로 나눴다. blackbox는 방어 파라미터를 모르고, graybox는 구조·하이퍼파라미터·학습 데이터까지 알며, whitebox는 파라미터까지 안다. whitebox 방어는 제시하지 않았고, 저자들 스스로 whitebox에서 성능이 "degraded sharply"였다고 적었다 ([B4 ar5iv](https://ar5iv.labs.arxiv.org/html/1705.09064)). **방어.** 오토인코더 재구성 오차 탐지기, 입력과 재구성 입력에 대한 softmax의 JS 발산 탐지기(T=10, 40), 입력을 매니폴드로 끌어당기는 reformer로 구성된다. graybox에 대비해 다양성 정규화로 학습한 오토인코더 8개 가운데 하나를 무작위로 고른다. 임계값은 정상 검증셋의 FPR로 정했다(MNIST 0.001 이하, CIFAR 0.005와 0.01). **지표.** 탐지율이 아니라 파이프라인 분류 정확도를 보고했다. 정상 입력 정확도는 MNIST 99.4 → 99.1, CIFAR 90.6 → 86.8로 내려갔다. 탐지된 예제를 정확도에서 어떻게 집계했는지는 미확인이다. **그림·표.** Table 6(방어 적용 전후, Carlini L2에서 MNIST 0.0 → 99.5%, CIFAR 0.0 → 93.7%), Table 7(graybox 결과. 공격과 시험에 쓴 오토인코더가 같으면 **0.0–0.1%**, 다르면 약 90.5–94.1%, 무작위 선택이면 80.3–81.7%), Fig. 5(confidence별 정확도 dip). 후속 short paper인 *MagNet and "Efficient Defenses Against Adversarial Attacks" are Not Robust to Adversarial Examples*(게재처 미표기)는 자체 오토인코더 32개를 대리로 학습하고 reformer 손실과 detector 손실을 모두 더해 공격했다. 결과는 MNIST 성공 **99%**(L2 1.64 → 2.25), CIFAR-10 **100%**(0.30 → 0.45)였다. APE-GAN의 재구성은 원본에서 평균 5.8 떨어져, 적대 예제(4.3)보다 오히려 멀었다 ([1711.08478](https://ar5iv.labs.arxiv.org/html/1711.08478)).

**시사점.** 우리 탐지기의 특징별 corruption head(다른 특징으로 재구성한 값과 비교)는 MagNet 재구성 탐지기와 같은 계열이다. 따라서 분류 손실과 탐지 점수를 함께 최소화하는 공격을 넣어야 한다. 업종 코드 세 개로는 좌표를 km 수준으로도 재구성할 수 없다. 그렇다면 10–1000 m 이동은 재구성 오차의 자연 분산에 묻힌다는 가설이 가장 간단하고, 정상 POI 재구성 오차의 분위수를 먼저 측정하면 반증할 수 있다. Table 7 대각선(0.0–0.1%)은 "작은 우위가 시드에 좌우됐다"는 우리 관찰과 같은 구조다. 그래서 시드마다 그 시드의 탐지기 사본을 겨냥한 graybox·적응형 공격을 따로 한다.

#### B5. Feature Squeezing (NDSS 2018)

**근거 범위.** *Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks*(Xu, Evans, Qi)는 ar5iv 변환본이 비어 있고 PDF 텍스트를 추출하지 못했다. 그래서 **본문의 데이터셋별 탐지율, ROC-AUC, 표·그림 번호가 모두 미확인**이다. 아래는 초록, 공식 재현 문서, 후속 논문으로 확인한 내용이다 ([abs](https://arxiv.org/abs/1704.01155)). **메커니즘·운영점.** 색 비트 깊이 축소와 공간 평활화로 압축한 입력의 예측을 원본 예측과 비교하고, 여러 squeezer의 L1 차이 최댓값으로 결합한다. MNIST는 1-bit + 2×2 median, CIFAR-10은 5-bit + 2×2 median + non-local means다. 임계값은 정상 입력 FPR 5% 이하이고, 재현 문서의 탐지 명령도 `fpr=0.05`다. 재현 문서 Section 9에 MNIST 적응형 공격 설정(`detector_threshold=0.002915`)이 있지만 결과 수치는 미확인이다 ([재현 문서](https://github.com/mzweilin/EvadeML-Zoo/blob/master/Reproduce_FeatureSqueezing.md); [Sharma & Chen](https://ar5iv.labs.arxiv.org/html/1803.09868)). **후속 점검.** Tramèr Table 1은 이 방어를 ImageNet ℓ2 1.0에서 주장 ≥67% 대 SOTA 54%인 의심 사례로 표시했다. Sharma & Chen(arXiv 1803.09868)은 원 논문과 같은 설정·임계값에서 공격 confidence만 높였다. 그러자 MNIST C&W의 비표적 성공률이 κ=10의 **0%**에서 κ=40의 **87%**(Next 97%, LL 100%)로 올랐고, CIFAR-10에서는 κ=70에서 100%였다. 다만 공격자가 squeezer를 알고 설계했는지는 명시되지 않았다. He et al. 2017(arXiv 1706.04701)이 Feature Squeezing을 공격 대상에 포함했는지는 초록에 이름이 없어 미확인이다 ([He et al.](https://arxiv.org/abs/1706.04701)).

**시사점.** FPR 5% 고정 임계값은 우리 95% clean 보존과 정확히 같은 운영점이다. 0%가 87–100%로 뒤집힌 결과는, 공격 강도 곡선 없이 낸 탐지 주장이 쉽게 뒤집힌다는 뜻이다. 범주형 공격도 비용 예산과 반복 수를 늘려 가며 탐지율 곡선을 보고한다.

#### B6. LID (ICLR 2018)와 후속 비판

**데이터·방법.** *Characterizing Adversarial Subspaces Using Local Intrinsic Dimensionality*(Ma et al.)는 MNIST(99.29%), CIFAR-10(84.56%), SVHN(92.18%)에서 정상 미니배치(크기 100) 기준 k-NN MLE로 층별 LID를 구하고 로지스틱 회귀 탐지기를 학습했다. 학습 데이터에는 **같은 크기의 노이즈를 더한 예제를 음성으로** 넣었다. ICLR 2018 게재는 Athalye et al.이 이 논문을 "ICLR 2018 accepted defenses"로 분석한 것을 근거로 간접 확인했다 ([B6 ar5iv](https://ar5iv.labs.arxiv.org/html/1801.02613)). **지표·필터.** 탐지 AUC를 쓰고 공격별로 탐지기를 학습했다. 오분류된 정상 이미지는 뺐지만, 실패한 공격을 걸렀는지는 서술하지 않았다. Opt 공격 후 MNIST 정확도가 3.92%이므로 실패한 예제가 일부 남아 있었다. **그림·표.** Table 1(Opt 공격 AUC: MNIST 99.24, CIFAR 98.94, SVHN 97.60), Table 2(FGM으로 학습 → BIM-b 91.61, Opt 93.32), Table 3(저자 자체 적응형 공격의 실패율 100%), Table 4(Opt MNIST 평균 L2 4.21. Tramèr Table 1의 ε=4.2와 일치). **후속 비판.** Athalye, Carlini, Wagner는 탐지기를 모르는 고신뢰 C&W(ℓ∞ 0.015)만으로 정확도를 약 2%까지 낮췄다. 이때 LID는 **적대 예제의 97%를 정상으로** 판정했다(정상 테스트는 98%를 정상 판정) ([Athalye](https://ar5iv.labs.arxiv.org/html/1802.00420)). Lu, Chen, Yu는 같은 공격·같은 confidence로 학습해도 결과가 나쁨을 보였다. CIFAR C&W에서 κ=0의 AUC 99.05%·탐지율 89.17%가 κ=20에서 83.24%·**43.18%**로 떨어졌다. 여러 κ를 섞어 학습하면 오히려 나빠졌고, 전이 공격 탐지율은 1.01–17.70%였다 ([Lu et al.](https://ar5iv.labs.arxiv.org/html/1803.09638)).

**시사점.** 저자 자체 적응형 공격의 100% 실패는 강건성의 증거가 되지 못했다. 우리도 "적응형 공격이 실패했다"를 결론으로 쓰기 전에 경사 없는 탐색, 고신뢰 공격, 탐지 점수가 0에 가까운 범주 조합의 전수 열거를 모두 시도한다. 같은 크기의 노이즈를 음성으로 둔 LID의 설계는, 좌표 공격과 같은 거리의 무작위 지터(GPS 오차 수준)를 음성 대조군으로 넣는 근거가 된다.

#### B7. Mahalanobis (NeurIPS 2018)

**데이터·방법.** *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks*(Lee et al.)는 CIFAR-10, CIFAR-100, SVHN에서 DenseNet-100과 ResNet-34의 층별 특징에 공분산을 공유하는 클래스 조건부 가우시안을 맞췄다. 여기에 점수를 높이는 입력 전처리와 층별 점수의 로지스틱 회귀 앙상블을 더했다. 탐지기는 **테스트 샘플의 10%를 무작위로 골라** 학습하고 나머지로 평가했다. "unknown attack" 설정은 FGSM으로 학습하고 BIM, DeepFool, CW로 시험했다. 성공한 적대 예제만 남겼는지는 미확인이다 ([B7 ar5iv](https://ar5iv.labs.arxiv.org/html/1807.03888)). **지표.** TNR@TPR95%, AUROC, 탐지 정확도, AUPR. **그림·표.** Table 3의 known 설정(CIFAR-10 DenseNet AUROC, FGSM/BIM/DeepFool/CW)은 99.94/99.78/83.41/87.31이었다. DeepFool에서는 LID(85.14)가 더 높았다. unknown 설정은 99.51/83.42/87.95로 LID의 94.55/70.86/71.50보다 높았다. Table 1(OOD ablation)에서는 TNR이 54.51에서 96.42로 올랐다. **적응형 평가.** 부록 E의 "garbage image" 공격은 Mahalanobis 항만 겨냥하며, 전처리와 앙상블까지 포함한 전체 파이프라인 적응형 공격은 없다. Tramèr Table 1의 "Lee et al. (2018)"(≥81% 대 59%)이 이 논문이라는 것은 저자명과 연도로 추정한 것이다. Joe et al.(arXiv 2012.03483) Table 2는 이 탐지기에 적응형 white-box PGD를 적용해 CIFAR-10 ℓ∞ 0.03에서 ASR 0.98·EROC 0.06(최악 1.00·0.00)을 보고했다. 다만 원표가 깨져 열 대응은 근사치다. 같은 논문 §4.1의 "Mahalanobis distance based detector is still vulnerable in adaptive whitebox attack model"은 Pang et al. 2020을 가리킨다. 이 문장을 Lee et al. 2018을 깬 근거로 인용하면 안 된다 ([Joe et al.](https://ar5iv.labs.arxiv.org/html/2012.03483)).

**시사점.** 우리 95% clean 보존 운영점은 TNR@TPR95와 정의상 같다. 이 지표로 통일하면 OOD 문헌과 비교할 수 있다. 반면 테스트 10%로 탐지기를 학습한 설계는 테스트 격리 규칙과 정면으로 충돌하는 반례다. 탐지기 학습·보정과 기각 임계값은 테스트와 분리된 validation에서만 정한다.

#### B8. Kantchelian, Tygar, Joseph: 트리 앙상블 회피와 강화

**데이터·위협모델.** *Evasion and Hardening of Tree Ensemble Classifiers*(arXiv 1509.07892)는 MNIST "2 vs 6" 이진 과제(학습 11,876, 테스트 1,990, 특징 784)에서 모든 모델이 정분류한 테스트 100개를 공격했다. ICML 2016이라는 게재처는 과제 설명에 따른 것이고 열람한 페이지에는 표기가 없어 미확인이다 ([B8 ar5iv](https://ar5iv.labs.arxiv.org/html/1509.07892)). **공격·방어.** 트리 앙상블 회피를 MILP로 정확히 풀어 L0(특징별 비용 포함), L1, L2, L∞ 최소 회피를 구한다. 상호배타 이진 특징 같은 추가 제약도 인코딩할 수 있다. 근사법은 L0 전용으로, symbolic prediction과 좌표하강을 결합한다. 트리 앙상블 회피 문제는 NP-complete다(3-SAT 환원). 강화 방법은 매 라운드 학습 예제 전체의 L0 예산(B=28) 적대 버전을 추가하는 adversarial boosting이다(최대 깊이 4 → 6, BDT-R). **지표·그림·표.** 거리 수치는 본문에 없고 Fig. 3 그래프에만 있다. 본문은 BDT와 RF가 "systematically rank at the bottom for robustness across all metrics"였고 "negligible L1 or L2 perturbations suffice"라고 적었다. BDT-R은 L0에서는 RBF-SVM보다 강건해졌지만 L1, L2, L∞에서는 원래 BDT보다 **유의하게 낮은** 점수를 보였다. Table 1의 테스트 오류는 BDT 0.25%, RF 0.20%, BDT-R 0.20%다. 탐지와 범주형 특징은 다루지 않는다.

**시사점.** MILP로 우리 트리 기준선(DT/RF/GBDT)의 **정확 최소 회피 거리(미터)와 최소 범주 변경 비용**을 계산할 수 있고, one-hot 상호배타 제약도 넣을 수 있다. 한 노름에 맞춘 강화가 다른 노름의 취약성을 키운 결과도 중요하다. 범주형 공격에 맞춘 강화나 탐지가 좌표 공격 취약성을 키우는지 교차로 보고해야 한다는 근거다.

#### B9. Chen et al. 2019: 강건 결정트리

**데이터·위협모델.** *Robust Decision Trees Against Adversarial Examples*(arXiv 1902.10660)는 특징을 [0,1]로 정규화하고 ℓ∞ 반경 ε 안의 비표적 공격을 가정하며, 정분류된 입력만 공격한다. ICML 2019라는 게재처는 과제 설명 기준이며 열람 페이지에는 표기가 없었다. GROOT 대신 이 논문을 고른 이유는 Kantchelian MILP로 정확한 최소 왜곡을 측정했고, URE Table 1의 기준선("-C")으로도 쓰였기 때문이다 ([B9 ar5iv](https://ar5iv.labs.arxiv.org/html/1902.10660)). **방어.** 분할 임계값 η±ε 안에 있는 모호한 점들에 대해 최악의 경우 이득을 최대화하는 max-min 분할이다. GBDT에서는 4가지 경우의 최솟값으로 근사한다. **지표.** robust accuracy 대신 **평균 최소 적대 왜곡**(Cheng 하드레이블 공격, Papernot, Kantchelian MILP)과 clean 정확도를 100–5,000개 표본에서 보고한다. **그림·표.** Table 3(GBDT, Cheng ℓ∞)에서 개선 폭은 1.15배(ijcnn1)부터 5.18배(MNIST, 0.373 대 0.072)까지였다. Table 6(RF, Kantchelian)에서는 breast-cancer 0.396 대 0.244였다. 정확도가 떨어진 경우도 있었다. cod-rna 0.965 → 0.880, HIGGS 0.760 → 0.709다. MILP는 HIGGS와 webspam에서 시간을 초과했고, 범주형과 탐지는 다루지 않는다.

**시사점.** "평균 최소 적대 왜곡"을 미터로 바꾸면 좌표에서는 "예측 경계까지의 거리"가 된다. 이것을 실제 시도 경계까지의 거리와 같은 그림에 그리면, 공격 성공이 모델의 약점 때문인지 경계 근접성 때문인지 구분할 수 있다. 정분류된 입력만 공격한다는 규칙도 프로토콜에 명시한다.

#### B10. Devos, Meert, Davis: 배포된 트리 앙상블의 적대 예제 탐지

**데이터·위협모델.** arXiv 2206.13083 v1(*Adversarial Example Detection in Deployed Tree Ensembles*)은 min-max 정규화한 정형 데이터 8종에서 XGBoost, RF, GROOT의 배포 후 탐지를 다룬다. 데이터는 phoneme(5특징, 5.4k), spambase, covtype(54특징, 581k), higgs, ijcnn1, mnist2v4, fmnist2v4, webspam이고, 특징 유형(범주형 여부)은 서술되지 않았다. 게재판은 Lorenzo Perini가 저자로 추가된 *Detecting Evasion Attacks in Deployed Tree Ensembles*(ECML PKDD 2023)다. DOI만 확인했고 Springer 본문은 열람하지 못했다 ([B10 ar5iv](https://ar5iv.labs.arxiv.org/html/2206.13083); [DOI](https://doi.org/10.1007/978-3-031-43424-2_8)). **공격·탐지.** Veritas(ℓ∞)로 정분류된 테스트 500개에서 적대 집합 세 종류를 만들었다. closest(최소 섭동), x2(섭동 중앙값의 2배 예산), x5(5배 예산)다. **탐지기를 아는 적응형 공격은 없다.** OC-score는 별도 학습이 필요 없다. 트리마다 도달한 잎의 집합을 구하고, 같은 레이블로 예측된 정분류 학습 예제들과의 최소 Hamming 거리를 점수로 삼아 판정 보류(abstain)를 결정한다. 경쟁 탐지기는 ambiguity, LOF, Isolation Forest, ML-LOO다. **지표.** 5-fold CV에서 적대 집합과 정상 2,500개를 섞어 ROC-AUC, coverage 대 detection rate, 예제당 시간을 보고한다. PR-AUC와 고정 FPR 지표는 없다. **그림·표.** Fig. 2(섭동 크기별 AUC), Fig. 3(coverage–detection 곡선), **Fig. 8(같은 ℓ∞·ℓ0 크기 무작위 섭동과의 Hamming 거리 밀도 비교)**, Table 2(시간), Table 3(정확도. covtype의 XGB/RF/GROOT는 0.89/0.76/0.69). OC-score는 "consistently performs the best overall"이었지만 정확한 AUC는 그림에만 있어 미확인이다. ambiguity는 phoneme의 큰 섭동에서 AUC가 0.5 아래로 떨어졌다(평균 ambiguity: 정상 0.017, closest 0.68, x5 0.008). OC-score를 깬 후속 논문은 찾지 못했다(미확인).

**시사점.** OC-score는 트리 기준선에 별도 학습 없이 붙일 수 있는 제3의 탐지기 기준선이다. Fig. 8처럼 같은 크기 무작위 섭동과 점수 분포를 비교하면, AUC 0.5가 "탐지할 수 없음"인지 "섭동 자체가 무작위와 구분되지 않음"인지 해석할 수 있다. coverage 대 detection-rate 곡선은 우리 95% 보존 운영점을 곡선 위의 한 점으로 보여 주는 표준 그림이 된다. 저자들 스스로 이 방법이 새 공격 전략을 촉발할 수 있다고 적었으므로, OC-score도 적응형 공격의 대상이다.

## 지리 10선은 71–91 m 자연 오차와 4.5–5.3% 오배정률을 기준점으로 준다

C군은 좌표 교란을 미터 단위 평면·측지 거리로 정의하고, 예산 하나가 아니라 변위 분포(분위수, 방향)를 보고한다(C1, C10). 탐지 가능성은 자연 측정 오차의 분위수로 판정한다(C2, C10). 좌표 인코딩의 최소 파장이 과제의 공간 스케일보다 거칠면 미세 구조를 배우지 못하고(C5–C7), 무작위 분할은 공간 자기상관 때문에 성능을 크게 부풀린다(C8, C9). 이 기준으로 보면 과거의 130–190 km 주기 인코딩, 0.7–3.6 m 변위, AUC 0.500은 설계에서 이미 예견된 결과다.

#### C1. Geo-Indistinguishability (ACM CCS 2013)

**데이터·교란 모델.** *Geo-Indistinguishability: Differential Privacy for Location-Based Systems*(Andrés, Bordenabe, Chatzikokolakis, Palamidessi)는 사용자 궤적 데이터셋 대신 LBS 사례 연구로 평가했다. 대역폭 분석에는 Google Places의 식당 밀도(파리 137개/km², 부에노스아이레스 22개/km²)를 썼다. 거리는 평면 유클리드이며, 위경도를 평면으로 바꾼 투영 방법은 미확인이다. 메커니즘 K가 모든 x, x′에 대해 d_P(K(x),K(x′)) ≤ ε·d(x,x′)를 만족하면 ε-geo-indistinguishability라 한다. ε는 거리 단위의 역수다(실행 예 ℓ=ln4, r=0.2 km) ([C1 ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)). **방법.** Planar Laplace는 각도를 U[0,2π)에서, 반경을 Lambert W 역CDF로 뽑는다. 반경은 Gamma(2, 1/ε)를 따른다. 허용 영역 밖에 떨어진 표본은 최근접점으로 재매핑해도 보장이 유지된다(Theorem 4.2). **지표.** (c, rad_I)-accuracy, 대역폭 오버헤드, Location Privacy(LP), Service Quality Loss(SQL). **그림·표.** Fig. 8은 보고 위치가 1 km/690 m/560 m/390 m 안에 들 확률이 0.992/0.95/0.9/0.75임을 보인다. Fig. 9는 AOR/AOI 면적비(최악 약 50배), Table 1은 대역폭(파리 실행 예 약 318 KB, 최악 1.7 MB)이다. 100 m 셀 9×9 격자 비교에서는 SQL을 107.03 m로 고정했을 때 ε=0.0162인 Planar Laplace가 사전분포에 의존하지 않는 기법 가운데 LP가 가장 좋았다. 다만 이 절의 ε 단위가 m⁻¹로 명시됐는지는 미확인이다. 한계는 보장이 r_max 안에서만 성립하고, n회 독립 적용하면 nε로 약해진다는 점이다.

**시사점.** Planar Laplace는 그대로 무작위 기준선이 된다. 평균 변위가 2/ε이므로 평균 100 m를 원하면 ε=0.02 m⁻¹다. 보고는 Fig. 8처럼 "변위 r 이내 확률"의 분위수 표로 한다. 재매핑은 "같은 시도 유지" 제약의 선례다. 그러나 재매핑은 변위 분포를 경계 쪽으로 몰아 왜곡하므로, 기준선에는 기각 표본추출을 쓰고 기각률을 보고한다.

#### C2. Narain et al. (IEEE S&P 2019): GPS/INS 일관성 탐지를 피하는 스푸핑 [대체 사례]

**데이터·위협모델.** *Security of GPS/INS based On-road Location Tracking Systems*는 10개 도시 OpenStreetMap 도로 그래프에서 도시마다 1–21 km 길이의 무작위 경로 1,000개를 만들었다. 센서 오차는 실제 주행 약 140회(스마트폰 4종)로 보정했다(좌표계 명시는 미확인). 공격자는 기기에 물리적으로 접근해 GPS-SDR-SIM으로 가짜 신호를 만든다. INS 일관성 탐지기를 피하려면 실제 경로가 스푸핑 경로와 거리·곡률·회전각에서 "의미적으로 유사"해야 한다 ([C2 ar5iv](https://ar5iv.labs.arxiv.org/html/1808.03515)). 후보였던 Crowd-GPS-Sec(S&P 2018)은 서지만 확인했고 본문은 읽지 못했다. NDSS 2021 "Trust the Crowd"의 "중간 크기 편차에서 탐지율 95% 초과"도 검색 요약만 본 것이라 사례에서 뺐다 ([서지](https://biblio.ub.rptu.de/frontdoor/index/index/year/2024/docId/12133); [NDSS PDF](https://www.ndss-symposium.org/wp-content/uploads/2021-552-paper.pdf)). **공격.** ESCAPE는 수정 DFS로 비순환 경로를 열거하고 곡률·회전 조합의 확률로 점수를 매긴다. 최단경로의 1.2배 이내인 경로 가운데 상위 100개를 유지한다. **탐지 임계값.** 실측 센서 오차의 **75분위수**로 정했다(Td1=0.2, Td2=3.3, Tθ=5.5°, Tϑ=2.8°). **지표·그림.** 지표는 의도 목적지로부터의 변위(km, Fig. 9)와 도달 가능 면적 비율(Fig. 10)이다. 대부분 도시에서 경로의 20% 이상이 10 km 넘는 이탈을 허용했다. Chicago와 Manhattan에서는 경로의 40% 이상이 15 km 이상 이탈을 허용했고, 대상 면적의 60% 이상에 도달할 수 있었다. 고급 센서를 가정한 25분위수 임계값은 5 km 넘게 변위하는 경로를 줄였다(Fig. 11b). 결과는 시뮬레이션이고, 보수적인 파라미터 때문에 공격 성능의 하한이다.

**시사점.** 탐지 임계값을 "깨끗한 데이터에서 관측한 자연 오차 분포의 분위수"로 정하는 선례다. 미국 지오코딩의 중위 오차 71–91 m(C10)에 비추면, 0.7–3.6 m 변위에서 AUC 0.500이 나온 것은 실패라기보다 탐지할 수 없는 영역에 해당할 가능성이 크다. 공격 성공은 km 변위나 면적 같은 물리량으로 정의한다. 도로망 의미 유사성 같은 은닉 제약은 우리 실험의 "같은 시도 유지 + 업종 코드와의 정합(예: 해상이나 산지 위 음식점 배제)" 타당성 제약을 설계하는 모형이 된다.

#### C3. Liu et al. (NeurIPS 2022): 시공간 교통예측 모델 공격

**데이터·위협모델.** *Practical Adversarial Attacks on Spatiotemporal Traffic Forecasting Models*는 PEMS-BAY(센서 325개, 샘플 34,272개)와 METR-LA(센서 207개, 52,116개)를 [0,1]로 정규화하고 시간순 70/10/20으로 분할했다. 테스트 시점에 피해 노드 10%의 속도 특징만 교란한다. 예산은 ε=0.5(정규화 단위)이고 노름 종류는 미확인이다. 설정은 grey-box(주 실험), white-box, black-box(STAWNET 대리 모델) 세 가지다 ([C3 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.02447); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/79081c95482707d2db390542614e29cd-Abstract.html)). **공격·방어.** 테스트 시점에는 정답이 없으므로 대리 라벨(예측 + U(−ε/10, ε/10) 잡음)을 쓴다. 시간의존 노드 saliency(TDNS)로 피해 노드를 고르고 STPGD/STMIM을 적용한다. 방어는 적대적 학습이다. **지표.** 정답 대비 Global MAE/RMSE와, 깨끗한 입력의 예측 대비 Local MAE/RMSE를 쓴다. **그림·표.** Table 1은 PEMS-BAY G-MAE가 clean 1.975에서 STPGD-TDNS 6.1329로 올랐음을 보이고, 무작위 노드 기준선 PGD-Random은 4.9876이었다. Table 3은 white-box 6.4709(68.65%)와 black-box 4.5636(56.67%), Table 4는 방어 효과(무방어 6.1477 → AT 2.5436)다. METR-LA에서는 PGD-Random(7.8947)이 STPGD-TDNS(7.7191)보다 G-MAE가 높았다. 헤드라인 저하율 67.79%는 (공격−깨끗)/공격으로 계산한 값이다. 즉 분모가 깨끗한 값이 아니다. 저자들은 예산을 mph나 km/h로 환산하지 않았고, "사람이 인지할 수 없다"는 주장의 탐지 가능성도 평가하지 않았다.

**시사점.** 정규화 단위로만 정의한 예산이 물리적 의미를 잃는 반례다. 우리 예산은 미터로 정의하고 변환식을 명시한다. METR-LA에서 무작위 선택이 제안 기법을 이긴 결과는, 무작위 기준선 없이 공격 효과를 주장하는 것이 위험함을 보여 준다. 저하율 공식의 분모를 명시하고 white-box와 전이 결과를 따로 보고한다. TDNS의 피해 노드 선택은 우리 실험에서 "경계 근처 POI를 saliency나 경계 거리로 고르는 것"에 대응한다.

#### C4. Cai et al. (KDD 2024): POI 추천 모델 공격과 Geo-Ind 방어 [대체 사례]

**데이터·위협모델.** *Where Have You Been? A Study of Privacy Risk for Point-of-Interest Recommendation*(arXiv 2310.18606v2)은 NYC 체크인 벤치마크 두 개를 썼다. Foursquare(POI 4,556, 체크인 63,648, 사용자 1,070)와 Gowalla(POI 2,559, 체크인 32,633, 사용자 1,419)다. 원자료에는 좌표가 있지만 지리 거리 분석은 하지 않았다. 공격자는 피해 모델에 black-box로 질의해 logit을 받고, LocExtract, TrajExtract, LocMIA, TrajMIA를 수행한다 ([C4 arXiv](https://arxiv.org/html/2310.18606v2)). POI 좌표를 교란하는 evasion·poisoning 공격의 1차 논문은 찾지 못해 이 논문으로 대체했다. 서베이가 언급한 LOKI는 원문을 검증하지 못했다 ([서베이](https://arxiv.org/pdf/2410.02191)). **방어.** DP-SGD는 (5, 0.001)-DP에서 top-10 정확도를 71%에서 4.97%로 떨어뜨렸다. Geo-Ind(ε_G 0.01·0.05, r=400 m)는 LocExtract ASR을 30%에서 **1%**로 줄였고 유틸리티는 약 10% 떨어졌다. JFT는 같은 보호 수준에서 Geo-Ind보다 정확도가 약간 높았다. **지표.** top-k ASR, AUC, 저FPR TPR, 무작위 추측 기준(LocExtract 0.04%, TrajExtract 약 10⁻⁸%). **그림·표.** Table 1(피해 모델 top-1/top-10. Foursquare GETNext 0.34/0.71), Fig. 2–3(공격 결과. 정확한 ASR 수치는 그림에만 있어 미확인), Fig. 4(방문자나 주변 체크인이 적은 위치가 더 취약), Fig. 20(a)(Geo-Ind). Geo-Ind를 질의와 학습 데이터 중 어디에 적용했는지, ε_G의 단위가 무엇인지는 명시되지 않았다.

**시사점.** 탐지기 평가에 AUC 외에 TPR@1%FPR을 넣는다. Geo-Ind를 m 반경(400 m)으로 파라미터화한 사례는 POI 맥락의 선례다. 취약성이 저밀도 위치에 몰렸으므로, 결과를 국소 POI 밀도로 층화한다.

#### C5. Space2Vec (ICLR 2020)

**데이터·방법.** *Multi-Scale Representation Learning for Spatial Feature Distributions using Grid Cells*(Mai et al.)는 Yelp Las Vegas 도심 POI 21,830개(POI 유형 1,191개, 다중 라벨)를 80/10/10으로 나눴다. 무작위 분할인지 공간 분할인지는 미확인이다. 좌표는 EPSG:5070(m)으로 투영했고, 모든 거리 파라미터를 미터로 지정했다. 스케일 s의 파장은 λ_min·g^{s/(S−1)}(g=λ_max/λ_min)이다. 위치 모델은 λ_min=50 m, λ_max=40 km, S=64를 쓰고, λ_max는 연구 영역 크기에 맞춘다 ([C5 ar5iv](https://ar5iv.labs.arxiv.org/html/2003.00824)). 교란이나 공격은 없다. **지표.** NLL, MRR, HIT@5, 분류 정확도. **그림·표.** Table 1(위치 모델 test MRR)에서 theory 0.144, grid 0.139, rbf 0.123, tile 0.120, direct 0.090이었다. theory의 λ_min을 **1 km로 키우면 0.121**로 rbf보다 낮아졌다. Table 2(Ripley's K 기준 그룹별)에서 clustered 그룹(r≤100 m)은 theory 0.127, tile 0.108, direct 0.080이었다. 저자들은 기준선들이 "한 스케일의 분포만 잘 처리한다"고 결론지었다. 이미지 분류 데이터에 쓴 λ 값(0.0001, 360)은 단위가 적혀 있지 않다.

**시사점.** 우리 탐지기의 최단 주기 130–190 km는 Space2Vec 최적 λ_min(50 m)보다 약 **2,600–3,800배** 거칠다. 재설계 인코딩은 m 단위 투영 좌표에 다중 스케일 sin/cos를 적용하고, λ_min ∈ {10, 50, 100 m}, λ_max ≈ 국토 범위(수백 km), S=32–64에서 탐색한다. 한국에서는 EPSG:5179(Korea 2000 / Unified CS) 같은 m 투영이 EPSG:5070에 대응하지만, 이는 일반 측지 지식이며 이번 조사에서 출처로 검증하지 않았다.

#### C6. Rußwurm et al. (ICLR 2024): spherical harmonics와 SIREN 위치 인코딩

**데이터·방법.** *Geographic Location Encoding with Spherical Harmonics and Sinusoidal Representation Networks*(arXiv v2)는 전 지구 위경도 데이터를 썼다. checkerboard(16 클래스), land-ocean, ERA5 보간(관측 6,483,600개 중 1%만 학습), iNaturalist 2018이다. Direct, Wrap, Grid, Theory, SphereC/M(+), SH 인코딩을 Linear, FcNet, SirenNet 네트워크와 조합해 Optuna 100회(iNat은 30회)로 탐색했다. SH 차수 L은 10–30, DFS의 r_min은 1°–90°에서 탐색했다 ([C6 HTML](https://arxiv.org/html/2310.06743); [ICLR](https://proceedings.iclr.cc/paper_files/paper/2024/hash/073c8584ef86bee26fe9d639ec648e28-Abstract-Conference.html)). Sphere2Vec 대신 이 논문을 고른 이유는 DFS 계열과 SH를 같은 조건에서 비교하고 해상도 상한을 직접 분석하기 때문이다. **결과.** checkerboard에서 SH+SirenNet **95.8%** 대 Direct+Linear **8.1%**, land-ocean에서 SH+FcNet 95.9% 대 71.4%, iNat top-1 +12.3, ERA5 MSE 0.58 대 SphereC+ 1.38이었다. Grid와 SphereC+에는 극지 아티팩트가 있고, 1층 SirenNet의 가중치를 고정하면 Grid DFS를 재현한다. **해상도 서술의 불일치.** Linear SH의 최대 주파수 f_max=180/(2L)도에 따르면 L=10과 20의 해상도는 9°와 4.5°다. 그런데 본문은 각각 9°와 18°보다 세밀한 해상도에서 정확도가 떨어진다고 서술해 공식과 맞지 않는다(PDF 재확인 필요). SirenNet도 합성 데이터에서 격자 간격이 약 6°보다 작아지면 정확도가 떨어졌다. 계산 비용은 L=40에서 폐형 SH 약 10초, 해석적 구현 약 1초, SphereC+ 0.3초다.

**시사점.** 전 지구 인코더의 실용 해상도는 도(°) 단위이고 1°는 약 111 km다. 우리 탐지기의 130–190 km 주기는 사실상 "전 지구 인코더 수준의 해상도"였다. 한국처럼 좁은 영역에는 지역 투영 기반 다중 스케일 인코딩이 맞고, 주파수를 학습하는 SirenNet류는 대안 후보다.

#### C7. Tancik et al. (NeurIPS 2020): Fourier features와 spectral bias

**데이터·방법.** *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*는 지리 좌표가 아닌 저차원 좌표 과제를 다룬다(2D 이미지 회귀, 3D occupancy, CT, MRI, NeRF). NTK 고유값이 주파수가 높아질수록 빠르게 줄어들어, 표준 MLP가 고주파 성분에 비현실적으로 느리게 수렴한다는 spectral bias를 보였다. 매핑 γ(v)=[a cos(2πBv), a sin(2πBv)], B~N(0,σ²)에서는 분포의 모양보다 스케일 σ가 훨씬 중요하다. σ가 작으면 과평활, 크면 고주파 아티팩트가 생기며, σ는 검증 신호로 스윕한다 ([C7 ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739); [NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/55053683268957697aa39fba6f231c68-Abstract.html)). 교란 모델과 공격은 해당 없다. **그림·표.** Table 1에서 Text PSNR은 no mapping 18.40에서 Gaussian **30.47**로, Natural은 19.32에서 25.57로, 3D IoU는 0.864에서 0.973으로 올랐다. Fourier 파라미터를 Adam으로 함께 학습해도 개선이 없었다. NTK 이론은 넓은 망, 작은 학습률, 경사하강법을 가정한다.

**시사점.** 위상 변화 2πδ/λ로 계산하면, δ=3.6 m, λ=130 km에서 약 **1.7×10⁻⁴ rad**이고 δ=1 km에서도 약 0.048 rad다. 이 인코딩을 쓰는 탐지기의 입력 변화는 거의 0이고, AUC 0.500은 설계에서 예견된다. 반대로 σ나 λ_min을 지나치게 미세하게 잡으면 좌표 암기(C9의 RFXY)로 이어진다. 그래서 λ_min은 공간 블록 검증 세트로 스윕한다.

#### C8. Meyer & Pebesma (Methods in Ecology and Evolution 2021): Area of Applicability [Roberts et al. 2017 대체]

**데이터·방법.** *Predicting into unknown space? Estimating the area of applicability of spatial prediction models*(MEE 12(9):1620–1633. 본문은 arXiv 2005.07939 프리프린트로 확인했고, 게재 정보는 CiNii 검색 요약 기준)는 유럽 WorldClim 생물기후 변수 19개로 만든 시뮬레이션 응답 972개 시나리오에 Random Forest를 적용했다. DI는 표준화·중요도 가중한 예측변수 공간에서 새 점과 최근접 학습점 사이의 거리를, 학습점 사이 평균 거리로 나눈 값이다. AOA 임계값은 다른 CV fold로 계산한 학습 DI의 0.95 분위수다 ([C8 ar5iv](https://ar5iv.labs.arxiv.org/html/2005.07939)). Roberts et al.(2017)은 서지만 확인했다. Wiley는 403을 반환했고 PDF는 파싱되지 않았으며 초록도 null이어서, 본문을 읽지 못해 대체했다 ([S2 기록](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1111/ecog.02881?fields=title,authors,venue,year,abstract,journal)). **결과·그림.** 0.95 임계값에서 CV RMSE와 AOA 안 RMSPE의 평균 차이는 0.002였다(Fig. 3). DI와 실제 절대오차의 상관은 r=0.71(중요도 가중을 빼면 0.62, Fig. 8)이었다. RMSE는 AOA 안 0.07, 전체 0.10, AOA 밖 **0.38**이었다. 군집 표본(Fig. 9)에서는 random CV RMSE 0.021, spatial CV 0.039, 실제 RMSE 0.043(spatial AOA 안)과 0.024(random AOA 안)였다. 한계로는 중요도 가중의 통계적 정당화가 없고, 단조 변환에 민감하며, RF로만 검증했다는 점을 밝혔다.

**시사점.** 테스트 점마다 지리 공간과 특징 공간 각각에서 최근접 학습점까지의 거리를 계산해 분포를 보고한다. AOA 밖(섬, 희소 지역)의 성능은 따로 보고한다. 도심 POI처럼 군집된 표본에서 random CV는 낙관적이다.

#### C9. Ploton et al. (Nature Communications 2020): 공간 검증이 드러낸 낮은 예측력

**데이터·방법.** *Spatial validation reveals poor predictive performance of large-scale ecological mapping models*(Nat Commun 11:4540)는 중앙아프리카 벌목 조차지 113곳의 0.5 ha 플롯 191,563개를 1 km 픽셀 28,225개로 집계했다(AGB 평균 296 Mg/ha). MODIS 반사율 9개와 환경변수 27개로 Random Forest를 학습했고, 검증 방식 세 가지를 비교했다. random 10-fold, 150 km 계층 군집 기반 spatial 44-fold, 버퍼 0–150 km의 buffered LOO다 ([C9 PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/)). **결과·그림.** R²는 random **0.53**(RMSPE 56.5 Mg/ha) 대 spatial **0.14**(77.5)였고, 평균만 쓰는 null 모델의 RMSPE는 82였다. B-LOO(Fig. 5a, 근사치)에서 R²는 버퍼 0 km에서 약 0.50, 약 50 km에서 약 0.15였고, 100 km를 넘으면 거의 0이었다. AGB의 공간 자기상관 범위는 약 120 km였다(Fig. 2a). 잔차 자기상관은 모델에 흡수돼 잔차 진단으로는 드러나지 않았다(Fig. 2c). 좌표만 쓴 RF(RFXY)가 전체 모델과 비슷한 성능을 냈고, 전 지구 선충 지도에서도 random CV R² 0.86에 대해 좌표만 쓴 모델이 약 0.8을 냈다.

**시사점.** 좌표만 쓴 모델의 성능이 높으면 모델이 공간 근접성을 이용하고 있다는 신호다. 우리 과제에서는 좌표가 사실상 라벨을 결정하므로, 같은 건물이나 같은 좌표의 POI가 train과 test로 갈리면 근접 중복 누수가 된다. 버퍼 거리별 성능 곡선과 잔차 variogram으로 블록 크기를 정하고, random 분할과의 격차(0.53 대 0.14 같은)를 함께 보고한다. 17개 지역 분류에서는 클래스 자체를 홀드아웃할 수 없으므로 시도보다 작은 블록(5–20 km 후보)을 쓴다.

#### C10. Strickland et al. (Environmental Health 2007): 좌표 오차로 인한 행정구역 오배정

**데이터·방법.** *Quantifying geocode location error using GIS methods*(Environ Health 6:10)는 애틀랜타 광역권 Fulton·Gwinnett 카운티 기록 599건(Fulton 339, Gwinnett 260)에 독립 지오코드 2개(조지아 OHIP, 상업 벤더)를 만들었다. 기준점은 0.3 m/픽셀 정사영상 위에서 세무 필지 안 건물에 찍은 점 376건(62.8%)이다. 오차 거리는 haversine으로 계산했고, 시뮬레이션은 UTM 16N(m)에서 했다 ([C10 Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1852798/fullTextXML)). **교란 모델.** 카운티마다 무작위 지오코드 5,000개를 만들고, 각 점을 균등 무작위 각도와 경험적 오차 분포에서 뽑은 거리만큼 이동시켰다. 그다음 point-in-polygon으로 Census tract를 다시 배정하는 Monte Carlo를 5,000회 반복했다. 경계까지 거리별 분석은 하지 않았다. **결과·그림.** 중위 오차는 벤더 **71 m**, OHIP **91 m**였다. 90분위수는 약 281 m와 301 m, 최대는 1,500 m와 20,677 m였다(Table 2). 오차 방향은 균등했다(24-bin 로즈 플롯 Fig. 2, Rayleigh 검정 p>0.2). tract 오배정률은 Fulton 4.5%(벤더)·5.3%(OHIP), Gwinnett 4.8%·5.2%였고, 괄호 구간의 정의는 미확인이다. Gwinnett은 중위 오차가 약 35% 더 큰데도 tract 면적이 커서 오배정률이 비슷했다. 위치를 찾지 못한 주소 164건(27.4%)은 오차가 더 클 수 있다.

**시사점.** 라벨이 행정경계로 결정되는 우리 과제와 구조가 가장 가깝다. "무작위 변위 → 행정 라벨 변경률" Monte Carlo를 17개 시도 폴리곤에 그대로 재현하면, 공격 없이도 생기는 기저 경계 교차율을 얻는다. 적대 공격의 성공률은 반드시 이 값과 비교한다. 큰 구역에서 오배정률이 낮았으므로 시도별 면적과 경계 길이로 층화한다. 경계 거리 구간별 분해는 이 연구에도 없으므로, 우리 실험이 새로 기여하는 부분이다.

## 방법론 10선은 노출된 test를 test snooping으로 규정하고 sanity check를 강제한다

D군은 강건성 주장을 세 층으로 검증하라고 요구한다. 공격자 목표·지식·능력을 담은 위협모델, 방어 전체를 겨냥한 적응형 공격과 다계열 공격 앙상블, 그리고 무제한 예산 100%·단조성·수렴·무작위 탐색 같은 sanity check다(D1–D4). 정형·보안 도메인에서는 ℓp 예산 대신 비용과 문제공간 제약으로 위협모델을 써야 한다(D5, D6). 테스트가 설계에 쓰였다면 test snooping으로 공개해야 하고(D7, D8), Table One은 p-value 없이 분석 표본을 기술하며(D9), 단일 데이터셋 비교에서는 시드보다 테스트 표본 분산을 먼저 다뤄야 한다(D10). 다만 D1–D6 어느 것도 정형·트리 모델의 적응형 공격 절차나 탐지기 평가의 신뢰구간 산출법을 구체적으로 주지 않는다.

#### D1. Carlini et al., *On Evaluating Adversarial Robustness* (arXiv 1902.06705)

**성격.** Carlini, Athalye, Papernot, Brendel, Rauber, Tsipras, Goodfellow, Madry, Kurakin의 v2(2019-02-20)는 "Living document"로 표기돼 있고 동료심사 게재 정보가 없다. 실증 데이터가 아니라 처방형 가이드라인이다 ([D1 abs](https://arxiv.org/abs/1902.06705)). **위협모델.** 위협모델은 "an integral component of the defense itself"다. 목표(§2.2.1), 능력(거리와 ε, §2.2.2), 지식(Kerckhoffs 원칙, §2.2.3)을 명시해야 한다. 악성코드 같은 도메인에서는 섭동을 작게 제한하는 것이 중요하지 않을 수 있다고 적는다. **평가 체크리스트.** §3.1은 다음을 요구한다. end-to-end 적응형 공격, clean accuracy 보고, **판정을 보류하거나 입력을 기각하는 방어의 ROC 곡선(§4.2)**, **성공률 100%에 도달하는 예산–성공률 곡선(§5.3)**, 적응형 공격이 다른 공격보다 강한지 확인(§5.4), 모든 공격과 하이퍼파라미터 기술(§5.7). §3.2–3.3은 다양한 공격, 경사 없는 공격과 hard-label 공격 최소 하나씩(§4.4), 전이 분석(§4.5), 무작위성 앙상블과 BPDA(§4.6–4.7), 수렴 확인(§4.8), brute-force 무작위 탐색(§4.11), 표적·비표적 공격 모두, **예시별 성공률(§5.6)**을 요구한다. **sanity check.** 원문은 "With unbounded distortion, any attack should eventually reach 100% success"(§5.3)다. 예산을 늘리면 성공률이 엄격히 증가해야 하고, 반복 공격은 단일 스텝 공격보다 우월해야 한다(§5.2). 반복 수를 두 배로 늘려도 성공률이 오르지 않아야 하고(§4.8), 무작위 시작점은 최소 10개 쓴다(§4.9). 무작위 노이즈 시도 수는 표현이 다르다. 체크리스트는 "10,000+"개, 본문은 약 100개 사례에 "a few hundred thousand random samples"라고 적는다. 보고는 "예시마다 가장 좋은 공격"의 평균으로 해 공격 간 cherry-picking을 막는다 ([D1 ar5iv](https://ar5iv.labs.arxiv.org/html/1902.06705)). **그림·표.** 추출 본문에서 그림·표 번호는 확인하지 못했다(미확인). 신뢰구간이나 테스트셋 재사용에 대한 논의도 없었다.

**시사점.** 재설계의 공격 단계 필수 산출물 대부분이 이 체크리스트에서 나온다. 위협모델 표, 무제한 예산까지 늘린 미터 예산–성공률 곡선, 같은 예산 무작위 이동 기준선(예시당 10,000개 이상), 반복 2배 수렴 확인과 무작위 시작 10개 이상, 예시별 최악 집계, 공격 하이퍼파라미터 표, 탐지기·선택적 분류의 ROC 또는 기각률–정확도 곡선이다. 단, 정답 보존 제약(같은 시도 유지)이 걸린 공격은 무제한 예산에서도 100%에 도달하지 않는 것이 정상이다. 그래서 "100% 도달" 점검은 제약을 뺀 변형으로 공격 기계 자체를 검증하는 데 쓰고, 제약 공격의 결과는 경계 거리로 계산한 상한 P(s<b)와 비교한다. 이 구분은 우리의 추론이다.

#### D2. Tramèr, Carlini, Brendel, Madry, *On Adaptive Attacks to Adversarial Example Defenses* (NeurIPS 2020)

**연구 내용.** 적응형 평가를 거쳤다고 주장한 ICLR·ICML·NeurIPS 게재 방어 **13개를 모두 우회**했다. 결론은 "adaptive attacks cannot be automated and always require careful and appropriate tuning to a given defense"다 ([D2 NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/11f38f8ecd71867b42433548d1078e38-Abstract.html)). 방어는 서로 다른 개념을 보여 주도록 같은 아이디어당 하나씩 골랐고, 저자들은 결과를 cherry-pick하지 않았다고 밝힌다. **원칙.** T0 "Strive for simplicity", T1 "Attack (a function close to) the full defense", T2 중요한 방어 부분 표적, T3 목적함수 단순화, T4 손실 일관성, T5 다른 최적화 방법, T6 적대적 학습에는 강한 적응형 공격 ([D2 ar5iv](https://ar5iv.labs.arxiv.org/html/2002.08347)). **탐지 사례.** §6 "The Odds are Odd"는 주장한 탐지율 **71.4%**가 feature-level logit-matching 손실로 공격하자 17%(노이즈원 1개)와 10%(10개)로, EOT를 더하자 **0%**로 떨어졌다. §7 생성형 분류기의 KL 탐지기 결합 시스템은 CIFAR-10에서 99% 우회됐다. §5 k-WTA는 주장한 13.1%/50.0%가 공격 후 0%/0.16%(ε=8/255)가 됐다. **그림·표.** 확인한 것은 Table 1(방어별 해당 주제 표시), Figure 1(k-WTA의 무작위 방향 손실 지형), Algorithm 1(§7 절차), 식 (1)(§6 목적함수)이다. **점검 권고.** 손실이 공격 성공의 대리지표로 일관적인지 확인한다(T4). 무제한 공격은 항상 100%여야 하므로 중앙값 왜곡을 보고한다(§13). 왜곡–정확도 그림으로 gradient masking을 드러낸다(§5). 수렴을 확인하고 무작위 시작 공격은 반복한다(§11). 적응형 공격이 oblivious 공격보다 상당히 강하지 않으면 공격 설계를 의심한다(§14, 일부만 확인). 결론 절은 읽은 범위 밖이라 미확인이다.

**시사점.** 탐지기 효과를 주장하려면 분류기와 탐지기를 함께 겨냥한 적응형 공격(T1)이 필요하다. 목적함수는 "오분류 + 탐지 점수가 고정 FPR 임계값 아래"(T3)로 두고, 그 결과를 oblivious 공격 결과와 나란히 보고한다. 같은 원리로 선택적 분류에는 "기각되지 않으면서 오분류"를 겨냥하는 공격 변형이 필요하다.

#### D3. Croce & Hein, AutoAttack (ICML 2020) + RobustBench (NeurIPS 2021 D&B)

**방법.** *Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks*(PMLR 119:2206–2216)의 AutoAttack은 APGD-CE, APGD-T(표적 9개), FAB-T, Square Attack(5,000 query)을 묶는다. white-box 공격은 각 100회 반복하고, 예산 관련 선택은 반복 수뿐이며 나머지 하이퍼파라미터는 고정한다 ([D3 ar5iv](https://ar5iv.labs.arxiv.org/html/2003.01690); [PMLR](https://proceedings.mlr.press/v119/croce20b.html)). **근거 규모와 불일치.** 초록은 50개가 넘는 모델 가운데 "all but one case"에서 원 논문보다 낮은 robust accuracy를 얻었다고 적는다. 그런데 서론에는 "all except two cases"라는 표현이 있어 **본문 안에서 서술이 일관되지 않는다**. §6에서는 주 표 49개 모델 가운데 개선 폭이 10%를 넘은 경우가 13건, 30%를 넘은 경우가 8건이었다. **지목한 함정.** 고정 step size가 결과에 크게 영향을 준다. 반복 수만으로 공격 강도를 판단하면 오해를 낳는다(손실이 일찍 정체되기 때문). CE 손실은 logit 스케일에 불변이 아니어서, 스케일을 키우면 유한 정밀도에서 경사가 사라진다. **그림·표.** Figure 1(반복 수에 따른 손실과 robust accuracy), Figure 2(logit 재스케일 배수별 0 경사 비율), Table 2(공격별 열 + AA + 원 보고값과 그 차이. 예: Zhang & Xu 2020은 AA 36.45% 대 보고 68.7%), Table 3(무작위화 방어 5회 평균·표준편차). 저자들은 AutoAttack을 "minimal test for any new defense"로 권하면서도 "the ultimate adversarial attack"은 아니라고 했다. 보조 문헌 RobustBench는 ℓ∞, ℓ2, common corruptions 위협모델로 리더보드 120개 이상, 라이브러리 80개 이상의 모델을 표준화했다. 구체적인 제외 규칙은 초록에서 확인하지 못했다(미확인) ([RobustBench](https://arxiv.org/abs/2010.09670)).

**시사점.** AutoAttack 자체는 ℓp-ball과 미분 가능한 신경망을 전제하므로 정형·트리 모델에 그대로 쓸 수 없다. 대신 세 가지 원칙을 가져온다. 계열이 다른 공격(gradient, 최소 노름, 경사 없는 무작위 탐색)의 앙상블, 사전에 고정한 설정, 그리고 Table 2 형식(공격별 열 + 예시별 최악 앙상블 열 + 기존 보고값 대비 차이)이다. Square Attack식 score 기반 무작위 탐색은 TabPFN과 트리 모델 모두에 쓸 수 있는 후보다. 다만 제약 공격에 맞는지는 따로 확인해야 한다.

#### D4. Athalye, Carlini, Wagner, *Obfuscated Gradients Give a False Sense of Security* (ICML 2018)

**근거.** PMLR 80:274–283. ICLR 2018에 실린 비인증 white-box 방어 9개 가운데 7개가 obfuscated gradients에 의존했다. 이 가운데 6개를 완전히, 1개를 부분적으로 우회했고, 모두 각 논문이 가정한 위협모델 안에서였다. 증명 가능한 보안을 주장한 2개와 black-box 보안만 주장한 1개는 대상에서 뺐다 ([D4 PMLR](https://proceedings.mlr.press/v80/athalye18a.html); [ar5iv](https://ar5iv.labs.arxiv.org/html/1802.00420)). **공격.** shattered gradients에는 BPDA(순전파는 유지하고 역전파를 미분 가능한 근사로 대체), stochastic gradients에는 EOT(무작위성에 대해 경사를 평균), exploding/vanishing gradients에는 reparameterization을 쓴다. **경고 징후 5종(원문 표제).** "One-step attacks perform better than iterative attacks", "Black-box attacks are better than white-box attacks", "Unbounded attacks do not reach 100% success", "Random sampling finds adversarial examples", "Increasing distortion bound does not increase success". **권고·그림·표.** 현실적 위협모델을 정의하고 공격자의 계산력을 인위적으로 제한하지 않는다. 검증 가능한 주장을 하고 코드와 모델을 공개한다. 이미지마다 가장 강한 공격을 골라 그 평균을 보고한다. Table 1(방어 9개의 데이터셋·거리 척도·공격 하 정확도), Figure 1(thermometer encoding의 ℓ∞ 왜곡–정확도 곡선). 이 PMLR 서지는 B 노트가 "열람한 페이지에 게재처가 표기되지 않았다"고 남긴 Athalye 2018의 ICML 게재를 확인해 준다.

**시사점.** DT, RF, XGBoost, LightGBM, CatBoost의 출력은 입력에 대해 계단형이다. 경사가 거의 어디서나 0이거나 정의되지 않으므로 사실상 shattered gradients와 같은 상황이다(추론). 따라서 트리에서 경사 기반 공격이 실패한 것을 강건성 근거로 삼지 않고, 경사 없는 공격, decision-based 공격, 대리 모델을 쓴 BPDA식 공격을 필수로 넣는다. 다섯 징후는 모든 모델×공격 조합에 PASS/FAIL로 붙이는 자동 점검표로 만들어 공격 단계의 표준 산출물로 삼는다.

#### D5. Apruzzese et al., *"Real Attackers Don't Compute Gradients"* (SaTML 2023)

**성격·근거.** *Bridging the Gap Between Adversarial ML Research and Practice*(pp. 339–364)는 position paper로, 실제 사례 연구 3개와 문헌 분석을 근거로 든다 ([D5 abs](https://arxiv.org/abs/2212.14315)). Facebook 스팸 탐지는 Automation, Access, Activity, Application의 "four A's"로 된 다층 깔때기이고, 콘텐츠 분류는 마지막 방어선일 뿐이다. 익명 기업의 피싱 탐지에서는 "uncertain" 스크린샷 9,174개 가운데 약 4,600개를 검토해 회피 페이지 100개를 찾았다. 수법은 회사명 스타일(25), 흐린 로고(23), 자르기(20) 같은 저비용 기법이었고, 경사 기반 적대 예제의 흔적은 없었다(Table II). 2021 피싱 회피 대회에서는 폐쇄형 ML 탐지기 7개를 4개 팀이 모두 회피했고, query 수는 320–9,982였다. **문헌 분석.** 2019–2021년 4대 보안 학회 논문 88편 가운데 72%가 공격을 다뤘고, 89%가 딥러닝만, 63%가 이미지를 다뤘다. 악성코드·피싱·침입탐지는 5%, 코드 공개는 51%였으며, 경제성이나 비용을 전혀 언급하지 않은 논문이 27%였다 ([D5 ar5iv](https://ar5iv.labs.arxiv.org/html/2212.14315)). **권고와 판본 차이.** 시스템의 모든 구성요소에 대해 공격자 관점을 정의하고, "box" 용어 대신 접근 수준을 정밀하게 기술하며, 공격자의 이득 대비 비용을 따지라고 권한다. 입장 개수는 arXiv 초록이 3개, ar5iv 본문 요약이 4개로 다르며, 판본 차이인지 요약 과정의 오류인지는 미확인이다. 본문에는 ℓp 노름이 비현실적이라는 명시적 문장이 없었다. 확인한 그림·표는 Fig. 1, 3, 4, 6과 Table I–III이다.

**시사점.** 공격 예산은 "누가 왜 POI 위치나 업종 코드를 조작하는가"라는 비용 서술(이동 거리, 바꾼 코드 수)로 정당화한다. 최상위 비교군에는 경사 없는 저비용 공격(무작위 이동, 코드 교체)을 반드시 넣는다. 탐지기, 선택적 기각, 전처리까지 포함한 전체 파이프라인을 하나의 "ML 시스템"으로 보고 공격한다.

#### D6. Pierazzi et al., *Intriguing Properties of Adversarial ML Attacks in the Problem Space* (IEEE S&P 2020)

**서지와 판본.** DOI는 10.1109/SP40000.2020.00073이다. 쪽수는 출처마다 1308–1325와 1332–1349로 달라 미확인이다. 아래 세부와 그림·표 번호는 ar5iv에 올라온 ACM 저널 확장판(2023, Cortellazzi 외) 기준이다 ([D6 ar5iv 확장판](https://ar5iv.labs.arxiv.org/html/1911.02142); [Royal Holloway](https://pure.royalholloway.ac.uk/en/publications/intriguing-properties-of-adversarial-ml-attacks-in-the-problem-sp/)). **위협모델.** 문제공간 제약을 Γ = {𝒯, Υ, Π, Λ}로 정의한다. 𝒯는 공격자가 실제로 할 수 있는 변환, Υ는 의미 보존, Π는 그럴듯함, Λ는 비 ML 전처리에 대한 강건성이다. feature space와 problem space를 구분해 inverse feature-mapping 문제를 제기하고, 제약을 만족시키느라 덩달아 바뀌는 side-effect features를 정의한다. 필요조건(Theorem 1)과 충분조건(Theorem 2)도 제시한다. **데이터의 판본 차이.** arXiv v1 초록은 2017–2018년 앱 17만 개로 DREBIN과 Sec-SVM을 회피했고 앱 하나당 평균 몇 분이 걸렸다고 적는다 ([v1](https://arxiv.org/abs/1911.02142v1)). 확장판은 2016-01–2018-12의 약 15만 개(goodware 135,708, malware 15,765)와, 생성에 성공한 앱의 오분류율 100.0%를 보고한다. **그림·표(확장판).** Figure 1(투영 과정에서 side-effect features가 생기는 모습), Figure 2(공격 없는 AUROC), Figure 3(회피 악성코드와 정상 앱의 통계 분포, IQR·3σ 음영), Table 1(도메인별 제약 충족 여부와 위협모델 ZK/LK/PK). S&P 판의 번호는 미확인이다.

**시사점.** 좌표와 계층 업종 코드에 대해 네 항목을 특징 정책 표로 명시한다. 𝒯(무엇을 얼마나 바꿀 수 있나), Υ, Π(계층 상하위 일관성, 실제로 존재하는 코드 조합인가), Λ(직렬화·전처리 뒤에도 살아남나)다. Υ의 정형 데이터 버전이 정답 레이블 오라클이다. 좌표가 실제 경계를 넘으면 정답 지역이 바뀌어, "공격 성공"이 실제로는 정답 예측이 된다. 그래서 공식 경계 기반 판정으로 (정답 불변, 예측 변경)인 경우만 성공으로 센다. 범주를 바꿀 때 상하위 코드가 함께 바뀌는 것은 side-effect features에 해당하므로, 공격 산출물에 실제로 바뀐 특징 목록을 남긴다.

#### D7. Arp et al., *Dos and Don'ts of Machine Learning in Computer Security* (USENIX Security 2022)

**근거.** arXiv 2010.09470의 "to appear at USENIX Security Symposium 2022" 표기 기준이며, 공식 쪽수는 미확인이다. 함정 10개를 단계별로 정리했다. 데이터 수집 단계의 P1 Sampling Bias와 P2 Label Inaccuracy, 설계·학습 단계의 P3 Data Snooping, P4 Spurious Correlations, P5 Biased Parameter Selection, 평가 단계의 P6 Inappropriate Baseline, P7 Inappropriate Performance Measures, P8 Base Rate Fallacy, 배치 단계의 P9 Lab-Only Evaluation과 P10 Inappropriate Threat Model이다. P3는 세 가지로 나뉜다. 최종 평가 전에 테스트로 특징·파라미터·알고리즘을 고르는 **test snooping**, 시간 순서를 무시하는 temporal snooping, 학습 시점에 없던 정보로 데이터를 정제하는 selective snooping이다 ([D7 ar5iv](https://ar5iv.labs.arxiv.org/html/2010.09470)). **유병률.** 4대 보안 학회 논문 30편을 연구자 6명이 편당 2명씩 독립 평가했다(불일치 해소 전 Krippendorff's α 0.83). 표본 편향은 약 90%, data snooping은 약 **73%**의 논문에서 적어도 부분적으로 나타났다. 부적절한 위협모델, lab-only 평가, 부적절한 지표는 각각 50% 이상이었다. 모든 논문이 적어도 세 함정에 걸렸고, 본문에서 논의된 함정은 약 **22%**뿐이었다. 저자 135명 가운데 49명(36%)이 응답했다. **영향 사례·그림·표.** 출처가 섞인 데이터에서 모바일 악성코드 recall이 Drebin 12.2%, Opseqs 16.9% 하락했다(Table 1). 3-gram SVM은 FPR 2.9%에서 TPR 0.963으로 VulDeePecker(0.818)를 앞섰다(Table 4). 템플릿 코드를 제거하자 저자 판별 정확도가 48% 하락했다(Figure 7). 침입 탐지에서는 단순 boxplot 기준선이 Kitsune과 맞먹었다(FPR 0.001에서 TPR 0.996 대 0.882, Table 5. 어느 값이 어느 방법인지는 노트에 명시되지 않았다). Figure 2는 1:100 불균형 데이터에서 ROC는 좋아 보여도 precision은 낮음을 보인다. USENIX 출판본의 번호와 "at least three pitfalls" 원문 문구는 미확인이다.

**시사점.** 과거 실행에서 test 좌표가 노출돼 분할·특징·모델·공격 설계에 영향을 줬을 수 있다면, 그것은 test snooping이다. 현재 테스트를 Table One, 하이퍼파라미터, 탐지·기각 임계값 결정에 전혀 쓰지 않는다는 잠금 기록을 남기고(P5), 노출 이력과 처리 방식을 한계 절에 명시한다. 함정이 본문에서 논의된 비율이 약 22%였다는 사실은 공개 자체가 신뢰성의 차별점이라는 뜻이다. 공식 경계로 point-in-polygon을 하는 비학습 기준선(P6)을 clean 비교에 넣고, 탐지기 지표에는 저FPR TPR, 가정한 기저율에서의 precision, PR 곡선(P7·P8)을 넣는다.

#### D8. Kapoor & Narayanan, *Leakage and the Reproducibility Crisis in Machine-Learning-based Science* (Patterns 2023) + REFORMS

**근거와 판본.** 출판본(Patterns 4(9):100804)은 17개 분야에서 함정을 보고한 논문 22편과 영향받은 논문 294편을 정리했다. arXiv v1(2022)은 20편, 17개 분야, 329편이다. 출판본 수치를 인용해야 하고, 그림 번호도 판본마다 다르다(출판본 Figure 1이 조사표이고 v1에서는 Table 1) ([D8 Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10499856/fullTextXML); [arXiv v1](https://arxiv.org/abs/2207.07048)). **누수 분류.** L1은 "Lack of clean separation of training and test dataset"이다(L1.1 No test set, L1.2 Pre-processing on training and test set, L1.3 Feature selection on training and test set, L1.4 Duplicates in datasets). L2는 "Model uses features that are not legitimate", L3는 "Test set is not drawn from the distribution of scientific interest"다(L3.1 Temporal leakage, L3.2 Nonindependence between training and test samples, L3.3 Sampling bias). 말단 유형은 8개다. 질문 21개로 된 model info sheet가 L1–L3의 세 논증을 이끈다. 개별 질문은 보충자료 S4에 있어 미확인이다. **재현 사례.** 내전 예측 논문 124편을 찾아 코드와 데이터를 모두 공유한 12편으로 좁혔다. 오류는 4편에서 나왔는데, 정확히 "복잡한 ML이 로지스틱 회귀보다 낫다"고 주장한 4편이었다. 교정하자 복잡한 모델의 우위가 사라졌다(예외인 Wang도 AUC 격차가 0.14에서 0.01로 줄었다). 12편 가운데 9편은 분류기 비교에 유의성 검정이나 불확실성 정량화를 쓰지 않았다. Blair & Sambanis는 테스트의 내전 발발 사례가 11건뿐이었고, AUC 0.85의 95% bootstrap CI가 0.66–0.95였다(단측 p 0.14–0.34). 보조 문헌 REFORMS(Science Advances 10(18):eadk3452, 2024)는 19명의 합의로 만든 8개 모듈, 32개 항목인데, 이번에 확인한 모듈명은 Study goals, Computational reproducibility, Data quality뿐이다 ([REFORMS](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361)). 두 문헌 모두 이미 노출된 테스트를 사후에 구제하는 정량 절차는 주지 않는다.

**시사점.** 재시작 전에 네 가지를 고정 문서로 둔다. (a) 과거 테스트 POI가 현재 train, validation, test에 각각 몇 개 들어 있는지의 POI 단위 중복표, (b) 분할 간 정확 중복 좌표와 수 m 이내 근접 중복 점검(L1.4, L3.2), (c) 업종 코드 각 수준과 지역 라벨의 순도를 train에서만 계산한 특징 정당성 표(L2), (d) 분할 이력·seed·전처리 적합 범위·특징별 정당화·17개 지역 비율을 담은 model info sheet다. 복잡한 모델의 우위가 누수 교정 뒤 사라진 사례는 "TabPFN이 GBDT보다 낫다" 같은 주장을 누수 점검 전에 쓰지 말라는 경고다.

#### D9. Pollard et al., *tableone* (JAMIA Open 2018) + Hayes-Larson et al. (J Clin Epidemiol 2019)

**tableone.** *tableone: An open source Python package for producing summary statistics for research papers*(JAMIA Open 1(1):26–31)는 범주형 변수를 자동 감지하고, 정규 변수는 mean (SD), 비정규로 지정한 변수는 median (IQR)로 요약한다. 층화, Bonferroni(기본)·Šidák 보정을 곁들인 p-value, 변수별 결측 개수 "Is null" 열, 범주 수준 표시 개수 제한, LaTeX/CSV/HTML 내보내기를 지원한다. "Hartigans Dip Test reports possible multimodal distributions"와 "Tukey rule indicates far outliers" 형식의 경고도 낸다 ([tableone PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6951995/)). 예시 Table 1은 MIMIC-III 환자 1,000명의 "Overall" 열 하나다(Age median 68 (53–79), SysABP mean 114.25 (40.16), 결측 291). 추출 본문에 "By default we do not support statistical hypothesis tests"라는 문장과 "p-value를 보정과 함께 보고한다"는 서술이 함께 있다. p-value가 기본 비활성 옵션이라는 뜻으로 읽히지만 원문 대조가 필요하다. 백분율 분모가 결측 제외 기준인지는 미확인이고, 함수 인자명은 논문에 나오지 않는다. PyPI에 보인 판은 0.9.6이지만 최신 판인지는 미확인이다 ([PyPI](https://pypi.org/project/tableone/)). **Hayes-Larson.** *Who is in this study, anyway? Guidelines for a useful Table 1*(J Clin Epidemiol 114:125–132)은 Table 1을 내적·외적 타당성을 판단하기 위한 표본 기술로 정의한다. 범주형은 n (%), 연속형은 mean (SD)로 쓰되 치우치면 median, 사분위수, min–max를 쓴다. N은 헤더에 두고, 값이 없는 셀은 대시나 음영과 각주로 표시하며, 범주화했다면 원래 형태도 함께 보인다. 완전 사례와 부분 사례를 나란히 보이고 Table 1을 최종 분석 표본과 일치시키며, 군집 자료는 군집 수준까지 기술한다. **교란 판단을 p-value에 맡기지 말라**고 하며, 표준화 차이는 다루지 않는다 ([Hayes-Larson PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773463/)). 확인한 그림은 Figure 1–3(기본 구조, 환자-대조군 예시, 결측 코호트 예시)이고, CONSORT 2010, STROBE, TREND를 인용한다.

**시사점.** Table 1a의 열은 Overall(train+validation) | train | validation으로 두고, 헤더에 N(23,800 / 3,400)을 적는다. 행은 좌표 2개(단위와 좌표계를 라벨에 명시)와 업종 코드 3개다. Table 1b는 17개 지역을 행으로 전치해 train과 validation의 n (%)를 나란히 놓는다. 지역은 이 과제의 결과변수이므로 지역 간 좌표 차이에 대한 p-value는 정보가 없어 끈다. 좌표는 다봉 분포일 것이므로 mean (SD)와 median [Q1, Q3]를 둘 다 쓰고, 필요하면 min–max도 붙여 KDE·box plot과 짝짓는다. 업종 코드는 상위 k개 + 기타로 보이고 전체 빈도는 부록 CSV로 낸다. 백분율 분모는 각주로 정의하고, 결측이 0이어도 "결측 0 (0.0%)"을 쓴다. test 열은 빼고 잠금 후 N과 지역별 n만 따로 보고한다. 분할 전 제외 건수는 흐름도나 각주로, tableone 판번호·호출 인자·입력 데이터 해시는 메타데이터로 남긴다.

#### D10. Bouthillier et al., *Accounting for Variance in Machine Learning Benchmarks* (MLSys 2021) + Demšar (JMLR 2006)

**근거.** ar5iv 페이지 머리말 템플릿에는 "3rd MLSys Conference ... 2020"이 찍혀 있지만 공식 proceedings 표기(2021)를 따른다. 5개 과제를 다뤘다. CIFAR10(VGG11), PascalVOC, GLUE SST-2와 RTE(BERT), MHC I 펩타이드 결합(얕은 MLP)이다. 분산 원천(데이터 표본, 증강, 초기화, dropout, 방문 순서, HPO, 수치 노이즈)마다 seed 200개를 바꿨고, HPO 절차를 320회 돌렸다(GPU 약 8년) ([D10 ar5iv](https://ar5iv.labs.arxiv.org/html/2103.03098); [MLSys](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html)). **결과.** **데이터 표본 분산이 지배적이었다.** 초기화 분산은 대체로 bootstrap 분산의 50% 미만이었고, 정확도 노이즈는 테스트 n의 이항분포로 잘 설명됐다(Figure 2). 초기화만 무작위화하면 추정이 거의 개선되지 않았다(RTE). HPO를 뺀 모든 원천을 무작위화한 FixHOptEst가 이상적 추정량에 훨씬 가까웠고, 비용은 51배 적었다(k=100에서 약 21시간 대 약 1,070시간). **권고.** 변동 원천을 최대한 무작위화하고, out-of-bootstrap 같은 다중 분할을 쓴다. 개선은 평균 차이가 아니라 P(A>B)와 percentile bootstrap CI로 판단한다(γ=0.75). CI 하한이 0.5보다 크면 "유의", CI 상한이 γ보다 크면 "의미 있음"이라는 판정 규칙은 WebFetch 요약에서 얻은 것이라 PDF 대조가 필요하다. γ=0.75, β=0.05의 최소 표본은 약 **29회** 학습이다. 확인한 그림은 Figure 1, 2, 3, 5, 6, C.1이다. 대조 문헌 Demšar(*Statistical Comparisons of Classifiers over Multiple Data Sets*, JMLR 7:1–30)는 여러 독립 데이터셋에 걸친 비교에 Wilcoxon signed-ranks test와 Friedman + post-hoc 검정, CD diagram을 권한다. post-hoc 검정 이름과 그림·표 번호는 PDF 추출 실패로 미확인이다 ([Demšar](https://www.jmlr.org/papers/v7/demsar06a.html)).

**시사점.** 우리 비교는 데이터셋 하나(34,000 POI)이고, 17개 지역은 같은 과제의 클래스다. 17개 지역을 독립 데이터셋처럼 Friedman이나 Wilcoxon에 넣으면 독립성 가정을 어긴다. 이항 근사로 보면 test n=6,800에서 정확도 표준편차는 p=0.95일 때 약 0.26%p, p=0.90일 때 약 0.36%p다. 지역별 n이 약 400이면 p=0.90에서 약 1.5%p다(문헌 값이 아니라 공식에 대입한 값이며, 실제 지역별 n으로 다시 계산해야 한다). 따라서 전체 0.5%p 안팎, 지역별 수 %p 미만의 차이는 우열로 서술하지 않는다. 모델 쌍마다 같은 테스트 POI에서 paired bootstrap CI(공간 군집을 고려하면 블록 단위)와 P(A>B)를 구하고, 시드 3개로는 시드 분산을 추정할 수 없다는 한계를 명시한다. 모델 8개의 쌍대 비교는 28쌍이고 지역 17개를 곱하면 476개다. 그러므로 사전에 지정한 주 비교만 확증적으로 보고하고 Holm 또는 FDR 보정을 밝힌다.

## 정형 모델·선택적 분류 10선은 버전 한계를 확인하고 AUGRC로 평가하라고 요구한다

E군은 세 가지를 정해 준다. 첫째, TabPFN은 버전마다 공식 한계(행·특징·클래스)가 크게 다르다. 그래서 우리 데이터(학습 문맥 약 23,800행, 17개 지역)에서는 버전에 따라 OvR이 필수인지 선택인지가 갈린다(E1, E2). 둘째, 공정한 비교에는 같은 튜닝 예산, 내부 CV, 반복 분할, 포화되지 않는 확률 지표, 쌍별 검정이 필요하다(E3–E7). 셋째, 선택적 분류는 고정 작동점 하나가 아니라 위험–커버리지 전 구간을 AUGRC 같은 지표로 평가해야 한다(E8–E10).

#### E1. Hollmann et al., TabPFN v2 (Nature 2025)

**데이터·설계.** *Accurate predictions on small data with a tabular foundation model*(Nature 637:319–326. nature.com은 로그인 리디렉션으로 열지 못해 Europe PMC XML 전문으로 읽음)은 AutoML Benchmark와 OpenML-CTR23에서 샘플 10,000개, 특징 500개, 클래스 10개 이하인 데이터셋만 골랐다(분류 29개, 회귀 28개). 시드를 바꿔 90/10 분할을 10회 반복했고, 기준 모델은 5-fold CV random search로 30초–4시간 튜닝했다 ([E1 Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11711098/fullTextXML); [Nature](https://www.nature.com/articles/s41586-024-08328-6)). 위협모델과 공격은 없다. 입력 처리는 범주를 정수로 매핑한 뒤 z-정규화하고 결측 지시자를 추가하는 방식이다. 앙상블 구성원마다 특징 순서 섞기, quantile 변환, Yeo–Johnson, one-hot 등을 일부 적용하고, softmax 온도의 기본값은 0.9다. n_estimators 기본값은 미확인이다. **지표.** 분류는 ROC AUC(OvR)와 정확도다. 데이터셋마다 최고 기준 모델을 1, 최저를 0으로 정규화하고, 95% CI와 양측 Wilcoxon을 보고한다. **그림·표.** Fig. 4a의 정규화 ROC AUC는 기본 TabPFN 0.939 대 기본 CatBoost 0.752, 튜닝 후 0.952 대 0.822였다. Fig. 4c에서 분류 소요 시간은 2.8초로, 4시간 튜닝한 기준 모델보다 5,140배 빨랐다. Fig. 5c–d에서 사후 앙상블 TabPFN은 0.971로 AutoGluon의 0.914보다 높았다. Fig. 5a–b는 정보 없는 특징을 추가하거나 셀 2%를 이상치로 바꿔도 TabPFN이 견고했음을 보인다. **한계.** 저자들은 결과를 "should not be taken as evidence that TabPFN scales well beyond the 10,000 samples and 500 features"라고 못 박았다. 큰 데이터와 매우 non-smooth한 회귀에서는 CatBoost, XGBoost, AutoGluon이 앞설 가능성을 언급했고, 저자들은 Prior Labs 관계자다.

**시사점.** 학습 문맥 약 23,800행과 17개 클래스는 v2의 검증 범위(10,000행, 10클래스)를 모두 벗어난다. v2를 후보로 넣으려면 서브샘플링과 OvR 분해가 필요하고, 결과는 "범위 밖에서 쓴 결과"로 표시한다. 행정 경계는 좌표에 대해 끊기는 함수이므로 원문의 "non-smooth" 경고가 바로 이 경우에 해당한다.

#### E2. TabPFN-2.5·3 기술보고서와 2.6 공식 문서

**서지·성격.** *TabPFN-2.5: Advancing the State of the Art in Tabular Foundation Models*(arXiv 2511.08667, v1 2025-11-11·v2 2026-02-05)와 *TabPFN-3: Technical Report*(arXiv 2605.13986, v1 2026-05-13·v3 2026-11-03)는 동료심사를 거치지 않은 업체 기술보고서다. TabPFN-2.6은 별도 보고서를 찾지 못해 HF 모델 카드와 공식 문서로 대체했다 ([2.5](https://arxiv.org/abs/2511.08667); [3](https://arxiv.org/abs/2605.13986); [2.6 HF](https://huggingface.co/Prior-Labs/tabpfn_2_6); [docs](https://docs.priorlabs.ai/models.md)). **버전별 한계와 출처 간 충돌.** v2는 10,000행, 500특징, 10클래스다. 2.5는 행 한계가 보고서 Table 1의 "recommended maximum" 50,000행과 docs의 100,000행으로 갈린다(특징 2,000개, 클래스 10개는 docs 기준). 보고서는 행 한계가 "not strict"이고 탐색적으로 약 160k×500까지 돌려 봤다고 적는다. 2.6도 HF 카드의 "Not tested for >50 000 samples"와 docs의 100,000행이 다르다. v3는 1M행(200특징 기준. 2,000특징이면 100k행)이고 클래스는 **Cmax=160**(§2.2)이다. 특징 수는 보고서가 "추정기당 기본 최대 200개"(§3.2.3), docs가 2,000개로 다르다 ([2.5 HTML](https://arxiv.org/html/2511.08667); [3 HTML](https://arxiv.org/html/2605.13986)). **설계 차이.** 2.5는 분류 24층, feature group 크기 3, 추정기마다 특징 최대 500개 서브샘플링을 쓴다. docs는 2.6이 2.5와 아키텍처·데이터 제약을 공유하고 벤치마크 성능만 개선됐다고 설명한다. v3는 열 단위 분포 임베딩 → 행 단위 특징 집계 → 행 간 in-context learning의 3단계 구조이고, 클래스 수와 무관한 attention 기반 retrieval decoder, 기본 8 estimators, 행 청킹, 10만 행 초과 시 Gini 특징 선택을 쓴다. **벤치마크·지표.** 두 보고서 모두 TabArena(51개 데이터셋)를 쓴다. 2.5는 TabPFN을 60개 설정, 기준 모델을 200개 설정으로 튜닝해 **튜닝 예산이 비대칭**이다. 2.5의 기본값은 기본 XGBoost를 상대로 10k행·500특징 이하 분류에서 100%, 최대 100k행·2k특징에서 87%, 회귀에서 85% 이겼다고 보고했다. v3는 튜닝·앙상블한 Real-TabPFN-2.5보다 Elo가 72 높고, 튜닝한 GBDT 상대 승률 80%, AutoGluon 1.5 extreme 상대 승률 56%라고 주장한다. 합성 다중 클래스 ROC-AUC OvR(정규화)은 TabPFN-3 1.00, TabICLv2 0.89, TabPFN-2.5 0.83이다(Fig. 17). SHAP 계산은 최대 120배 빨라졌다고 한다. 3 보고서 §3.2.3 본문은 many-features 결과를 "Figure 19"로 인용하지만, 캡션상 해당 그림은 Figure 18이다. **라이선스·최신판.** 2.5, 2.6, 3, 3.5 가중치는 비상업 라이선스다. TabPFN-3.5는 2026년 9월 기술보고서와 함께 나왔고 현재 기본 모델이다. 범주형 처리의 공식 권고는 "Do not apply data scaling or one-hot encoding when feeding data to the model"이다. 10클래스 초과는 TabPFN Extensions의 `many_class`로 다룬다 ([GitHub](https://github.com/PriorLabs/TabPFN)).

**시사점.** 17개 클래스는 2.5와 2.6의 클래스 한계(10개)를 넘으므로 OvR이나 many-class 확장이 필수이고, v3는 네이티브 다중 클래스로 돌릴 수 있다. "v2.5/2.6은 OvR, v3는 네이티브"로 섞어 비교하면 버전 효과와 분해 방식 효과가 섞인다. 그러므로 모든 버전을 같은 OvR 프로토콜로 돌리고, v3 네이티브 다중 클래스는 추가 조건으로 둔다. 23,800행은 50k와 100k 어느 기준으로도 범위 안이다. v3 설정(문맥 23,800행, n_estimators 8)은 보고서 기본값과 같다. "최신 TabPFN"이라고 쓰려면 3.5를 포함할지 결정하고 그 결정을 기록한다. 업체 보고서의 우위 주장은 독립 벤치마크(E5)의 결과와 구분해서 인용한다.

#### E3. Grinsztajn, Oyallon, Varoquaux (NeurIPS 2022 D&B)

**데이터·설계.** *Why do tree-based models still outperform deep learning on typical tabular data?*(arXiv 제목에는 "typical"이 없다)는 선택 기준(이질적 열, d/n < 1/10, 특징 4개 이상, 샘플 3,000개 이상, 너무 쉬운 데이터와 결정론적 데이터 제외)으로 데이터셋을 골랐다(초록 기준 45개). 학습셋은 10,000개(medium)나 50,000개(large)로 잘랐다. 분류는 빈도가 가장 높은 두 클래스만 남겨 이진화했고, 20개 수준을 넘는 범주형 특징은 제거했다 ([E3 ar5iv](https://ar5iv.labs.arxiv.org/html/2207.08815); [proceedings](https://papers.nips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf)). 데이터셋 수는 부록 표(분류 15+7개, 회귀 20+13개)와 그림 캡션(15/19/7/14개)이 서로 다른 **원문 불일치**가 있다. **튜닝·지표.** 모델마다 약 400회 random search를 했고, 탐색 순서를 15번 섞어 평균했다(총 20,000시간). 정확도와 R²는 분위 기준으로 affine 정규화한다. **그림.** Fig. 1–2는 모든 탐색 예산에서 트리가 앞섬을 보인다. Fig. 3은 학습 타깃을 Gaussian kernel로 평활화하면 트리는 크게 나빠지고 신경망은 거의 변하지 않음을 보이며, 저자들은 이를 신경망의 smooth bias로 해석한다. Fig. 4–5는 정보 없는 특징이 MLP 계열에 더 해롭다는 결과다. Fig. 6에서는 데이터를 무작위로 회전하면 순위가 뒤집히고, 회전 불변 모델은 ResNet뿐이다. 공격과 방어는 없다.

**시사점.** 지역 레이블은 좌표의 구간별 상수 함수다. 평활화에 약한 트리와 smooth bias를 가진 신경망이 경계 근처에서 서로 다른 오류 패턴을 보일 것이라는 가설을 세울 수 있다. 행정 경계는 축에 평행하지 않으므로, 회전 결과는 "좌표 회전·투영 변환에 대한 모델 민감도" 보조 실험의 근거가 된다. 다만 이 논문은 다중 클래스를 이진화했으므로 17클래스 결과로 직접 일반화하지 않는다.

#### E4. McElfresh et al., TabZilla (NeurIPS 2023 D&B)

**데이터·설계.** *When Do Neural Nets Outperform Boosted Trees on Tabular Data?*는 19개 알고리즘을 OpenML 분류 데이터셋 176개에서 비교했다. 주 분석은 실패 사례를 뺀 98개 데이터셋(Table 1)이고, 1,250행 이하 57개는 Table 2에 따로 있다. OpenML이 제공하는 학습/테스트 fold 10개를 쓰고, 분할당 최대 10시간, 설정 최대 30개(기본값 1 + Optuna 랜덤 29)로 튜닝했다. 2023년 v1 세대 TabPFN은 런타임과 메모리가 학습 크기의 제곱에 비례해서, 3,000행을 넘는 데이터에서는 랜덤 3,000개만으로 학습했다(TabPFN*) ([E4 HTML v4](https://arxiv.org/html/2305.02997v4)). **지표.** 정확도가 주 지표이고 log loss, F1, ROC AUC도 보고한다. 정확도에 동점이 많아서 통계 검정에는 log loss를 썼다. Friedman 검정(p<10⁻²⁰) 뒤에 Holm–Bonferroni 보정을 한 쌍별 Wilcoxon 검정을 했다. **그림·표.** Fig. 3·9(임계 차이 그림), Table 1(98개 데이터셋 순위), Table 3(PyMFE 메타특징 965개 분석). 98개 기준 평균 순위 1위는 CatBoost인데, 본문은 5.06, Table 1은 5.50으로 적어 **원문 불일치**다. 1,250행 이하에서는 TabPFN*가 평균 순위 4.88로 1위였다. 데이터셋의 약 3분의 1에서는 CatBoost를 가볍게 튜닝하는 효과가 GBDT냐 신경망이냐를 고르는 효과보다 컸다. 인스턴스 수(log)가 클수록 GBDT가 유리했다(정규화 log loss와의 상관: XGBoost −0.27~−0.18, LightGBM −0.36~−0.28).

**시사점.** 34k행은 GBDT에 유리한 큰 쪽이다. 좌표만으로 macro F1이 약 0.997인 천장 상황에서는 정확도와 F1에 동점이 많아 검정력이 떨어지므로, 이 논문처럼 log loss로 검정한다. 가벼운 튜닝의 효과가 모델 선택보다 클 수 있으므로 GBDT의 기본값과 튜닝값을 모두 보고한다.

#### E5. TabArena (NeurIPS 2025 D&B)

**데이터·설계.** *TabArena: A Living Benchmark for Machine Learning on Tabular Data*(arXiv 2506.16791 v4. GitHub의 BibTeX 연도는 2026으로 검색 요약상 확인)는 14개 기존 벤치마크의 데이터셋 1,053개를 10가지 기준(IID, 실제 데이터, 허용 라이선스, 학습 샘플 500–250,000개 등)으로 걸러 51개를 골랐다. 외부 분할은 2,500샘플 미만이면 3-fold × 10회, 그 이상이면 × 3회 반복하고, 분류는 층화한다. 내부 검증은 8-fold CV와 CV 앙상블이다. 튜닝은 랜덤 설정 200개와 기본값을 쓰고, 설정 하나·학습 분할 하나당 1시간 제한이다 ([E5 HTML](https://arxiv.org/html/2506.16791); [proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1697e3fb412da11dc9488249f9e7bbc9-Abstract-Datasets_and_Benchmarks_Track.html)). 모델은 RF, ExtraTrees, XGBoost, LightGBM, CatBoost, EBM, MLP 계열, RealMLP, TabM, ModernNCA, TabPFNv2, TabICL, TabDPT, 선형, KNN 등 16개이고, 기준 파이프라인은 AutoGluon 1.3(best_quality, 4시간)이다. **지표.** 이진 분류는 ROC AUC, 다중 클래스는 log loss, 회귀는 RMSE다. 주 집계는 Elo다(기본 RF를 1000으로 고정, 400점 차이 = 10:1 승률, 200회 bootstrap 95% CI). 보조 지표로 improvability를 쓴다. **그림.** Fig. 1에서 튜닝만 하면 CatBoost가 1위이고, 사후 앙상블까지 하면 TabM, LightGBM, RealMLP가 상위 3개가 되며 CatBoost는 4위다. 수치 Elo는 읽은 텍스트에 없어 미확인이다. Fig. 4에서 TabPFNv2는 학습 샘플 10,000개, 특징 500개, 클래스 10개 이하인 33개 데이터셋에서만 평가됐고, 그 부분집합에서 큰 차이로 1위였다. 한계를 넘는 데이터셋은 대치하지 않고 제외했다. Fig. 6은 holdout 검증이 모든 모델을 과소평가하고 이미 앙상블을 쓰는 모델에 유리함을, Fig. 7은 모든 모델의 앙상블이 최고임을 보인다.

**시사점.** 기본값 / 튜닝 / 튜닝+앙상블 세 층위를 모든 모델에 똑같이 적용하고, HPO 검증은 학습 데이터 안의 내부 CV로 한다. 데이터셋이 하나뿐이라 데이터셋 간 Elo는 쓸 수 없으므로, 시드·분할 반복과 bootstrap CI로 불확실성을 보고한다. 다중 클래스 주 지표를 log loss로 두는 관행은 F1이 포화된 우리 상황에 그대로 옮길 수 있다.

#### E6. Gorishniy, Rubachev, Babenko, 수치 특징 임베딩 (NeurIPS 2022)

**방법.** *On Embeddings for Numerical Features in Tabular Deep Learning*은 두 임베딩을 정의한다. PLE는 구간 T개마다 0/1/선형 보간 값을 이어 붙이는 방식으로, 구간은 학습셋 분위수로 정하거나(개수 [2,256]에서 튜닝) 단일 특징 결정트리로 정한다(target-aware). Periodic은 f(x)=[sin(2πcx), cos(2πcx)]이고, c~N(0,σ)로 초기화해 학습하며 k는 [1,128]에서 튜닝한다. 특징마다 따로 임베딩해야 하며, 여러 특징을 섞는 원래 Fourier features는 대부분 데이터에서 일반 MLP보다 나빴다(Appendix D.2 Table 12, 예: GE 0.612 대 0.632) ([E6 HTML](https://arxiv.org/html/2203.05556); [GitHub](https://github.com/yandex-research/rtdl-num-embeddings)). **데이터·지표.** 공개 데이터셋 11개(9,873–1,200,192행, 특징 8–200개)를 Optuna TPE로 튜닝했고(시행 횟수 미확인), 시드 15개와 앙상블 3×5를 썼다. 지표는 정확도·RMSE의 시드 평균과 평균 순위다. **그림·표.** Table 6에서 MLP-PLR의 평균 순위는 **3.0±2.4**로 GBDT를 포함한 전체에서 가장 좋았고, 일반 MLP는 8.5±2.6이었다. CA(California Housing) RMSE는 MLP 0.495, MLP-PLR 0.467, MLP-T 0.447, CatBoost 0.430이었다. Table 7에서 CH의 MLP-LR 파라미터 수는 기본 MLP의 약 1931배였다. 저자들은 "proper embeddings are the only thing needed to close the gap with GBDT"라고 썼다. **공식 README 권고.** 원문은 "The `frequency_init_scale` hyperparameter is important"이고, "Prioritize testing smaller values, because they are safer"라고 권한다. 최적값은 과제의 약 25%에서 0.03 미만, 50%에서 0.05 미만, 75%에서 0.5 미만이었다. 탐색 범위는 TPE 50–100회일 때 LogUniform[0.01, 1.0], 연구용으로는 [0.01, 10.0]이다. 임베딩은 연속형 특징에만 적용하고 범주형에는 쓰지 않는다 ([README](https://github.com/yandex-research/rtdl-num-embeddings/blob/main/package/README.md)).

**시사점.** 우리 탐지기의 다중 스케일 sinusoidal 좌표 인코딩은 P/PLR 계열이다. 경도와 위도를 섞는 2D 주파수 행렬을 쓴다면 네 조건을 비교하는 ablation이 필요하다. (a) 특징별 PLR, (b) 혼합 Fourier, (c) target-aware PLE, (d) 원좌표만이다. 행정 경계를 분해하려면 높은 주파수가 필요하므로 "작은 σ가 안전하다"는 README 권고와 충돌한다. 그래서 σ(또는 고정 주파수 사다리의 최대 주파수)를 연구용 범위까지 검증셋에서 넓게 탐색하고, σ–성능 곡선을 km 파장으로 환산해 보고한다. σ의 물리적 의미는 입력 전처리(도 단위 원좌표인지, 표준화한 좌표인지)에 달려 있으므로 전처리를 함께 명시한다.

#### E7. Gorishniy et al., FT-Transformer (NeurIPS 2021)

**데이터·설계.** *Revisiting Deep Learning Models for Tabular Data*는 데이터셋 11개(CA 20,640개, 분할 13,209/3,303/4,128 등)에서 모든 알고리즘이 고정 학습/검증/테스트 분할 하나를 공유하게 했다. 전처리는 quantile transform이다. Optuna TPE는 FT-Transformer가 데이터셋 A에서 100회, B에서 50회였고 MLP와 ResNet은 100회였다. 시드 15개, 앙상블 3×5, early stopping patience 16을 썼다 ([E7 ar5iv](https://ar5iv.labs.arxiv.org/html/2106.11959); [NeurIPS](https://neurips.cc/virtual/2021/poster/26866)). Shwartz-Ziv & Armon 2022 대신 이 논문을 고른 이유는 세 가지다. 재현 가능한 프로토콜을 자세히 공개했고, Feature Tokenizer의 선형 수치 임베딩이 E6의 기준(L)이며, 좌표가 있을 법한 CA가 포함돼 있다. 다만 CA에 위경도가 있다는 사실은 본문에서 확인하지 못했다. **지표·결과.** 지표는 RMSE와 정확도, 평균 순위, 단측 Wilcoxon(p=0.01)이다. Table 2 평균 순위는 FT-Transformer 1.8(1.2), ResNet 3.3(1.8), NODE 3.9였다. Table 4에서는 튜닝한 GBDT가 CA, AD, YA에서 우세했고, 저자들은 "there is still no universally superior solution among GBDT and deep models"라고 결론지었다. Fig. 3의 합성 실험에서는 GBDT에 유리한 타깃으로 갈수록 ResNet은 나빠지고 FT-Transformer는 경쟁력을 유지했다. 학습 비용은 ResNet의 0.9–13.8배다.

**시사점.** 특징이 5개뿐이라 self-attention의 제곱 비용은 문제가 되지 않는다. 신경망 기반 대조군을 넣는다면 "고정 분할 + 시드 15개 + 같은 HPO 반복 수"가 최소 기준이고, 과거의 시드 3개는 이에 크게 못 미친다.

#### E8. Geifman & El-Yaniv, *Selective Classification for Deep Neural Networks* (NeurIPS 2017)

**정의·방법.** 선택적 분류기 (f,g)에 대해 커버리지 φ=E[g], 선택적 위험 R=E[ℓ·g]/φ, 위험–커버리지 곡선을 정의한다. 목표 위험 r*를 확률 1−δ로 보장하면서 커버리지를 최대화하는 SGR 알고리즘도 제시한다. 신뢰도 κ로 정렬하고 ⌈log₂m⌉회 이진 탐색하며, 반복마다 이항 꼬리 역함수 bound를 δ/k 수준에서 계산한다(실험 δ=0.001). 신뢰도 함수는 softmax response(SR, 최대 softmax)와 MC-dropout이다 ([E8 ar5iv](https://ar5iv.labs.arxiv.org/html/1705.08500); [arXiv](https://arxiv.org/abs/1705.08500)). **데이터.** CIFAR-10·CIFAR-100(VGG-16), ImageNet(VGG-16, ResNet-50)이다. CIFAR-10은 검증셋을 약 5,000/5,000으로 나눠 SGR 학습과 시험에 썼다. 위협모델은 없다. **그림·표.** Table 1(CIFAR-10, r*=0.01)에서 테스트 위험 0.0092, 커버리지 0.7856을 얻었다. Table 4(ImageNet VGG-16 top-5, r*=0.02)는 0.0179와 0.5351, Table 6(ResNet-50 top-5)은 0.0189와 0.5935였다. Fig. 2에서 CIFAR는 SR과 MC-dropout이 거의 같았고, ImageNet top-1에서는 커버리지 60%일 때 SR이 약 10%, MC-dropout이 20% 초과로 SR이 분명히 나았다. **한계.** i.i.d.를 가정하고, f와 g를 분리해 다루며, κ가 이상적이지 않으면 bound가 r*에서 멀어질 수 있고, 0/1 손실만 다뤘다.

**시사점.** 고정 TabPFN v3의 최대 확률(SR)은 따로 학습하지 않아도 되는 강한 거부 기준선이다. 우리 탐지기 기반 거부와 같은 커버리지(예: 95%)에서 반드시 비교한다. SGR의 위험 보장은 i.i.d. 가정에 기대므로, 정상 데이터에서 보장한 상한을 공격 조건으로 그대로 옮겨 말하지 않는다.

#### E9. SelectiveNet (ICML 2019)

**방법.** *SelectiveNet: A Deep Neural Network with an Integrated Reject Option*(PMLR 97:2151–2159, ICML 2019 Oral)은 예측 헤드 f, sigmoid 선택 헤드 g, 학습할 때만 쓰는 보조 헤드 h를 둔다. 손실은 r̂ + λΨ(c−φ̂)(Ψ(a)=max(0,a)²)이고 전체 목적함수는 L=αL_(f,g)+(1−α)L_h이며, 모든 실험에서 λ=32, α=0.5를 썼다. 저자들은 보조 헤드가 없으면 학습셋 일부에 과적합한다고 본다 ([E9 ar5iv](https://ar5iv.labs.arxiv.org/html/1901.09192); [PMLR](https://proceedings.mlr.press/v97/geifman19a.html)). Chow 1970 대신 이 논문을 고른 이유는 목표 커버리지에 맞춘 임계값 보정과 커버리지 위반량을 실증적으로 다루기 때문이다. **보정·지표.** 비레이블 검증셋에서 g값의 100(1−c) 백분위를 임계값으로 정하고, Hoeffding으로 ε=√(ln(2/δ)/(2n))를 준다. 데이터는 SVHN, CIFAR-10, Cats vs Dogs, UCI Concrete(회귀, 1,030개)이고, 목표 커버리지별 선택적 위험을 SR, MC-dropout과 비교한다. **그림·표.** Table 1(CIFAR-10)의 평균 커버리지 위반은 SelectiveNet **3.63%**, SR **11.98%**였다. Table 2(CIFAR-10)에서 상대 개선은 MC-dropout 대비 커버리지 0.75에서 최대 26.86%, SR 대비 0.95에서 8.56%였다. Table 3(SVHN)에서는 커버리지 0.95일 때 방법 간 차이가 통계적으로 구분되지 않았다. Table 6은 커버리지 c로 학습한 모델을 근처 커버리지로 다시 보정해도 손실이 작음을 보인다. 회귀 개선 폭으로 본문이 든 "26.81%–30.48%"는 실제로 Table 5의 위험값이어서 **원문 불일치**다. 목표 커버리지마다 따로 학습해야 하고 보정에 별도 검증셋이 필요하다는 한계도 밝혔다.

**시사점.** "정상 95% 유지"는 보정 데이터에서 정한 백분위다. 그러므로 테스트에서 실제로 유지된 커버리지(위반량)를 CI와 함께 보고한다. 0.95 같은 높은 커버리지에서는 방법 간 차이가 구분되지 않을 수 있으므로, 여러 커버리지에 걸친 곡선이 필요하다. 우리 구조는 탐지기와 분류기가 분리된 post-hoc 방식이고 SelectiveNet은 통합 방식이다. 이 차이는 설계 선택지로 적어 둔다.

#### E10. Traub et al., *Overcoming Common Flaws in the Evaluation of Selective Classification Systems* (NeurIPS 2024)

**정의.** 평가 지표가 갖춰야 할 요구조건 다섯 가지를 제시한다. R1 과제 정렬, R2 단조성, R3 순위 해석 가능성, R4 임의 신뢰도 함수(CSF) 적용 가능, R5 임의 오류 함수 적용 가능이다. 그런데 §1에는 "six requirements"라고 적혀 있어 **원문 불일치**다. 선택적 위험 P(오류 | 수락)와 일반화 위험 P(오류 ∧ 수락)를 구분한다. AURC는 선택적 위험의 적분이고, AUGRC는 일반화 위험의 적분이며 범위는 [0, 1/2]다. AUGRC의 닫힌 형태는 (1−AUROC_f)·acc·(1−acc)+½(1−acc)²다 ([E10 HTML](https://arxiv.org/html/2407.01032); [NeurIPS](https://neurips.cc/virtual/2024/poster/96815)). CCAT 대신 이 논문을 고른 이유는 질문이 "선택적 분류를 어떻게 평가하는가"이기 때문이다. **지적한 결함.** AURC는 거부된 사례를 무시하고 확신도 높은 오류에 지나친 가중치를 주며(Fig. 2a), R2와 R3을 위반한다. AUROC_f는 분류기 성능을 무시한다. NLL과 Brier는 순위와 보정을 섞는다. 고정 작동점은 그 임계값 하나의 정보만 전달한다. **벤치마크·지표.** FD-Shifts 프레임워크에서 CSF 13개를 데이터셋 6개(iWildCam, BREEDS-Entity-13, CAMELYON-17-Wilds, CIFAR-100, CIFAR-10, SVHN)로 비교했고, 분포 이동(새 클래스, 하위 클래스, corruption) 조건도 넣었다. 통계는 bootstrap 500회 rank-then-aggregate, 단측 Wilcoxon, Holm 보정 5%다. **그림·표.** Fig. 3과 Tables 3–4에서 AUGRC로 바꾸면 6개 데이터셋 가운데 **5개**에서 상위 3개 CSF가 바뀌었다. Fig. 4(CIFAR-10)에서 AURC는 분류와 순위 모두 더 나은 DG-Res보다 MCD-PE를 선호했다. 원인은 몇 개의 고확신 오류였고, 이 오류들은 레이블 모호성이나 레이블 오류인 경우가 많았다. 권고는 AUGRC를 주 지표로, 응용별 작동점 지표를 보조로 쓰고, 특정 범위만 의미가 있으면 partial AUGRC를 쓰는 것이다. partial AUGRC의 정의식 세부는 미확인이다.

**시사점.** 정상 오류율이 약 0.3–1%인 우리 상황에서 AURC는 경계 근처 점이나 레이블 오류 가능성이 있는 소수의 고확신 오류에 좌우될 위험이 크다. 그래서 AUGRC를 주 지표로, 95% 작동점을 보조로 둔다. 일반화 위험 P(오류 ∧ 수락)는 정상과 적대 입력이 섞인 모집단에도 그대로 정의된다. "수락된 적대적 오분류"를 실패로 셀 수 있으므로 공격 탐지와 선택적 분류를 한 지표로 묶을 수 있다. 행정코드 개편 등으로 경계 근처에서 좌표와 레이블이 어긋난 사례가 AURC를 왜곡할 수 있다는 경고로도 읽는다.

## 재설계 원칙: Table One에서 선택적 분류까지 여덟 게이트를 순서대로 통과한다

50개 사례에서 나오는 첫 원칙은 **순서**다. 분할·누수 감사가 끝나기 전에는 Table One을 만들지 않는다. Table One과 clean 비교가 잠기기 전에는 공격을 설계하지 않는다. 적응형 공격이 준비되기 전에는 탐지기 비교의 결론을 내지 않는다. 이 순서는 현재 프로젝트 규칙과도 맞는다. 규칙은 보존한 원본 `data/source/poi_data_region.csv`에서 새 표본과 분할을 만들고, 과거 표본·코드·결과는 legacy로 보관해 분석에 다시 쓰지 않으며, 이번 범위를 정상 자료의 Table One, 분포·임베딩·연관성 분석, 지역분류 모델 비교, 피처 ablation으로 한정한다. 강건성 비교와 최종 test 평가는 별도 단계다. 과거 test 좌표 노출은 Arp의 test snooping이자 Kapoor의 L1 누수다(D7, D8). 그러므로 새 분할에서도 과거 test에 속했던 POI를 식별해, 새 확증용 test에서 빼거나 노출/비노출 하위집단으로 따로 보고한다. 두 문헌 모두 노출된 테스트의 사후 구제 절차를 주지 않으므로, 이 "배제 또는 분리 보고" 권고는 L1 원칙에서 끌어낸 우리의 추론이며 한계 절에 그렇게 적는다. 분할은 같은 좌표나 같은 건물(예: 10 m 격자 셀)의 POI를 한 fold에 묶은 공간 블록 분할(시도보다 작은 5–20 km 블록, 17개 지역 층화, test 블록 둘레 버퍼)을 기본으로 한다. 여기에 random 분할과의 격차를 함께 보고한다(C8, C9).

둘째 원칙은 **단위와 성공 정의**다. 좌표 예산은 정규화 L2가 아니라 POI마다 국소 접평면(ENU)에서 잰 미터 L2 원판으로 정의하고, 달성 변위는 측지거리로 다시 잰다. A1의 [0,1] 정규화나 C3의 정규화 속도처럼 데이터 범위에 따라 물리적 의미가 바뀌는 예산은 부록 환산표로만 둔다. C 노트의 측지 계산에 따르면 두 가지 함정이 있다. 하나는 경위도 L∞ 상자다. 한국 위도(약 33–38.6°N)에서 경도 1°는 위도 1°의 약 0.78–0.84배 길이라 상자가 동서로 찌그러진다. 다른 하나는 표준화 좌표 공간이다. 경도 std 0.9°는 약 80 km, 위도 std 1.1°는 약 122 km이므로 1 km 예산이 표준화 공간에서 약 0.008–0.0125 std에 불과해, 스텝 크기 단위 오류가 생기기 쉽다. 범주 예산은 L0 1–3에 계층 수준별 비용을 더한다(A4, A5). 성공은 세 조건을 모두 만족할 때만 센다. 정상 입력에서 정분류됐고, 공식 시도 경계 point-in-polygon으로 판정한 정답이 그대로이며, 예측이 바뀌었을 때다. 제약 위반은 강건으로 세고(A2, A3), 정답이 바뀐 경우는 적대 예제도 무해 섭동도 아닌 별도 범주로 뺀다(B3, D6). 이 label oracle은 50편 어디에도 선례가 없는 우리 고유 구성요소라고 명시한다.

셋째 원칙은 **기준선과 sanity check**다. 모든 예산 b에 대해 무작위 이동 세 가지를 같은 지표로 보고한다. 고정 반경 링(변위 = b. 같은 최대 변위에서 경계 교차 확률이 가장 크다), 균등 원판(≤ b), Planar Laplace(평균을 b/2 등으로 맞춤)다. 여기에 무작위 유효 범주 교체를 더한다(A7, C1, C10). 균등 원판을 명시적 기준선으로 쓴 1차 논문은 찾지 못했으므로 이것도 우리 정의다. C 노트의 기하 유도에 따르면, 경계가 국소적으로 직선이고 경계까지 거리가 s인 POI가 정확히 d만큼 균등한 방향으로 움직일 때 교차 확률은 d > s이면 arccos(s/d)/π다. 따라서 완벽한 분류기라면 적대 공격의 라벨 변경률 상한은 P(s < b)다. 공격 성공률은 s/b 구간(<0.25, 0.25–0.5, 0.5–1, >1)별로 보고한다. s/b > 1인데 예측이 바뀌었다면, 분류기의 결정 경계가 행정경계와 어긋난 모델 오류로 분리한다. 공격 기계 자체는 제약 없는 변형으로 다섯 가지 점검을 통과해야 한다. 무제한 예산 100% 도달, 예산 단조성, 반복 2배에서 정체, 무작위 시작 10개 이상, D4 경고 징후 5종이다(D1, D4).

넷째 원칙은 **모델별 직접 공격**이다. TabPFN과 MLP에는 CAPGD류 gradient 공격을 쓴다. 트리에는 MOEVA류 탐색·decision-based 공격과 MILP 정확 최소 회피를 쓴다. 범주에는 계층상 유효한 조합의 전수 열거를, 2차원 좌표에는 격자·링 전수 탐색을 쓴다. 이 공격들을 CAA식 cascade와 예시별 최악 집계로 묶는다(A2, A5, A10, B8, D3). 대리 모델 전이는 2311.04503의 시나리오 C로 명시한 보조 결과로만 두고, 대상 TabPFN의 context가 대리 모델 학습 데이터와 같은지 기록한다(A8, A10).

다섯째 원칙은 **탐지기 비교의 판정 기준**이다. "자체 TabPFN 구조 모델 > URE embedding + RF"라는 주장은 다음 조건에서만 성립한다. 같은 ε(미터·범주 비용)과 같은 clean 보존(95%, 99%)에서, 탐지기마다 그 탐지기를 목적함수에 넣은 적응형 공격을 했을 때의 R_adv-det를 시드 단위 쌍대 차이 CI로 비교해야 한다(B3, D2). 비적응형 AUC의 우위는 부록 보조 지표다. AUC는 세 가지로 나눠 보고한다. (a) 전체 섭동 입력, (b) 예측을 바꾼 성공 공격만, (c) 같은 크기 무작위 이동을 음성으로 둔 경우다. 예측을 바꾸지 못한 좌표 이동이 양성에 섞이면 AUC가 0.5 쪽으로 끌려가기 때문이다(B 노트 추론, B6, B7, B10). 탐지기의 좌표 인코딩은 m 투영 다중 스케일(λ_min 10–100 m)로 다시 만들고, σ는 공간 블록 검증으로 고른다(C5, C7, E6). URE의 좌표 binning 해상도는 먼저 점검한다(B1). 기준 탐지기로 OC-score(B10), 정리 5 격자 탐지기(B3), TabPFN SR(E8), 무작위 거부를 둔다.

여섯째 원칙은 **선택적 분류를 위험–커버리지 전 구간으로 평가하는 것**이다. 통과 표본만 분류하는 파이프라인은 정상과 공격이 섞인 모집단에서 AUGRC(일반화 위험의 적분)를 주 지표로 쓰고, 커버리지 0.90·0.95·0.99의 선택적 위험을 보조로 보고한다. 거부 점수는 다섯 가지를 같은 커버리지에서 비교한다. 우리 탐지기, URE+RF, TabPFN v3의 SR, 무작위, 오라클(오분류만 거부)이다(E8, E10). (정상/공격) × (정분류/오분류) × (수락/기각) 분해표가 있어야, 과거 "통과 표본 F1 0.886–0.900 대 탐지기 없음 0.9905"의 차이가 정상 정분류 표본을 과하게 거부한 탓인지, 통과한 적대 오분류 탓인지 구분된다. E 노트의 추론에 따르면 정상 오류율이 약 1% 미만이므로, 95% 유지에서 오라클 거부는 정상 오류를 모두 제거할 수 있고 무작위 거부는 오류율을 바꾸지 않는다. 탐지기가 무작위보다 나쁘다면 탐지 점수가 "분류하기 쉬운 정상 표본"과 상관돼 있다는 신호다. 테스트에서의 커버리지 위반은 CI와 함께 보고하고(E9), 기각을 피하도록 설계한 적응형 공격 아래의 곡선을 따로 그린다(D1, D2).

일곱째 원칙은 **통계 해석의 하한**이다. 테스트 표본의 이항 잡음(전체 약 0.26–0.36%p, 지역별 약 1.5%p)보다 작은 차이는 우열로 쓰지 않는다. 시드는 10회 이상(문헌은 10–15회, P(A>B) 기준 최소 약 29회)으로 늘리고, 주 비교는 사전에 지정한다(D10, E5, E7). 아래 표가 단계별 필수 절차와 표·그림을 묶은 게이트다. 표 번호(T·F)는 재설계 문서에서 쓸 제안 번호다.

| 단계 | 필수 절차 | 필수 표 | 필수 그림 | 근거 사례 |
|---|---|---|---|---|
| 0. 분할·노출 감사 | 원본에서 새 표본·분할을 만들고, 과거 test POI를 식별해 확증용 test에서 빼거나 분리 보고한다. 같은 좌표·건물 그룹을 한 fold에 묶고, 시도보다 작은 공간 블록 + 버퍼 + 17지역 층화로 분할하며 random 분할을 병행한다. test 잠금을 기록하고 model info sheet(L1/L2/L3)를 둔다. 모든 임계값은 validation에서만 정한다 | T0a 과거 test POI 중복표, T0b 정확·근접 중복 좌표표, T0c 특징 정당성(코드 수준별 라벨 순도, train만), T0d fold별 경계 1 km 이내 비율 | F0a 공간 블록·버퍼 지도, F0b 버퍼 거리별 성능 곡선(B-LOO) | D7, D8, C8, C9, B7(반례) |
| 1. Table One | 최종 분석 표본(train, validation)만 기술한다. 헤더에 N을 둔다. 좌표는 단위·좌표계를 명시하고 mean (SD) + median [Q1, Q3] + min–max로 요약한다. 업종 코드는 n (%) 상위 k개 + 기타로 보이고 전체 빈도는 부록 CSV로 낸다. 결측 행(0이라도), 백분율 분모 각주를 넣고 p-value는 없다. test 열을 빼고 잠금 후 N과 지역별 n만 따로 보고한다. 제외 흐름을 각주로 적고 tableone 판번호·인자·데이터 해시를 기록한다 | T1a 분할별 요약, T1b 17지역 × 분할 n (%)(전치), T1c(제안) 경계 거리·최근접 POI 거리 분위수와 10/100/1000 m 이내 비율 | F1 좌표 KDE·box plot(Hartigan dip·Tukey 경고 기록) | D9, D7, D8, C10, A6 |
| 2. Clean 비교 | 같은 튜닝 예산으로 기본값 / 튜닝 / 튜닝+앙상블을 비교하고 내부 CV를 쓴다. 시드·분할을 10회 이상 반복한다. TabPFN 2.5·2.6·3은 같은 OvR로 돌리고 v3 네이티브는 추가 조건, v2는 범위 밖으로 표시하며 3.5 포함 여부를 기록한다. 비학습 point-in-polygon 기준선과 좌표만·범주만 모델을 넣는다. 주 지표는 log loss와 오류 개수, macro F1은 보조다. paired bootstrap CI와 P(A>B)를 쓰고 사전 지정 주 비교 + Holm/FDR로 보정한다 | T2a 모델×설정×시드, T2b 쌍별 차이 CI·P(A>B), T2c 지역별 Wilson CI, T2d 경계 거리 구간별 오류 | F2a 지역별 forest plot, F2b 경계 거리별 오류율 곡선, F2c σ/λ_min 민감도(임베딩을 쓰는 경우) | E1–E7, D10, D7 P6, A4, C9 |
| 3. 위협모델·특징 정책 | 목표(비표적 / 인접 지역 표적), 지식(Kerckhoffs. A–E 사다리 + 탐지기 zero/limited/perfect), 능력(좌표: ENU 미터 원판과 측지 재측정, 범주: 계층 유효 조합의 L0 1–3과 계층 비용, 혼합)을 정한다. 𝒯/Υ/Π/Λ를 명시하고, 정답 오라클(공식 시도 경계 point-in-polygon)을 두며 정답 변경은 별도 범주로 뺀다. 허용 오차 제약 검사기와 동일 직렬화(float32 대 소수점 9자리)를 쓴다 | T3a 위협모델, T3b 특징 정책·제약(범위, 해상·국경 배제, 계층, 정밀도) | F3 위협모델·파이프라인 도식 | D1, D5, D6, A1, A2b, A3, A4, A9, B2, B4 |
| 4. 공격 생성 | 모델별 직접 공격(TabPFN·MLP는 gradient, 트리는 탐색·decision-based·MILP, 범주는 전수 열거, 좌표는 격자·링 탐색)을 cascade와 예시별 최악으로 묶는다. 무작위 기준선 3종 + 무작위 유효 범주 교체를 예시당 10,000개 이상 시도한다. 제약 없는 변형으로 무제한 예산 100%를 점검하고, 제약 공격은 P(s<b)와 비교한다. 반복 2배 수렴, 무작위 시작 10개 이상, D4 경고 징후 PASS/FAIL, 예산 대비 달성 변위 로깅을 한다. 전이는 보조로 두고 context 동일성을 기록한다 | T4a 공격 하이퍼파라미터, T4b 공격×모델 robust accuracy·실행 시간·예시별 최악 열, T4c 유효성 분해(C/M/C&M, 비현실적 값 비율, 정답 변경 비율, 제약별 만족률), T4d 경고 징후, T4e 전이 행렬 | F4a 미터 예산–성공률 곡선(무작위 기준선 겹침), F4b 반복·세대 수렴, F4c 달성 변위 분포·로즈 플롯과 최근접 POI 거리 비교, F4d s/b 구간별 성공률, F4e 제약 반영/미반영 산점도, F4f 공격 간 Venn | A1–A10, B8, B3, C1, C3, C10, D1–D4 |
| 5. 탐지기 비교 | 탐지기 2종 + 기준(OC-score, 정리 5 격자 탐지기, SR, 무작위)을 둔다. URE 좌표 해상도를 점검하고, 좌표 인코딩을 m 투영 다중 스케일로 재설계해 특징별 PLR 대 혼합 Fourier를 ablation하며 σ는 공간 블록 검증으로 고른다. 임계값은 validation에서 95%·99% 보존으로 정한다. AUC를 3종으로 나누고, 탐지기별·시드별 적응형 공격(오분류 + 탐지 점수 임계값 아래)을 oblivious 결과와 나란히 보고하며 R_adv-det를 낸다 | T5a TPR@FPR 1%·5%, AUC 3종, R_adv-det(oblivious/adaptive), T5b 가정 기저율(1%, 10%)에서의 precision, T5c 시드별 쌍대 차이 CI | F5a ROC(저FPR 확대), F5b PR 곡선, F5c coverage–detection 곡선, F5d 적대 대 같은 크기 무작위 점수 밀도, F5e 공격 강도–탐지율 곡선 | B1–B10, D2, D7, C4, C5–C7, E6 |
| 6. 선택적 분류 | 탐지를 통과한 표본만 분류한다. 거부 점수 5종(우리 탐지기, URE+RF, TabPFN v3 SR, 무작위, 오라클)을 같은 커버리지에서 비교한다. AUGRC를 주 지표로, 커버리지 0.90·0.95·0.99의 선택적 위험과 일반화 위험을 보조로 쓴다. 정상+공격 혼합 모집단에서 평가하고, 2×2×수락/기각 분해와 test 커버리지 위반 CI를 보고한다. 기각 회피 적응형 공격을 하고, SGR 보장은 정상 i.i.d.에만 적용한다 | T6a AUGRC·작동점 위험, T6b 수락·기각 분해, T6c 커버리지 위반 | F6a 위험–커버리지 곡선(SR·무작위·오라클 포함), F6b 적응형 공격 하 곡선 | E8, E9, E10, D1 §4.2, D2 |
| 7. 재현성·공개 | 코드, 설정, seed, 공격 하이퍼파라미터, 시드별 탐지기 사본을 보존한다. 노출 이력과 처리 방식을 한계 절에 명시하고, PDF로 대조하지 못한 문헌 수치는 인용 전에 재확인한다 | T7 재현 메타데이터(판번호, 해시, 하드웨어) | — | D1, D4, D5, D7, D8 |

과거 관측치를 이 원칙에 대입하면 각 이상 현상의 진단과 조치가 정해진다. 아래 표의 과거 관측치는 노트에 기록된 과제 배경이고, 진단은 노트의 문헌 근거와 추론을 합친 것이다.

| 과거 관측(노트 기록) | 문헌 기반 진단 | 재설계 조치 | 근거 |
|---|---|---|---|
| 과거 test 좌표 노출 이력 | test snooping(P3)과 L1 누수에 해당한다. 일반화 주장이 깎이며, 사후 구제의 정량 절차는 두 문헌 모두 주지 않는다 | 노출 POI 추적표, 확증 test에서 배제하거나 분리 보고, 한계 절에 공개 | D7, D8 |
| 예산 10–1000 m인데 변위 중앙값 0.7–3.6 m | 최소 노름 방식이나 첫 성공 조기 종료, gradient 실패, 스텝을 표준화·도 단위로 잡은 오류, 거친 인코딩의 기울기 소실, 투영·클리핑이 후보 원인이다 | 반복마다 예산 대비 달성 변위 비율을 로깅하고, 최근접 POI·경계 거리와 비교하며, 고정 반경 링 기준선을 둔다 | A 노트 추론, C Q1, A6, A2 |
| 좌표 공격 탐지 AUC 0.500 | 130–190 km 최단 주기에서 위상 변화가 2×10⁻⁵–1.7×10⁻⁴다. 업종 코드로는 좌표를 재구성할 수 없어 이동이 재구성 오차에 묻힌다. URE가 10구간 binning이면 입력이 같아진다. FPR 5%에서 Eq. 4 상한이 약 1이다 | m 투영 다중 스케일 인코딩, 정상 POI 재구성 오차 분위수 측정, URE 해상도 점검, "좌표 공격 방어" 주장 철회 | C5–C7, B1, B3, B4 |
| 범주·혼합 공격 AUC 0.95–0.999 | 비적응형 결과다. 계층을 어긴 무작위 변경은 쉽게 잡히지만 적응형 공격자는 계층과 맞는 조합을 쓴다 | 계층 유효 조합 전수 열거 + 탐지 점수를 목적함수에 넣은 공격, ε/2 범주 강건 정확도로 Tramèr 점검 | B2, B3, B4, B6 |
| 탐지기 우위가 시드에 좌우됨 | MagNet Table 7과 같은 구조다. 비적응형 결과만으로는 A > B의 근거가 아니다 | 시드별 탐지기 사본에 적응형 공격, R_adv-det 쌍대 CI | B3, B4 |
| MLP 대리 → TabPFN·트리 전이 | 시나리오 C이며, 대리 모델 94–99%가 트리 전이에서 14–38%로 떨어진 사례가 있다 | 모델별 직접 공격을 기본으로 하고 전이는 보조로 둔다 | A2b, A8, A10 |
| float32 대 소수점 9자리 형식 문제 | 비현실적 값과 허용 오차 문제다 | 동일 직렬화 경로, 허용 오차 검사기, 비현실적 값 비율 지표 | A3, A9 |
| 통과 표본 F1 0.886–0.900 대 탐지기 없음 0.9905 | 정상 정분류의 과다 거부와 통과한 적대 오분류가 섞여 있을 수 있다 | 2×2 분해, SR·무작위·오라클 거부와 같은 커버리지 비교, AUGRC | E8–E10 |
| 좌표만으로 macro F1 약 0.997 | 천장 효과로 동점이 많아 검정력이 떨어진다. 과제가 사실상 point-in-polygon이다 | log loss 주 지표, 경계 거리 층화, 비학습 기준선 | E4, E5, D7 |
| 시드 3개 | 시드만 바꾸면 분산을 과소추정한다. P(A>B) 판정에는 최소 약 29회가 필요하다 | 10회 이상 반복과 테스트 표본 bootstrap | D10, E7 |

마지막으로 50개 노트가 근거를 주지 않는 영역도 밝혀 둔다. 프로젝트의 독립 검수 규칙은 SHAP과 LIME의 지역별·clean/adversarial 범위를 확인하라고 요구한다. 그러나 50편 가운데 설명 기법의 평가 설계를 다룬 사례는 없고, 관련 언급은 TabPFN-3 보고서의 "SHAP 계산 최대 120배 가속" 주장(E2)뿐이다. 이 부분은 별도 문헌 조사가 필요하다.

## 노트에 남은 불일치·판본 차이·미확인 항목은 인용 전에 PDF로 닫아야 한다

다섯 노트의 수치는 모두 HTML·XML을 자동 추출한 것이고, 그림 이미지는 직접 보지 않았다. 아래 표는 같은 논문 안의 수치 불일치, 판본·출처 간 차이, 노트 사이의 해석 차이, 그리고 결론에 영향을 주는 주요 미확인 항목을 모은 것이다. 이 항목들은 재설계 문서나 논문에 인용하기 전에 PDF 원문으로 닫아야 한다.

| 사례 | 유형 | 내용 |
|---|---|---|
| A1 | 본문 내 불일치 | 방어 조합 77.43%(Table 3) 대 77.23%(본문·Table 7). Fig. 2 ε 목록의 0.5는 0.05의 오기로 추정(추론). 공격 실험의 정답 필터 여부와 재현 저장소 URL은 미확인 |
| A2 | 본문 내 불일치·판본 | LCLD 특징 28(Table 5) 대 47(부록). 승리 17/20(초록) 대 "한 개 빼고 전부"(5.2절). "75배 빠름"(서론) 대 Table 3. ε 영향 "little impact" 대 부록 16/20 하락. MOEVA 격차 21.7 대 21.9. NeurIPS PDF 미추출(arXiv v1 기준). 2311.04503은 별개 문서(이전 메모는 2406.00775만 기록). ε 정규화 미확인 |
| A3 | 본문 내 불일치 | LCLD 28특징·9제약 대 부록 47·10·19. WIDS 제약 31 대 30. 모델 "over 200" 대 270. Fig. 3 방향과 ε 정규화 미확인 |
| A4 | 판본·미확인 | arXiv v2 확장판 기준이며 NDSS판과의 차이 미확인. 기준 정확도표가 어느 모델 값인지 미확인. Table 1 IEEE-CIS 열 머리글 깨짐 |
| A5 | 판본·미확인 | 제목 "and"(ICML) 대 "&"(arXiv). 하이퍼파라미터, SR 분모, ICML판 대 arXiv v3 차이 미확인 |
| A6 | 본문 내 불일치·미확인 | 가중치 스케일링 서술 대 수식. 데이터 표본·특징 수, λ, N 미확인 |
| A7 | 본문 내 불일치·미확인 | MADE 변경 가능 특징 31 대 38. 사후 투영 2/412 대 "0.005%". 네트워크 분모 407 또는 397. Table 16 열 대응은 추정. ACM DL DOI 미확인 |
| A8 | 판본·미확인 | 저널판(heterogeneous tabular data)과 arXiv판(Heterogeneous Data) 제목이 다르고, 저널판 본문은 미열람. "adjusted attack" 정의 미확인 |
| A9 | 미보고 | IEEE-CIS 결과와 공격 표본 수는 논문이 보고하지 않음 |
| A10 | 본문 내 불일치·미확인 | LCLD/TabPFNv2 CAA 8.5%(서론) 대 9.0%(Table I). 노름 종류, FM gradient 계산, 정답 필터 미확인 |
| B1 | 저자 정정·미확인 | 과제 설명의 "Kireev, Kulynych, Troncoso"는 A4의 저자다. URE는 Kireev, Andriushchenko, Troncoso, Flammarion. Fig. 1 정확값과 후속 적응형 검증 미확인 |
| B3 | 개수 불일치 | 의심 사례가 초록은 13개 중 11개, HTML v2 자동 집계는 14개 중 12개 |
| B5 | 본문 미열람 | 탐지율, ROC-AUC, 적응형 실험 수치 미확인. He et al. 2017의 Feature Squeezing 포함 여부와 WOOT 게재 미확인 |
| B6·B8·B9 | 게재처 | LID의 ICLR 2018은 간접 확인. Kantchelian의 ICML 2016과 Chen의 ICML 2019는 과제 설명 기준이며 열람 페이지에 표기 없음 |
| B6 ↔ D4 | 노트 간 차이 | B 노트는 Athalye 2018의 게재처를 "열람 페이지에 표기 없음"으로 남겼으나, D 노트가 PMLR 80:274–283으로 ICML 2018 게재를 확인 |
| B7 | 인용 주의·근사 | Tramèr Table 1의 "Lee et al. (2018)"이 이 논문이라는 것은 추정. Joe et al. 표는 깨져 수치가 근사치. Joe et al. §4.1 문장은 Pang et al. 2020을 가리킴 |
| B3 ↔ D2 | 혼동 주의 | Tramèr 2022(B3, 탐지-분류 환원)와 Tramèr et al. 2020(D2, 적응형 공격)은 별개 논문 |
| B10 | 판본 | arXiv v1 대 ECML PKDD 2023판(Perini 추가)의 본문 차이 미확인. OC-score의 정확한 AUC는 그림에만 있음 |
| C1 | 미확인 | 위경도 투영 방법, 비교 절 ε 단위 |
| C2·C4·C8 | 대체·미확인 | Crowd-GPS-Sec·Trust the Crowd 본문 미열람. C2 좌표계 미확인. C4 ASR 수치·ε_G 단위·Geo-Ind 적용 위치 미확인, LOKI 미검증. Roberts et al. 2017 본문 미열람. C8 게재 정보는 검색 요약 기준 |
| C5 | 미확인 | POI 분할이 무작위인지 공간 분할인지, 이미지 데이터 λ 단위 |
| C6 | 본문 내 불일치 | L=10·20의 해상도 서술(9°·18°) 대 공식 f_max=180/(2L)(9°·4.5°) |
| C10 | 미확인 | 오배정률 괄호 구간의 정의 |
| D1 | 표현 차이·미확인 | 무작위 노이즈 "10,000+"(체크리스트) 대 약 100개 사례에 "a few hundred thousand"(본문). 그림·표 번호 미확인 |
| D2 | 미확인 | 결론 절, §14 이후 일부 |
| D3 | 본문 내 불일치·미확인 | "all but one case"(초록) 대 "all except two cases"(서론). RobustBench 제외 규칙 미확인 |
| D5 | 판본 | 입장 3개(arXiv 초록) 대 4개(ar5iv 본문 요약) |
| D6 | 판본 | 쪽수 1308–1325 대 1332–1349. 앱 17만 개(v1 초록) 대 약 15만 개(확장판). 그림·표 번호는 확장판 기준 |
| D7 | 판본 | USENIX 출판본 쪽수·번호와 "at least three pitfalls" 원문 미확인. Table 5의 TPR 0.996·0.882가 어느 방법인지 노트에 명시 없음 |
| D8 | 판본·미확인 | 출판본 22편·294편 대 arXiv v1 20편·329편. 그림 번호가 판본마다 다름. 보충자료 S4의 질문 21개와 REFORMS 모듈 5개 미확인 |
| D9 | 해석 모호·미확인 | tableone의 p-value가 기본 비활성인지 모호. 백분율 분모, 현재 API 인자, 최신 판(PyPI 0.9.6) 미확인 |
| D10 | 연도·미확인 | ar5iv 머리말 2020 대 proceedings 2021. P(A>B) 판정 규칙은 요약 기반. Demšar의 post-hoc 검정 이름 미확인 |
| E1 | 미확인 | n_estimators 기본값 |
| E2 | 출처 간 충돌 | 2.5·2.6 행 한계 50k(보고서·HF 카드) 대 100k(docs). v3 특징 200(보고서, 추정기당) 대 2,000(docs). Figure 19 대 18. 2.6 기술보고서 부재(docs에는 "Apr 2026"만). v2·2.5·2.6 n_estimators, 범주형 지정 API 이름, OvR 확률 보정 권고 미확인 |
| E3 | 원문 불일치·판본 | 데이터셋 수 15+7·20+13 대 15/19/7/14. arXiv 제목에 "typical"이 없음 |
| E4 | 원문 불일치 | CatBoost 평균 순위 5.06(본문) 대 5.50(Table 1) |
| E5 | 판본·미확인 | NeurIPS 2025 대 GitHub BibTeX 2026. 수치 Elo 미확인 |
| E6 | 미확인 | Optuna 시행 횟수, 부록 E의 σ 분포 |
| E7 | 미확인 | CA 데이터에 위경도가 있는지 |
| E9 | 원문 불일치 | 회귀 개선 폭 "26.81–30.48%"는 실제로 Table 5의 위험값 |
| E10 | 원문 불일치 | §1 "six requirements" 대 R1–R5 다섯 개. partial AUGRC 정의식 미확인 |
| E6 ↔ C5·C7 | 노트 간 해석 긴장 | E6 README는 "작은 σ가 안전"을 권하지만, C5는 λ_min 50 m(고주파)이 최적이었고 C7은 σ가 작으면 과평활된다고 본다. 좌표 과제에서는 공간 블록 검증으로 넓은 범위를 스윕해 해소한다 |
| A군 ↔ B10·C3·C10·D1 | 범위 차이 | A 노트의 "무작위 섭동 기준선은 A7에만"은 A군 10편 한정이다. B10 Fig. 8, C3 PGD-Random, C10 Monte Carlo, D1 §4.11도 무작위 대조를 둔다 |
| C Q2 | 선례 부재 | 균등 원판 무작위 기준선과, Planar Laplace를 적대 공격의 대조군으로 쓴 1차 논문은 찾지 못함. 재설계의 이 기준선들은 우리 정의 |

## Conclusion

50개 사례가 바꾸는 가장 큰 해석은, 과거 결과가 "모델이 강건하다"나 "우리 탐지기가 낫다"가 아니라 "측정 장치가 그 질문에 답할 해상도를 갖지 못했다"로 읽힌다는 점이다. 130–190 km 주기 인코딩, 10구간 binning일 수 있는 URE 입력, 탐지기를 모르는 공격, 정답 오라클 없는 성공 판정, 시드 3개라는 다섯 요소가 각각 결과를 0.5, 0.95–0.999, "시드에 좌우되는 우위"로 미리 고정했다. 따라서 재실험의 첫 산출물은 새 모델이 아니라 측정 장치의 검증이어야 한다. 구체적으로 무제한 예산 100% 점검, 같은 예산 무작위 기준선, 반복 2배 정체 확인, 탐지기별 적응형 공격이 통과해야 비로소 강건성 숫자에 의미가 생긴다.

또 하나의 함의는 좌표만으로 macro F1 약 0.997인 과제에서 강건성 정보 거의 전부가 경계 근처의 소수 POI에 있다는 점이다. 정답 불변 조건에서 좌표 공격 성공률의 상한은 P(s < b)이고, Tramèr의 환원에 따르면 좌표 공격 탐지의 상한도 경계에서 ε/2 안에 있는 POI 비율이 정한다. 그러므로 Table One 단계에서 경계 거리 분포(T1c)를 계산해 두면, 이후 공격·탐지·선택적 분류 결과의 분모와 기대 상한을 실험 전에 고정할 수 있다. 50편 어디에도 없는 세 구성요소인 미터 예산 + label oracle, 경계 거리 상한 대비 성공률, 정형 탐지기의 적응형 평가를 "우리가 처음 정의한다"고 밝히는 것은 정직성의 요구이자, 이 연구의 실제 기여점이기도 하다.
