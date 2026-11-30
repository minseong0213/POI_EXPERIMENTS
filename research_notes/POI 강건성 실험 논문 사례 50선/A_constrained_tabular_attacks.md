# A. 제약 기반 정형(tabular) 데이터 적대적 공격과 강건성 벤치마크: 1차 논문 10편 사례 분석 (A1–A10)

> **작성 방식과 검증 수준 (2026-11-26)**
> - 10편 모두 arXiv HTML(arxiv.org/html 또는 ar5iv)의 **본문 텍스트**를 읽고 정리했다. 학회·저널 서지 정보는 공식 proceedings 페이지, arXiv 메타데이터(comment 필드), 검색 결과로 확인했다.
> - 본문 텍스트는 자동 추출 도구로 읽었다. **그림 이미지는 직접 보지 않았다.** 그림·표 번호와 내용은 본문 캡션과 본문 서술에서 확인한 것이다. 수치는 HTML 본문 표에서 옮겼으므로 논문 설계 문서에 넣기 전에 PDF 원문과 대조해야 한다.
> - 본문에서 확인하지 못한 항목은 **미확인**으로 표시했다. 같은 논문 안에서 서로 다른 값이 나오는 경우는 **본문 내 불일치**로 따로 적었다.
> - 후보 10편을 모두 찾아 읽었으므로 대체한 논문은 없다. A2는 NeurIPS 2024 게재본(arXiv 2406.00775)이 중심이고, 같은 저자군의 선행 프리프린트(arXiv 2311.04503)를 보조 자료로 함께 정리했다. 두 문서는 내용이 다르다.
> - 이전 메모(`restart/opus_literature_result_20261105.json`)는 단서를 찾는 데만 썼고, 내용은 모두 다시 확인했다. 그 메모는 CAA의 arXiv 번호를 2406.00775로만 적었는데, 2311.04503은 제목과 내용이 다른 별도 프리프린트다.

## 사례 A1–A10: 논문별 구조화 분석

### Takeaway
10편 모두 예산을 **정규화된 특징 공간의 L2/L0 거리**(A1, A2, A3, A7, A10)나 **비용 단위(달러, A4)**로 정의한다. **지리 좌표나 미터 단위 예산을 쓴 논문은 하나도 없다.** 성공률 분모는 대개 "정상 입력에서 맞게 분류한 공격 대상 클래스 표본"이며, 제약을 어긴 예시는 실패(=강건)로 센다. 무작위 섭동 기준선은 FENCE(A7)에만 있다.

### Cited Findings

#### 요약 비교표

| 사례 | 예산 단위 | 제약 처리 방식 | 성공률 분모 | 무작위 기준선 | 전이(transfer) 실험 |
|---|---|---|---|---|---|
| A1 MoEvA2 | [0,1] 정규화 공간의 L2 ([A1](https://ar5iv.labs.arxiv.org/html/2112.01156)) | 제약 문법 + 페널티 함수, 다목적 탐색 ([A1](https://ar5iv.labs.arxiv.org/html/2112.01156)) | 테스트셋의 class-1 표본(정답 여부 필터는 본문에 불명확) ([A1](https://ar5iv.labs.arxiv.org/html/2112.01156)) | 없음 ([A1](https://ar5iv.labs.arxiv.org/html/2112.01156)) | 없음 ([A1](https://ar5iv.labs.arxiv.org/html/2112.01156)) |
| A2 CAA/CAPGD | L2, ε=0.5 (정규화 여부 미확인) ([A2](https://arxiv.org/html/2406.00775)) | 손실 페널티 + 반복마다 repair 연산자 ([A2](https://arxiv.org/html/2406.00775)) | 정상 입력에서 맞게 분류한 critical class 표본. 무효 예시는 정답으로 셈 ([A2](https://arxiv.org/html/2406.00775)) | 없음 ([A2](https://arxiv.org/html/2406.00775)) | NeurIPS판 없음. 2311.04503에 있음 ([A2b](https://ar5iv.labs.arxiv.org/html/2311.04503)) |
| A3 TabularBench | L2, ε=0.5 (정규화 여부 미확인) ([A3](https://arxiv.org/html/2408.07579)) | CAA, 제약 위반 시 원래 입력으로 되돌림 ([A3](https://arxiv.org/html/2408.07579)) | 맞게 분류한 critical class 표본 ([A3](https://arxiv.org/html/2408.07579)) | 없음 ([A3](https://arxiv.org/html/2408.07579)) | 없음 ([A3](https://arxiv.org/html/2408.07579)) |
| A4 Kireev | 달러 단위 비용 상한 ε ([A4](https://ar5iv.labs.arxiv.org/html/2208.13058)) | 특징별 실행 가능 집합, 특징 간 독립 가정 ([A4](https://ar5iv.labs.arxiv.org/html/2208.13058)) | 테스트셋 전체(맞게 분류된 경우만 성공으로 셈) ([A4](https://ar5iv.labs.arxiv.org/html/2208.13058)) | 무작위 추측 정확도만 있음 ([A4](https://ar5iv.labs.arxiv.org/html/2208.13058)) | 미확인 ([A4](https://ar5iv.labs.arxiv.org/html/2208.13058)) |
| A5 PCAA | L0 (바뀐 범주형 특징 수, ε=1–5) ([A5](https://ar5iv.labs.arxiv.org/html/2210.09364)) | 범주 분포 위의 연속 최적화 ([A5](https://ar5iv.labs.arxiv.org/html/2210.09364)) | 미확인 ([A5](https://ar5iv.labs.arxiv.org/html/2210.09364)) | 없음 ([A5](https://ar5iv.labs.arxiv.org/html/2210.09364)) | 없음 ([A5](https://ar5iv.labs.arxiv.org/html/2210.09364)) |
| A6 LowProFool | 특징 중요도 가중 L2 ([A6](https://ar5iv.labs.arxiv.org/html/1911.03274)) | [min, max] 범위로 clip, 순서 없는 범주형은 제거 ([A6](https://ar5iv.labs.arxiv.org/html/1911.03274)) | 테스트 표본 전체 ([A6](https://ar5iv.labs.arxiv.org/html/1911.03274)) | 없음 (FGSM·DeepFool과 비교) ([A6](https://ar5iv.labs.arxiv.org/html/1911.03274)) | 없음 ([A6](https://ar5iv.labs.arxiv.org/html/1911.03274)) |
| A7 FENCE | 특징 공간 L2 d_max (2–20, 정규화 여부 미확인) ([A7](https://ar5iv.labs.arxiv.org/html/1909.10480)) | feature family와 의존성 갱신, 투영 ([A7](https://ar5iv.labs.arxiv.org/html/1909.10480)) | MADE: 맞게 분류된 악성 412건 ([A7](https://ar5iv.labs.arxiv.org/html/1909.10480)) | **있음** (Baseline 1·2) ([A7](https://ar5iv.labs.arxiv.org/html/1909.10480)) | 있음 (FFNN에서 LR·RF·다른 DNN으로) ([A7](https://ar5iv.labs.arxiv.org/html/1909.10480)) |
| A8 Mathov | L0 ([A8](https://ar5iv.labs.arxiv.org/html/2010.03180)) | 변경 불가 마스크 + Project(일관 집합으로 clip) ([A8](https://ar5iv.labs.arxiv.org/html/2010.03180)) | 공격 집합 500건 ([A8](https://ar5iv.labs.arxiv.org/html/2010.03180)) | 없음 ([A8](https://ar5iv.labs.arxiv.org/html/2010.03180)) | 있음 (대리 신경망에서 DT·RF·GBM으로) ([A8](https://ar5iv.labs.arxiv.org/html/2010.03180)) |
| A9 Cartella | 사용자 정의 가중 노름 ([A9](https://ar5iv.labs.arxiv.org/html/2101.08030)) | 편집 가능 마스크 + 자료형 보정 ([A9](https://ar5iv.labs.arxiv.org/html/2101.08030)) | 맞게 탐지된 사기 건 (건수 미기재) ([A9](https://ar5iv.labs.arxiv.org/html/2101.08030)) | 없음 ([A9](https://ar5iv.labs.arxiv.org/html/2101.08030)) | 독일 신용 데이터에서는 시험하지 않음 ([A9](https://ar5iv.labs.arxiv.org/html/2101.08030)) |
| A10 Djilani | ε=0.5 (노름 종류 미확인) ([A10](https://arxiv.org/html/2506.02978)) | CAPGD repair + MOEVA 페널티 ([A10](https://arxiv.org/html/2506.02978)) | 양성 클래스 테스트 표본(=recall) ([A10](https://arxiv.org/html/2506.02978)) | 없음 (identity 공격만 대조군) ([A10](https://arxiv.org/html/2506.02978)) | 있음 (전체 전이 행렬) ([A10](https://arxiv.org/html/2506.02978)) |

---

#### A1. MoEvA2 / C-PGD: 제약 특징 공간의 통합 공격·방어 프레임워크

**서지**
- 제목: *A Unified Framework for Adversarial Attack and Defense in Constrained Feature Space* — [IJCAI 2022](https://www.ijcai.org/proceedings/2022/183)
- 저자: Thibault Simonetto, Salijona Dyrmishi, Salah Ghamizi, Maxime Cordy, Yves Le Traon (University of Luxembourg) — [arXiv 2112.01156](https://arxiv.org/abs/2112.01156)
- 게재: IJCAI-22 본 트랙, pp. 1313–1319, DOI 10.24963/ijcai.2022/183 — [검색 결과로 확인한 IJCAI 서지](https://www.ijcai.org/proceedings/2022/183)
- 재현 코드 저장소 이름은 "moeva2-ijcai22-replication"이다. URL은 미확인. — [A1 ar5iv](https://ar5iv.labs.arxiv.org/html/2112.01156)

**데이터셋과 제약** ([A1 ar5iv](https://ar5iv.labs.arxiv.org/html/2112.01156))
- **LCLD (신용평가)**
  - 규모: 학습 915K, 테스트 305K. 입력 특징 47개이고, 범주형은 one-hot으로 인코딩했다.
  - 제약: 경계 조건 94개, 관계 제약 10개(선형 3, 비선형 7). 변경 불가 특징은 19개다.
  - 공격 대상: class-1 후보 가운데 무작위로 고른 4,000건.
- **CTU-13 (봇넷 트래픽)**
  - 규모: 학습 143K, 테스트 55K. 봇넷 비율은 0.74%다.
  - 특징: 756개 가운데 432개가 변경 가능하고 324개는 변경 불가다.
  - 제약: 관계 제약 360개(선형 326, 비선형 34).
  - 공격 대상: 389건.
- **Malware (PE 파일)**
  - 규모: 17,584건(양성 패킹 4,396, 양성 언패킹 4,396, 악성 8,792). 학습·검증과 테스트를 85/15로 나눴다.
  - 특징: 24,222개, 변경 불가 88개. 제약은 7개(선형 4, 비선형 3)다.
  - 공격 대상: 1,308건.
- **URL (피싱)**
  - 규모: 정상 5,715건, 악성 5,715건. 75/25로 분할했다.
  - 제약: 14개(선형 7, if-then-else 7).
  - 공격 대상: 1,129건.
- 특징 유형은 데이터셋 전체에 대해 "binary, integer, and continuous features"라고만 적었고, 데이터셋별 구성은 미기재다.
- **제약 문법 (2.1절)**
  - 논리식: ∧, ∨, 비교 연산(<, ≤, =, ≠, ≥, >), 집합 소속(f ∈ {ψ1…ψk}).
  - 수치식: 상수, 특징, 사칙연산, 원래 특징 값 xi.
  - 예시: LCLD 할부금 공식 I = L·R(1+R)^T/((1+R)^T−1), CTU-13 최대 패킷 크기 1500 bytes, Malware의 API import 이진 특징 합 < api_nb.

**위협 모델과 예산** ([A1 ar5iv](https://ar5iv.labs.arxiv.org/html/2112.01156))
- 공격자 지식: 분류기 h와 파라미터, 특징 집합 F, 제약 Ω를 모두 안다. 본문은 C-PGD를 "white-box", MoEvA2를 "grey-box"로 부른다.
- 공격자 능력: 변경 가능한 특징만 수정하고, Ω를 만족하는 예시만 제출할 수 있다.
- 입력 공간: "𝒳 ⊆ [0,1]^n"으로 정규화한다고 가정한다. 거리는 L2를 쓴다. 저자들은 연속형에는 L∞, 이진형에는 L1, 혼합형에는 L2를 권한다.
- ε 값
  - LCLD: 공격 0.2, 방어 0.05.
  - CTU-13: 공격 4.0, 방어 1.0.
  - Malware와 URL은 LCLD와 같은 값을 쓴다.
  - [0,1] 정규화 공간에서 가능한 최대 L2는 √n이다. LCLD는 6.86, CTU-13은 27.48이다.
- 방어(재학습)용 ε은 공격 ε의 1/4이다.
- 전이 공격: NN과 RF 사이의 전이는 다루지 않는다. 각 모델은 자기 자신을 대상으로 한 공격으로만 평가한다.

**공격 방법** ([A1 ar5iv](https://ar5iv.labs.arxiv.org/html/2112.01156))
- **C-PGD**
  - 목적함수: 손실에서 제약 페널티 합을 뺀 값을 최대화한다(Eq. 2).
  - 갱신(Eq. 3): sign gradient 단계 → 페널티 gradient 차감 → repair 함수 R → 투영 Π.
  - 페널티 함수는 Table 1에 정리돼 있다. ∧는 합, ∨는 min, ≤는 max(0, ψ1−ψ2), =는 |ψ1−ψ2|로 바꾼다. 볼록 페널티만 쓴다.
- **MoEvA2**
  - 세 목적을 동시에 최소화한다. g1 = h(x)(분류 점수, g1 < t), g2 = Lp 거리(≤ ε), g3 = 제약 페널티 합(= 0).
  - 다중 클래스 확장(부록 B.1): targeted는 g1 = 1 − h_ŷ(x), untargeted는 g1 = h_y(x).
  - 알고리즘: R-NSGA-III. 원본을 복제해 초기화하고, binary tournament, two-point crossover, polynomial mutation을 쓴다.
  - mutation 단계에서 단일 특징 제약(경계, 변경 불가)을 강제한다.
  - 세대 수: LCLD·Malware·URL은 100, CTU-13은 1000.
- **비교 기준**: PGD, PGD+SAT(Gurobi), RF에는 Papernot 공격.

**모델** ([A1 ar5iv](https://ar5iv.labs.arxiv.org/html/2112.01156))
- LCLD NN: 은닉층 64-32-16, AUROC 0.7236.
- CTU-13 NN: 64-64-32, AUROC 0.9967.
- RF: LCLD는 125 estimators, AUROC 0.72. CTU-13 0.9925, Malware 0.9957, URL 0.9676.

**방어** ([A1 ar5iv](https://ar5iv.labs.arxiv.org/html/2112.01156))
- C-PGD 또는 MoEvA2로 만든 예시로 적대적 재학습. 학습 표본 가운데 class 1로 맞게 분류된 것을 원본으로 쓴다.
- **제약 증강**: 이진 특징 fe(x) = (f̂1 ≤ x1) XOR (f̂2 ≤ x2)를 만든다(f̂은 학습셋 평균). 그리고 "fe는 원래 정의를 유지해야 한다"는 제약을 Ω에 추가한다.
- 두 방어를 함께 쓰는 조합도 평가한다.

**평가 지표와 분모** ([A1 ar5iv](https://ar5iv.labs.arxiv.org/html/2112.01156))
- 세 지표로 나눠 보고한다.
  - **C**: 제약과 예산을 만족하는 예시를 찾은 비율.
  - **M**: 제약을 무시하고 오분류를 만든 비율.
  - **C&M**: 둘 다 달성한 비율.
- 분모는 원본 예시 수의 %다. 원본은 "a subset of the test data from class 1"이다. 공격 실험에서 정답으로 분류된 표본만 골랐는지는 "classified in class 1"이라는 표현 때문에 불명확하다. 방어 실험에서는 "correctly classifies in class 1"로 명시돼 있다.
- 무작위 노이즈 기준선은 없다.

**그림·표** (본문 캡션 기준, [A1 ar5iv](https://ar5iv.labs.arxiv.org/html/2112.01156))
- Fig. 1: LCLD NN과 방어 모델들에 대한 MoEvA2 성공률을 세대별로 그린 곡선.
- Fig. 2: LCLD에서 ε 예산별 C&M 성공률. ε 목록은 본문에 "[0.025, 0.5, 0.1, 0.2, 0.4]"로 적혀 있다. 순서상 0.5는 0.05의 오기로 보이지만, 이는 추론이며 PDF 대조가 필요하다.
- Table 1: 제약식과 페널티 함수의 대응.
- Table 2: 공격별 C / M / C&M (NN 2종, RF 4종).
- Table 3: NN 방어 결과. Table 4와 Table 8: RF 방어 결과.
- Table 5: MoEvA2 세대 수 민감도. Table 6: C-PGD 반복 수 민감도. Table 7: LCLD NN에서 방어 4종 비교.

**주요 수치** (Table 2, C / M / C&M %, [A1 ar5iv](https://ar5iv.labs.arxiv.org/html/2112.01156))
- NN LCLD: PGD 0 / 22.20 / 0. C-PGD 61.68 / 22.03 / 9.85. **MoEvA2 100 / 99.90 / 97.48**.
- NN CTU-13: PGD 0 / 100 / 0. C-PGD 0 / 17.57 / 0. **MoEvA2 100 / 100 / 100**.
- RF에 대한 MoEvA2 C&M: LCLD 41.51, CTU-13 5.41, Malware 39.30, URL 31.89. 같은 조건에서 Papernot 공격의 C&M은 0, 0.0, 0, 8.50이다.
- 세대 수 민감도(Table 5)
  - LCLD: 50세대 95.45, 100세대 97.48, 200세대 98.45.
  - CTU-13: 100세대 **12.92**, 500세대 99.48, 1000세대 100.00.
- C-PGD는 CTU-13에서 반복 수 500, 1000, 2000 모두 0.00이다(Table 6).
- 방어(Table 3, LCLD NN): MoEvA2 성공률은 무방어 97.48, MoEvA2 재학습 85.20, 제약 증강 80.43, 조합 77.43이다. 본문과 Table 7은 조합을 77.23으로 적어 **본문 내 불일치**가 있다.
- 방어(Table 4, RF MoEvA2): LCLD는 무방어 41.51, 재학습 3.90, 조합 0.77이다.

**저자가 밝힌 한계** ([A1 ar5iv](https://ar5iv.labs.arxiv.org/html/2112.01156))
- 별도의 한계 절은 없다. 본문에 흩어진 서술은 다음과 같다.
  - C-PGD가 CTU-13에서 실패한 원인으로 360개 제약이 만드는 상충하는 gradient를 든다.
  - CTU-13에는 1000세대가 필요했다.
  - 재학습 후에도 LCLD NN에 대한 성공률이 85.20%로 남았다.

**POI 실험 시사점 [추론]**
- **따라 할 것**
  - C / M / C&M을 분리해 보고한다. 제약 위반 때문에 걸러진 비율이 그대로 드러난다.
  - 범주 계층은 집합 소속 제약으로 표현한다. 예: 소분류 ∈ children(중분류).
  - 세대·반복 수 민감도 표를 의무로 넣는다. CTU-13에서는 100세대와 1000세대 결과가 12.92%와 100%로 갈렸다.
  - 트리 모델에는 gradient 없이 쓸 수 있는 탐색 공격을 직접 적용한다.
- **피할 것**
  - 좌표를 [0,1]로 정규화한 공간에서 ε을 정하지 않는다. ε의 물리적 의미가 데이터 범위(bounding box)에 따라 달라지기 때문이다.

---

#### A2. CAPGD / CAA: Constrained Adaptive Attack (NeurIPS 2024) + 선행 프리프린트 2311.04503

**서지**
- **본 사례(게재본)**
  - 제목: *Constrained Adaptive Attack: Effective Adversarial Attack Against Deep Neural Networks for Tabular Data*
  - 저자: Thibault Simonetto, Salah Ghamizi, Maxime Cordy
  - 게재: NeurIPS 2024 Main Conference Track, DOI 10.52202/079017-0873 — [NeurIPS proceedings](https://papers.nips.cc/paper_files/paper/2024/hash/3106a1387b24c33bf66682e7ff393d56-Abstract-Conference.html), [arXiv 2406.00775](https://arxiv.org/abs/2406.00775)
- **보조 자료(선행 프리프린트)**
  - 제목: *Constrained Adaptive Attacks: Realistic Evaluation of Adversarial Examples and Robust Training of Deep Neural Networks for Tabular Data*
  - 저자: Simonetto, Ghamizi, Antoine Desjardins, Cordy, Le Traon (2023-11-08 v1)
  - arXiv에 게재처 표기가 없다. — [arXiv 2311.04503](https://arxiv.org/abs/2311.04503)
- NeurIPS PDF는 텍스트를 추출하지 못했다. 아래 내용은 arXiv 2406.00775 v1 HTML 기준이며, 카메라레디와의 차이는 미확인이다.

**데이터셋과 제약** (Table 5, 부록 A.3, [A2 arXiv HTML](https://arxiv.org/html/2406.00775))
- **URL**: 11,430건, 특징 63개, 클래스 비율 50/50. 제약 14개(선형 7, Boolean 함의 7).
- **LCLD**
  - 1,220,092건, 클래스 비율 80/20.
  - 특징 수는 Table 5가 28개, 부록이 47개로 **본문 내 불일치**가 있다.
  - 변경 불가 19개, 관계 제약 10개. 경계는 학습셋의 최솟값·최댓값으로 정한다. 범주형은 one-hot으로 인코딩한다.
- **CTU-13**: 198,128건, 특징 756개(변경 가능 432), 클래스 비율 99.3/0.7. 제약 360개.
- **WiDS**: 91,713건, 특징 186개, 클래스 비율 91.4/8.6. 선형 제약 30개.
- **repair 연산자**: f = ψ 형태의 제약이 걸린 특징을 나머지 특징 값으로 계산한 ψ로 강제한다. 범주형 투영이나 반올림 절차는 본문에서 찾지 못했다.

**위협 모델과 예산** ([A2 arXiv HTML](https://arxiv.org/html/2406.00775))
- untargeted 회피 공격이다. gradient를 쓰므로 white-box 접근을 전제한다.
- 예산: "We use the L2-norm", "We set ϵ to 0.5 for all datasets". 부록 B.2에서 ε ∈ {0.25, 0.5, 1.0, 5.0}을 바꿔 본다.
- **특징 정규화나 스케일링 언급은 본문에서 찾지 못했다(미확인).**
- 반복 수
  - CPGD·CAPGD: 10회.
  - LowProFool: 20,000회.
  - MOEVA: 100세대, 자손 100, 개체군 200.
  - BF*: 150 bins, 100회.
- 모든 공격을 대상 모델에 직접 적용했고, 전이 실험은 없다.

**공격 방법** ([A2 arXiv HTML](https://arxiv.org/html/2406.00775))
- **CAPGD**
  - 적응형 step: 2ε에서 시작하고 checkpoint마다 손실 개선 조건(ρ=0.75)을 보고 절반으로 줄인다.
  - momentum α=0.75.
  - 매 반복 repair를 적용한다.
  - 원본 점과 L_p 볼 안의 무작위 점, 두 곳에서 시작한다.
  - 손실: 모델 손실에서 제약 페널티를 뺀 값.
- **CAA**
  - 이미 오분류된 예시를 먼저 제외한다.
  - CAPGD를 돌리고, 실패한 예시에만 MOEVA를 돌리는 cascade 방식이다.
  - BF*는 비용 때문에 제외했다.
- **Table 1 (공격별 지원 범위)**
  - LowProFool은 연속형만 지원한다.
  - Cartella, Gressel, Kireev/BF*, Mathov는 범주형과 이산형을 지원하지만 관계 제약은 지원하지 않는다.
  - Xu, Wang, Bao는 범주형만 지원한다.
  - CPGD, MOEVA, CAPGD, CAA는 범주형, 이산형, 관계 제약을 모두 지원한다.

**모델과 방어** ([A2 arXiv HTML](https://arxiv.org/html/2406.00775))
- 모델: TabTransformer, TabNet, RLN, STG, VIME.
- 방어: PGD 기반 Madry 적대적 학습(Table 4).

**평가 지표와 분모** ([A2 arXiv HTML](https://arxiv.org/html/2406.00775))
- robust accuracy는 공격이 만든 유효 적대 예시에 대한 정확도다.
- 정상 입력에서 이미 오분류된 표본은 공격하지 않는다. critical class 표본만 공격한다.
- **무효 예시(제약 위반 또는 ε 초과)는 정답으로 분류된 것으로 센다.**
- Table 3의 "Clean" 열은 공격 대상 부분집합에서의 정확도다.

**그림·표** (본문 캡션 기준, [A2 arXiv HTML](https://arxiv.org/html/2406.00775))
- Table 1: 공격별 지원 범위.
- Table 2: LowProFool, CPGD, CAPGD의 robust accuracy (데이터 4종 × 모델 5종).
- Fig. 1: CAPGD, CPGD, LowProFool이 성공한 예시를 겹쳐 본 Venn diagram.
- Fig. 2: CAPGD, MOEVA, BF*의 Venn diagram.
- Table 3: CAPGD, BF*, MOEVA, CAA의 robust accuracy와 실행 시간(초).
- Fig. 3: CTU에서 ε, gradient 반복 수, 탐색 반복 수를 바꿨을 때의 CAA 결과.
- Table 4: Madry 적대적 학습 모델에 대한 결과.
- Table 7과 Fig. 4: CAPGD 구성요소 ablation.
- Table 8과 Fig. 5: ε별 결과.
- Table 9와 Fig. 6: CAPGD 반복 수별 결과.
- Table 10과 Fig. 7: MOEVA 반복 수별 결과.

**주요 수치** ([A2 arXiv HTML](https://arxiv.org/html/2406.00775))
- **URL / TabTransformer**
  - robust accuracy: clean 93.6, CPGD 91.9, CAPGD 10.9, BF* 93.2, MOEVA 18.2, **CAA 8.9**.
  - 실행 시간: CAPGD 11초, BF* 33초, MOEVA 75초, CAA 17초.
- **LCLD**: TabTransformer는 clean 69.5, LowProFool 69.2, CPGD 69.5, CAPGD 27.1. STG는 clean 66.4, CAPGD 55.5.
- **CTU**: TabTransformer와 STG 모두 gradient 공격 3종(LowProFool, CPGD, CAPGD)이 95.3으로 clean과 같다. 본문은 "gradient attacks are ineffective on the CTU dataset"이라고 적었다.
- **CAA와 다른 공격의 격차**
  - CAPGD 대비 최대 96.1%p 낮다(CTU/TabNet, 96.1 → 0.0).
  - MOEVA 대비 최대 21.7%p 낮다(LCLD/VIME, 24.1 → 2.4). 초록에는 21.9로 적혀 있다.
  - MOEVA보다 최대 5배 빠르다.
- CAPGD만 성공한 예시가 6,597건이다. CPGD가 성공한 132건과 LowProFool이 성공한 3건은 모두 CAPGD도 성공했다.
- **본문 내 불일치**
  - 승리 횟수: 초록은 20개 설정 중 17개, 5.2절은 한 개 빼고 전부라고 적었다.
  - 서론의 "CAPGD는 MOEVA보다 75배 빠르다"는 주장은 Table 3에서 확인되는 최대 비율과 맞지 않는다(PDF 대조 필요).
  - ε 영향: 5.3절은 "little impact"라고 했지만, 부록 B.2는 20개 중 16개 조합에서 ε을 키우면 robust accuracy가 떨어진다고 보고한다.

**보조: 2311.04503의 위협 모델 사다리** ([A2b ar5iv](https://ar5iv.labs.arxiv.org/html/2311.04503))
- **시나리오 10개 (Table 2)**: 기본 시나리오 A–E마다 제약 도메인 지식이 있는 경우(1)와 없는 경우(2)를 둔다.
  - A: white-box.
  - B: 질의 기반. 이진 출력만 보고 MOEVA 질의 예산을 쓴다.
  - C: 대리 모델. 학습셋 전체를 갖고 있지만 대상 모델의 구조는 모른다.
  - D: 대리 모델 + 학습셋의 일부(예: 10%).
  - E: 대리 모델 + 같은 분포의 다른 데이터.
- **white-box robust accuracy (Table 4, CPGD / CAPGD / MOEVA / CAA)**
  - LCLD 표준 RLN: 0.019 / 0.265 / 0.006 / 0.001.
  - LCLD 표준 TabTransformer: 0.584 / 0.477 / 0.150 / 0.135.
  - URL 강건 RLN: 0.811 / 0.821 / 0.563 / 0.562.
- **전이**: Table 7(LCLD)과 부록 Table 12–13은 정확도가 아니라 **순위(rank)**로 보고한다. 표준 학습한 URL·LCLD 모델은 시나리오 E를 포함한 모든 전이 공격에 취약했다. CTU 모델은 전이에 강했다.
- **도메인 지식이 없는 공격자**: 저자들은 이 경우 모델이 "completely robust in transfer attacks"라고 적었다(Fig. 4, LCLD).
- **Table 9**: LCLD / TabTransformer에서 제약별 만족률. 대부분 1.000이지만 MOEVA에서 ϕ5는 0.317, ϕ6은 0.082다. 정확한 분모 정의는 미기재다.
- **Table 5 실행 시간** (URL 표준 RLN, 단위 미기재): MOEVA 77.277, CAA 16.463.
- **저자가 밝힌 한계**: 이진 분류만 다룬다. L2만 다룬다. repair는 단일 특징 등식 제약만 처리한다.

**POI 실험 시사점 [추론]**
- **따라 할 것**
  - 맞게 분류한 표본만 공격하고, 무효 예시는 강건으로 센다.
  - gradient 공격으로 먼저 걸러 낸 뒤 탐색 공격을 쓰는 cascade 구조를 쓴다.
  - Venn diagram으로 공격들이 서로 보완하는지 보여 준다.
  - ε, gradient 반복 수, 탐색 반복 수 세 축의 민감도를 함께 그린다.
  - 실행 시간 표를 넣는다.
  - 2311.04503의 A–E 사다리를 우리 위협 모델 정의에 그대로 쓴다. 과거 MLP 대리 모델에서 TabPFN·트리로 전이한 실험은 대략 C에 해당한다.
- **피할 것**
  - 정규화 공간의 ε=0.5를 그대로 빌려 오지 않는다. 이 논문에서도 정규화 기준이 미확인이다.

---

#### A3. TabularBench: 실제 사용 사례 기반 tabular DL 적대적 강건성 벤치마크

**서지**
- 제목: *TabularBench: Benchmarking Adversarial Robustness for Tabular Deep Learning in Real-world Use-cases*
- 저자: Thibault Simonetto, Salah Ghamizi, Maxime Cordy — [arXiv 2408.07579](https://arxiv.org/html/2408.07579)
- 게재: NeurIPS 2024 Datasets and Benchmarks 포스터 — [NeurIPS virtual 97710](https://neurips.cc/virtual/2024/poster/97710)
- 코드와 리더보드: [github.com/serval-uni-lu/tabularbench](https://github.com/serval-uni-lu/tabularbench). 코드, 데이터셋, 모델 모두 MIT 라이선스다(부록 A.5). — [A3](https://arxiv.org/html/2408.07579)

**데이터셋** (Table 2·4, [A3](https://arxiv.org/html/2408.07579))

| 데이터셋 | 과제 | 규모 | 특징 수 | 제약 | 클래스 비율 |
|---|---|---|---|---|---|
| CTU | 봇넷 탐지 | 198,128 | 756 (변경 가능 432) | 선형 360 | 99.3/0.7 |
| LCLD | 대출 거절 | 1,220,092 | 28 | 9 | 80/20 |
| Malware | 악성 소프트웨어 | 17,584 | 24,222 | 7 | 45.5/54.5 |
| URL | 피싱 | 11,430 | 63 | 14 | 50/50 |
| WIDS | ICU 생존 | 91,713 | 186 | 31 | 91.4/8.6 |

- **본문 내 불일치**: LCLD는 부록에서 입력 특징 47개, 제약 10개, 변경 불가 19개로 적었다. WIDS는 부록에서 제약 30개로 적었다.
- 제약은 `Feature(0) == Feature(1) + Feature(2)` 같은 파이썬 표현식으로 정의한다.
- `ConstraintChecker`는 **허용 오차(tolerance)를 두고** 제약 만족 여부를 판정한다. `ConstraintsFixer`는 guard 제약과 fix 제약을 받는다.

**모델, 학습, 공격** ([A3](https://arxiv.org/html/2408.07579))
- 모델 5종: TabTransformer, TabNet, RLN, STG, VIME.
- 학습 방식
  - 표준 학습, CAA 기반 적대적 학습.
  - 데이터 증강 6종(CTGAN, TableGAN, TVAE, WGAN, GOGGLE, Cutmix), 데이터셋마다 100배 증강.
  - 데이터셋당 70개 모델(구조 5 × 증강 7(없음 포함) × 학습 방식 2). 전체 모델 수는 본문이 "over 200", 부록이 270이라고 적었다.
- 공격 설정
  - CAPGD: 10회, M=7, α=0.75, ρ=0.75.
  - MOEVA: 100세대, 자손 100, 생존 200.
  - 예산: L2, 기본 ε=0.5.
  - 민감도: ε ∈ {0.25, 1, 5}, gradient 반복 {5, 20, 100}, 탐색 반복 {50, 200, 1000}.
- **ε이 정규화 공간에서 정의됐는지는 본문에서 찾지 못했다(미확인).** MinMax 변환은 생성기(GAN 등) 학습 전처리에서만 언급된다.

**평가 지표와 분모** ([A3](https://arxiv.org/html/2408.07579))
- 정상 입력에서 맞게 분류한 critical class 표본만 공격한다. critical class는 피싱 URL, 거절 대출, 악성코드, 봇넷, 비생존 환자다.
- **제약을 어긴 적대 예시는 실패로 보고 원래 입력으로 되돌린다.**
- 정상 성능은 ID accuracy로 보고하고, 부록 Table 7에서 AUC, precision, recall, MCC를 함께 보고한다.
- 시드는 5개이고, Table 9에 표준편차를 보고한다. 신뢰구간은 없다.

**그림·표** (본문 캡션 기준, [A3](https://arxiv.org/html/2408.07579))
- Table 1: 관련 벤치마크 비교.
- Table 2: 사용 사례 속성.
- Table 3: 구조별 ID와 robust accuracy (표준 학습 / 적대적 학습).
- Fig. 2: 가로축 ID accuracy, 세로축 robust accuracy인 산점도.
- **Fig. 3: 제약을 고려한 결과(ADV+CTR, 세로축)와 고려하지 않은 결과(ADV, 가로축).**
- Fig. 4: URL에서 공격 예산 영향. (a) ε, (b) gradient 반복 수, (c) 탐색 반복 수.
- Figs. 7–10: LCLD, CTU, WIDS, Malware에 대한 같은 분석.
- Table 10: 제약 반영 robust accuracy와 ID / ADV 사이의 Pearson 상관.
- Fig. 6: 생성 표본에 대한 OOD 탐지기 결과.
- Fig. 11: 리더보드 화면.

**주요 수치** (Table 3, 표준 / 적대적 학습, [A3](https://arxiv.org/html/2408.07579))
- LCLD robust: TabTransformer 7.9 / 70.3, RLN 0.0 / 63.0, VIME 2.4 / 10.4, STG 53.6 / 12.1, TabNet 0.4 / 0.0.
- URL robust: TabTransformer 8.9 / 56.7, TabNet 11.0 / 91.8, STG 58.0 / 90.0.
- WIDS robust: STG 50.3 / 45.2. 적대적 학습 후 오히려 떨어졌다.
- Malware: 증강 없이도 모든 모델이 강건하다(robust 93–97 수준).
- LCLD에서 ID와 robust 성능의 Pearson 상관은 적대적 학습 후 0.15에서 0.76으로 올랐다.
- Cutmix는 20개 시나리오 중 7개에서 강건성이 가장 높았다.
- Fig. 4 (URL, ε=5): TabNet은 적대적 학습 + 증강이면 40% 이상을 유지했고, 적대적 학습만 하면 0%였다.
- 서론의 요점은 "Disregarding domain constraints overstimates robustness"(원문 철자 그대로)와 "Test performance is misleading"이다. 첫 문장이 Fig. 3과 어떤 방향으로 대응하는지는 그림을 보지 못해 미확인이다.

**저자가 밝힌 한계 (5절)** ([A3](https://arxiv.org/html/2408.07579))
- L2 거리만 다룬다. 다른 지각 불가능성 척도를 사람의 판단과 비교하지 않았다.
- **이진 분류만 다룬다.** 공개된 제약 데이터가 모두 이진이기 때문이다.
- 방어는 증강 + 적대적 학습만 평가했다.

**POI 실험 시사점 [추론]**
- **따라 할 것**
  - 제약을 반영한 공격과 반영하지 않은 공격의 결과를 산점도(Fig. 3 형식)로 나란히 보인다.
  - ID–robust 산점도를 넣는다.
  - 5개 시드의 표준편차를 보고한다.
  - 허용 오차 기반 제약 검사기를 쓴다. 과거 float32 대 소수점 9자리 형식 문제를 막으려면 정상 행과 공격 행에 같은 직렬화와 같은 허용 오차를 적용해야 한다.
- **피할 것**
  - 이진 critical class 가정을 그대로 쓰지 않는다. 우리는 17개 클래스 one-vs-rest이므로 critical class 정의부터 따로 해야 한다.

---

#### A4. Kireev, Kulynych, Troncoso: 비용·효용 인지 강건성 (NDSS 2023)

**서지**
- 제목: *Adversarial Robustness for Tabular Data through Cost and Utility Awareness*
- 저자: Klim Kireev, Bogdan Kulynych(공동 1저자), Carmela Troncoso (EPFL SPRING Lab)
- 게재: NDSS 2023 — [NDSS 논문 페이지](https://www.ndss-symposium.org/ndss-paper/adversarial-robustness-for-tabular-data-through-cost-and-utility-awareness/), [arXiv 2208.13058](https://arxiv.org/abs/2208.13058)
- 아래 내용은 arXiv v2(확장판, 부록 포함)를 읽고 정리했다. — [A4 ar5iv](https://ar5iv.labs.arxiv.org/html/2208.13058)

**데이터셋과 비용 정의** ([A4 ar5iv](https://ar5iv.labs.arxiv.org/html/2208.13058))
- **TwitterBot**
  - 계정 3,400여 개, 사람과 봇 분류. 수치 특징 19개를 쓴다.
  - 이득(gain): 팔로워 수.
  - 비용(Table 5, USD): likes_per_tweet 0.025, retweets_per_tweet 0.025, user_tweeted 2, user_replied 2. 다크넷 시장의 계정 가격으로 추정했다.
- **IEEE-CIS**
  - 금융 거래 약 600K건, 사기와 정상 분류.
  - 이득: 거래 금액.
  - 비용(Table 6): DeviceType 0.1, P_emaildomain 0.2, card_type 20 (새 카드를 구하는 비용).
- **HomeCredit**
  - 대출 신청자 약 300K명. 특징 33개 가운데 28개가 변경 가능하다.
  - 이득: 대출 금액.
  - 비용(Table 7)은 그룹별로 정했다. $0.1 그룹, 소득은 $1 늘릴 때마다 $1, SIM 카드 $10, 임시 서류 변경 $100, 위조나 영구 상태 변경 $1,000.
  - 신용점수는 piggybacking 모델로 비용을 매긴다. 비용 = C·n, n = log2((1−x)/(1−x′)), 예시 C = $10,000.
- 실행 가능 집합: 수치 특징은 모든 양수 값, 범주 특징은 모든 범주 값이다. **변경 가능한 특징들은 서로 독립이라고 가정한다.**
- 비용은 특징별 비용의 합(modular)이다. 수치 특징은 증가와 감소의 비용이 다른 비대칭 piecewise-linear 함수를 쓴다.

**위협 모델과 예산** ([A4 ar5iv](https://ar5iv.labs.arxiv.org/html/2208.13058))
- black-box: 공격자는 모델에 질의해 점수 f(x)를 얻는다. PGD 기준선은 gradient가 필요해 미분 가능한 TabNet에서만 돌렸다.
- **예산은 Lp 거리가 아니라 비용(달러) 상한 ε이다.**
- 효용: u = g(x*) − c(x, x*), 즉 이득에서 비용을 뺀 값이다. 효용 상한(utility-bounded, UB) 공격자는 효용이 τ 이상일 때만 공격한다.
- 의미 보존(semantics preservation)은 요구하지 않는다. 도메인 실행 가능성만 요구한다.

**공격 방법** ([A4 ar5iv](https://ar5iv.labs.arxiv.org/html/2208.13058))
- 그래프 탐색으로 정식화한다. 노드는 실행 가능한 예시이고, 간선은 특징 하나를 바꾸는 변환이다. 연속 특징은 격자로 이산화한다.
- Best-first search에 우선순위 큐 크기 제한을 둔다.
- Universal Greedy(UG)는 beam 크기 1, 점수 s = −(f(t) − f(v)) / c(v,t)를 쓴다.
- 비교 대상
  - 점수 함수: A*, Potential Search, Basic Greedy.
  - 최소 비용 예시를 찾는 UCS.
  - 가중 L1 PGD (100회와 1,000회).
- 범주형은 relaxed 공간에서 one-hot으로 다루고, 비용은 min cost × ½‖x̄ − x̄′‖₁로 완화한다.

**방어** ([A4 ar5iv](https://ar5iv.labs.arxiv.org/html/2208.13058))
- 완화된 볼록 집합 위에서 PGD로 적대적 학습을 한다. 두 가지 변형이 있다.
  - 비용 상한(cost-bounded, CB): 모든 예시에 같은 ε.
  - 효용 상한(UB): 예시마다 ε(x) = [g(x) − τ]₊.
- 학습 설정(Table 4)
  - IEEE-CIS: CB의 ε ∈ {1, 3, 10, 30}, UB의 τ ∈ {0, …, 500}.
  - HomeCredit: CB의 ε ∈ {1, …, 10000}.
- 결과
  - CB 학습은 방어자가 예산을 제대로 맞혔을 때 CB 공격에 효과적이다.
  - UB 학습은 UB 공격과 CB 공격 모두에 대해 강건성을 높인다.
  - CB 학습은 UB 공격자에게 약하다. HomeCredit에서는 CB 학습(ε=4000) 후 공격자의 효용이 오히려 올라가기도 했다.

**평가 지표와 분모** ([A4 ar5iv](https://ar5iv.labs.arxiv.org/html/2208.13058))
- **성공률 = 테스트 예시 가운데 "정상 입력에서 맞게 분류됐고, 공격이 오분류 예시를 찾은" 비율.** 분모는 테스트셋 전체이고, 맞게 분류됐다는 조건은 분자에 들어간다.
- 평균 비용과 평균 효용은 성공한 공격에 대해서만 평균한다.
- 비교 기준 정확도(Table 2)는 clean / robust / random 세 가지다. robust는 변경 가능 특징을 0으로 지운 모델, random은 무작위 추측이다.
  - TwitterBot 0.775 / 0.773 / 0.566.
  - IEEE-CIS 0.755 / 0.685 / 0.500.
  - HomeCredit 0.680 / 0.556 / 0.501.
  - 이 값이 어느 모델의 정확도인지는 추출 텍스트에서 확인하지 못했다.

**그림·표** (본문 캡션 기준, [A4 ar5iv](https://ar5iv.labs.arxiv.org/html/2208.13058))
- Table 1: 점수 함수 비교(성공률, 성공/시간 비). IEEE-CIS 패널의 열 머리글은 추출 과정에서 깨졌다.
- Table 2: 기준 정확도.
- Table 3: 관련 연구 요약.
- Fig. 1: UG, PGD, UCS의 성공률과 비용 비교(TabNet).
- Fig. 2: 무방어 모델에 대한 CB 공격. IEEE-CIS는 LR, XGBT, TabNet, HomeCredit은 XGBT, TabNet.
- Fig. 3: CB 적대적 학습의 ε별 결과. Fig. 4: UB 적대적 학습의 τ별 결과.
- Fig. 5: UG가 찾은 예시의 비용과 최소 비용 비교.
- Fig. 6: UB 그래프 공격.
- Table 8: beam 크기 비교. Fig. 9: 방어 방식별 trade-off.

**주요 수치** ([A4 ar5iv](https://ar5iv.labs.arxiv.org/html/2208.13058))
- UG가 찾은 예시의 비용은 최소 비용 예시보다 TabNet에서 약 1.03배, 전체 모델 평균 1.80배, 중앙값 1배였다. 일부 이상치는 100배를 넘었다.
- **Table 8 (IEEE-CIS, beam 1)**: 비용 상한별 성공률은 상한 10에서 45.32%, 30에서 56.57%, Gain에서 56.22%, ∞에서 68.20%다. beam 크기를 바꿔도 성공률 차이는 약 1%p 이내였다.
- 무방어 IEEE-CIS TabNet에서 공격 1건당 평균 효용은 약 $125다. HomeCredit은 $400,000–600,000이다.
- HomeCredit에서 UB 학습(τ=1M)을 하면 정확도를 잃지 않고 성공률이 약 40% 줄었다.

**저자가 밝힌 한계** ([A4 ar5iv](https://ar5iv.labs.arxiv.org/html/2208.13058))
- 방어자가 공격자의 목적, 비용 모델, 예산을 정확히 안다고 가정한다. 잘못 지정했을 때의 영향은 다루지 않았고, 저자들은 이를 주된 한계로 꼽는다.
- 탐욕 탐색과 격자 이산화 때문에 더 싼 예시를 놓칠 수 있다.
- 특징 간 의존성을 고려하지 않는다.
- 비용 값은 가상의 시나리오다. 신용점수 모델은 "not a fully realistic model"이라고 적었다.

**POI 실험 시사점 [추론]**
- **따라 할 것**
  - 예산을 원래 단위로 정의하는 근거로 쓴다. 좌표는 미터, 범주는 변경 비용으로 정한다. 예를 들어 같은 중분류 안에서 소분류를 바꾸는 비용을 대분류를 바꾸는 비용보다 낮게 둔다.
  - 맞게 분류된 표본만 성공 분자에 넣는다.
  - "변경 가능 특징을 지운 모델" 기준선을 넣는다. 우리 데이터에서는 좌표 없이 범주만 쓴 모델이다. 지역 정보가 좌표와 범주에서 각각 얼마나 오는지 보여 준다.
- **피할 것**
  - 특징 독립 가정을 그대로 쓰지 않는다. 우리 범주 코드는 계층 구조이므로 서로 독립이 아니다.

---

#### A5. PCAA: Probabilistic Categorical Adversarial Attack (ICML 2023)

**서지**
- 제목: *Probabilistic Categorical Adversarial Attack and Adversarial Training*. arXiv 판 제목은 "&"를 쓴다.
- 저자: Han Xu, Pengfei He, Jie Ren, Yuxuan Wan, Zitao Liu, Hui Liu, Jiliang Tang
- 게재: ICML 2023, PMLR 202:38428–38442 — [PMLR](https://proceedings.mlr.press/v202/xu23e.html), [arXiv 2210.09364](https://arxiv.org/abs/2210.09364)
- 아래 내용은 ar5iv 본문을 읽고 정리했다. — [A5 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.09364)

**데이터셋** ([A5 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.09364))
- **IPS (침입 방지 시스템)**: 242,467건, 특징 20개, 특징당 범주 1,103개, 레이블 3개. LSTM 모델. 공격 실험용.
- **Splice (유전자 서열)**: 3,190건, 특징 60개, 범주 5개, 레이블 3개. LSTM 모델. 공격 실험용.
- **AG's News**: 문자 단위 CNN, 치환 집합 크기 70. 공격과 방어 실험용.
- **IMDB**: 동의어 집합. 방어 실험용.
- 특징은 모두 범주형이다. 순서형 여부와 **범주 간 계층 제약은 본문에서 찾지 못했다(미확인).**

**위협 모델과 예산** ([A5 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.09364))
- 목적: ‖x′ − x‖₀ ≤ ε 조건에서 손실을 최대화한다(Eq. 1). 예산 ε은 바뀐 특징 수이고, 1–5를 시험했다.
- 모델 gradient를 쓰므로 white-box 접근을 전제한다. 본문은 "white-box"라는 용어를 쓰지 않는다.
- 다른 모델로의 전이는 시험하지 않았다.

**공격 방법** ([A5 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.09364))
- 특징마다 독립인 범주 분포 πᵢ를 두고, Gumbel-Softmax로 재매개화한다(Eq. 4).
- n_g개 Gumbel 표본의 평균으로 gradient를 추정한다(Eq. 5).
- L0 제약 대신 원래 값과의 cross-entropy에 임계값 ζ와 페널티 λ를 건다(Eq. 3).
- gradient 상승을 한 뒤 (0, C]로 clip하고, 분포에서 표본을 뽑아 예산을 만족하는 것만 쓴다(Algorithm 1).
- 하이퍼파라미터 C, τ, n_g, I, λ, γ 값은 본문에서 찾지 못했다(미확인).
- 비교 기준
  - SA (Search Attack): 손실 기준 top-K 후 전수 탐색.
  - GA (Greedy Attack).
  - GSA, GGA: gradient로 안내하는 탐색과 탐욕 공격.

**방어** ([A5 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.09364))
- PAdvT: PCAA 분포에서 뽑은 예시로 적대적 학습을 한다(Algorithm 2). TRADES 변형은 부록 A.3에 있다.
- 비교 대상: ERM, Hotflip, Adv ℓ₂-ball, ASCC.

**평가 지표와 분모** ([A5 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.09364))
- 성공률(SR): ζ마다 표본 100개를 뽑아, 예산을 만족하면서 모델을 속인 표본이 있으면 성공으로 센다. **분모는 명시되지 않았다.**
- 시간 T: 평균 실행 시간(초). "-"는 10시간 초과를 뜻한다.
- 결과는 5회 실행의 95% 신뢰구간으로 보고한다.

**그림·표** (본문 캡션 기준, [A5 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.09364))
- Fig. 1: PCAA 개념도.
- Fig. 2: (1 − SR)과 실행 시간의 trade-off.
- Figs. 3–4: IMDB와 AG's News 방어 결과.
- Fig. 5: IPS에서 최적화된 분포(ε=1, 3, 5).
- Table 1: 알고리즘별 시간 복잡도.
- Table 2: ε=1–5에서 공격 SR과 시간.
- Tables 3–7: 방어 ablation과 정밀 결과.

**주요 수치** (Table 2, ε=1→5, [A5 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.09364))
- **IPS**
  - PCAA: 67.56 / 80.51 / 88.37 / 93.67 / 96.63.
  - SA: 66.11 / 81.24, ε ≥ 3에서는 10시간 초과.
  - ε=5에서 GA 91.15, GGA 82.43.
- **AG's News**
  - PCAA: 46.31 / 67.27 / 76.71 / 84.65 / 90.21.
  - ε=5에서 GA 86.63.
  - SA는 ε=4에서 19,160초가 걸렸다.
- **Splice**: PCAA 72.05 / 79.33 / 86.12 / 90.33 / 92.90. ε=5에서 SA 92.58.
- **실행 시간**
  - PCAA: IPS와 AG's News에서 약 12–20초, Splice에서 약 2.5–3.3초.
  - IPS ε=2: SA 2,028초, GSA 1,022초.
- **방어**
  - IMDB: PAdvT는 정상 오류율 18.57(LSTM), PCAA 공격 SR 33.90이다. ERM은 PCAA 공격 SR 92.26이다.
  - AG's News: PAdvT는 정상 오류율 14.62, PCAA 공격 오류율 49.50이다.

**한계 (본문 서술)** ([A5 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.09364))
- 별도의 한계 절은 없다.
- IPS와 Splice는 규모가 작아 방어 실험을 하지 않았다.
- IMDB에서는 PAdvT가 ASCC보다 약간 약하다.
- 인증된 방어와 다른 구조로의 전이는 향후 과제로 남겼다.

**POI 실험 시사점 [추론]**
- PCAA의 장점은 특징과 범주가 많을 때(IPS: 특징 20 × 범주 1,103) 전수 탐색보다 빠르다는 것이다. 우리 데이터는 범주형 특징이 3개뿐이다. 계층 구조상 유효한 (대, 중, 소) 조합만 L0 ≤ 3 안에서 **전부 열거하면 정확한 상한**을 구할 수 있다. 참고로 IPS ε=2에서도 SA(81.24)가 PCAA(80.51)보다 약간 높았다.
- 그래서 PCAA는 전수 탐색과 비교하는 기준선 정도로만 쓰는 것이 맞다.
- PCAA는 특징을 서로 독립인 분포로 다룬다. 계층을 어긴 코드가 나오지 않도록 유효성 필터를 반드시 붙여야 한다.

---

#### A6. LowProFool: Imperceptible Adversarial Attacks on Tabular Data

**서지**
- 제목: *Imperceptible Adversarial Attacks on Tabular Data*
- 저자: Vincent Ballet, Xavier Renard, Jonathan Aigrain, Thibault Laugel, Pascal Frossard, Marcin Detyniecki
- 게재: NeurIPS 2019 Workshop on Robust AI in Financial Services (arXiv comment 필드) — [arXiv 1911.03274](https://arxiv.org/abs/1911.03274)
- 아래 내용은 ar5iv 본문을 읽고 정리했다. — [A6 ar5iv](https://ar5iv.labs.arxiv.org/html/1911.03274)

**데이터셋** ([A6 ar5iv](https://ar5iv.labs.arxiv.org/html/1911.03274))
- German Credit, Australian Credit, Default Credit Card, Lending Club. 모두 금융 데이터다.
- 표본 수와 특징 수는 본문에서 찾지 못했다(미확인).
- 이산 특징은 연속으로 취급하고, **순서 없는 범주형 특징은 제거한다.**
- 분할: 테스트 250건, 검증 50건, 나머지는 학습.
- 변경 불가 특징은 다루지 않는다.

**위협 모델과 예산** ([A6 ar5iv](https://ar5iv.labs.arxiv.org/html/1911.03274))
- white-box: 공격자는 모델과 데이터셋 전체에 접근한다.
- 지각 척도: d_v(r) = ‖r ⊙ v‖_p², 실험은 ℓ2.
- v는 각 특징과 타깃의 |Pearson 상관|을 스케일링한 값이다. 스케일링 서술과 수식이 서로 다르다(**본문 내 불일치**).
- 각 특징은 데이터에서 관찰된 [min, max] 범위로 clip한다.

**공격 방법** ([A6 ar5iv](https://ar5iv.labs.arxiv.org/html/1911.03274))
- 목적: g(r) = L(x + r, t) + λ‖v ⊙ r‖_p. gradient descent로 N회 반복한다.
- 레이블을 바꾼 반복 결과 가운데 d_v가 가장 작은 것을 반환한다.
- λ, N, α 값은 미기재다.
- 비교 대상: FGSM, DeepFool.

**평가 지표와 분모** ([A6 ar5iv](https://ar5iv.labs.arxiv.org/html/1911.03274))
- 성공률 SR = |X̂| / |X|. X̂은 f(x) ≠ f(x′)인 쌍이고, **분모는 테스트 표본 전체**다. 정상 입력 정답 여부로 거르는 단계는 언급이 없다.
- 평균 섭동 노름과 가중 평균 노름은 성공한 쌍에 대해서만 계산한다.
- MD_O와 WMD_O: 각 원본 표본에서 데이터셋의 최근접 이웃까지의 평균(가중) 거리. 섭동 크기를 이 값과 비교한다.

**그림·표** (본문 캡션 기준, [A6 ar5iv](https://ar5iv.labs.arxiv.org/html/1911.03274))
- Fig. 1: 개념도. 중요한 특징(급여)과 덜 중요한 특징(애완동물 수)을 바꿀 때의 차이.
- Fig. 2: 섭동 노름과 최근접 이웃 거리의 비율.
- Fig. 3: LowProFool과 DeepFool의 성공률 비율과 가중 노름 비율.
- Table 1: 데이터셋 × 방법별 SR, Mean, WMean, MD_O, WMD_O.

**주요 수치** (Table 1, SR: LowProFool / DeepFool / FGSM, [A6 ar5iv](https://ar5iv.labs.arxiv.org/html/1911.03274))
- 데이터셋별 성공률
  - German: 0.94 / 1.0 / 0.192.
  - Default: 0.856 / 0.996 / 0.588.
  - Australian: 0.968 / 1.0 / 0.
  - Lending Club: 0.944 / 0.996 / 0.
- 가중 평균 노름(LowProFool / DeepFool)
  - German 0.039 / 0.076, Default 0.002 / 0.005, Australian 0.21 / 0.263, Lending Club 0.014 / 0.024.
- 최근접 이웃 거리 대비: 대부분 데이터셋에서 평균 섭동은 약 60%, 가중 섭동은 약 77% 작았다. Australian은 예외로, 가중 섭동이 이웃 거리의 약 4배였다.
- 참고: A2(CAA) Table 2에서 LowProFool은 LCLD / TabTransformer의 정확도를 69.5에서 69.2로만 낮췄다. 제약이 있는 설정에서는 거의 효과가 없었다. — [A2](https://arxiv.org/html/2406.00775)

**저자가 밝힌 한계** ([A6 ar5iv](https://ar5iv.labs.arxiv.org/html/1911.03274))
- white-box만 다룬다.
- 이산 특징을 처리하기 어렵다.
- 50건 검증셋으로 정한 하이퍼파라미터가 일반화되지 않을 수 있다.
- Pearson 상관은 전문가 지식을 단순하게 대신한 것이다.

**POI 실험 시사점 [추론]**
- **따라 할 것**
  - 섭동 크기를 데이터 고유의 거리 척도와 비교한다(MD_O 개념). 우리 데이터에서는 실제 이동 거리를 최근접 POI 사이 거리나 지역 경계까지의 거리와 비교한다. 과거 중앙값 0.7–3.6 m 이동이 의미 있는 크기였는지 판단하는 근거가 된다.
- **피할 것**
  - 범주형 특징을 버리지 않는다.
  - 성공률 분모를 테스트 전체로 두지 않는다. 오분류된 표본이 성공률을 부풀린다.
  - Pearson 기반 가중치를 쓰지 않는다. 17개 클래스에서 좌표와 레이블의 선형 상관은 의미가 없다.

---

#### A7. FENCE: Feasible Evasion Attacks on Neural Networks in Constrained Environments

**서지**
- 저자: Alesia Chernikova, Alina Oprea (Northeastern University)
- 게재: ACM Transactions on Privacy and Security 25(4): 34:1–34:34 (2022), dblp 기준 — [dblp](https://dblp1.uni-trier.de/rec/journals/tissec/ChernikovaO22.html)
- DOI 10.1145/3544746은 집계 사이트에서만 확인했다. ACM DL에서는 미확인이다.
- arXiv 1909.10480 v4 (2022-06) — [A7 ar5iv](https://ar5iv.labs.arxiv.org/html/1909.10480)

**데이터셋과 의존성 정의** ([A7 ar5iv](https://ar5iv.labs.arxiv.org/html/1909.10480))
- **CTU-13 (네트워크 트래픽)**
  - Neris 봇넷 시나리오 1, 2, 9를 쓴다. 두 개로 학습하고 나머지 하나로 테스트한다.
  - 원시 표현: 3,712,935건, 봇넷 151,625건.
  - 공학적 특징: 포트 17개 + OTHER에 대해 1분 단위 Max / Min / Total 집계, 756개. 학습셋은 악성 3,869건, 정상 194,259건이다.
  - 5.1절은 변경 가능 통계 특징을 432개로 적었다.
- **MADE (악성 도메인)**
  - 기업 내부 HTTP 프록시 로그에서 만든 비공개 데이터. 특징 89개, 7개 범주.
  - 도메인 227,033건.
  - 테스트: 악성 500건, 정상 500건.
  - 변경 가능 특징 수는 본문 31개, Table 6 행 수 38개로 **본문 내 불일치**가 있다.
- **의존성 유형**
  - 도메인 의존성(Table 3): Range, Ratio(패킷 크기 ≤ 1500 bytes), one-hot(포트, 연결 유형).
  - 수학적 의존성(Table 4): 통계(min ≤ avg ≤ max), 선형, 비선형.
- **feature family**: 함께 갱신해야 하는 특징 묶음이다. 각 family에는 대표 특징(예: 보낸 패킷 수, Num_Conn)이 있다.
- **변경 가능 범위**: 네트워크 공격자는 트래픽을 **추가만** 할 수 있다. 받은 bytes와 packets는 0으로 둔다. MADE에서는 기존 이벤트를 지우거나 고치지 않는다. URL 파라미터 관련 특징은 변경 불가로 둔다.

**위협 모델과 예산** ([A7 ar5iv](https://ar5iv.labs.arxiv.org/html/1909.10480))
- 주 설정: 테스트 시점 white-box 회피 공격. 악성에서 정상으로 바꾸는 것이 목표다.
- 전이 설정: 공격자는 특징 표현만 알고, 정확한 모델이나 학습 데이터는 모른다.
- 예산: L2 거리 상한 d_max, 실험 범위 2–20. **특징을 스케일링한 뒤 거리를 쟀는지는 본문에서 찾지 못했다(미확인).**
- 네트워크 예시: 거리 14에서 TCP 연결 12개를 추가했다.

**공격 방법** (Algorithms 1–2, [A7 ar5iv](https://ar5iv.labs.arxiv.org/html/1909.10480))
- gradient가 가장 큰 변경 가능 특징을 고르고, 사용한 특징은 후보에서 뺀다.
- 고른 특징이 family에 속하면 대표 특징을 gradient로 갱신한 뒤 의존 특징을 UPDATE_DEP로 맞춘다.
- d_max를 넘으면 섭동을 절반으로 줄이며 이진 탐색한다. 그 외에는 L2 볼로 투영한다.
- 목적함수는 Projected와 Penalty 두 가지다. Penalty는 ‖δ‖₂ + c·max(0, Z1(x+δ))이고, c는 0–1 범위에서 0.05 간격으로 찾는다.
- 성공한 예시는 PROJECT_TO_RAW로 원시 공간에 되돌린다(세부 구현은 미기재).

**방어** ([A7 ar5iv offset](https://ar5iv.labs.arxiv.org/html/1909.10480))
- 거리 20의 Projected 공격으로 FFNN을 적대적 학습했다. 11 epoch, epoch당 약 7시간.
- 적대적 학습 모델의 AUC는 89%다.
- Fig. 11: 균형 데이터에서 적대적 학습 모델에 대한 성공률은 거리 20에서 16.5%다.

**평가 지표와 분모** ([A7 ar5iv](https://ar5iv.labs.arxiv.org/html/1909.10480))
- MADE: **FFNN이 맞게 분류한 악성 테스트 412건**이 분모다(Fig. 6a, Fig. 8).
- 네트워크: 악성 테스트 407건 가운데 397건이 맞게 예측됐다. 분모가 407인지 397인지는 명시되지 않았다.
- 공격받은 상태의 ROC와 AUC도 보고한다.
- 실행 가능성은 갱신 함수가 구조적으로 보장한다고 주장한다. 비교 기준인 C&W는 실행 불가능한 예시를 만든다(Table 2).

**무작위 기준선** ([A7 ar5iv](https://ar5iv.labs.arxiv.org/html/1909.10480))
- **Baseline 1**: 반복할 때마다 바꿀 특징을 무작위로 고른다.
- **Baseline 2**: Baseline 1과 같되, 섭동 크기를 N(0,1)에서 뽑는다.
- 비교 결과
  - 원시 네트워크, 거리 2: FENCE 100%, Baseline 2 73%.
  - MADE Projected, 거리 20: FENCE 98.3%, Baseline 1 91.7%, Baseline 2 57%.

**그림·표** (본문 캡션 기준, [A7 ar5iv](https://ar5iv.labs.arxiv.org/html/1909.10480))
- Fig. 4: 네트워크 Projected 공격. (a) 성공률, (b) 공격받은 상태의 ROC, (c) 갱신된 포트 수.
- Figs. 6–7: MADE Projected와 Penalty 공격(성공률, ROC, 불균형 비율 민감도).
- Fig. 8: Projected, Penalty, C&W, 사후 투영 비교.
- Fig. 9: 특징 수정 빈도와 중요도의 관계.
- Fig. 10: 정상을 악성으로 바꾸는 공격.
- Fig. 11: 적대적 학습 결과.
- Table 9와 Table 13: 학습 데이터 L2 노름과 섭동 노름 비교.
- Table 16: FFNN에서 LR·RF로의 전이. Table 17: DNN 구조 사이의 전이. Table 18: 관련 공격 비교.

**주요 수치** ([A7 ar5iv](https://ar5iv.labs.arxiv.org/html/1909.10480))
- 공학적 특징 네트워크: 거리 16에서 성공률 99%. AUC는 0.98(무공격), 0.93(거리 8), 0.77(거리 10), 0.12(거리 12)로 떨어진다.
- 섭동 노름 평균은 7.66으로, 학습 데이터 평균 38.12보다 훨씬 작다.
- MADE: Projected는 거리 20에서 98.3%, Penalty는 79%다. AUC는 거리 7에서 0.87 → 0.52(Projected), 0.87 → 0.59(Penalty)다.
- **C&W 비교**: 제약 없는 C&W는 거리 20에서 약 98%지만 실행 불가능한 예시를 만든다. 사후 투영은 2/412건만 성공했다. 본문에는 "0.005%"라는 다른 표기도 있다.
- **전이 (Table 16, FFNN → LR / RF)**
  - 불균형 비율 1: 40% / 51.7%.
  - 비율 50: 98.2% / 94.8%. 이 두 열의 대응은 캡션 순서로 추정한 것이다.
- **전이 (Table 17, DNN1 → DNN2 / DNN3)**: 비율 1에서 57.6% / 42.3%, 비율 50에서 96% / 97.1%.

**한계 (본문 서술)** ([A7 ar5iv offset](https://ar5iv.labs.arxiv.org/html/1909.10480))
- 별도의 한계 절은 확인하지 못했다.
- 적대적 학습을 개선하는 일과 제약 환경에서 DNN의 회복력을 높이는 일은 "important open problem"이라고 적었다.
- MADE는 비공개라 재현할 수 없다.

**POI 실험 시사점 [추론]**
- **따라 할 것**
  - 10편 가운데 **유일하게 무작위 섭동 기준선이 있다.** 우리 실험의 "같은 거리 무작위 이동" 기준선과 "무작위 유효 범주 교체" 기준선의 직접 선례다.
  - 사후 투영이 처참하게 실패했다(2/412). 레이블 보존 제약과 좌표 범위 제약을 최적화 루프 안에 넣어야 한다는 근거다.
  - family 개념으로 대·중·소분류를 함께 갱신한다.
  - 공격받은 상태의 ROC와 AUC를 보고한다.
- **피할 것**
  - 특징 공간 L2 예산을 그대로 쓰지 않는다. 미터 단위가 필요하다.

---

#### A8. Mathov et al.: Not All Datasets Are Born Equal (Knowledge-Based Systems 2022)

**서지**
- 저널판 제목: *Not all datasets are born equal: On heterogeneous tabular data and adversarial examples*
- 게재: Knowledge-Based Systems 242, 108377 (2022-04), DOI 10.1016/j.knosys.2022.108377. 검색 결과 요약에서만 확인했고 원문 페이지는 열람하지 못했다. — [researchr BibTeX](https://researchr.org/publication/MathovLKSE22/bibtex), [BGU researcher page](https://www.bgu.ac.il/en/researcher/yuval-elovici/publications/319253402/)
- 저자: Yael Mathov, Eden Levy, Ziv Katzir, Asaf Shabtai, Yuval Elovici (Ben-Gurion University)
- arXiv 판 제목은 "…On Heterogeneous Data and Adversarial Examples"다. — [arXiv 2010.03180](https://arxiv.org/abs/2010.03180)
- 아래 내용은 arXiv v2 기준이며, 저널판과의 차이는 미확인이다. — [A8 ar5iv](https://ar5iv.labs.arxiv.org/html/2010.03180)

**데이터셋과 제약** ([A8 ar5iv](https://ar5iv.labs.arxiv.org/html/2010.03180))
- **HCDR (Home Credit)**: 약 300,000건, 상환 가능 여부 이진 분류. 특징 52개, 변경 불가 2개.
- **ICU**: 약 91,000건, 사망 이진 분류. 특징 126개, 변경 불가 81개.
- **Airbnb**: 약 57,000건, 가격 회귀. 특징 157개, 변경 불가 48개.
- Table 1은 제약 유형별 특징 수를 정리한다. 유형은 Integer, Positive, Negative, Normalized, Categorical이다. 예를 들어 Airbnb는 범주형 제약 특징이 133개다.
- 누가 제약을 정의했는지는 미기재다.
- 전처리
  - 결측 75% 초과 특징과 |상관| > 0.95인 중복 특징을 제거한다.
  - 결측은 대치한다.
  - 범주는 연속 정수로 인코딩한다.
  - [0,1]로 rescale하거나 표준화한다.

**위협 모델과 예산** ([A8 ar5iv](https://ar5iv.labs.arxiv.org/html/2010.03180))
- 공격자는 학습 데이터에 접근할 수 있다. untargeted 공격이다.
- **대리 모델에서 만든 예시를 대상 모델로 전이한다.** 대상은 DT, RF, GBM(LightGBM)이다. 본문은 white-box나 black-box라는 용어를 쓰지 않는다.
- 대리 모델은 triplet loss로 학습한 embedding 네트워크에 단일 뉴런 분류기를 붙인 구조다. embedding 크기는 4(HCDR), 20(ICU), 15(Airbnb)다.
- 예산: ℓ0(바뀐 특징 수). 상한은 변경 가능 특징 수다. ℓ1은 수치 특징에 대해서만 보고한다.

**공격 방법** (Algorithm 1, [A8 ar5iv](https://ar5iv.labs.arxiv.org/html/2010.03180))
- ℓ0 JSMA 변형이다. gradient가 가장 큰 변경 가능 특징을 고른다. 트리 대상일 때는 정보 이득이 가장 큰 특징을 고른다.
- Adam으로 step을 계산한 뒤 Project한다. 일관된 집합이나 연속 범위로 clip하는 단계다.
- 변경 불가 특징은 마스크로 막는다.
- ε-consistency(결합 확률이 임계값 이상) 기준을 정의했고 CTGAN 등으로 근사할 수 있다고 제안한다. 하지만 실험에서 강제했다는 서술은 없고, 결합 확률이 0이 아님을 보장하지 않는다고 명시한다.

**평가 지표와 분모** ([A8 ar5iv](https://ar5iv.labs.arxiv.org/html/2010.03180))
- 성공률은 과제마다 500건인 공격 집합에 대해 계산한다.
- Table 3의 평균값은 성공한 예시에 대해서만 계산한다.
- 전이율은 전이에 성공한 비율이다. 괄호 안 값은 "adjusted attack" 결과인데, 정의는 추출 텍스트에서 확인하지 못했다(미확인).
- 유효성이나 일관성을 정량화한 지표는 없다.
- 무작위 기준선은 없다.

**그림·표** (본문 캡션 기준, [A8 ar5iv](https://ar5iv.labs.arxiv.org/html/2010.03180))
- Fig. 1: 공격 파이프라인.
- Fig. 2: ℓ0 노름 히스토그램. 대부분 특징 1–2개만 바꿨다.
- Table 1: 제약 유형별 특징 수.
- Table 2: 모델별 학습·검증 점수.
- Table 3: ℓ0(범주, 수치, 합계), ℓ1, 성공률.
- Table 4: 전이율.
- Algorithm 1: 공격 절차.

**주요 수치** ([A8 ar5iv](https://ar5iv.labs.arxiv.org/html/2010.03180))
- 대리 모델에 대한 성공률(Table 3): HCDR 98.20%, ICU 94.40%, Airbnb 99.80%. 평균 ℓ0는 2.27, 3.51, 5.28이다.
- **전이율 (Table 4, 괄호는 adjusted)**

| 데이터셋 | GBM | RF | DT |
|---|---|---|---|
| HCDR | 38.29% (44.26%) | 35.85% (42.22%) | 38.20% (47.50%) |
| ICU | 27.00% (36.32%) | 20.40% (36.32%) | 23.60% (60.53%) |
| Airbnb | 14.42% (29.78%) | 18.83% (32.93%) | 21.36% (31.50%) |

- 검증 AUC(Table 2): HCDR의 GBM 0.75, 대리 모델 0.73. ICU의 GBM 0.91, 대리 모델 0.88.

**한계 (본문 서술)** ([A8 ar5iv](https://ar5iv.labs.arxiv.org/html/2010.03180))
- 특징 간 상관이 보존되는지 정량 평가하지 않았고, 향후 과제로 남겼다.
- ε-consistency를 실험에서 강제하지 않았다.
- 데이터셋 3개, untargeted ℓ0 설정만 다뤘다.
- 방어를 평가하지 않았다.

**POI 실험 시사점 [추론]**
- 우리의 과거 설계(신경망 대리 모델 → 트리·TabPFN 전이)와 구조가 가장 비슷한 선례다. 대리 모델에서는 94–99% 성공했지만 트리로 전이하면 14–38%에 그쳤다. **전이 성공률만으로 트리 모델의 강건성을 주장하면 안 되고, 트리에는 탐색 기반 직접 공격을 같이 돌려야 한다.**
- ε-consistency 개념은 그대로 가져올 만하다. 우리 데이터에서는 "공격 후 (좌표, 업종 코드) 조합이 그 지역에 실제로 있을 법한가"를 보는 결합 분포 타당성 검사가 된다.
- **피할 것**: 범주를 연속 정수로 인코딩하는 방식은 범주 사이에 가짜 순서를 만든다.

---

#### A9. Cartella et al.: 사기 탐지와 불균형 데이터를 위한 tabular 적대적 공격

**서지**
- 제목: *Adversarial Attacks for Tabular Data: Application to Fraud Detection and Imbalanced Data*
- 저자: Francesco Cartella, Orlando Anunciação, Yuki Funabiki, Daisuke Yamaguchi, Toru Akishita, Olivier Elshocht (Sony)
- 게재: SafeAI 2021 (AAAI 2021 공동 개최 워크숍), arXiv comment 필드 기준 — [arXiv 2101.08030](https://arxiv.org/abs/2101.08030)
- 아래 내용은 ar5iv 본문을 읽고 정리했다. — [A9 ar5iv](https://ar5iv.labs.arxiv.org/html/2101.08030)

**데이터셋과 제약** ([A9 ar5iv](https://ar5iv.labs.arxiv.org/html/2101.08030))
- **German Credit (주 데이터셋)**
  - 1,000건(승인 700, 거절 300). 거절을 사기로 간주한다.
  - 특징 20개(정수 7, 범주 13)를 one-hot으로 펼쳐 61개가 된다.
  - 분할: 학습 70 / 테스트 30. 학습분을 다시 80/20으로 나눠, 검증셋으로 임계값을 정한다.
- **편집 불가 특징**: Credit history, Personal status and sex, Other debtors/guarantors, Age.
- **심사자가 확인하는 필드**: 20개 가운데 10개로 가정했다.
- **다른 데이터셋**: IEEE-CIS도 썼지만 결과는 상세히 보고하지 않았다. 내부 비공개 데이터셋도 있다.

**위협 모델** ([A9 ar5iv](https://ar5iv.labs.arxiv.org/html/2101.08030))
- 공격자는 학습 데이터를 갖고 대리 모델을 만들 수 있으며, 실제 모델의 구조는 모른다고 가정한다.
- 하지만 실험은 XGBoost에 직접 공격했다.
- 질의 예산은 미기재다.

**공격 방법** ([A9 ar5iv](https://ar5iv.labs.arxiv.org/html/2101.08030))
- ART의 ZOO, Boundary, HopSkipJump를 변형해 썼다.
- **사용자 정의 임계값 τ**: 기본 0.5 대신 업무 요구에 맞춘 τ를 쓴다. ZOO 손실을 max[([M(t)]_1 − τ), −ν]로 바꿨다.
- **현실적 값 보정 (Table 1)**: boolean, 정수, 양의 정수, 양의 실수, one-hot 각각에 보정 규칙을 둔다.
- **편집 가능 마스크**: 편집 가능한 특징만 바꾼다.
- **사용자 정의 노름 (Eq. 5)**: 심사자가 확인하는지 여부와 특징 중요도로 가중한다. α, β 값은 미기재다.

**평가 지표와 분모** ([A9 ar5iv](https://ar5iv.labs.arxiv.org/html/2101.08030))
- 성공률: 같은 모델이 비사기로 분류한 적대 예시의 비율이다. 모델이 맞게 탐지한 사기 건만 공격한다. 건수는 미기재다.
- 보조 지표: **비현실적 값의 비율**, 바뀐 확인 필드 수, 바뀐 편집 불가 필드 수.
- 섭동 노름과 질의 수는 보고하지 않았다.

**그림·표** (본문 캡션 기준, [A9 ar5iv](https://ar5iv.labs.arxiv.org/html/2101.08030))
- 추출 텍스트에 그림은 없었다.
- Table 1: 자료형별 보정 규칙.
- Table 2: 실험 구성 5가지. 임계값, 현실적 값, 사용자 노름, 편집 가능 마스크를 하나씩 켜는 방식이다.
- Tables 3–5: Boundary, HopSkipJump, ZOO 결과.
- Table 6: ZOO 예시. "Status checking account"를 A12에서 A14로 바꾸자 위험 점수가 0.275에서 0.127로 떨어졌다.

**주요 수치** ([A9 ar5iv](https://ar5iv.labs.arxiv.org/html/2101.08030))
- 성공률은 수정하지 않은 ART(실험 1)에서 0%였고, 임계값을 넣은 뒤(실험 2) 세 공격 모두 100%가 됐다.
- 실험 2의 비현실적 값 비율: Boundary 47.6%, HopSkipJump 87.0%, ZOO 1.6%. 실험 3에서는 모두 0%다.
- 바뀐 확인 필드 수(실험 3 → 4): Boundary 592 → 214, HopSkipJump 554 → 465, ZOO 159 → 133.
- 실험 5에서 바뀐 편집 불가 필드는 0개다.
- 임계값은 0.192(F2 최대화)다. 테스트셋에서 recall 91%, precision 42.5%, 진양성 82건이다.
- 실서비스: 제출한 44건 가운데 35건(약 80%)의 위험 점수가 낮아졌고, 6건(13.6%)이 사람 심사 없이 자동 승인됐다.
- 방어는 평가하지 않았다.

**한계 (본문 서술)** ([A9 ar5iv](https://ar5iv.labs.arxiv.org/html/2101.08030))
- 상세 결과는 공개 데이터셋 하나(German Credit)에 대해서만 있다.
- 지각 불가능성은 확인 필드 수라는 대리 지표로만 쟀다.
- α와 β는 튜닝하지 않았다.
- 전이는 German Credit에서 시험하지 않았다.

**POI 실험 시사점 [추론]**
- **따라 할 것**
  - 결정 규칙을 공격 목적함수에 명시적으로 넣는다. 우리 과제에서는 17-class OvR의 argmax와 클래스별 임계값 가운데 무엇을 쓰는지가 결과를 0%와 100%로 가를 수 있다.
  - 자료형 보정(Table 1)을 공격 루프 안에 넣고 "비현실적 값 비율"을 지표로 보고한다. 과거 float32 대 소수점 9자리 형식 문제가 바로 이 지표로 잡혀야 하는 결함이다.
  - 제약을 하나씩 켜는 ablation 표(Table 2–5 형식)를 쓴다.

---

#### A10. Djilani et al.: Tabular Foundation Model(TabPFNv2, TabICL)의 강건성과 in-context 방어 (SaTML 2026)

**서지**
- 제목: *On the Robustness of Tabular Foundation Models: Test-Time Attacks and In-Context Defenses*
- 저자: Mohamed Djilani, Thibault Simonetto, Karim Tit, Florian Tambon, Salah Ghamizi, Maxime Cordy, Mike Papadakis
- 게재: IEEE SaTML 2026 채택(arXiv comment 필드, v2 2026-04-09) — [arXiv 2506.02978](https://arxiv.org/abs/2506.02978)
- 아래 내용은 v2 HTML을 읽고 정리했다. — [A10 HTML](https://arxiv.org/html/2506.02978)

**모델과 데이터셋** ([A10 HTML](https://arxiv.org/html/2506.02978))
- foundation model(FM): TabPFNv2와 TabICL. TabPFN v1은 배경 설명에만 나온다.
- 비교 모델: TabTransformer, RLN, VIME, STG, TabNet, XGBoost, RF. TabularBench의 튜닝된 모델을 재사용했다. MLP는 없다.
- 데이터셋: TabularBench의 LCLD(특징 28, 비선형 제약 9), URL(특징 63, 제약 14), WIDS(특징 186, 선형 제약 31).
- Malware와 CTU는 FM의 특징 수 한계(약 500개) 때문에 제외했다.
- context는 최대 10k로 제한했다. 큰 데이터셋은 10개 시드로 부분 추출하고, 검증 MCC로 골랐다.
- **범주형 특징은 다루지 않는다.** 저자들은 "Our approach could be extended to categorical problems"라고만 적었다.

**위협 모델과 예산** ([A10 HTML](https://arxiv.org/html/2506.02978))
- white-box: 가중치와 context에 모두 접근한다. 직접이든 API를 통해서든 상관없다.
- **테스트 입력만 섭동하고 context는 오염시키지 않는다.** 백도어와 poisoning은 범위 밖이다.
- 예산: 공격 ε=0.5, 방어 ε=0.3. **노름 종류(L2/L∞)와 정규화 여부는 본문에 명시되지 않았다(미확인).** TabularBench를 기반으로 했으므로 L2일 가능성은 있지만 확인하지 못했다.
- 공격 종류
  - identity: 정상 입력 대조군.
  - CAPGD: 10회. 순수 gradient 공격이라 XGB와 RF에는 적용하지 않았다.
  - CAA: MOEVA 100회.
- FM을 통과하는 gradient를 어떻게 계산했는지는 본문에 상세 설명이 없다(미확인).

**전이 실험** ([A10 HTML](https://arxiv.org/html/2506.02978))
- **Table II**: 출발 모델 × 대상 모델의 CAA 전이 행렬. 값은 robust accuracy(%)다.
  - TabPFNv2 → RF: LCLD 30.8, URL 82.2, WIDS 29.0.
  - TabICL → RF: 34.8, 86.5, 27.7.
  - TabPFNv2 → XGB: 32.7, 53.1, 57.3.
  - XGB → TabPFNv2: 28.8, 62.5, 50.4.
  - RF → TabICL: 35.8, 72.6, 69.1.
  - 저자들의 결론은 두 가지다. 기존 모델은 FM을 공격하는 좋은 대리 모델이고, FM은 트리 모델을 공격하는 효과적인 대리 모델이다.
- **Table III**: FM에서 FM으로 전이할 때 context 조건을 바꾼 결과. LCLD / TabPFNv2는 10% 부분집합 46.0, 같은 분포 32.6, 정확히 같은 context 9.2였다.

**방어** ([A10 HTML](https://arxiv.org/html/2506.02978))
- **AFT**: Madry 방식으로 가중치를 갱신한다. AdamW, 학습률 1e-6.
- **AICL**: 가중치는 고정하고 context 표본만 적대 예시로 바꾼다. 섭동은 항상 정상 데이터에서 만든다.
- 공통 설정: 분할 5개, 최대 20 epoch, ε=0.3, 학습용 공격은 CAPGD 또는 CAA.
- Table IV (CAA robust accuracy)
  - LCLD / TabPFNv2: 원본 9.0 → AICL-CAA 41.2. AFT-CAA는 12.0.
  - URL / TabICL: 20.2 → 75.6.
  - WIDS / TabICL: 30.5 → 54.7.

**평가 지표와 분모** ([A10 HTML](https://arxiv.org/html/2506.02978))
- 양성 클래스에 대한 robust accuracy로, 이진 과제에서는 recall과 같다. 식은 1/N Σ[y_true = y_pred]이고, N은 양성 클래스 적대 입력 수다.
- 공격은 "on the positive label test data"에 적용한다. 정상 입력에서 맞게 분류된 것만 골랐는지와 제약 위반을 어떻게 셌는지는 미확인이다.
- 정상 성능은 MCC로도 보고한다.
- 시드는 5개다.

**그림·표** (본문 캡션 기준, [A10 HTML](https://arxiv.org/html/2506.02978))
- Table I: 모델별 clean / CAPGD / CAA (괄호 안은 clean MCC).
- Fig. 1: ε ∈ {0.25, 0.5, 1.0}.
- Fig. 2: CAPGD 반복 수 ∈ {5, 10, 20}.
- Fig. 3: MOEVA 반복 수 ∈ {50, 100, 200}.
- Fig. 4: context 크기 ∈ {1000, 5000, 10000}.
- Table II–III: 전이. Table IV: AFT와 AICL 비교. Table V: 정상 성능 지표. Table VI: Madry 학습한 기존 모델과 AICL 학습한 FM 비교.
- 부록: Table VII–XIII, Figs. 5–7.

**주요 수치** (Table I, clean / CAPGD / CAA, [A10 HTML](https://arxiv.org/html/2506.02978))

| 모델 | LCLD | URL | WIDS |
|---|---|---|---|
| TabPFNv2 | 59.7 / 22.4 / 9.0 | 97.1 / 47.6 / 25.2 | 70.7 / 49.2 / 30.8 |
| TabICL | 59.6 / 18.5 / 10.2 | 96.7 / 82.9 / 20.2 | 75.5 / 38.2 / 30.5 |
| XGB | 67.9 / N/A / 10.3 | 97.4 / N/A / 16.3 | 80.4 / N/A / 35.7 |
| RF | 64.6 / N/A / 27.5 | 95.9 / N/A / 48.3 | 49.3 / N/A / 11.0 |
| STG | 66.0 / 56.1 / 52.6 | 93.3 / 71.5 / 56.9 | 77.6 / 64.2 / 63.6 |

- 민감도: MOEVA 반복 수를 늘리면 URL과 WIDS에서 robust accuracy가 떨어졌고, URL에서는 절반 이하가 됐다. LCLD에서는 변화가 없었다. ε과 CAPGD 반복 수의 영향은 작았다.
- **본문 내 불일치**: 서론은 LCLD / TabPFNv2의 CAA 결과를 8.5%로 적었지만 Table I은 9.0이다.

**저자가 밝힌 한계** ([A10 HTML](https://arxiv.org/html/2506.02978))
- 데이터셋 3개, FM 2개만 다뤘고 context는 10k로 제한했다.
- 가장 강한 white-box 위협 모델만 시험했다.
- **범주형 특징을 다루지 않는다.**
- AICL은 휴리스틱이고, 수렴 증명은 가정 A1–A5에 의존한다.
- CAPGD만으로 평가하면 "false sense of security"를 줄 수 있다고 경고한다.
- 공격은 기본 파라미터로만 돌렸다.

**POI 실험 시사점 [추론]**
- **따라 할 것**
  - TabPFN은 미분 가능하므로 대리 모델을 거치지 말고 **직접 white-box 공격**(CAPGD 계열)을 해야 한다. 우리 데이터는 특징이 5개라 특징 수 한계도 문제가 되지 않는다.
  - 전이 실험을 할 때는 대상 TabPFN의 context가 대리 모델의 학습 데이터와 같은지를 반드시 기록한다. LCLD / TabPFNv2에서 context 조건만 바꿔도 9.2와 46.0으로 갈렸다.
  - 전이 행렬은 Table II 형식으로 보고한다.
- 이 논문은 범주형 특징을 다루지 않았다. 따라서 범주 코드 공격이 TabPFN에 미치는 영향은 선행 근거가 없는 우리 고유의 검증 항목이 된다.

### Inferences
- 10편 가운데 **좌표나 지리 공간에서 미터 단위 예산을 쓴 논문은 없다.** 원래 단위로 예산을 정의한 선례는 달러 비용을 쓴 A4뿐이다. 그래서 POI 실험의 미터 예산은 A4의 "공격자 비용을 원래 단위로 정의한다"는 원칙을 근거로 삼고, 미터는 우리가 처음 정의하는 단위라고 명시하는 것이 정직하다.
- 10편 모두 제약은 **도메인 실행 가능성**만 다룬다. 범위, 변경 불가 특징, 자료형, 특징 간 관계가 그 내용이다. 공격 후에도 **정답 레이블이 그대로인지**를 확인하는 오라클은 어디에도 없다. A4는 의미 보존을 요구하지 않는다고 명시했다. 좌표를 옮기면 실제 지역(정답)이 바뀌는 우리 과제에서는 point-in-polygon 같은 정답 판정이 선례 없는 필수 구성요소다.
- A1–A3와 A10은 모두 **이진 critical class**를 전제로 한다. 다중 클래스 목적함수를 명시한 것은 A1 부록 B.1뿐이다. 17-class one-vs-rest 과제에서는 untargeted(어느 지역이든 틀리게)와 targeted(특정 인접 지역으로)를 따로 정의해야 한다.
- 범주형 특징이 3개뿐이라 유효한 계층 조합을 전부 열거할 수 있다. 그래서 범주형 공격의 "정확한 최악의 경우"를 구할 수 있고, PCAA(A5) 같은 근사법보다 엄밀하다.
- 과거 실험에서 좌표 이동이 중앙값 0.7–3.6 m에 그친 것은 두 가지 해석이 가능하다. 첫째, 최소 노름 방식이나 첫 성공에서 멈추는 방식의 결과일 수 있다. 둘째, gradient 공격이 제대로 작동하지 않았을 수 있다(A2에서 확인한 CTU의 TabTransformer와 STG에서는 gradient 공격 3종이 정확도를 전혀 낮추지 못했다). 이를 가리려면 실제 이동 거리의 분포를 예산 상한, 최근접 POI 거리(A6의 MD_O 개념), 경계까지의 거리와 함께 그려야 한다.

### Gaps
- 그림 이미지는 하나도 직접 보지 않았다. 그림 번호와 내용은 캡션과 본문 서술에 의존했다. 수치는 HTML 본문 표를 자동으로 추출한 것이라 PDF 원문과 대조해야 한다.
- A2: NeurIPS 2024 카메라레디 PDF는 텍스트를 추출하지 못했다. arXiv v1과의 차이, Limitations 절의 유무와 내용은 미확인이다.
- A2, A3, A10: ε=0.5가 min-max 정규화 공간의 값인지 본문에서 확인하지 못했다. A1은 [0,1] 정규화를 명시했다. A7도 정규화 여부를 확인하지 못했다.
- A4: NDSS 게재본과 arXiv 확장판의 차이는 미확인이다. Table 1의 IEEE-CIS 열 대응은 추출 과정에서 깨졌다.
- A5: 하이퍼파라미터, 성공률 분모, ICML 판과 arXiv v3의 차이는 미확인이다.
- A6: 데이터셋별 표본 수와 특징 수, λ와 N 값은 미확인이다.
- A7: 네트워크 실험의 성공률 분모(407 또는 397), Table 16의 열 대응, ACM DL DOI는 미확인이다.
- A8: 저널판(KBS)은 읽지 못했다. "adjusted attack"의 정의도 미확인이다.
- A9: IEEE-CIS 결과와 공격 표본 수는 논문에 보고되지 않았다.
- A10: 노름 종류, FM을 통과하는 gradient 계산 방식, 정답 필터 여부는 미확인이다.

## Q1. 실행 가능성 제약(도메인 규칙, 변경 불가 특징, 범주 유효성, 계층)을 어떻게 정의하고 강제했는가?

### Takeaway
정의 방식은 세 계열이다. **(a) 제약 문법과 페널티 함수**(A1, A2, A3, A10), **(b) 특징 family와 의존성 갱신 규칙**(A7), **(c) 마스크, 범위 clip, 자료형 보정**(A6, A8, A9)이다. 강제 방식은 손실 페널티, 매 반복 repair·투영, 사후 필터 가운데 하나 이상을 쓴다. 사후 투영만 하면 성공률이 무너진다(A7: 2/412). 범주 **계층** 제약을 명시적으로 다룬 논문은 없다.

### Cited Findings
- **A1의 제약 문법**은 ∧, ∨, 비교, 집합 소속(f ∈ {ψ1…ψk}), 사칙연산으로 경계와 수치 관계를 표현한다. 각 식을 볼록 페널티로 바꿔 C-PGD 손실에 넣는다(Table 1). — [A1](https://ar5iv.labs.arxiv.org/html/2112.01156)
- **A1의 강제 방식**: MoEvA2는 mutation 단계에서 단일 특징 제약(경계, 변경 불가)을 강제한다. 다중 특징 제약은 목적 g3 = 0으로 다룬다. — [A1](https://ar5iv.labs.arxiv.org/html/2112.01156)
- **A2의 repair 연산자**는 f = ψ 형태 제약의 f를 나머지 특징 값으로 계산한 ψ로 강제한다. LCLD 범주형은 one-hot으로 인코딩한다. 반올림 같은 범주 투영 절차는 본문에서 찾지 못했다. — [A2](https://arxiv.org/html/2406.00775)
- 2311.04503은 repair가 "단일 특징 등식 제약"만 처리한다는 점을 한계로 밝혔다. — [A2b](https://ar5iv.labs.arxiv.org/html/2311.04503)
- **A3의 구현**: 제약은 파이썬 표현식으로 정의하고, `ConstraintChecker`가 허용 오차를 두고 검사한다. 제약을 어긴 적대 예시는 원래 입력으로 되돌린다. — [A3](https://arxiv.org/html/2408.07579)
- **A4의 실행 가능 집합**: 수치 특징은 양수 전체, 범주 특징은 모든 범주 값이다. 변경 가능 특징은 서로 독립이라고 가정한다. 비대칭 비용으로 증가와 감소를 구분한다. — [A4](https://ar5iv.labs.arxiv.org/html/2208.13058)
- **A7의 의존성**
  - 도메인 의존성은 Range, Ratio(패킷 ≤ 1500 bytes), one-hot이다. 수학적 의존성은 통계, 선형, 비선형이다.
  - family의 대표 특징을 바꾸면 의존 특징을 함께 갱신한다.
  - 공격자는 트래픽을 추가만 할 수 있다.
  - 사후 투영한 C&W는 412건 가운데 2건만 성공했다.
  - [A7](https://ar5iv.labs.arxiv.org/html/1909.10480)
- **A8**은 변경 불가 마스크와 Project(일관 집합이나 범위로 clip)를 쓴다. 제약 유형은 Integer, Positive, Negative, Normalized, Categorical이다. 결합 분포 일관성(ε-consistency)은 정의만 하고 강제하지 않았다. — [A8](https://ar5iv.labs.arxiv.org/html/2010.03180)
- **A9**는 편집 가능 마스크와 자료형별 보정 규칙(Table 1: boolean, 정수, 양의 정수, 양의 실수, one-hot)을 쓴다. 보정이 없으면 비현실적 값이 HopSkipJump에서 87.0%까지 나왔다. — [A9](https://ar5iv.labs.arxiv.org/html/2101.08030)
- **A6**는 관찰된 [min, max] 범위로 clip할 뿐이고, 순서 없는 범주형은 제거한다. — [A6](https://ar5iv.labs.arxiv.org/html/1911.03274)
- **A5**는 특징마다 독립인 범주 분포를 쓰며, 범주 간 제약은 본문에서 확인하지 못했다. — [A5](https://ar5iv.labs.arxiv.org/html/2210.09364)
- **A10**은 CAPGD의 repair와 MOEVA의 페널티를 그대로 쓰고, 범주형 특징은 다루지 않는다. — [A10](https://arxiv.org/html/2506.02978)
- **A2 Table 1**의 지원 범위: 범주형, 이산형, 관계 제약을 모두 지원하는 공격은 CPGD, MOEVA, CAPGD, CAA뿐이다. — [A2](https://arxiv.org/html/2406.00775)

### Inferences
- POI 범주 계층(대 → 중 → 소)은 A1 문법의 **집합 소속 제약**으로 쓸 수 있다. 예: 소분류 ∈ children(중분류) ∧ 중분류 ∈ children(대분류). 공격 과정에서는 A7처럼 **family 단위로 함께 갱신**하는 것이 자연스럽다.
- 좌표 제약에는 세 가지를 넣어야 한다. (i) 국토 경계와 바다를 배제하는 Range류 제약, (ii) **정답 레이블 보존 제약**(원래 지역 다각형 안에 남는가, 아니면 일부러 경계를 넘기는가), (iii) 정밀도와 자료형 제약(A9 Table 1처럼 보정한다). 10편 어디에도 (ii)의 선례는 없다.
- 과거의 float32 대 소수점 9자리 형식 문제는 A3의 허용 오차 기반 검사기와 A9의 "비현실적 값 비율" 지표로 막을 수 있다. 정상 행과 공격 행은 같은 자료형과 같은 직렬화 경로를 거쳐야 한다.

### Gaps
- 범주 계층 제약을 명시적으로 다룬 1차 논문은 이 10편에 없다. 다른 범주형 공격 논문(Bao et al., Wang et al. 등)에 있는지는 이번 범위에서 확인하지 않았다.

## Q2. 예산은 어떻게 표현했는가 (정규화 공간 L_p와 원래 단위)? 지리·미터 단위를 쓴 논문이 있는가?

### Takeaway
대부분 **정규화된(또는 정규화 여부가 불명확한) 특징 공간의 L2** 예산을 쓴다(A1, A2, A3, A7, A10). 범주형 공격은 **L0**를 쓴다(A5, A8). **원래 단위 예산은 A4의 달러 비용뿐**이고, **미터나 지리 단위 예산은 10편 모두에 없다.**

### Cited Findings
- A1은 "𝒳 ⊆ [0,1]^n"으로 정규화한 공간에서 L2를 쓴다. LCLD는 ε=0.2, CTU-13은 ε=4.0이고, 가능한 최대 L2는 √n(6.86, 27.48)이다. 방어 ε은 공격 ε의 1/4이다. — [A1](https://ar5iv.labs.arxiv.org/html/2112.01156)
- A2는 L2, ε=0.5를 "for all datasets"에 쓰고 {0.25, 0.5, 1.0, 5.0}로 바꿔 본다. 정규화 언급은 본문에서 찾지 못했다. — [A2](https://arxiv.org/html/2406.00775)
- 2311.04503은 "L2 norm of 0.5"를 쓰고, Madry 적대적 학습에는 ε = 4/255를 썼다. — [A2b](https://ar5iv.labs.arxiv.org/html/2311.04503)
- A3는 L2, 기본 ε=0.5에 {0.25, 1, 5}를 더해 시험한다. MinMax는 생성기 전처리에서만 언급된다. — [A3](https://arxiv.org/html/2408.07579)
- A10은 공격 ε=0.5, 방어 ε=0.3을 쓰며, 노름 종류는 본문에 명시되지 않았다. — [A10](https://arxiv.org/html/2506.02978)
- A7은 L2 d_max 2–20을 쓰며, 정규화 여부는 미확인이다. 원시 공간에서는 "TCP 연결 12개 추가"처럼 실제 행위로 해석한다. — [A7](https://ar5iv.labs.arxiv.org/html/1909.10480)
- A4는 예산을 **달러 단위 비용 상한**으로 정의한다.
  - 예: IEEE-CIS card_type $20, HomeCredit의 위조·영구 변경 $1,000.
  - 효용 상한 공격자는 ε(x) = [g(x) − τ]₊이다.
  - Lp 거리를 주된 제약으로 쓰는 방식은 명시적으로 거부했다.
  - [A4](https://ar5iv.labs.arxiv.org/html/2208.13058)
- A5는 L0 ε=1–5(바뀐 범주형 특징 수)를 쓴다. — [A5](https://ar5iv.labs.arxiv.org/html/2210.09364)
- A8은 L0(상한은 변경 가능 특징 수)를 쓰고, 수치 특징에 대해서만 L1을 보고한다. — [A8](https://ar5iv.labs.arxiv.org/html/2010.03180)
- A6는 중요도 가중 L2를 쓰고, 섭동 크기를 최근접 이웃 거리(MD_O, WMD_O)와 비교한다. — [A6](https://ar5iv.labs.arxiv.org/html/1911.03274)
- A9는 심사자 확인 여부와 중요도로 가중한 사용자 정의 노름을 쓴다(α, β 값은 미기재). — [A9](https://ar5iv.labs.arxiv.org/html/2101.08030)
- A3는 L2만 다룬 것을 한계로 밝혔다. 다른 지각 불가능성 척도는 사람의 판단과 비교하지 않았다. — [A3](https://arxiv.org/html/2408.07579)

### Inferences
- 정규화 공간의 ε은 데이터 범위에 따라 물리적 의미가 바뀐다. 예를 들어 A1의 [0,1] 정규화를 우리 데이터에 적용하면, 위경도의 최솟값과 최댓값 폭에 따라 ε=0.1이 수 km가 될 수도, 수십 km가 될 수도 있다. POI 실험은 **미터(측지 거리 또는 투영 좌표계 거리)**로 예산을 정하고, 정규화 공간 ε은 부록에서 환산표로만 보이는 것이 좋다.
- 범주형 예산은 L0(1–3)를 기본으로 두되, A4처럼 **계층 수준별 비용**을 두는 변형을 함께 보고한다. 예: 소분류만 바꾸면 비용 1, 중분류까지 바꾸면 2, 대분류까지 바꾸면 3.
- A6와 A7은 "섭동 노름 대 데이터 고유 거리" 비교 표를 둔다(A6 Fig. 2, A7 Table 9·13). 이는 미터 예산의 현실성을 정당화하는 그림의 선례다. 예: 예산 대 최근접 POI 거리 중앙값, 예산 대 GPS 오차 수준.

### Gaps
- 지리 좌표 입력에 대한 적대적 공격(GPS spoofing, 위치 기반 분류)을 다룬 1차 문헌은 이번 10편 범위 밖이라 찾지 않았다. 다른 장(章)에서 다뤄야 한다.

## Q3. 성공률을 어떻게 보고했는가? (분모, 정답 필터, 제약 위반 필터, 무작위 기준선)

### Takeaway
최근 벤치마크(A2, A3)는 **정상 입력에서 맞게 분류한 critical class 표본만 공격하고, 무효 예시는 강건(정답)으로 센다.** A1은 C / M / C&M 세 지표로 제약 위반 필터의 효과를 그대로 보여 준다. A6는 분모를 테스트 전체로 둔다. **무작위 섭동 기준선은 A7에만 있다.**

### Cited Findings
- A1: C, M, C&M을 원본 예시 수 대비 %로 보고한다. 원본은 테스트셋의 class-1 부분집합이고, 공격 실험의 정답 필터 여부는 문구가 불명확하다. — [A1](https://ar5iv.labs.arxiv.org/html/2112.01156)
- A2: 이미 오분류된 표본은 공격하지 않는다. critical class만 공격한다. 무효 예시(제약 위반 또는 ε 초과)는 정답으로 센다. Clean 열은 공격 대상 부분집합에서의 정확도다. — [A2](https://arxiv.org/html/2406.00775)
- 2311.04503: 무효 예시는 "defacto considered unsuccessful"이며 원래 입력으로 되돌린다. Table 9는 제약별 만족률을 보고하고, MOEVA에서 ϕ6은 0.082였다. — [A2b](https://ar5iv.labs.arxiv.org/html/2311.04503)
- A3: 맞게 분류한 critical class 표본만 공격하고, 제약을 어기면 실패로 보고 되돌린다. 시드 5개의 표준편차를 보고한다. — [A3](https://arxiv.org/html/2408.07579)
- A4: 성공률은 "맞게 분류됐고 공격이 성공한" 테스트 예시의 비율이며 분모는 테스트 전체다. 비용과 효용은 성공한 공격에 대해서만 평균한다. 기준 정확도표에 무작위 추측 정확도(0.500–0.566)를 넣었지만, 무작위 섭동 공격 기준선은 아니다. — [A4](https://ar5iv.labs.arxiv.org/html/2208.13058)
- A5: ζ마다 표본 100개를 뽑아 하나라도 성공하면 성공으로 센다. 분모는 미기재이고, 결과는 5회 실행의 95% 신뢰구간으로 보고한다. — [A5](https://ar5iv.labs.arxiv.org/html/2210.09364)
- A6: SR = |X̂| / |X|이며 분모는 테스트 전체다. 노름은 성공한 쌍에 대해서만 계산한다. — [A6](https://ar5iv.labs.arxiv.org/html/1911.03274)
- A7: MADE의 분모는 FFNN이 맞게 분류한 악성 412건이다.
  - **Baseline 1**은 무작위로 특징을 고르고, **Baseline 2**는 여기에 N(0,1) 크기를 더한다.
  - MADE 거리 20: FENCE 98.3%, Baseline 1 91.7%, Baseline 2 57%. 원시 네트워크 거리 2: FENCE 100%, Baseline 2 73%.
  - [A7](https://ar5iv.labs.arxiv.org/html/1909.10480)
- A8: 성공률은 공격 집합 500건 기준이고, ℓ0 평균은 성공한 예시만으로 계산한다. 무작위 기준선은 없다. — [A8](https://ar5iv.labs.arxiv.org/html/2010.03180)
- A9: 맞게 탐지한 사기 건만 공격한다. 보조 지표는 비현실적 값 비율, 바뀐 확인 필드 수, 바뀐 편집 불가 필드 수다. — [A9](https://ar5iv.labs.arxiv.org/html/2101.08030)
- A10: 양성 클래스의 robust accuracy(=recall)를 보고하고, 공격은 양성 레이블 테스트 데이터에 적용한다. 정답 필터 여부는 미확인이다. — [A10](https://arxiv.org/html/2506.02978)

### Inferences
- POI 실험의 주 지표는 두 가지로 정한다.
  - **robust accuracy**: 정상 입력에서 맞게 분류된 표본만 분모로 쓰고, 무효 예시는 강건으로 센다.
  - **attack success rate**: robust accuracy의 보수(補數)다.
- 보조 지표로는 C / M / C&M 분해(A1), 비현실적 값 비율(A9), 제약별 만족률(2311.04503 Table 9)을 함께 둔다.
- A7의 Baseline 1이 91.7%까지 나온 것은 경계 근처 표본이 많으면 무작위로도 대부분 뒤집힌다는 뜻이다. 그래서 **같은 미터 거리의 무작위 이동 기준선**이 없으면 "적대적 취약성"과 "경계 근접성"을 구분할 수 없다. 이 기준선은 POI 실험에서 필수다.
- 불확실성 보고는 A5처럼 신뢰구간으로 하거나 A3처럼 시드 표준편차로 한다. 10편 가운데 비율에 대한 이항 신뢰구간이나 군집 부트스트랩을 쓴 논문은 없다.

### Gaps
- A2와 A3의 정확한 분모 표본 수(데이터셋별 공격 대상 건수)는 본문에서 확인하지 못했다.

## Q4. 전이 공격과 직접 공격, 그리고 방어에 대한 적응형 공격은 어떻게 다뤘는가?

### Takeaway
대부분 **직접(white-box) 공격**만 평가한다(A1, A2 NeurIPS판, A3, A5, A6). 전이는 A7, A8, A10, 2311.04503에서 다룬다. **신경망에서 트리로의 전이율은 낮거나 들쭉날쭉하다**(A8: 14–38%). 방어 평가에서는 "같은 공격으로 학습한 모델을 같은 공격으로 평가"하는 경우가 많다. 약한 공격으로만 평가하면 거짓 안도감을 준다는 경고가 A10에 있다.

### Cited Findings
- A1은 각 모델을 자기 자신에 대한 공격으로만 평가하며, NN과 RF 사이 전이는 없다. — [A1](https://ar5iv.labs.arxiv.org/html/2112.01156)
- A1의 제약 증강 방어는 "fe는 원래 정의를 유지해야 한다"는 제약을 Ω에 추가한다. 따라서 공격도 증강된 제약을 만족해야 한다. — [A1](https://ar5iv.labs.arxiv.org/html/2112.01156)
- A2(NeurIPS)는 모든 공격을 대상 모델에 직접 적용하며 전이 실험은 없다. — [A2](https://arxiv.org/html/2406.00775)
- 2311.04503의 A–E 사다리(white-box, 질의 기반, 대리 모델 3종 × 도메인 지식 유무)
  - 표준 학습한 URL·LCLD 모델은 시나리오 E(같은 분포 데이터)까지 포함한 모든 전이에 취약했다.
  - 적대적 학습으로 이를 막았는데, LCLD의 VIME은 예외였다.
  - 도메인 지식이 없으면 전이 공격에 대해 "completely robust"했다.
  - [A2b](https://ar5iv.labs.arxiv.org/html/2311.04503)
- A3: 방어 평가는 CAA로 적대적 학습한 모델을 CAA로 공격하는 방식이다. 저자들은 다른 방어들이 적응형 공격에 효과가 없다고 적었다. — [A3](https://arxiv.org/html/2408.07579)
- A4: CB 학습은 UB 공격자에게 약했다. HomeCredit에서는 CB 학습 후 공격자 효용이 오히려 올라갔다. 방어자와 공격자의 위협 모델이 어긋나는 문제다. — [A4](https://ar5iv.labs.arxiv.org/html/2208.13058)
- A7: FFNN에서 LR과 RF로 전이한 성공률은 불균형 비율에 따라 40–98% 범위로 크게 달랐다. 적대적 학습 모델에 대한 Projected 공격 성공률은 16.5%(거리 20)였다. — [A7](https://ar5iv.labs.arxiv.org/html/1909.10480)
- A8: 신경망 대리 모델에서 GBM, RF, DT로 전이한 비율은 HCDR 35.85–38.29%, ICU 20.40–27.00%, Airbnb 14.42–21.36%였다. — [A8](https://ar5iv.labs.arxiv.org/html/2010.03180)
- A9: 대리 모델 시나리오를 가정했지만 실험은 XGBoost에 직접 공격했다. 전이는 향후 과제다. — [A9](https://ar5iv.labs.arxiv.org/html/2101.08030)
- A10
  - 기존 모델은 FM을 공격하는 좋은 대리 모델이고, FM은 트리 모델을 공격하는 효과적인 대리 모델이었다(Table II).
  - context가 같은지에 따라 FM 사이의 전이가 크게 달랐다(Table III: 46.0 / 32.6 / 9.2).
  - AICL과 AFT 방어는 CAPGD와 CAA로 평가했다.
  - CAPGD만 쓰는 약한 공격은 "false sense of security"를 줄 수 있다고 경고한다.
  - [A10](https://arxiv.org/html/2506.02978)

### Inferences
- 과거 설계에는 한계가 있었다. "MLP 대리 모델로 만든 공격을 TabPFN과 트리에 전이"한 것은 2311.04503 기준으로 시나리오 C에 해당한다. 이 결과만으로는 대상 모델의 강건성을 과대평가할 수 있다. A8에서 대리 모델 94–99% 성공이 전이 후 14–38%로 떨어진 것이 그 예다.
- 새 설계는 모델마다 다음과 같이 공격한다.
  - TabPFN과 MLP: 직접 gradient 공격.
  - 트리: 직접 탐색 공격(MOEVA류), 범주형은 전수 열거.
  - 전이 행렬(A10 Table II 형식)은 보조 결과로만 쓴다.
- 탐지기나 방어를 넣는다면, 방어 구성요소까지 목적함수에 넣은 적응형 공격으로 평가해야 한다. 약한 공격으로만 평가하지 말라는 A10의 경고와, 위협 모델이 어긋나면 방어가 역효과를 낸다는 A4의 결과가 근거다.

### Gaps
- 이번 10편 가운데 탐지기 기반 방어를 적응형으로 평가한 사례는 없다. 해당 근거는 다른 장(일반 적대적 평가 방법론)에서 보충해야 한다.

## Q5. 어떤 그림·표가 표준이었는가?

### Takeaway
반복해서 나오는 형식은 다음과 같다.
1. **예산과 반복 수별 robust accuracy 곡선** (ε, gradient 반복 수, 탐색 반복 수 세 축)
2. **공격 × 모델 × 데이터셋 robust accuracy 표**(실행 시간 포함)
3. **제약 만족 또는 유효성 표** (C / M / C&M, 제약별 만족률, 비현실적 값 비율)
4. **제약을 반영한 평가와 반영하지 않은 평가의 비교**
5. **전이 행렬**
6. **공격 간 Venn diagram**
7. **데이터셋, 제약, 변경 불가 특징 속성표**

### Cited Findings
- **예산 곡선**
  - A1 Fig. 2: LCLD에서 ε별 C&M.
  - A2 Fig. 3, Fig. 5 / Table 8.
  - A3 Fig. 4, Figs. 7–10.
  - A10 Fig. 1, Fig. 5.
  - [A1](https://ar5iv.labs.arxiv.org/html/2112.01156), [A2](https://arxiv.org/html/2406.00775), [A3](https://arxiv.org/html/2408.07579), [A10](https://arxiv.org/html/2506.02978)
- **반복 수와 세대 수 민감도**
  - A1 Table 5–6, Fig. 1.
  - A2 Fig. 6–7 / Table 9–10.
  - A3 Fig. 4(b)(c).
  - A10 Fig. 2–3.
  - [A1](https://ar5iv.labs.arxiv.org/html/2112.01156), [A2](https://arxiv.org/html/2406.00775), [A3](https://arxiv.org/html/2408.07579), [A10](https://arxiv.org/html/2506.02978)
- **공격 × 모델 robust accuracy와 실행 시간**
  - A2 Table 2–3.
  - 2311.04503 Table 4–5.
  - A3 Table 3.
  - A10 Table I.
  - A5 Table 2(SR과 시간), Fig. 2(SR과 시간의 trade-off).
  - [A2](https://arxiv.org/html/2406.00775), [A2b](https://ar5iv.labs.arxiv.org/html/2311.04503), [A3](https://arxiv.org/html/2408.07579), [A10](https://arxiv.org/html/2506.02978), [A5](https://ar5iv.labs.arxiv.org/html/2210.09364)
- **제약 만족과 유효성**
  - A1 Table 2 (C / M / C&M).
  - 2311.04503 Table 9 (제약별 만족률).
  - A9 Table 3–5 (비현실적 값 비율, 바뀐 확인 필드 수, 바뀐 편집 불가 필드 수).
  - A7 Table 2 (C&W가 만든 실행 불가능 예시).
  - [A1](https://ar5iv.labs.arxiv.org/html/2112.01156), [A2b](https://ar5iv.labs.arxiv.org/html/2311.04503), [A9](https://ar5iv.labs.arxiv.org/html/2101.08030), [A7](https://ar5iv.labs.arxiv.org/html/1909.10480)
- **제약 반영과 미반영 비교**
  - A3 Fig. 3 (ADV+CTR과 ADV 산점도), Table 10 (상관).
  - 2311.04503 Fig. 4 (도메인 지식 유무).
  - [A3](https://arxiv.org/html/2408.07579), [A2b](https://ar5iv.labs.arxiv.org/html/2311.04503)
- **정상 성능과 강건성 비교**: A3 Fig. 2 (ID와 robust 산점도). — [A3](https://arxiv.org/html/2408.07579)
- **전이**
  - A10 Table II–III.
  - A8 Table 4.
  - A7 Table 16–17.
  - 2311.04503 Table 7 (순위).
  - [A10](https://arxiv.org/html/2506.02978), [A8](https://ar5iv.labs.arxiv.org/html/2010.03180), [A7](https://ar5iv.labs.arxiv.org/html/1909.10480), [A2b](https://ar5iv.labs.arxiv.org/html/2311.04503)
- **공격 간 상보성**: A2 Fig. 1–2 (Venn), Fig. 4 (ablation 히트맵). — [A2](https://arxiv.org/html/2406.00775)
- **공격받은 상태의 ROC와 AUC**: A7 Fig. 4(b), 6(b), 7(b). — [A7](https://ar5iv.labs.arxiv.org/html/1909.10480)
- **섭동 크기와 데이터 고유 거리 비교**
  - A6 Fig. 2, Table 1 (MD_O).
  - A7 Table 9·13 (학습 데이터 노름 대 섭동 노름).
  - A8 Fig. 2 (ℓ0 히스토그램).
  - [A6](https://ar5iv.labs.arxiv.org/html/1911.03274), [A7](https://ar5iv.labs.arxiv.org/html/1909.10480), [A8](https://ar5iv.labs.arxiv.org/html/2010.03180)
- **비용과 효용 곡선**: A4 Figs. 2–4, 9. — [A4](https://ar5iv.labs.arxiv.org/html/2208.13058)
- **데이터와 제약 속성표**
  - A2 Table 5.
  - A3 Table 2·4.
  - A8 Table 1.
  - A7 Table 3–4 (의존성 유형).
  - [A2](https://arxiv.org/html/2406.00775), [A3](https://arxiv.org/html/2408.07579), [A8](https://ar5iv.labs.arxiv.org/html/2010.03180), [A7](https://ar5iv.labs.arxiv.org/html/1909.10480)

### Inferences
- **POI 본문 최소 세트 제안 [추론]**
  1. 특징 정책과 제약표: 좌표 범위, 레이블 보존 규칙, 계층 유효성, 미터 예산 정의. A3 Table 2와 A7 Table 3–4 형식.
  2. 미터 예산별 robust accuracy 곡선: 모델별로 그리고, 같은 거리의 무작위 이동 기준선을 겹친다. A1 Fig. 2, A3 Fig. 4, A7 Baseline.
  3. 공격 × 모델 robust accuracy와 실행 시간 표. A2 Table 3 형식.
  4. 유효성 분해표: C / M / C&M, 비현실적 값 비율, 정답 레이블 변경 비율. A1 Table 2와 A9 Table 3–5 형식.
  5. 반복 수 수렴 확인. A1 Table 5, A2 Fig. 6–7 형식.
  6. 직접 공격과 전이 공격 행렬. A10 Table II 형식.
- **부록 후보**: Venn diagram(A2 Fig. 1–2), ID–robust 산점도(A3 Fig. 2), 실제 이동 거리와 최근접 POI 거리 비교(A6 Fig. 2 형식), ℓ0 히스토그램(A8 Fig. 2 형식).

### Gaps
- 그림 이미지를 직접 보지 않았기 때문에 축 범위, 오차 막대 유무, 범례 구성 같은 시각 형식의 세부는 미확인이다.
