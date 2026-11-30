# D. 평가 방법론·보고 표준: 강건성 평가, 누수·테스트 격리, Table One, 통계적 비교 (사례 D1–D10)

작성일 2026-11-26. 1차 문헌 10건(D1–D10)을 직접 읽어 정리했다. 원문은 arXiv HTML(ar5iv), 공식 proceedings, PMC/Europe PMC로 확인했다. 단, 모든 본문 추출은 WebFetch가 HTML을 요약한 결과이므로 그림·표 번호와 수치는 **읽은 판본 기준**이다. 판본마다 번호가 다를 수 있어 사례마다 판본을 밝혔다. 직접 보지 못한 그림·표·세부 사항은 `미확인`으로 표시했다. 사례 배치는 D1–D6이 핵심 질문 1(강건성 평가 프로토콜), D7–D8이 질문 2(누수·테스트 격리), D9가 질문 3(Table One), D10이 질문 4(시드·지역 간 비교)다. 이전 메모(`restart/opus_literature_result_20261105.json`)는 단서로만 쓰고 모든 항목을 다시 검증했다.

## 질문 1. 강건성·방어 논문이 갖춰야 할 최소 평가 프로토콜은 무엇인가 (위협 모델, 적응형 공격, 무제한 예산 → 0% 정확도 같은 sanity check, 무작위 노이즈 기준선, 예산별 곡선)

### Takeaway
D1–D6은 모두 같은 결론에 이른다. 신뢰할 만한 강건성 주장에는 네 가지가 필요하다.
- 공격자의 목표·지식·능력과 문제공간 제약을 명시한 위협 모델
- 방어 전체(전처리·탐지기·기각 포함)를 겨냥한 적응형 공격과, 서로 다른 계열의 공격 앙상블
- 예산–성공률 곡선(무제한 예산에서 성공률 100%까지)과 단조성·수렴·무작위 탐색 기준선 같은 sanity check
- 공격별·예시별 최악값 보고와 코드·하이퍼파라미터 공개

정형(tabular) 데이터나 보안 도메인에서는 여기에 두 가지가 더 붙는다. ℓp 예산 대신 공격자 비용과 문제공간 제약(변환 가능성, 의미 보존, 그럴듯함, 전처리 강건성)으로 위협 모델을 정의해야 한다(D5, D6).

### Cited Findings

#### D1. Carlini et al., "On Evaluating Adversarial Robustness" (arXiv 1902.06705, 2019)
- **서지:** Nicholas Carlini, Anish Athalye, Nicolas Papernot, Wieland Brendel, Jonas Rauber, Dimitris Tsipras, Ian Goodfellow, Aleksander Madry, Alexey Kurakin. arXiv 프리프린트이며 v2(2019-02-20)가 최신이다. 동료심사 학회 게재 정보는 없고, 페이지에 "Living document"로 표기돼 있다. — [arXiv abs](https://arxiv.org/abs/1902.06705)
- **성격:** 방어 평가의 방법론적 토대와 모범 사례를 정리한 가이드라인이다. 방어 연구자·독자·심사자가 흔한 함정을 피하도록 돕는 것이 목적이다. — [arXiv abs](https://arxiv.org/abs/1902.06705)
- **위협 모델(§2.2):** 위협 모델은 "an integral component of the defense itself"로 규정된다. 목표(§2.2.1: 비표적 오분류, source→target, 표적), 능력(§2.2.2: 거리 𝒟와 ε 경계), 지식(§2.2.3: 방어 내부를 완전히 안다고 가정하는 Kerckhoffs 원칙)을 명시해야 한다. §2.2.2는 악성코드 같은 도메인에서는 "restricting adversarial perturbations to be small may not always be important"라고 적는다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.06705)
- **체크리스트 §3.1 "Common Severe Flaws":**
  - 체크리스트를 기계적으로 따르지 말 것(§3).
  - 목표·지식·능력을 포함한 정밀한 위협 모델을 제시하고 ℓp 경계를 정당화할 것(§2.2).
  - 강건성의 상한을 주는 end-to-end 적응형 공격을 쓰고, 필요하면 손실함수를 바꿀 것(§2.5).
  - 해당 위협 모델에서 가장 강한 공격에 집중할 것(§4.3).
  - 사전학습 모델과 소스코드를 한 줄 분류 스크립트와 함께 공개할 것(§2.6).
  - clean accuracy를 보고하고, **판정을 보류(abstain)하거나 입력을 기각(reject)하는 방어는 ROC 곡선을 생성할 것(§4.2)**.
  - 공격 성공에 대한 기본 sanity test를 할 것(§5.2).
  - **성공률 100%에 도달하는 공격 성공률–예산 곡선을 그릴 것(§5.3)**.
  - 적응형 공격이 다른 공격보다 강한지 확인할 것(§5.4).
  - 모든 공격과 하이퍼파라미터를 기술할 것(§5.7).
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.06705)
- **체크리스트 §3.2 "Common Pitfalls":**
  - 서로 거의 같지 않은 다양한 공격을 쓸 것(§4.3).
  - 경사 없는(gradient-free) 공격과 hard-label 공격을 최소 하나씩 쓸 것(§4.4).
  - 비슷한 대리 모델로 전이성 분석을 할 것(§4.5).
  - 무작위성에 대해 앙상블을 하고, 무작위성을 고정해도 공격이 통하는지 확인할 것(§4.6).
  - 미분 불가능한 구성요소에는 BPDA 등을 적용할 것(§4.7).
  - 공격 수렴을 확인할 것(§4.8).
  - 공격 하이퍼파라미터를 탐색하고 보고할 것(§4.9).
  - 선행연구와 비교하되 그 선행연구가 이미 깨지지 않았는지 확인할 것(§5.1).
  - 범용 방어는 회전·손상·노이즈 같은 더 넓은 강건성도 시험할 것(§4.10).
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.06705)
- **체크리스트 §3.3 "Special-Case Pitfalls":**
  - 증명 가능한(provable) 접근을 검토할 것(§4.1).
  - brute-force 무작위 탐색을 해 볼 것(§4.11).
  - 표적·비표적 공격을 모두 쓸 것(§4.12).
  - 방어가 없는 유사 모델을 공격하고 ablation을 할 것(§4.13).
  - 새 공격은 이미 깨진 방어나 합성으로 만든 취약 모델에서 검증할 것(§4.14).
  - 비이미지 도메인을 고려할 것(§5.5).
  - **예시별(per-example) 공격 성공률을 보고할 것(§5.6)**.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.06705)
- **Sanity check 원문:**
  - §5.3: "With unbounded distortion, any attack should eventually reach 100% success." 곡선의 x축은 모델 정확도가 0%가 될 때까지 늘려야 한다.
  - §5.2: 예산을 늘리면 성공률이 엄격히 증가해야 하고, 감소하면 공격에 결함이 있다는 뜻이다. 반복 공격은 단일 스텝 공격보다 엄격히 우월해야 한다.
  - §4.8: 반복 수를 두 배로 늘려도 성공률이 오르지 않아야 한다(정체 확인).
  - §4.11 / §3.3: 체크리스트는 무작위 노이즈 "10,000+"개를 시도하라고 한다. 본문은 약 100개 사례에 대해 "a few hundred thousand random samples"로 검증하라고 하며, 무작위 공격은 white-box 공격보다 덜 성공해야 한다.
  - §4.9: 무작위 시작점을 최소 10개 쓸 것.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.06705)
- **보고 방식(§5.6):** 가장 좋은 공격 하나의 평균이 아니라 **"예시마다 가장 좋은 공격"의 평균**을 보고해, 공격 간 cherry-picking을 막는다. 무제한 공격에서는 평균·중앙값 거리가 가장 유용하다(§5.3). — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.06705)
- **근거 유형:** 감사한 논문 수나 효과크기를 제시하는 실증 연구가 아니라 처방형 가이드라인이다. 추출한 본문에서 특정 그림·표 번호는 확인되지 않았다(그림·표: 미확인). 추출한 본문에는 신뢰구간이나 테스트셋 재사용에 대한 논의가 없었다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.06705)

#### D2. Tramèr, Carlini, Brendel, Madry, "On Adaptive Attacks to Adversarial Example Defenses" (NeurIPS 2020)
- **서지:** Florian Tramèr, Nicholas Carlini, Wieland Brendel, Aleksander Madry. Advances in Neural Information Processing Systems 33 (NeurIPS 2020). — [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2020/hash/11f38f8ecd71867b42433548d1078e38-Abstract.html)
- **연구 내용:** 적응형 평가를 거쳤다고 주장한 방어 **13개**(ICLR·ICML·NeurIPS 게재작)를 모두 우회했다. 결론: "adaptive attacks cannot be automated and always require careful and appropriate tuning to a given defense." — [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2020/hash/11f38f8ecd71867b42433548d1078e38-Abstract.html)
- **선정 기준:** 방어마다 서로 다른 개념을 보여 주도록 골랐고, 같은 아이디어를 공유하는 방어는 하나만 택했다. 저자들은 결과를 cherry-pick하지 않았다고 밝힌다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2002.08347)
- **원칙(주제) 목록:**
  - T0 "Strive for simplicity"(메타 주제)
  - T1 "Attack (a function close to) the full defense"
  - T2 "Identify and target important defense parts"
  - T3 "Adapt the objective to simplify the attack"
  - T4 "Ensure the loss function is consistent"
  - T5 "Optimize the loss function with different methods"
  - T6 "Use a strong adaptive attack for adversarial training"
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2002.08347)
- **탐지형 방어 사례:**
  - §6 "The Odds are Odd": 주장한 탐지율은 71.4%였다. 다른 클래스의 정상 예시 logit을 맞추는 feature-level 손실로 공격하자 탐지율이 17%(노이즈원 1개), 10%(노이즈원 10개)로 떨어졌고, 여기에 EOT를 더하자 0%가 됐다.
  - §7 생성형 분류기: KL 기반 탐지기와 분류기를 결합한 시스템을 feature adversary가 CIFAR-10에서 99% 우회했다.
  - §3(T3): feature adversary는 많은 탐지 기반 방어에 효과적이다.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2002.08347)
- **점검·보고 권고:**
  - 손실함수가 공격 성공의 대리지표로서 일관적인지 확인할 것(T4).
  - 무제한 공격의 성공률은 항상 100%여야 하므로 대신 중앙값 왜곡을 보고할 것(§13).
  - 왜곡–정확도 그림으로 gradient masking을 드러낼 것(§5).
  - 수렴을 확인하고 무작위 시작 공격은 반복할 것(§11).
  - 적응형 공격은 oblivious 공격보다 상당히 강해야 하며, 그렇지 않으면 공격 설계가 부적절할 가능성이 높다(§14, 일부만 확인).
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2002.08347)
- **확인한 그림·표:** Table 1(방어별로 해당 주제 표시), Figure 1(k-WTA의 무작위 방향 손실 지형), Algorithm 1(§7 생성형 분류기 절차), 식 (1)(§6 logit-matching 목적함수). 확인한 수치 예: §5 k-WTA는 주장 13.1%/50.0%에서 공격 후 0%/0.16%(ε=8/255). 결론 절은 읽은 범위 밖이라 미확인이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2002.08347)

#### D3. Croce & Hein, "Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks" (ICML 2020), 보조: RobustBench (NeurIPS 2021 D&B)
- **서지:** Francesco Croce, Matthias Hein. Proceedings of the 37th ICML, PMLR 119:2206–2216, 2020. — [PMLR](https://proceedings.mlr.press/v119/croce20b.html)
- **AutoAttack 구성:** APGD-CE(무작위 재시작 없음), APGD-T(표적 DLR 손실, 표적 9개), FAB-T(표적 9개), Square Attack(5,000 query 1회). white-box 공격은 각 100회 반복한다. 예산 관련 선택은 반복 수뿐이고 나머지 하이퍼파라미터는 데이터셋·모델·노름에 걸쳐 고정된다(parameter-free). APGD는 white-box, FAB는 최소 노름, Square는 경사 없는 black-box 무작위 탐색이다. 서로 다른 공격이 서로 다른 점에서 성공하므로 다양성이 도움이 된다고 저자들은 설명한다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.01690)
- **근거(감사 규모):**
  - 초록: 50개가 넘는 모델에 적용했고, "all but one case"에서 원 논문보다 낮은 robust accuracy를 얻었으며 차이는 흔히 10%p를 넘었다. — [PMLR](https://proceedings.mlr.press/v119/croce20b.html)
  - 본문 §6: 35개 방어의 50여 분류기 중 주 표의 49개 모델에서 개선폭이 10%를 넘은 경우가 13건, 30%를 넘은 경우가 8건이었다. 서론에는 "all except two cases"라는 표현도 있어 본문 안에서 서술이 일관되지 않다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.01690)
- **지목한 평가 함정:**
  - 고정 step size는 결과에 강하게 영향을 준다.
  - 반복 수만으로 공격 강도를 판단하면 오해를 낳는다(손실이 일찍 정체됨).
  - CE 손실은 logit 스케일에 불변이 아니어서, 스케일을 키우면 유한 정밀도에서 경사가 사라진다.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.01690)
- **권고 문구:** AutoAttack은 "should become the minimal test for any new defense"이다. 동시에 저자들은 이것이 "the ultimate adversarial attack"이라고 주장하지 않는다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.01690)
- **확인한 그림·표:**
  - Figure 1: 반복 수에 따른 CE 손실과 robust accuracy(PGD와 APGD 비교).
  - Figure 2: logit 재스케일 배수에 따른 0 경사 비율.
  - Table 2: 공격별 robust accuracy, AA, 원 논문 보고값과 그 차이. 예: Zhang & Xu (2020)는 AA 36.45% 대 보고 68.7%, Carmon et al.은 AA 59.53% 대 보고 62.5%.
  - Table 3: 무작위화 방어(5회 실행의 평균과 표준편차).
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.01690)
- **보조 문헌 RobustBench:** Croce, Andriushchenko, Sehwag, Debenedetti, Flammarion, Chiang, Mittal, Hein. NeurIPS 2021 Datasets and Benchmarks Track(arXiv comments 기준).
  - AutoAttack으로 평가를 표준화하고, 허용 모델에 "restrictions (possibly loosened in the future)"를 둔다.
  - 리더보드에 120개 이상, 라이브러리에 80개 이상의 모델이 있다.
  - 위협 모델은 ℓ∞, ℓ2, common corruptions다.
  - 구체적인 제외 규칙(무작위화·미분불가 방어 등)은 초록에서 확인하지 못했다(미확인).
  — [arXiv 2010.09670](https://arxiv.org/abs/2010.09670)

#### D4. Athalye, Carlini, Wagner, "Obfuscated Gradients Give a False Sense of Security" (ICML 2018)
- **서지:** Anish Athalye, Nicholas Carlini, David Wagner. Proceedings of the 35th ICML, PMLR 80:274–283, 2018. — [PMLR](https://proceedings.mlr.press/v80/athalye18a.html)
- **근거(사례 연구):** ICLR 2018에 실린 비인증 white-box 방어 9개 중 7개가 obfuscated gradients에 의존했다. 이 가운데 6개를 완전히, 1개를 부분적으로 우회했으며, 모두 각 논문이 가정한 위협 모델 안에서였다. — [PMLR](https://proceedings.mlr.press/v80/athalye18a.html). 증명 가능한 보안을 주장한 2개와 black-box 보안만 주장한 1개는 대상에서 뺐다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1802.00420)
- **유형과 대응 공격:**
  - shattered gradients(미분 불가능하거나 수치적으로 불안정): BPDA(순전파는 그대로 두고 역전파에서 미분 가능한 근사로 대체)
  - stochastic gradients(시험 시점의 무작위성): EOT(무작위성에 대해 경사를 평균)
  - exploding/vanishing gradients(반복 전개): reparameterization
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/1802.00420)
- **경고 징후(원문 표제):**
  - "One-step attacks perform better than iterative attacks."
  - "Black-box attacks are better than white-box attacks."
  - "Unbounded attacks do not reach 100% success."
  - "Random sampling finds adversarial examples."
  - "Increasing distortion bound does not increase success."
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/1802.00420)
- **권고(§6 Discussion):**
  - (현실적인) 위협 모델을 정의할 것. 최소한 아키텍처와 학습 알고리즘에 대한 지식과 query 접근을 허용해야 하며, 공격자의 계산력을 인위적으로 제한하는 데 반대한다.
  - 구체적이고 검증 가능한 주장을 할 것. 소스코드와 사전학습 모델 공개가 가장 유용한 방법으로 제시된다.
  - 적응형 공격으로 평가할 것. 이미지마다 가장 좋은 공격의 평균을 보고하라는 제안이 있다.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/1802.00420)
- **확인한 그림·표:** Table 1(방어 9개의 데이터셋, 거리 척도, 공격 하 정확도), Figure 1(thermometer encoding의 ℓ∞ 왜곡–정확도 곡선. 캡션에 따르면 적대적 학습만 쓰면 ε=0.031에서 약 50%), Figure 2(부록 B, Defense-GAN 예시 이미지). — [ar5iv](https://ar5iv.labs.arxiv.org/html/1802.00420)

#### D5. Apruzzese et al., "'Real Attackers Don't Compute Gradients': Bridging the Gap Between Adversarial ML Research and Practice" (SaTML 2023)
- **서지:** Giovanni Apruzzese, Hyrum S. Anderson, Savino Dambra, David Freeman, Fabio Pierazzi, Kevin A. Roundy. 2023 IEEE Conference on Secure and Trustworthy Machine Learning (SaTML), pp. 339–364, DOI 10.1109/SaTML54575.2023.00031. — [arXiv abs](https://arxiv.org/abs/2212.14315); [DBLP](https://dblp.org/rec/conf/satml/ApruzzeseADFPR23)
- **성격:** position paper. 실제 사례 연구 3개, 최상위 보안 학회 적대적 ML 논문 분석, 그리고 몇 가지 입장(position)으로 구성된다. arXiv 초록은 입장을 **3개**(정밀한 비용 기반 위협 모델링, 산학 협력, 재현 가능한 연구)로 적는다. — [arXiv abs](https://arxiv.org/abs/2212.14315). 그런데 ar5iv 본문 요약에서는 "Adapt threat models to ML systems", cost-driven assessments, 산학 협력, just culture·재현성의 **4개** 항목이 나왔다. 판본 차이인지 요약 과정의 오류인지는 미확인이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.14315)
- **실제 사례 근거:**
  - Facebook 스팸 탐지는 "four A's of abuse fighting"(Automation, Access, Activity, Application)으로 이루어진 다층 깔때기다. 콘텐츠 분류는 마지막 방어선일 뿐이다.
  - 피싱 웹페이지 탐지(익명 기업): "uncertain" 스크린샷 9,174개 중 약 4,600개를 검토해 회피 페이지 100개를 찾았다. 수법은 자르기, 마스킹, 로고 늘이기, 흐리기, 회사명 변경 같은 저비용 기법이었고 경사 기반 적대적 예시의 흔적은 없었다. Table II에 따르면 가장 흔한 수법은 회사명 스타일(25), 흐린 로고(23), 자르기(20)였다.
  - 2021 피싱 회피 대회: 폐쇄형 ML 탐지기 7개를 4개 팀이 모두 회피했다. query 수는 320~9,982였다. 저자들은 query 수만으로는 공격 비용을 잘못 나타낸다고 주장한다.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.14315)
- **문헌 분석:** 2019–2021년 4대 보안 학회(CCS, USENIX Security, NDSS, IEEE S&P)의 논문 88편을 분석했다. 72%가 공격, 28%가 방어를 다뤘고, 89%가 딥러닝만, 63%가 이미지 데이터를 다뤘다. 악성코드·피싱·침입탐지를 다룬 논문은 5%, 소스코드를 공개한 논문은 51%였다. 27%는 경제성이나 비용을 전혀 언급하지 않았다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.14315)
- **권고:**
  - 시스템의 모든 구성요소에 대해 공격자 관점(목표·지식·능력·전략)을 정의할 것.
  - "box" 용어(white/black-box)를 버리고 접근 수준을 정밀하게 기술할 것.
  - 공격자의 이득 대비 비용(시간·전문성 같은 인적 노력 포함)과 방어자의 비용 대비 위험을 따질 것.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.14315)
- **확인한 그림·표:** Fig. 1(전처리+모델 파이프라인으로서의 ML 시스템), Fig. 3(Facebook 4층 깔때기), Fig. 4(회피 피싱 예시), Fig. 6(공격자·방어자 관점의 비용 기반 위협 모델링), Table I(개방형·폐쇄형 ML 시스템), Table II(회피 전략 빈도), Table III(관찰 10개). 본문에는 ℓp 노름이 비현실적이라는 명시적 문장이 없었다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.14315)

#### D6. Pierazzi et al., "Intriguing Properties of Adversarial ML Attacks in the Problem Space" (IEEE S&P 2020)
- **서지:** Fabio Pierazzi, Feargus Pendlebury, Jacopo Cortellazzi, Lorenzo Cavallaro. 41st IEEE Symposium on Security and Privacy (2020), DOI 10.1109/SP40000.2020.00073. — [S2 Lab 프로젝트 페이지](https://s2lab.cs.ucl.ac.uk/projects/intriguing); [arXiv v1](https://arxiv.org/abs/1911.02142v1)
  - 쪽수는 출처마다 1308–1325와 1332–1349로 달라 미확인이다. — [Royal Holloway](https://pure.royalholloway.ac.uk/en/publications/intriguing-properties-of-adversarial-ml-attacks-in-the-problem-sp/)
  - 확장판은 ACM 저널(2023)에 실렸고 저자는 Cortellazzi, Pendlebury, Arp, Quiring, Pierazzi, Cavallaro다. **아래 본문 세부와 그림·표 번호는 ar5iv에 올라온 확장판 기준이다.** — [ar5iv (확장판)](https://ar5iv.labs.arxiv.org/html/1911.02142)
- **문제공간 제약 Γ = {𝒯, Υ, Π, Λ}:**
  - 𝒯 available transformations: 공격자가 실제로 할 수 있는 수정(예: 코드 추가는 가능하고 삭제는 불가)
  - Υ preserved semantics: 수정 후에도 원래 동작이 유지되는지 검사(일반적으로 결정 불가능하므로 테스트로 확인)
  - Π plausibility: 수정된 객체가 문제공간 분포의 정상 구성원처럼 보이는지(자동화가 어려움)
  - Λ robustness to preprocessing: 비 ML 전처리(죽은 코드 제거 등)를 거쳐도 공격이 살아남는지
  — [ar5iv (확장판)](https://ar5iv.labs.arxiv.org/html/1911.02142)
- **핵심 개념:**
  - feature space와 problem space를 구분하고, 특징 벡터를 실제 객체로 되돌리기 어렵다는 inverse feature-mapping 문제를 제기한다.
  - side-effect features: 제약을 만족시키느라 덩달아 바뀌는 특징이며, 분류 점수를 어느 쪽으로든 움직일 수 있다.
  - 필요조건(Theorem 1: feature-space 공격이 존재해야 함)과 충분조건(Theorem 2)을 제시한다.
  — [ar5iv (확장판)](https://ar5iv.labs.arxiv.org/html/1911.02142)
- **근거(Android 평가):** arXiv v1 초록은 2017–2018년 앱 17만 개로 DREBIN과 Sec-SVM을 회피했고 앱 하나당 평균 몇 분이 걸렸다고 적는다. — [arXiv v1](https://arxiv.org/abs/1911.02142v1). 확장판 본문은 2016-01~2018-12의 약 15만 개(goodware 135,708, malware 15,765)와, 생성에 성공한 앱에서 오분류율 100.0%를 보고한다. 데이터 규모가 판본마다 다르다. — [ar5iv (확장판)](https://ar5iv.labs.arxiv.org/html/1911.02142)
- **확인한 그림·표(확장판):** Figure 1(feature-space 공격 벡터를 실현 가능한 문제공간으로 투영하면서 side-effect features가 생기는 모습), Figure 2(공격 없는 AUROC), Figure 3(회피 악성코드와 정상 앱의 통계 분포, IQR과 3σ 음영), Table 1(도메인별 문제공간 공격의 제약 충족 여부와 위협 모델 ZK/LK/PK, 탐색 전략). S&P 2020 판의 번호는 미확인이다. — [ar5iv (확장판)](https://ar5iv.labs.arxiv.org/html/1911.02142)

### Inferences
- **D1 → POI 필수 단계:**
  - (a) **위협 모델 표**를 둔다. 공격자 목표(비표적 지역 오분류 또는 특정 지역 쌍), 지식(모델·탐지기·기각 임계값 공개 가정), 능력(좌표 이동 거리, 범주 코드 변경 개수와 허용 도메인)을 적는다.
  - (b) **예산–성공률 곡선**을 그린다. x축은 미터 단위 이동 거리이고, 무제한 예산에서 성공률 100%(정확도 0%)에 도달하는 데까지 늘린다.
  - (c) **같은 예산의 무작위 이동 기준선**을 둔다. 예시당 10,000개 이상을 시도한다.
  - (d) 반복 수를 두 배로 늘린 수렴 확인과 무작위 시작점 10개 이상을 쓴다.
  - (e) 예시별로 여러 공격 중 최악값을 집계해 보고한다.
  - (f) 공격 하이퍼파라미터 표를 만든다.
  - (g) 탐지기와 선택적 분류처럼 판정을 보류하는 장치는 clean accuracy와 함께 **ROC 또는 기각률–정확도 곡선**으로 보고한다(§4.2를 선택적 분류에 그대로 적용).
- **D4 → 트리 모델의 경사 문제:** DT/RF/XGBoost/LightGBM/CatBoost의 출력은 입력에 대해 계단형이다. 경사가 거의 어디서나 0이거나 정의되지 않으므로 사실상 "shattered gradients"와 같은 상황이다(추론). 따라서 경사 기반 공격이 실패한 것을 강건성의 근거로 삼아서는 안 된다. 경사 없는 공격, decision-based 공격, 대리 모델을 쓴 BPDA식 공격이 필수다. 탐지기나 전처리에 무작위성이 있으면 EOT도 필요하다.
- **경고 징후 자동 점검표:** D4의 다섯 징후를 자동 점검표로 만들어 모든 모델×공격 조합에 PASS/FAIL로 붙인다. 이것을 공격 단계의 표준 산출물로 삼는다(추론).
- **D2 → 탐지기 평가 프로토콜:**
  - 탐지기 효과를 주장하려면 **분류기와 탐지기를 함께 겨냥한 적응형 공격**(T1)이 필요하다. 목적함수는 "오분류 + 탐지 점수가 고정 FPR 임계값 아래"로 둔다(T3, feature-level). 이 결과를 비적응형(oblivious) 공격 결과와 나란히 보고한다.
  - 적응형 결과가 비적응형보다 크게 나쁘지 않으면 공격 설계부터 의심한다(§14).
  - 같은 원리를 선택적 분류에도 적용한다. 공격 목적함수가 "기각되지 않으면서 오분류"를 겨냥하는 변형이 필요하다(추론).
- **D3 → 공격 앙상블 구성:** AutoAttack 자체는 ℓp-ball과 미분 가능한 신경망을 전제한다. 그래서 정형 데이터와 트리 모델에는 그대로 적용할 수 없다(추론). 다만 다음 원칙은 이식할 수 있다.
  - 계열이 다른 공격을 앙상블한다(경사 기반, 최소 노름, 경사 없는 무작위 탐색).
  - 설정을 사전에 고정해 튜닝 편향을 없앤다(parameter-free).
  - Table 2 형식, 즉 공격별 열 + 앙상블(예시별 최악) 열 + 사전 보고값 대비 차이를 쓴다.
  - Square Attack식 score 기반 무작위 탐색은 TabPFN과 트리 모델 모두에 적용할 수 있는 후보다. 이것이 정형 데이터의 제약 공격에 맞는지는 별도로 확인해야 한다.
- **D5·D6 → 정형 데이터 위협 모델:**
  - 좌표와 계층 범주 코드에 대해 𝒯(어떤 특징을 바꿀 수 있는가, 범위), Υ(의미 보존), Π(그럴듯함: 계층 코드의 상하위 일관성, 실제로 존재하는 코드 조합인지), Λ(전처리 후에도 살아남는지)를 **특징 정책 표**로 명시한다.
  - 의미 보존(Υ)의 정형 데이터 버전으로 **정답 레이블 오라클 점검**이 필요하다(추론). 좌표를 옮겨 실제 행정 경계를 넘으면 정답 지역 자체가 바뀐다. 이 경우 "공격 성공"은 실제로는 정답 예측이다. 따라서 공식 경계 기반의 정답 판정으로 (정답 불변, 예측 변경)인 경우만 성공으로 센다.
  - 범주 코드를 바꿀 때 상하위 코드가 함께 바뀌는 것은 side-effect features에 해당한다. 공격 산출물에 실제로 바뀐 특징 목록을 남긴다.
  - D5에 따라 공격 예산은 "누가 왜 POI 위치나 코드를 조작하는가"라는 비용 서술(이동 거리, 변경한 코드 수)로 정당화한다. 최상위 비교군에는 경사 없는 저비용 공격(무작위 이동, 코드 교체)을 반드시 넣는다.
  - 탐지기, 선택적 기각, 전처리까지 포함한 **전체 파이프라인**을 "ML 시스템"으로 보고 공격한다.

### Gaps
- D1의 그림 유무와 번호: 추출 본문에서 확인하지 못했다(미확인).
- D2의 결론 절과 일부 후반부(§14 이후): 읽기 범위 밖이었다.
- D3 본문의 "all but one" 대 "all except two" 불일치: PDF 원문 대조가 필요하다.
- RobustBench의 허용 모델 제한 규칙: 본문을 열람하지 않았다(미확인).
- D5의 입장 개수(초록 3개 대 본문 요약 4개): 판본 확인이 필요하다.
- D6 S&P 2020 판의 그림·표 번호와 쪽수: 미확인.
- 이 6편 중 어느 것도 **정형 데이터·트리 모델에서의 적응형 공격 절차**나 **탐지기 평가 시 신뢰구간 산출법**을 구체적으로 다루지 않는다. 정형 데이터 전용 문헌(예: TabularBench, CAA)은 이 사례군의 범위 밖이라 이번에 검증하지 않았다.

## 질문 2. 테스트셋이 이미 노출된 경우 테스트 격리와 누수를 어떻게 다루고 공개해야 하는가

### Takeaway
두 문헌은 같은 처방을 준다. 데이터는 일찍 분할하고, 테스트는 최종 평가 전까지 격리하며, 모델·임계값 선택은 별도의 검증셋에서만 한다. 테스트가 이미 특징·파라미터·알고리즘 선택에 쓰였다면 "test snooping"(Arp P3)이다. 이는 누수 분류 L1 "Lack of clean separation"(Kapoor·Narayanan)에 해당하므로 결과의 일반화 주장을 깎고 명시적으로 공개해야 한다. Kapoor·Narayanan의 사례에서는 누수를 고친 뒤 복잡한 모델의 우위가 사라졌다. 두 논문 모두 함정이 실제 논문 본문에서 거의 논의되지 않는다는 점을 보여 준다.

### Cited Findings

#### D7. Arp et al., "Dos and Don'ts of Machine Learning in Computer Security" (USENIX Security 2022)
- **서지:** Daniel Arp, Erwin Quiring, Feargus Pendlebury, Alexander Warnecke, Fabio Pierazzi, Christian Wressnegger, Lorenzo Cavallaro, Konrad Rieck. arXiv 2010.09470 표기 기준 "to appear at USENIX Security Symposium 2022"이다. 공식 proceedings의 쪽수는 미확인이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2010.09470)
- **함정 10개(단계별):**
  - 데이터 수집: P1 "Sampling Bias", P2 "Label Inaccuracy"
  - 설계·학습: P3 "Data Snooping", P4 "Spurious Correlations", P5 "Biased Parameter Selection"
  - 성능 평가: P6 "Inappropriate Baseline", P7 "Inappropriate Performance Measures", P8 "Base Rate Fallacy"
  - 배치·운영: P9 "Lab-Only Evaluation", P10 "Inappropriate Threat Model"
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2010.09470)
- **P3 Data Snooping의 하위 유형:**
  - test snooping: 최종 평가 전에 테스트셋을 써서 특징·파라미터·알고리즘을 고른 경우
  - temporal snooping: 시간 의존성을 무시하고 과거와 현재 표본을 섞은 경우
  - selective snooping: 학습 시점에 없던 정보로 데이터를 정제한 경우(예: 전체 데이터 기준 이상치 제거)

  권고는 일찍 분할하고, 테스트 데이터를 최종 평가 전까지 격리하고, 시간 순서를 지키고, 잘 알려진 데이터셋을 최근 데이터로 보완하라는 것이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2010.09470)
- **다른 함정의 권고:**
  - P5: 모델 선택과 임계값 보정에는 별도 검증셋을 쓴다.
  - P2: 불확실한 표본을 테스트셋에서 빼지 않는다.
  - P6: 단순하고 잘 이해된 모델, AutoML, 비학습(non-learning) 기준선을 넣는다.
  - P8: precision·recall·PR 곡선, MCC를 쓰고, ROC/AUC는 다룰 만한 낮은 FPR 구간으로 한정하며, 위양성을 음성의 기저율과 연관 지어 해석한다.
  - P10: 위협 모델을 정밀하게 정의하고 적응형 공격자를 가정하며, 적대적 평가를 필수로 본다.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2010.09470)
- **근거(유병률 조사):**
  - 대상은 최근 10년간 4대 보안 학회(CCS, S&P, USENIX Security, NDSS) 논문 30편이다. 연구자 6명이 편당 2명씩 독립 평가하고 불일치는 3번째 평가자가 판정했다. 분쟁 해소 전 Krippendorff's α는 0.83이었다.
  - 표본 편향은 약 90%, data snooping은 약 73%의 논문에서 적어도 부분적으로 나타났다. 부적절한 위협 모델, lab-only 평가, 부적절한 지표는 각각 50% 이상이었다.
  - 추출 본문 문구는 "every paper is affected by at least three pitfalls"이다. 함정 사례 중 본문에서 논의된 것은 약 22%에 그쳤다.
  - 저자 135명에게 연락해 49명(36%)이 응답했고, 30편 중 13편을 포괄했다.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2010.09470)
- **근거(영향 분석 사례):**
  - 모바일 악성코드: 출처가 섞인 데이터셋에서 recall이 Drebin 12.2%, Opseqs 16.9% 하락했다(Table 1).
  - 취약점 탐지: 3-gram SVM이 FPR 2.9%에서 TPR 0.963으로 VulDeePecker(0.818)를 앞섰다(Table 4).
  - 저자 판별: 템플릿 코드를 제거하자 정확도가 48% 하락했다(Figure 7).
  - 침입 탐지: 단순 boxplot 기준선이 Kitsune과 맞먹었고, FPR 0.001에서 TPR 0.996 대 0.882였다(Table 5).
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2010.09470)
- **확인한 그림·표(arXiv/ar5iv 판):** Figure 1(워크플로 전반의 함정), Figure 2(1:100 불균형 데이터의 ROC 대 PR. ROC는 좋아 보여도 precision은 낮음), Figure 3(논문 30편별 함정 누적 막대), Tables 1–5(위 사례). USENIX 출판본의 번호는 미확인이다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2010.09470)

#### D8. Kapoor & Narayanan, "Leakage and the Reproducibility Crisis in Machine-Learning-based Science" (Patterns 2023), 보조: REFORMS (Science Advances 2024)
- **서지:** Sayash Kapoor, Arvind Narayanan. *Patterns* 4(9):100804, 2023(온라인 2023-08-04), DOI 10.1016/j.patter.2023.100804. — [Europe PMC 전문(PMC10499856)](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10499856/fullTextXML)
- **근거 규모(판본별):**
  - 출판본: 17개 분야에서 함정을 보고한 논문 22편을 조사했고, 영향받은 논문은 294편이다. — [Europe PMC 전문](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10499856/fullTextXML)
  - arXiv v1(2022): 20편, 17개 분야, 329편. — [arXiv 2207.07048](https://arxiv.org/abs/2207.07048)
  - 출판본 수치를 인용해야 한다.
- **누수 분류(출판본 원문):**
  - [L1] "Lack of clean separation of training and test dataset"
    - [L1.1] "No test set"
    - [L1.2] "Pre-processing on training and test set"
    - [L1.3] "Feature selection on training and test set"
    - [L1.4] "Duplicates in datasets"
  - [L2] "Model uses features that are not legitimate"
  - [L3] "Test set is not drawn from the distribution of scientific interest"
    - [L3.1] "Temporal leakage"
    - [L3.2] "Nonindependence between training and test samples"
    - [L3.3] "Sampling bias in test distribution"

  말단 유형은 모두 8개다. — [Europe PMC 전문](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10499856/fullTextXML)
- **model info sheet:** 질문 21개로 세 가지 논증을 이끌어 낸다. (1) 학습/테스트가 모든 단계에서 깨끗하게 분리됐는가(L1), (2) 각 특징이 정당한가(L2), (3) 테스트셋이 관심 분포에서 뽑혔는가(L3). 개별 질문은 보충자료 S4에 있어 미확인이다. — [Europe PMC 전문](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10499856/fullTextXML)
- **근거(내전 예측 재현 사례):**
  - 체계적 검색으로 124편을 찾고, train-test 분할을 쓰며 코드와 데이터를 모두 공유한 12편으로 좁혔다.
  - 오류는 12편 중 4편에서 나왔다. 정확히 "복잡한 ML이 로지스틱 회귀보다 낫다"고 주장한 4편이었다.
  - 교정하자 복잡한 모델의 우위가 사라졌다. 예외인 Wang은 AUC 격차가 0.14에서 0.01로 줄었다.
  - 원인은 각기 달랐다. Muchlinski et al.은 학습·테스트를 함께 대치(imputation)했고, Kaufman et al.은 타깃의 대리변수를 썼다.
  — [Europe PMC 전문](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10499856/fullTextXML)
- **불확실성 관련 근거:**
  - 12편 중 9편이 분류기 비교에 유의성 검정이나 불확실성 정량화를 쓰지 않았다.
  - Blair & Sambanis는 테스트셋의 내전 발발 사례가 11건뿐이었다. AUC 0.85의 95% bootstrap CI는 0.66–0.95였고, 기준 모델 대비 우위는 유의하지 않았다(단측 p 0.14–0.34). 다중비교 보정도 하지 않았다.
  — [Europe PMC 전문](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10499856/fullTextXML)
- **확인한 그림·표(출판본):** Figure 1(22편 조사표와 누수 유형), Figure 2(정치학 "civil war"+"machine learning" 논문 수 급증), Figure 3(내전 논문의 보고값 대 교정값). arXiv v1에서는 조사표가 Table 1이고 보고값 대 교정값이 Figure 1로, 번호가 다르다. — [Europe PMC 전문](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10499856/fullTextXML); [ar5iv v1](https://ar5iv.labs.arxiv.org/html/2207.07048)
- **테스트 재사용:** 출판본 추출 범위에는 "모델 선택에 테스트셋을 반복 사용"하는 상황을 직접 다룬 문장이 없었다. 테스트가 전처리·특징 선택·모델링의 어느 단계와도 상호작용하지 않아야 한다는 L1 원칙으로만 다뤄진다. — [Europe PMC 전문](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10499856/fullTextXML)
- **보조 문헌 REFORMS:** Kapoor et al. (19명), "REFORMS: Consensus-based Recommendations for Machine-learning-based Science", *Science Advances* 10(18):eadk3452, 2024. — [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361)
  - 8개 모듈, 32개 항목과 항목별 지침으로 구성되며, 5개 분야 연구자 19명의 합의로 만들었다. — [arXiv 2308.07832](https://arxiv.org/abs/2308.07832); [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361)
  - 확인한 모듈명은 Study goals, Computational reproducibility, Data quality뿐이고 나머지 5개는 미확인이다.
  - 엄격히 일괄 적용하기보다 저자·심사자가 관련 항목을 판단해 쓰도록 권한다. — [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361)

### Inferences
- **노출된 이전 테스트셋의 성격:** 이전 실행에서 테스트셋 좌표가 노출됐고 그 사실이 분할·특징·모델·공격 설계에 영향을 줬을 수 있다. 그렇다면 Arp P3의 test snooping이자 Kapoor L1에 해당한다. 따라서 다음이 필수다.
  - (a) 이전 테스트셋과 현재 분할의 **POI 단위 중복 표**: 현재 test/val/train 각각에 이전 테스트의 POI가 몇 개(%) 들어 있는지.
  - (b) 분할 간 **정확 중복 좌표와 근접 중복** 점검(L1.4, L3.2). 예: 같은 좌표나 수 m 이내 이웃이 train과 test에 함께 있는 비율. 공간적으로 가까운 점은 독립 표본이 아니다.
  - (c) 현재 테스트셋을 Table One, 하이퍼파라미터 선택, 탐지기 임계값, 기각 임계값 결정에 **전혀 쓰지 않는다**는 서약과 잠금 기록(P5). 모든 임계값은 검증셋에서 정한다.
  - (d) 논문·보고서 한계 절에 노출 이력과 처리 방식을 **명시적으로 공개**한다. Arp의 조사에서 함정 중 본문에서 논의된 것은 약 22%뿐이었으므로, 공개 자체가 신뢰성 차별점이 된다.
- **특징 정당성(L2) 점검:** 3개 계층 범주 코드 중 어느 것이든 행정구역(라벨)을 직접 부호화하거나 강하게 대리한다면 L2 누수다. 각 코드와 라벨의 교차표, 예컨대 코드 수준별로 라벨 하나가 차지하는 순도를 train에서만 계산해 **특징 정당성 표**에 남겨야 한다(추론).
- **model info sheet 적용:** Kapoor의 세 논증(L1/L2/L3)을 POI 재시작의 사전 기록 문서로 그대로 쓸 수 있다. 분할 이력과 seed, 전처리 적합 범위(train만), 특징별 정당화, 테스트 분포의 대표성(17개 지역 비율)을 포함한다.
- **비학습 기준선(Arp P6):** 이 과제는 "좌표가 어느 행정 경계 안에 있는가"에 가깝다. 그래서 공식 경계로 point-in-polygon을 수행하는 비학습 기준선이나 오라클을 clean 비교 표에 함께 두면, ML 모델의 오류가 경계 근처 점에서 생기는지 판단할 수 있다(추론. 경계 데이터를 확보할 수 있어야 함).
- **탐지기 지표(P7·P8):** 공격 탐지는 운영상 적대적 입력이 드문 기저율 문제다. ROC/AUC 하나로 끝내지 말고 다음을 함께 보고한다.
  - 낮은 FPR(예: 1%, 5%)에서의 TPR
  - 가정한 적대 비율(예: 1%, 10%)에서의 precision
  - PR 곡선
  - clean 입력과 무작위 이동 입력에 대한 위양성률

### Gaps
- Arp의 USENIX 출판본 쪽수와 그림·표 번호, "at least three pitfalls" 문구의 출판본 원문: 미확인.
- Kapoor model info sheet의 21개 질문 원문(보충자료 S4): 미확인.
- REFORMS 8개 모듈 중 5개의 이름과 32개 항목 원문: 미확인.
- 두 문헌 모두 "이미 노출된 테스트셋을 사후에 어떻게 구제하는가"(재사용 가능한 홀드아웃, 새 홀드아웃 수집 등)에 대한 정량 절차는 주지 않는다. 이전 메모에 있던 Dwork et al. 2015(reusable holdout)는 이번 10선 범위 밖이라 검증하지 않았다.

## 질문 3. Table One은 어떻게 작성해야 하는가 (분모, 결측, 연속형 대 범주형 요약, 그룹별 열, p-value 같은 제외 항목)

### Takeaway
Table One은 분석에 들어간 표본을 기술하는 표다. 연속형은 mean (SD), 치우치거나 다봉이면 median [IQR] 또는 사분위수와 min–max로 요약하고, 범주형은 n (%)로 요약한다. 헤더에 N을 표시하고, 결측을 행이나 열로 드러내며, 최종 분석 표본과 일치시켜야 한다. p-value는 권장되지 않는다. 특히 집단 간 차이 판단을 p-value에 맡기지 말라는 것이 Hayes-Larson 등의 입장이다. `tableone` 패키지는 그룹별 층화, 결측 개수 열("Is null"), 비정규 변수 지정, 다봉성과 이상치 경고를 제공한다. p-value는 선택 사항이며 다중비교 보정(기본 Bonferroni)을 함께 제공한다.

### Cited Findings

#### D9. Pollard et al., "tableone: An open source Python package for producing summary statistics for research papers" (JAMIA Open 2018) + Hayes-Larson et al., "Who is in this study, anyway? Guidelines for a useful Table 1" (J Clin Epidemiol 2019)
- **서지 (1):** Tom J. Pollard, Alistair E. W. Johnson, Jesse D. Raffa, Roger G. Mark. *JAMIA Open* 1(1):26–31, 2018, DOI 10.1093/jamiaopen/ooy012, PMCID PMC6951995. — [PMC6951995](https://pmc.ncbi.nlm.nih.gov/articles/PMC6951995/)
- **서지 (2):** Eleanor Hayes-Larson, Katrina L. Kezios, Stephen J. Mooney, Gina Lovasi. *Journal of Clinical Epidemiology* 114:125–132, 2019, DOI 10.1016/j.jclinepi.2019.06.011, PMCID PMC6773463. — [PMC6773463](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773463/)
- **tableone 기능(논문 기준):**
  - 범주형 변수는 자동으로 감지한다.
  - 정규로 가정한 변수는 mean (SD), 비정규로 지정한 변수는 median (IQR)로 요약한다.
  - 1차 결과변수 같은 변수로 층화할 수 있다.
  - p-value는 다중비교 보정과 함께 제공되며 기본은 Bonferroni, Šidák도 구현돼 있다.
  - 표에 변수별 결측 개수 "Is null" 열이 있다.
  - 변수 라벨 변경, 범주 수준 표시 개수 제한, LaTeX/CSV/HTML 내보내기를 지원한다.
  - 함수 인자명(`groupby`, `nonnormal`, `pval` 등)은 논문 본문에 나오지 않아, 이 문헌으로는 미확인이다.
  — [PMC6951995](https://pmc.ncbi.nlm.nih.gov/articles/PMC6951995/)
- **tableone 경고:** "Warning, Hartigans Dip Test reports possible multimodal distributions for: Age, Height, SysABP"와 "Warning, Tukey rule indicates far outliers in: Height" 형식의 경고를 낸다. — [PMC6951995](https://pmc.ncbi.nlm.nih.gov/articles/PMC6951995/)
- **tableone 저자 주의사항:**
  - 다른 기술통계 방법, 특히 시각화와 함께 쓸 것.
  - 형식 검정은 작은 표본에서 그다지 유용하지 않다.
  - 연구에 쓸 때 통계 전문가의 조언을 구할 것("We, therefore, suggest seeking guidance from a statistician...").
  - 추출 본문에는 "By default we do not support statistical hypothesis tests for comparison of distributions"라는 문장과, p-value를 보정과 함께 보고한다는 서술이 함께 있다. p-value가 기본 비활성 옵션이라는 뜻으로 읽히지만 정확한 의미는 원문 대조가 필요하다.
  — [PMC6951995](https://pmc.ncbi.nlm.nih.gov/articles/PMC6951995/)
- **tableone 예시(확인한 표·그림):**
  - Table 1: MIMIC-III 환자 1,000명, "Overall" 열만 있음. Age는 median (IQR) 68 (53–79), SysABP는 mean (SD) 114.25 (40.16)에 결측 291. ICU 유형은 CCU 162 (16.2%), CSRU 202 (20.2%), MICU 380 (38.0%), SICU 256 (25.6%). 병원 내 사망은 136 (13.6%).
  - Figure 2: Age와 SysABP의 KDE. SysABP는 0 부근과 120 부근에 봉우리가 있다.
  - Figure 3: 수염 길이 3×IQR인 box plot.
  - 백분율 분모가 결측 제외 기준인지는 논문에 서술이 없다. 예시 변수에도 결측이 없어 판단할 수 없다(미확인).
  — [PMC6951995](https://pmc.ncbi.nlm.nih.gov/articles/PMC6951995/)
- **Hayes-Larson: 목적:** Table 1은 내적 타당성(교란, 선택 편향, 측정 오차)과 외적 타당성(목표 집단으로의 일반화)을 판단하도록 표본을 기술한다. 인과효과 추정 연구를 중심으로 하지만 일부는 기술·예측 연구에도 적용된다고 밝힌다. — [PMC6773463](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773463/)
- **Hayes-Larson: 구조와 열:**
  - 가장 단순한 형태는 전체 표본 열 하나와, 적어도 주 분석에 쓰인 변수들의 행이다.
  - 범주형은 n (%), 연속형은 mean (SD) 또는 median (IQR 또는 min–max)로 요약한다.
  - 코호트·RCT·횡단 연구는 노출로 층화하고, 환자-대조군 연구는 사례/대조로 층화한다.
  - 가능하면 목표 집단 열을 추가한다.
  — [PMC6773463](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773463/)
- **Hayes-Larson: p-value:** p-value 같은 추론 통계는 논쟁적이다. 교란 평가는 p-value에 의존하지 말고, 노출–공변량 관계가 인과 이론에 맞는지와 차이가 의미 있는 크기인지로 판단해야 한다. — [PMC6773463](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773463/)
- **Hayes-Larson: 셀 작성:**
  - N은 헤더에 두고 셀에는 백분율 중심으로 써서 군더더기를 줄인다.
  - 백분율은 반올림하고, 소수 자릿수는 의미가 있을 때만 늘린다.
  - 치우치거나 분포가 다른 연속형은 mean (SD) 대신 min, 사분위수, median, max를 쓴다.
  - 값이 없는 셀은 빈칸이 아니라 대시나 음영으로 표시하고 각주로 설명한다.
  - 변수는 주 분석에서 쓴 형태대로 보이되, 범주화했다면 원래 형태도 함께 보여 범주화 선택을 투명하게 한다.
  — [PMC6773463](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773463/)
- **Hayes-Larson: 결측:**
  - 완전 사례와 부분 사례를 나란히 보여, 결측이 측정 변수(특히 결과변수)와 관련 있는지 판단하게 한다.
  - Table 1에는 분석과 일치하는 최종 분석 표본을 보인다.
  - 결측 처리의 근거와 민감도 분석을 보고한다.
  — [PMC6773463](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773463/)
- **Hayes-Larson: 군집 자료:** 군집 수준과 개인 수준을 모두 기술한다. 군집마다 표본추출 비율이 다르면 군집별 관측 수와 표본추출 비율을 보고한다. — [PMC6773463](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773463/)
- **Hayes-Larson: 확인한 그림과 인용 지침:** Figure 1(Table 1의 기본 구조와 열·행·셀별 고려사항), Figure 2(가상 환자-대조군 예시: 층화, 범주화, p-value, 반올림, 효과 수정자), Figure 3(결측이 있는 가상 코호트 예시: 완전/부분 사례, 최종 분석 표본). CONSORT 2010, STROBE(설명·정교화 문서와 성명), TREND를 인용한다. 표준화 차이(standardized difference)는 다루지 않는다. — [PMC6773463](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773463/)
- **패키지 버전:** 검색 결과에 보인 PyPI 최신 판은 0.9.6이었다(정확한 최신 판은 미확인). 논문(2018) 이후 기능이 바뀌었을 수 있다. — [PyPI tableone](https://pypi.org/project/tableone/)

### Inferences
- **POI Table One 구성안(D9 근거):**
  - **Table 1a, 분할별 요약:** 열은 Overall(train+val) | train | validation. 헤더에 N(23,800 / 3,400)을 둔다. 행은 좌표 2개(단위와 좌표계를 라벨에 명시)와 계층 범주 코드 3개다.
  - **Table 1b, 지역별 분포:** 17개 지역을 행으로 두고 train n (%)과 validation n (%)를 나란히 놓는다. 17개 지역×2개 분할을 열로 펼치면 34열이 돼 읽을 수 없으므로 행으로 전치한다.
  - 지역은 이 과제의 **결과변수(라벨)**다. 지역별 수치 요약(좌표의 지역별 median [IQR])은 부록 표로 돌린다. 지역에 따라 좌표가 다른 것은 정의상 당연하므로, 집단 비교 p-value는 정보가 없다. 따라서 p-value를 끈다(Hayes-Larson의 p-value 비권장 입장과 일치).
- **연속형 요약:** 좌표는 17개 지역에 걸쳐 다봉 분포일 가능성이 높다. tableone의 Hartigan dip 경고가 뜰 것으로 예상된다(추론). 사용자 계획대로 mean (SD)와 median [Q1, Q3]를 **둘 다** 보고하고, 필요하면 min–max도 붙인다(Hayes-Larson의 치우친 변수 권고). 같은 표에 두 요약을 동시에 내는 방법(같은 변수를 두 번 넣기, 두 표 병합 등)은 패키지 판에서 확인해야 한다.
- **범주형과 분모:**
  - 계층 코드의 수준이 많으면 "범주 수준 표시 개수 제한" 기능으로 상위 k개와 기타를 보여 준다. 전체 수준별 빈도는 부록 CSV로 낸다.
  - 백분율 분모(결측 포함 전체 N인지, 결측 제외 n인지)는 패키지 문서로 확인되지 않았다. 따라서 **각주에 분모 정의를 명시**하고, 결측 n (%)을 별도 행으로 둔다.
  - 결측이 0이어도 "결측 0 (0.0%)"을 표기해 결측을 점검했다는 근거로 삼는다(추론).
- **최종 분석 표본과 test 제외:**
  - Table 1은 실제로 학습·검증에 쓴 최종 표본과 일치시킨다(Hayes-Larson). 분할 전 제외 규칙(중복 제거, 좌표 범위 밖 제거 등)으로 빠진 건수는 흐름도나 각주로 보고한다.
  - Table One에서 test 열을 빼는 사용자 계획은 테스트 격리(D7 P3, D8 L1)와 일관된다. test는 N과 지역별 n만 잠금 후 별도 보고하는 방안을 권한다(추론).
- **재현성:** tableone 판번호, 호출 인자(층화 변수, 비정규 변수 목록, 소수 자릿수, 범주 제한 등), 입력 데이터 해시를 Table One 산출물의 메타데이터로 남긴다. tableone 저자들이 통계 전문가 검토와 시각화 병행을 권하므로, 좌표 분포의 KDE나 box plot을 Table One과 짝지어 둔다(추론).

### Gaps
- tableone의 현재 판 API: 인자명, 결측을 범주로 포함하는 옵션, 백분율 분모 계산 방식, mean/SD와 median/IQR을 동시에 출력하는 방법. 2018 논문에는 없으므로 패키지 공식 문서나 소스로 확인해야 한다(미확인).
- Hayes-Larson은 인과 연구 중심이라, 결과변수(라벨)로 층화하는 예측 과제용 Table One 지침은 직접 주지 않는다. 위 구성안은 추론이다.
- STROBE 원문은 이번에 직접 열람하지 않았다. Hayes-Larson이 인용한다는 것만 확인했다.

## 질문 4. 시드·지역에 걸쳐 불확실성을 포함해 모델을 어떻게 비교하고, 작은 차이를 과장하지 않으려면 어떻게 해야 하는가

### Takeaway
3 seeds × 17 regions × paired bootstrap CI 구조에는 **Bouthillier et al. (MLSys 2021)**이 Demšar (JMLR 2006)보다 직접 적용된다. Demšar는 서로 독립인 **여러 데이터셋**을 비교 단위로 삼는 순위 검정(Wilcoxon, Friedman)을 다룬다. 반면 우리 실험은 데이터셋 하나(34,000 POI)이고 17개 지역은 같은 과제의 클래스다. Bouthillier는 단일 벤치마크 안에서 다음을 보였다.
- 데이터 표본(테스트셋 크기)에서 오는 분산이 가장 크고, 시드만 바꾸면 분산을 과소추정한다.
- 개선은 평균 차이가 아니라 P(A>B)와 그 bootstrap CI로 판단해야 한다.

### Cited Findings

#### D10. Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks" (MLSys 2021), 대조: Demšar, "Statistical Comparisons of Classifiers over Multiple Data Sets" (JMLR 2006)
- **서지:** Xavier Bouthillier, Pierre Delaunay, Mirko Bronzi, Assya Trofimov, Brennan Nichyporuk, Justin Szeto, Naz Sepah, Edward Raff, Kanika Madan, Vikram Voleti, Samira Ebrahimi Kahou, Vincent Michalski, Dmitriy Serdyuk, Tal Arbel, Chris Pal, Gaël Varoquaux, Pascal Vincent. *Proceedings of Machine Learning and Systems* 3 (MLSys 2021). — [MLSys proceedings](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html). ar5iv 페이지 머리말 템플릿에는 "3rd MLSys Conference ... 2020"이 찍혀 있다. 공식 proceedings 표기(2021)를 따른다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2103.03098)
- **연구 설계:**
  - 분산의 원천으로 데이터 표본(bootstrap), 데이터 증강, 가중치 초기화, dropout, 데이터 방문 순서, 하이퍼파라미터 최적화(random/grid/Bayesian), 수치 노이즈를 조사했다.
  - 과제는 5개다. CIFAR10(VGG11), PascalVOC(FCN/ResNet18), GLUE SST-2와 RTE(BERT), MHC I 펩타이드 결합(얕은 MLP).
  - 원천마다 seed 200개를 바꿨고, 하이퍼파라미터 최적화 절차 320회(각 최대 200 trial)를 돌렸다. 계산량은 GPU 약 8년이다.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2103.03098)
- **핵심 근거:**
  - **데이터 표본 분산이 지배적이다.** 가중치 초기화의 분산은 대체로 bootstrap 분산의 50% 미만이고, 하이퍼파라미터 최적화는 초기화와 비슷한 분산을 보탠다.
  - 분류 정확도의 노이즈는 테스트 표본 n의 **이항분포**로 잘 모델링되며, 이항 모델의 표준편차가 bootstrap으로 관측한 값과 잘 맞는다(Figure 2). 저자들은 데이터 표본 분산이 대체로 테스트셋 크기의 한계로 설명된다고 결론짓는다.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2103.03098)
- **시드만으로는 부족하다:**
  - 가중치 초기화만 무작위화하면 추정 개선이 작다. RTE에서는 k=2 이상 시드를 늘려도 이상적 추정량에 크게 가까워지지 않았다.
  - 하이퍼파라미터 최적화를 뺀 모든 원천을 무작위화한 FixHOptEst(k, All)가 이상적 추정량에 훨씬 가깝다. 저자들은 고정된 seed를 공유하는 실행들 사이의 상관이 추정량의 분산을 키운다고 설명한다.
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2103.03098)
- **권고:**
  - 가능한 한 많은 변동 원천을 무작위화한다(하이퍼파라미터 최적화 포함).
  - 고정 테스트셋 하나 대신 out-of-bootstrap 같은 다중 데이터 분할을 쓴다.
  - 개선을 평균 차이가 아니라 **P(A>B)**로 판단한다. 임계 γ=0.75와 percentile bootstrap CI를 쓰며, 추출 본문에 따르면 CI 하한이 0.5보다 크면 "유의", CI 상한이 γ보다 크면 "의미 있음"이다.
  - 관측한 개선폭을 벤치마크 분산이나 발표된 개선폭과 비교한다.
  - γ=0.75, β=0.05에서 최소 표본은 약 29회 학습이다.
  - FixHOptEst는 IdealEst보다 계산 비용이 51배 적다(k=100 기준 약 21시간 대 약 1,070시간).
  — [ar5iv](https://ar5iv.labs.arxiv.org/html/2103.03098); [MLSys proceedings](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html)
- **확인한 그림:** Figure 1(원천별 분산을 bootstrap 분산 대비 비율로), Figure 2(이항 모델 대 관측 표준편차), Figure 3(발표된 개선폭 대 벤치마크 분산의 시간 추이), Figure 5(k에 따른 편향·이상 추정량의 표준오차), Figure 6(비교 방법별 검출률), Figure C.1(γ에 따른 최소 표본 수). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2103.03098)
- **Demšar (대조용):** Janez Demšar, *JMLR* 7:1–30, 2006. 여러 데이터셋에 걸친 분류기 비교를 다루며, 단순한 비모수 검정이 안전하고 강건하다고 결론짓는다. 두 분류기에는 Wilcoxon signed-ranks test를, 여러 분류기에는 Friedman test와 그에 맞는 post-hoc 검정을 권하고, CD(critical difference) diagram을 새 표현 방식으로 제안한다. — [JMLR](https://www.jmlr.org/papers/v7/demsar06a.html). 본문 PDF는 텍스트 추출이 되지 않아 post-hoc 검정의 이름(Nemenyi 등), 선행 실무 조사의 대상 학회와 편수, 그림·표 번호는 미확인이다.

### Inferences
- **Bouthillier를 고른 이유(추론):**
  - Demšar 방법론의 표본 단위는 서로 독립인 데이터셋이다. 17개 지역을 "데이터셋"으로 보고 Friedman이나 Wilcoxon을 돌리면 같은 모델, 같은 테스트셋, 클래스 간 혼동이라는 상관을 무시하게 되어 독립성 가정을 어긴다.
  - 시드 3개를 표본으로 쓰는 검정은 n=3이라 검정력이 거의 없다.
  - Bouthillier는 단일 데이터셋 안의 불확실성(테스트 표본 bootstrap과 시드)을 다루고 P(A>B)라는 해석 가능한 효과 척도를 준다. 우리 구조에 직접 맞는다.
- **테스트 크기로 본 잡음 하한(이항 근사, 추론):**
  - test n=6,800에서 정확도의 이항 표준편차 √(p(1−p)/n)는 p=0.95일 때 약 0.26%p, p=0.90일 때 약 0.36%p다.
  - 지역별 n이 균형에 가깝다면 약 400개(6,800/17)이고, 이때 p=0.90의 표준편차는 약 1.5%p다.
  - 따라서 **전체 정확도에서 0.5%p 안팎, 지역별 정확도에서 수 %p 미만의 차이는 테스트 표본 잡음과 구별되지 않을 수 있다.** 이런 차이를 우열로 서술하지 않는다. 지역별 실제 n은 확인이 필요하다.
- **권장 비교 프로토콜(D10 + D8 근거):**
  - (a) 모델 쌍마다 **같은 테스트 POI에서 paired bootstrap**으로 지표 차이의 95% CI를 구한다. 리샘플 단위는 POI이고, 공간 군집을 고려한다면 공간 블록 단위로 한다(공간 블록 부분은 추론).
  - (b) 시드 3개는 bootstrap 안에서 함께 리샘플하거나, 시드별 결과와 시드 평균을 모두 보고한다. 3개로는 시드 분산을 신뢰성 있게 추정할 수 없다는 한계를 명시한다. Bouthillier의 γ=0.75 기준 최소 약 29회에 못 미친다.
  - (c) 효과 척도는 정확도·macro-F1 차이의 CI와, 가능하면 P(A>B)의 bootstrap CI로 한다.
  - (d) 모델 8개의 쌍대 비교는 28쌍이고, 지역 17개를 곱하면 476개다. 그러므로 **사전에 지정한 주 비교**(예: 최고 GBDT 대 TabPFN 최신판, clean 대 공격)만 확증적으로 보고하고 나머지는 탐색적이라고 표시한다. 보정 방식(Bonferroni/Holm, 또는 FDR)도 명시한다. Kapoor 사례(D8)에서 불확실성 정량화가 없던 9/12편과 다중비교 미보정이 과장으로 이어졌다는 점이 근거다.
  - (e) 지역별 지표에는 Wilson CI를 붙인 forest plot이나 표를 만들고, 지역별 n을 함께 표기한다.
  - (f) 하이퍼파라미터 탐색을 했다면 그 분산도 보고 대상에 포함한다(Bouthillier: 초기화와 비슷한 크기).

#### 종합: POI 재시작의 단계별 필수 산출물 (D1–D10 근거, 추론으로 구성)
| 단계 | 필수 표·그림·점검 | 근거 사례 |
|---|---|---|
| 0. 분할·누수 감사 | 이전 테스트 POI 중복 표, 분할 간 정확/근접 중복 좌표 표, 특징 정당성(코드–라벨 순도) 표, 테스트 잠금 기록, model info sheet(L1/L2/L3 논증) | D7 P3·P5, D8 L1–L3, REFORMS |
| 1. Table One | Table 1a(분할별, 헤더 N, mean (SD)+median [IQR], n (%), 결측 행, 분모 각주, p-value 없음), Table 1b(지역별 train/val n (%)), tableone 버전·인자 메타데이터, 좌표 분포 시각화 | D9 |
| 2. Clean 비교 | 모델×시드 결과표, 비학습 기준선(point-in-polygon 등)과 단순 모델, paired bootstrap 차이 CI·P(A>B), 지역별 Wilson CI, 사전 지정 주 비교와 다중비교 보정 | D7 P6, D10, D8 |
| 3. 위협 모델 | 목표·지식·능력 표, 특징 정책 표(𝒯/Υ/Π/Λ), 비용 정의(미터, 코드 변경 수) | D1 §2.2, D5, D6 |
| 4. 공격 생성 | 예산–성공률 곡선(무제한 예산에서 100%), 같은 예산의 무작위 이동 기준선(예시당 10,000개 이상), 경사 없는·decision-based 공격 포함, 반복 2배 수렴 점검, 예시별 최악 공격 집계, 하이퍼파라미터 표, 경고 징후 5종 PASS/FAIL 표, 정답 레이블 오라클 점검 | D1 §5.2–5.6·§4.4·§4.8·§4.11, D3, D4, D6 |
| 5. 탐지기 비교 | 비적응형 대 적응형(분류기+탐지기 동시 공격) 결과, ROC와 FPR 1%/5%에서의 TPR, 가정 기저율에서의 precision과 PR 곡선, clean·무작위 이동 입력의 위양성 | D2 T1·T3·§6, D1 §4.2, D7 P7·P8 |
| 6. 선택적 분류 | clean accuracy와 기각률–정확도(위험–커버리지) 곡선, 기각을 회피하도록 설계한 적응형 공격 하의 곡선 | D1 §4.2, D2 T1 |
| 7. 재현성·공개 | 코드, 설정, seed, 공격 하이퍼파라미터 공개, 테스트 노출 이력과 처리 방식을 한계 절에 명시 | D1 §2.6·§5.7, D4 §6, D5, D7, D8 |

### Gaps
- Bouthillier의 P(A>B) 판정 규칙(CI 하한 > 0.5, CI 상한 > γ)은 WebFetch 요약에서 얻었다. 원문 식과 문구는 PDF 대조가 필요하다.
- Bouthillier는 딥러닝 과제를 대상으로 했다. 트리 앙상블과 TabPFN(사전학습 in-context 모델)에서 시드 분산과 데이터 분산의 비율이 같을지는 이 문헌으로 알 수 없다.
- Demšar 본문(post-hoc 검정 이름, 실무 조사 대상, 그림·표 번호): PDF를 텍스트로 추출하지 못해 미확인이다.
- 공간 자기상관을 고려한 블록 bootstrap의 블록 크기 선택 근거는 이번 10선에 없다. 공간 교차검증 문헌(예: Roberts et al. 2017)은 범위 밖이라 검증하지 않았다.
- 위 이항 잡음 수치는 문헌 값이 아니라 공식에 대입해 계산한 것이다. 실제 지역별 테스트 n과 정확도로 다시 계산해야 한다.
