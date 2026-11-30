# C. 지리공간 좌표의 적대적 교란·스푸핑, 좌표 인코딩, 공간 검증: 1차 논문 사례 10선 (C1–C10)

> 작성일 2026-11-26. 각 사례는 본문을 직접 읽고 정리했다. 읽은 판본은 arXiv/ar5iv HTML, PMC/Europe PMC 전문이다. 이 환경에서는 PDF 텍스트를 추출할 수 없어 HTML 판본이 있는 1차 문헌만 검증했다. 본문에서 확인하지 못한 수치·그림 번호는 "미확인"으로 표기했다.
> 후보 목록 대비 대체 내역은 다음과 같다.
> - C2: Crowd-GPS-Sec 본문을 읽지 못해 Narain et al.(S&P 2019)로 대체했다.
> - C4: POI 좌표를 교란하는 공격의 1차 논문을 찾지 못해 Cai et al.(KDD 2024)로 대체했다.
> - C6: Sphere2Vec 대신 Rußwurm et al.(ICLR 2024)을 선택했다.
> - C8: Roberts et al.(2017)은 본문에 접근할 수 없어 Meyer & Pebesma(2021)로 대체했다.
> - C10: 행정경계 점-폴리곤 오배정 연구인 Strickland et al.(2007)을 선택했다.

## 사례 분석: 10개 1차 논문 C1–C10

### Takeaway
선례가 보여 주는 것은 다음과 같다.
- 좌표 교란은 미터 단위 평면·측지 거리로 정의한다. 예산뿐 아니라 실제 변위 분포(분위수, 방향)도 함께 보고한다(C1, C10).
- 탐지 가능성은 자연 측정오차와 물리적 일관성 임계값에 비추어 판단한다(C2, C10).
- 좌표 인코딩의 최소 파장이 과제의 공간 스케일보다 거칠면 미세 구조를 학습하지 못한다(C5–C7).
- 무작위 분할은 공간 자기상관 때문에 성능을 크게 부풀린다(C8, C9).

이 선례들로 보면, 과거 실험의 결과(130–190 km 주기 인코딩, 0.7–3.6 m 변위, AUC 0.500)는 설계에서 이미 예견되는 결과에 가깝다.

### Cited Findings

#### C1. Geo-Indistinguishability (ACM CCS 2013): 미터 단위 Planar Laplace 교란
- **서지**: "Geo-Indistinguishability: Differential Privacy for Location-Based Systems". Miguel E. Andrés, Nicolás E. Bordenabe, Konstantinos Chatzikokolakis, Catuscia Palamidessi. ACM CCS 2013(Berlin, 11월 4–8일), arXiv:1212.1984 — [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/1212.1984)
- **데이터**: 사용자 궤적 데이터셋 대신 LBS 사례 연구로 평가했다.
  - 대역폭 분석에는 Google Places API의 식당 밀도를 썼다. 파리는 137개/km², 부에노스아이레스는 22개/km²이고, 평균 POI 레코드는 0.84 KB다.
  - 거리 d는 평면 유클리드 거리다. 위경도를 평면으로 바꾸는 투영 방법은 미확인이다.
  - 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
- **교란 모델(정의)**: 메커니즘 K가 모든 x, x′에 대해 d_P(K(x),K(x′)) ≤ ε·d(x,x′)를 만족하면 ε-geo-indistinguishability라 한다. 사용자가 반경 r 안에서 ℓ-privacy를 원하면 ε=ℓ/r로 둔다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
- **ε의 단위**: ε는 거리 단위의 역수다. m 기준 ε=0.1은 km 기준 ε=100과 같다. 본문의 실행 예는 ℓ=ln(4), r=0.2로, 동반 수치(300 m, 0.3 km)로 보아 km 단위다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
- **방법(Planar Laplace)**: 밀도는 D_ε(x0)(x)=(ε²/2π)·e^{−ε·d(x0,x)}다. 표본 추출 절차는 다음과 같다. 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
  - 각도 θ는 U[0,2π)에서 뽑는다.
  - 반경은 r=C_ε⁻¹(p)로 뽑는다. 여기서 C_ε(r)=1−(1+εr)e^{−εr}이고, C_ε⁻¹(p)=−(1/ε)(W₋₁((p−1)/e)+1)이다. W₋₁은 Lambert W 함수의 −1 분지다.
  - 반경과 각도는 독립이다. 반경은 shape 2, scale 1/ε인 감마분포를 따른다.
- **이산화·절단**:
  - 격자 스냅과 유한 정밀도 연산 때문에 보장이 깨질 수 있다. Theorem 4.1은 r_max 안에서만 성립하는 ε′ 보정 조건을 준다. 배정밀도에서는 추가 잡음이 무시할 만하다(Fig. 5, r_max=100 km).
  - 허용 영역 A 밖에 떨어진 표본은 A∩G의 최근접점으로 재매핑한다(Theorem 4.2).
  - 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
- **평가지표**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
  - (c, rad_I)-accuracy: 관심 영역(AOI)이 검색 영역(AOR)에 확률 c 이상으로 포함되는지 본다. rad_R=rad_I+C_ε⁻¹(c)로 둔다.
  - 대역폭 오버헤드.
  - Location Privacy(LP): 베이즈 적대자의 기대 오차.
  - Service Quality Loss(SQL): 보고 위치와 실제 위치 사이의 기대 거리.
- **주요 그림·표와 수치**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
  - Fig. 8(ℓ=ln4, r=0.2): 보고 위치가 1 km 안에 들 확률 0.992, 690 m 안 0.95, 560 m 안 0.9, 390 m 안 0.75.
  - 실행 예(rad_I=0.3 km, c=0.95): AOR 약 1 km.
  - Fig. 9: AOR/AOI 면적비는 최악 약 50배.
  - Table 1: 파리 실행 예 약 318 KB. 최악(ℓ=log2, c=0.99, 파리) 1.7 MB. 부에노스아이레스 26–279 KB.
- **기법 비교**: 100 m 셀로 된 9×9 격자에서 비교했다. cloaking은 3×3 구역을 썼다. 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
  - SQL을 107.03 m로 고정하면 ε=0.0162인 Planar Laplace가 사전분포에 의존하지 않는 기법 중 LP가 가장 좋다(세 사전분포 모두).
  - rad_I=200 m, c=0.99로 고정하면 ε=0.016인 Planar Laplace가 cloaking보다 우수하다.
  - 비교 절의 ε 단위는 문맥상 m⁻¹로 보이나, 명시 여부는 미확인이다.
- **한계**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
  - 보장은 r_max 안에서만 성립한다.
  - n회 질의나 n개 위치에 독립 적용하면 보장이 nε로 약해진다. 상관된 위치에서는 보호가 더 약해지며, 합성성은 향후 과제로 남겼다.
  - 사전지식으로 인한 누출은 막지 못한다.
  - 고밀도 지역에서는 대역폭이 크게 늘어난다.

#### C2. Narain et al. (IEEE S&P 2019): GPS/INS 일관성 탐지를 회피하는 스푸핑 [대체 사례]
- **대체 사유**: 후보였던 Crowd-GPS-Sec(Jansen, Schäfer, Moser, Lenders, Pöpper, Schmitt, IEEE S&P 2018, pp. 1018–1031)은 서지만 확인했고 본문은 읽지 못했다 — [RPTU 서지](https://biblio.ub.rptu.de/frontdoor/index/index/year/2024/docId/12133). 후속 NDSS 2021 "Trust the Crowd"도 검색 요약만 봤다. 요약에 따르면 중간 크기의 GPS 스푸핑 편차에서 탐지율이 95%를 넘는다. 본문을 읽지 못해 사례에서 제외했다 — [NDSS PDF](https://www.ndss-symposium.org/wp-content/uploads/2021-552-paper.pdf). 대신 본문 전체를 읽을 수 있고, 실측 센서 오차로 탐지 임계값을 보정해 평가한 Narain et al.을 택했다.
- **서지**: "Security of GPS/INS based On-road Location Tracking Systems". Sashank Narain, Aanjhan Ranganathan, Guevara Noubir(Northeastern University). IEEE S&P 2019, pp. 1092–1106. arXiv:1808.03515 — [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/1808.03515), [NSF PAR 서지](https://par.nsf.gov/biblio/10132939)
- **데이터**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1808.03515)
  - 10개 도시의 OpenStreetMap 도로 그래프를 썼다. 도시는 Atlanta, Boston, Chicago, Houston, Manhattan, San Francisco, Beijing, London, Frankfurt, Paris다.
  - 도시마다 무작위 Home/Work 경로 1,000개를 만들었다. 경로 길이는 1–21 km에서 균등하게 분포한다.
  - 센서 오차 보정에는 실제 주행 약 140회(Boston·Waltham, 스마트폰 4종)를 썼다.
  - 좌표계 명시는 미확인이다. 거리 단위는 km다.
- **위협 모델**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1808.03515)
  - 능력: 공격자는 차량이나 기기에 물리적으로 접근해 GPS-SDR-SIM으로 임의 경로의 가짜 신호를 만든다. 추적 소프트웨어와 기기는 변조할 수 없다.
  - 목표: 지정 목적지에서 먼 곳으로 가거나 다른 경로로 이동하면서, 시스템에는 지정 경로를 보고한다.
  - 은닉 제약: 실제 경로가 스푸핑 경로와 거리·곡률·회전각에서 "의미적으로 유사"해야 한다. 그래야 INS와 GPS가 어긋나지 않는다.
  - 탐지기: 가속도계(거리), 자이로(회전각·곡률), 자력계(방위)의 일관성을 검사한다. 저자들은 자력계를 코일로 물리적으로 스푸핑할 수 있음을 시연했다.
- **방법(ESCAPE)**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1808.03515)
  - 도로 구간을 정점으로 하는 방향 그래프를 만든다.
  - 수정 DFS로 비순환 경로를 열거하고, 곡률·회전 조합의 확률로 점수를 매긴다.
  - 최단경로의 F=1.2배 이내인 경로만 남기고, 상위 N=100개를 유지한다.
  - 각 스푸핑 경로마다 회전 수·각도·곡률·거리 필터를 통과하는 탈출 경로를 찾는다.
- **탐지 임계값**: 실측 센서 오차의 75분위수로 정했다(Fig. 5). Td1=0.2, Td2=3.3(거리 오차비), Tθ=5.5°, Tϑ=2.8°다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1808.03515)
- **평가지표와 결과**: 지표는 의도 목적지로부터의 변위(km)와 도달 가능 면적 비율이다. 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1808.03515)
  - 변위(Fig. 9): 대부분 도시에서 경로의 20% 이상이 10 km 넘는 이탈을 허용한다. 모든 도시에서 경로의 최소 10%가 최대 30 km 이탈을 허용한다. Chicago와 Manhattan에서는 경로의 40% 이상이 15 km 이상 이탈을 허용한다.
  - 면적(Fig. 10): Chicago와 Manhattan은 대상 면적의 60% 이상에 도달할 수 있다. London, Frankfurt, Atlanta도 약 20%다.
- **대응책**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1808.03515)
  - 고급 센서를 가정한 25분위수 임계값을 쓰면 5 km 넘게 변위하는 경로가 줄어든다(Fig. 11b).
  - 경로 점수를 뒤집어 스푸핑이 어려운 경로를 고를 수 있다(Fig. 11a).
- **한계**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/1808.03515)
  - 대응책은 Chicago와 San Francisco 두 도시의 예비 결과다.
  - 임계값이 하나의 데이터셋(폰 4종)에서 나왔다.
  - 경로 결과는 시뮬레이션이다.
  - 파라미터가 보수적이어서 보고된 공격 성능은 하한이다.

#### C3. Liu et al. (NeurIPS 2022): 시공간 교통예측 모델에 대한 실용적 적대 공격
- **서지**: "Practical Adversarial Attacks on Spatiotemporal Traffic Forecasting Models". Fan Liu, Hao Liu, Wenzhao Jiang. NeurIPS 2022(Advances in NeurIPS 35) — [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/2210.02447), [NeurIPS 프로시딩](https://proceedings.neurips.cc/paper_files/paper/2022/hash/79081c95482707d2db390542614e29cd-Abstract.html)
- **데이터**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.02447)
  - PEMS-BAY: Bay Area, 센서 325개, 2017-01-01~05-31, 5분 간격, 샘플 34,272개.
  - METR-LA: LA County, 센서 207개, 2012-03-01~06-30, 샘플 52,116개.
  - 속도는 [0,1]로 정규화했다. 물리 단위는 적혀 있지 않다.
  - 시간순으로 70/10/20 분할했다. 입력과 출력은 각각 12스텝(약 60분)이다.
- **위협 모델**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.02447)
  - 테스트 시점 입력 윈도우의 노드 속도 특징만 교란한다. 그래프 위상은 고정한다.
  - 피해 노드 비율은 η=10%이며, 시점마다 새로 고른다.
  - 예산은 ε=0.5(정규화 단위)이고 ε-ball로 클리핑한다. 노름의 종류는 명시되지 않았다(미확인).
  - 설정은 grey-box(주 실험), white-box(정답 라벨 접근), black-box(STAWNET 대리모델) 세 가지다.
- **방법**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.02447)
  - 테스트 시점에는 정답이 없으므로 대리 라벨 Ŷ=g_φ(H)+δ를 쓴다. 여기서 δ~U(−ε/10, ε/10)이다.
  - 시간의존 노드 saliency(TDNS)로 top-k 피해 노드를 고른다.
  - 피해 노드에 한정한 STPGD/STMIM을 적용한다(K=5, step 0.1, batch 64).
- **지표**: Global MAE/RMSE는 정답 대비, Local MAE/RMSE는 깨끗한 입력에 대한 예측 대비로 잰다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.02447)
- **주요 결과(G-MAE)**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.02447)
  - Table 1 PEMS-BAY(grey-box): clean 1.975 → STPGD-TDNS 6.1329. 무작위 노드 기준선은 PGD-Random 4.9876, MIM-Random 5.3645다.
  - Table 1 METR-LA: clean 6.3504 → STMIM-TDNS 7.9381. 이 데이터에서는 PGD-Random(7.8947)이 STPGD-TDNS(7.7191)보다 G-MAE가 높다.
  - Table 2(ablation): TDNS를 빼면 5.9024, STPGD를 빼면 4.5969다.
  - Table 3: white-box 6.4709(68.65%), black-box 4.5636(56.67%)이다.
  - Table 4(방어): 무방어 6.1477 → AT 2.5436, AT-TDNS 2.4695다. 깨끗한 데이터에서는 AT-TDNS 2.0935, 무방어 2.0288이다.
- **헤드라인 수치의 계산 방식**: 67.79%(PEMS-BAY G-MAE)와 19.88%(METR-LA) 저하율은 (공격−깨끗)/공격 공식으로 산출했다. 예를 들어 (6.1329−1.975)/6.1329≈67.8%다. 즉 분모가 깨끗한 값이 아니다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.02447)
- **이론**: 피해 노드 수, 교란 상한, 최대 노드 차수로 최악 성능 경계를 도출했다. — [NeurIPS 프로시딩](https://proceedings.neurips.cc/paper_files/paper/2022/hash/79081c95482707d2db390542614e29cd-Abstract.html)
- **한계**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.02447)
  - 예산을 정규화 단위로만 정의하고 mph나 km/h로 환산하지 않았다.
  - "사람이 인지할 수 없다"고 주장하지만 탐지 가능성은 평가하지 않았다.
  - 방어는 PGD 계열 공격에 대해서만 평가했다.
  - black-box, METR-LA, ASTGCN에서는 이득이 작다.

#### C4. Cai et al. (KDD 2024): POI 추천 모델에 대한 공격과 Geo-Ind 방어 [대체 사례]
- **대체 사유**: POI 추천이나 LBS 모델에서 좌표를 교란하는 evasion·poisoning 공격의 1차 논문은 확인하지 못했다. POI 보안 서베이가 LOKI(강화학습 기반 next-item poisoning)를 언급하지만, 서베이 내용도 검색 요약으로만 봤고 LOKI 원문은 검증하지 못했다 — [POI 추천 보안 서베이](https://arxiv.org/pdf/2410.02191). 대신 POI 추천 모델에 대한 1차 공격 연구이면서 Geo-Ind를 m 단위 반경으로 방어에 적용한 이 논문을 택했다.
- **서지**: "Where Have You Been? A Study of Privacy Risk for Point-of-Interest Recommendation". Kunlin Cai, Jinghuai Zhang, Zhiqing Hong, William Shand, Guang Wang, Desheng Zhang, Jianfeng Chi, Yuan Tian. KDD 2024(Barcelona), arXiv:2310.18606v2 — [arXiv HTML](https://arxiv.org/html/2310.18606v2)
- **데이터(Table 4)**: 두 벤치마크 모두 NYC 체크인이다. 원자료에는 좌표가 있으나 지리 거리 분석은 하지 않았다. 출처: [arXiv HTML](https://arxiv.org/html/2310.18606v2)
  - Foursquare: 원시 체크인 76,481개(2012-04~2013-02). 전처리 후 POI 4,556, 체크인 63,648, 사용자 1,070, 궤적 17,700.
  - Gowalla: 원시 체크인 35,674개(2009-02~2010-10). 전처리 후 POI 2,559, 체크인 32,633, 사용자 1,419, 궤적 7,256.
- **위협 모델**: 피해 모델에 black-box로 질의하고 logit을 받는다. 출처: [arXiv HTML](https://arxiv.org/html/2310.18606v2)
  - LocExtract: 추가 지식이 필요 없다.
  - TrajExtract: 사용자가 방문한 시작 위치가 필요하다.
  - LocMIA, TrajMIA: 섀도 데이터가 필요하다.
- **방법**: LocExtract는 무작위 시공간 질의와 soft voting을 쓴다(기본 q=50, t=0.5). TrajExtract는 빔서치를, MIA는 LiRA 변형을 쓴다. — [arXiv HTML](https://arxiv.org/html/2310.18606v2)
- **피해 모델 성능(Table 1, top-1/top-10)**: 출처: [arXiv HTML](https://arxiv.org/html/2310.18606v2)

  | 데이터 | GETNext | LSTPM | RNN |
  |---|---|---|---|
  | Foursquare | 0.34/0.71 | 0.25/0.67 | 0.24/0.68 |
  | Gowalla | 0.16/0.48 | 0.15/0.39 | 0.10/0.26 |

- **지표**: top-k ASR, AUC, 정확도, 저FPR에서의 TPR이다. 저FPR 영역을 강조한다. 무작위 추측 기준선은 LocExtract 0.04%, TrajExtract 약 10⁻⁸%다. — [arXiv HTML](https://arxiv.org/html/2310.18606v2)
- **결과**: 네 공격 모두 무작위 기준선을 넘었다(Fig. 2–3). 정확한 ASR 수치는 그림에만 있어 미확인이다. 방문 사용자가 적거나 주변 체크인이 적은 위치가 LocMIA에 더 취약했다(Fig. 4). 저자들은 이런 위치를 "데이터 이상치"로 본다. — [arXiv HTML](https://arxiv.org/html/2310.18606v2)
- **방어**: 출처: [arXiv HTML](https://arxiv.org/html/2310.18606v2)
  - DP-SGD: (5, 0.001)-DP에서 top-10 정확도가 4.97%로 떨어진다(무방어 71%).
  - Geo-Ind: ε_G=0.01, 0.05, r=400 m로 민감 POI를 인근 위치로 대체했다. LocExtract ASR이 30%에서 1%로 줄고 유틸리티는 약 10% 떨어졌다(Fig. 20(a)).
  - JFT: 같은 보호 수준에서 Geo-Ind보다 정확도가 약간 높다.
- **한계**: 출처: [arXiv HTML](https://arxiv.org/html/2310.18606v2)
  - NYC 데이터 2개와 모델 3개만 평가했다.
  - logit 접근을 가정했고 label-only 설정은 평가하지 않았다.
  - Geo-Ind를 질의와 학습데이터 중 어디에 적용했는지 명확하지 않다.
  - ε_G의 단위가 적혀 있지 않다.

#### C5. Space2Vec (ICLR 2020, spotlight): 다중 스케일 sinusoid 위치 인코딩
- **서지**: "Multi-Scale Representation Learning for Spatial Feature Distributions using Grid Cells". Gengchen Mai, Krzysztof Janowicz, Bo Yan, Rui Zhu, Ling Cai, Ni Lao. ICLR 2020, arXiv:2003.00824 — [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/2003.00824), [ICLR 2020 포스터](https://iclr.cc/virtual_2020/poster_rJljdh4KDH.html)
- **데이터**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.00824)
  - Yelp Las Vegas 도심 POI 21,830개, POI 유형 1,191개(다중 라벨)다. train/val/test는 80/10/10이며, 무작위 분할인지 공간 분할인지는 미확인이다.
  - 좌표는 NAD83/Conus Albers(EPSG:5070)로 투영했다. 거리 파라미터(λ_min, λ_max, σ, c)의 단위는 m다.
  - 이미지 분류 데이터(BirdSnap†, NABirds†)의 λ 값(0.0001, 360)은 단위가 적혀 있지 않다.
- **방법**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.00824)
  - S개 스케일을 쓴다. 스케일 s의 파장은 λ_min·g^{s/(S−1)}이고, g=λ_max/λ_min이다.
  - theory: 120° 간격의 단위벡터 3개에 대한 sin/cos 뒤에 FC ReLU를 둔다.
  - grid: 좌표 축마다 sin/cos를 적용한다.
  - 하이퍼파라미터: 위치 모델은 λ_min=50 m, λ_max=40 km, S=64다. 맥락 모델은 λ_min=10 m, λ_max=10 km다.
  - λ_max는 인코딩이 유일하도록 연구 영역 크기에 맞춘다.
- **기준선**: direct, tile(최적 셀 500 m), wrap, rbf(최적 σ=1 km, 앵커 200개)다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.00824)
- **지표**: NLL, MRR, HIT@5, 분류 정확도다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.00824)
- **결과**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.00824)
  - Table 1(위치 모델 test MRR): direct 0.090, tile 0.120, wrap 0.119, rbf 0.123, grid(λ_min=50 m) 0.139, theory(λ_min=50 m) 0.144.
  - theory의 λ_min을 1 km로 키우면 MRR이 0.121로 rbf보다 낮아진다.
  - Table 2(Ripley's K 기준 그룹별 MRR): clustered 그룹(r≤100 m, POI 16,016개)에서 theory 0.127, tile 0.108, direct 0.080이다. even 그룹(r≥200 m)에서 theory 0.131, tile 0.111이다.
  - 저자들은 기준선들이 "한 스케일의 분포만 잘 처리한다"고 결론지었다.
  - Table 4(이미지 분류): BirdSnap†에서 grid 79.44%, NABirds†에서 theory 81.59%로 각각 최고다.
  - Table 3(맥락 모델): theory 0.185, 기준선 0.167–0.181로 이득이 작다.
- **한계**: 별도의 한계 절은 없다. 단일 스케일 주기함수는 전역 코드북이 아니어서 서로 다른 위치가 같은 인코딩을 가질 수 있다. 저자들은 λ_max를 연구 영역 크기로 잡아 이를 피했다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.00824)

#### C6. Rußwurm et al. (ICLR 2024, spotlight): 구면조화함수와 SIREN 위치 인코딩
- **서지**: "Geographic Location Encoding with Spherical Harmonics and Sinusoidal Representation Networks". Marc Rußwurm, Konstantin Klemmer, Esther Rolf, Robin Zbinden, Devis Tuia. ICLR 2024, arXiv:2310.06743v2 — [arXiv HTML](https://arxiv.org/html/2310.06743), [ICLR 2024 프로시딩](https://proceedings.iclr.cc/paper_files/paper/2024/hash/073c8584ef86bee26fe9d639ec648e28-Abstract-Conference.html), [ICLR 포스터](https://www.iclr.cc/virtual/2024/poster/18690)
- **선택 이유**: Sphere2Vec보다 이 논문을 택했다. DFS(Double Fourier Sphere) 계열(Space2Vec의 grid·theory 포함)과 구면조화함수(SH)를 같은 조건에서 비교하고, 해상도 상한을 직접 분석하기 때문이다.
- **데이터**: 전 지구 위경도(도) 데이터를 썼다. — [arXiv HTML](https://arxiv.org/html/2310.06743)
  - checkerboard: 피보나치 격자, 16 클래스.
  - land-ocean 분류.
  - ERA5 보간: 8개 변수, 관측 6,483,600개, 1%만 학습.
  - iNaturalist 2018.
- **방법**: 출처: [arXiv HTML](https://arxiv.org/html/2310.06743)
  - 인코딩: Direct, Cartesian3D, Wrap, Grid, Theory, SphereC, SphereC+, SphereM, SphereM+, SH.
  - 네트워크: Linear, FcNet, SirenNet.
  - SH 차수 L은 10–30에서 탐색했다.
  - DFS 스케일은 α_s=r_min·(r_max/r_min)^{s/(S−1)}이다. r_min은 1°–90°(9° 간격)에서 탐색했고 r_max=360°다.
  - 하이퍼파라미터 탐색은 Optuna 100회(iNat은 30회)다.
- **결과**: 출처: [arXiv HTML](https://arxiv.org/html/2310.06743)

  | 과제 | 최고 조합 | 비교 대상 |
  |---|---|---|
  | checkerboard 정확도 | SH+SirenNet 95.8% | Direct+Linear 8.1% |
  | land-ocean 정확도 | SH+FcNet 95.9% | Direct+Linear 71.4% |
  | iNat top-1 증분(이미지 단독 59.2% 대비) | SH+SirenNet +12.3 | — |
  | ERA5 MSE | SH+FcNet 0.58 | SphereC+ +FcNet 1.38 |

- **극지 아티팩트**: Grid와 SphereC+는 위경도 영역을 직사각형으로 가정해 극지 아티팩트가 생기고 고위도에서 정확도가 떨어진다. SH에서는 이런 저하가 없다. — [arXiv HTML](https://arxiv.org/html/2310.06743)
- **SIREN과 DFS의 관계**: 1층 SirenNet의 가중치를 고정하면 Grid DFS를 재현한다. 즉 SirenNet은 스케일을 학습하는 DFS로 볼 수 있다. — [arXiv HTML](https://arxiv.org/html/2310.06743)
- **해상도**: 출처: [arXiv HTML](https://arxiv.org/html/2310.06743)
  - Linear SH의 최대 주파수는 f_max=180/(2L)도로 제시된다.
  - 본문은 L=10과 L=20에서 각각 9°, 18°보다 세밀한 해상도에서 정확도가 떨어진다고 서술한다. 이는 공식(9°, 4.5°)과 맞지 않는다(아래 Gaps 참조).
  - SirenNet도 합성 데이터에서 격자 간격이 약 6°보다 작아지면 정확도가 떨어진다.
- **계산 비용**: L=40에서 추론 시간은 폐형 SH 약 10 s, 해석적 구현 약 1 s, SphereC+ 0.3 s다. — [arXiv HTML](https://arxiv.org/html/2310.06743)
- **한계**: 해상도 분석이 합성 데이터에 한정된다. SH는 구현이 어렵다. 하이퍼파라미터 탐색 횟수가 제한적이다. — [arXiv HTML](https://arxiv.org/html/2310.06743)

#### C7. Tancik et al. (NeurIPS 2020, spotlight): Fourier features와 spectral bias
- **서지**: "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains". Matthew Tancik, Pratul P. Srinivasan, Ben Mildenhall, Sara Fridovich-Keil, Nithin Raghavan, Utkarsh Singhal, Ravi Ramamoorthi, Jonathan T. Barron, Ren Ng. NeurIPS 2020(Advances in NeurIPS 33) — [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/2006.10739), [NeurIPS 프로시딩](https://proceedings.neurips.cc/paper/2020/hash/55053683268957697aa39fba6f231c68-Abstract.html)
- **데이터·과제**: 2D 이미지 회귀(natural, text), 3D 형상 occupancy, 2D CT(Shepp, ATLAS), 3D MRI, 3D NeRF다. 모두 저차원 좌표를 입력으로 쓴다. 지리 좌표는 아니다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)
- **교란 모델**: 해당 없음. 표현 학습 이론 논문이다.
- **핵심 주장(spectral bias)**: NTK의 고유값 스펙트럼은 주파수가 높아질수록 빠르게 줄어든다. 그래서 표준 MLP는 고주파 성분에 비현실적으로 느리게 수렴한다. — [NeurIPS 프로시딩](https://proceedings.neurips.cc/paper/2020/hash/55053683268957697aa39fba6f231c68-Abstract.html)
- **방법**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)
  - 매핑은 γ(v)=[a_j cos(2π b_jᵀv), a_j sin(2π b_jᵀv)]이고, Gaussian 매핑에서는 B~N(0,σ²)이다.
  - 분포의 형태보다 스케일 σ가 훨씬 중요하다.
  - σ가 너무 작으면 과소적합(과평활)이, 너무 크면 과적합(고주파 아티팩트)이 생긴다.
  - σ는 검증 신호에 대한 하이퍼파라미터 스윕으로 고른다.
  - Positional encoding은 축 정렬 주파수 쪽으로 치우친다.
- **Table 1**: 이미지·CT·MRI·NeRF는 PSNR, 3D 형상은 IoU다. 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)

  | 매핑 | Natural | Text | 3D IoU | CT Shepp | CT ATLAS | MRI | NeRF |
  |---|---|---|---|---|---|---|---|
  | No mapping | 19.32 | 18.40 | 0.864 | 16.75 | 15.44 | 26.14 | 22.41 |
  | Basic | 21.71 | 20.48 | 0.892 | 23.31 | 16.95 | 28.58 | 23.16 |
  | Positional enc. | 24.95 | 27.57 | 0.960 | 26.89 | 19.55 | 32.23 | 25.28 |
  | Gaussian | 25.57 | 30.47 | 0.973 | 28.33 | 19.88 | 34.51 | 25.48 |

- **한계**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)
  - Fourier 파라미터를 Adam으로 함께 학습해도 개선이 없었다.
  - NTK 이론은 넓은 망, 작은 학습률, 경사하강법을 가정한다.
  - CT·MRI처럼 간접 감독인 경우, 측정되지 않는 주파수는 감독을 받지 못한다.

#### C8. Meyer & Pebesma (Methods in Ecology and Evolution 2021): Area of Applicability [Roberts et al. 2017 대체]
- **대체 사유**: Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure"(Ecography 40:913–929, 2017)는 서지만 확인했다 — [Semantic Scholar 기록](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1111/ecog.02881?fields=title,authors,venue,year,abstract,journal). 초록은 null이었다. Wiley 원문은 403을 반환했고, 프라이부르크 대학이 호스팅한 PDF는 이 환경에서 텍스트 파싱이 불가능했다 — [호스팅 PDF](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf).
- **서지**: "Predicting into unknown space? Estimating the area of applicability of spatial prediction models". Hanna Meyer, Edzer Pebesma. Methods in Ecology and Evolution 12(9):1620–1633(2021), DOI 10.1111/2041-210X.13650. 본문은 arXiv:2005.07939 프리프린트로 확인했다 — [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/2005.07939). 게재 정보는 [CiNii 기록](https://cir.nii.ac.jp/crid/1360576120152916224)에서 확인했다(검색 요약 기준).
- **데이터**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2005.07939)
  - 유럽을 대상으로 virtualspecies 방식의 시뮬레이션 응답을 만들었다.
  - 예측변수는 WorldClim 생물기후 변수 19개다. 응답은 bio2, bio5, bio10, bio13, bio14, bio19의 PCA로 만들었다.
  - 응답 81종 × 표본 크기 25/50/75/100 × 3반복으로 972개 시나리오다.
  - 모델은 Random Forest(500 trees, mtry 2–19)다.
- **방법**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2005.07939)
  - DI(Dissimilarity Index): 예측변수를 표준화하고 변수중요도로 가중한 공간에서, 새 점과 최근접 학습점 사이의 유클리드 거리를 학습점 간 평균 거리로 나눈 값이다.
  - 학습점의 DI는 다른 CV fold의 점만으로 계산한다.
  - AOA 임계값은 학습 DI의 0.95 분위수다.
- **설계**: 무작위 표본(50점, random 10-fold CV)과 군집 표본(50개 위치 × 10점 = 500점, leave-cluster-out spatial CV)을 비교했다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2005.07939)
- **결과**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2005.07939)
  - 0.95 임계값에서 CV RMSE와 AOA 내 RMSPE의 평균 차이는 0.002다(Fig. 3).
  - 사례 연구: CV R² 0.95, RMSE 0.08이다. DI는 0–2.89이고 임계값은 0.59다.
  - DI와 실제 절대오차의 상관은 r=0.71이다. 중요도 가중을 빼면 0.62다(Fig. 8).
  - RMSE는 AOA 안 0.07, 전체 0.10, AOA 밖 0.38이다. 상관은 각각 r=0.97, 0.92, 0.16이다.
  - 군집 표본(Fig. 9): random CV RMSE 0.021, spatial CV RMSE 0.039다. 실제 RMSE는 spatial AOA 안 0.043, random AOA 안 0.024다.
- **권고**: 예측 지도와 함께 AOA를 보고한다. DI 임계값은 표본 설계에 맞는 CV fold로 도출한다. 무작위 표본에는 random CV를, 군집 표본에는 spatial CV를 쓴다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2005.07939)
- **한계**: 출처: [ar5iv](https://ar5iv.labs.arxiv.org/html/2005.07939)
  - 중요도 가중에는 통계적 정당화가 없다.
  - DI가 예측변수의 단조 변환에 민감하다.
  - 최근접 학습점 하나만 쓴다.
  - 0.95 임계값이 다른 상황에도 맞을지는 불확실하다.
  - Random Forest로만 검증했다.

#### C9. Ploton et al. (Nature Communications 2020): 공간 검증이 드러낸 낮은 예측력
- **서지**: "Spatial validation reveals poor predictive performance of large-scale ecological mapping models". Pierre Ploton, Frédéric Mortier, Maxime Réjou-Méchain, Nicolas Barbier, Nicolas Picard, Vivien Rossi, Carsten Dormann, Guillaume Cornu, Gaëlle Viennois, Nicolas Bayol, Alexei Lyapustin, Sylvie Gourlet-Fleury, Raphaël Pélissier. Nat Commun 11:4540(2020), DOI 10.1038/s41467-020-18321-y — [PMC 전문](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/)
- **데이터**: 출처: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/)
  - 중앙아프리카 벌목 조차지 113곳의 산림 인벤토리(CoFor-AGB)다.
  - 0.5 ha 플롯 191,563개(94,513 ha), 수목 측정 1,182만 건, 분류군 1,091개다.
  - 플롯을 1 km 픽셀로 집계해 59,857 픽셀을 얻었고, 필터 후 28,225 픽셀을 썼다.
  - 범위는 가봉·카메룬 대서양 연안부터 콩고민주공화국 내륙까지 5개국이다.
  - AGB 평균은 296 Mg/ha(범위 49–678)다.
  - 예측변수는 MODIS(MAIAC) 반사율 9개와 환경변수 27개다.
- **방법**: Random Forest에 세 가지 검증을 적용했다. 출처: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/)
  - random 10-fold CV.
  - spatial 44-fold CV: 계층 군집(complete linkage)을 150 km 높이에서 잘라 fold를 만들었다.
  - buffered LOO(B-LOO): 버퍼 0–150 km를 10 km 간격으로 16단계 적용했다.
- **결과**: 출처: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/)

  | 검증 방식 | R² | RMSPE |
  |---|---|---|
  | random 10-fold CV | 0.53 | 56.5 Mg/ha (19%) |
  | spatial 44-fold CV | 0.14 | 77.5 Mg/ha (26%) |
  | 평균만 쓰는 null 모델 | — | 82 Mg/ha (27.7%) |

  - B-LOO(Fig. 5a): R²는 버퍼 0 km에서 약 0.50, 약 50 km에서 약 0.15이고, 100 km를 넘으면 거의 0이다(근사치). RMSPE는 100 km를 넘으면 null 모델 수준에서 정체한다(Fig. 5b).
  - AGB의 공간 자기상관 범위는 약 120 km다(Fig. 2a). 예측변수는 약 250–500 km 범위로 구조화되어 있다(Fig. 2b).
  - random CV는 과적합을 가렸다. 잔차 자기상관이 모델에 흡수되어 잔차 진단으로는 드러나지 않았다(Fig. 2c).
  - 좌표만 쓰는 모델(RFXY)이 버퍼 거리 전반에서 전체 모델과 비슷한 성능을 냈다. 예측변수만으로 픽셀 위치를 RMSE 약 25 km로 맞힐 수 있었다.
  - 저자들이 같은 방식을 적용한 전 지구 선충 지도는 random CV R²가 0.86이었는데, 좌표만 쓴 모델도 R² 약 0.8을 냈다.
- **권고**: 대규모 지도화에서는 공간 명시적 검증을 기본으로 삼는다. 자기상관 범위 안의 관측은 독립 시험자료가 아니라 의사반복(pseudoreplicate)으로 다룬다. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/)
- **한계**: 출처: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/)
  - 결과는 사용한 MODIS 변수에 의존한다.
  - 기존 GLAS 기반 지도가 틀렸다고 주장하지는 않는다. GLAS 자료가 비공개라 직접 검증할 수 없었다.
  - 선형 모델은 과적합이 덜했는데(보충 Fig. 1), 이 차이는 충분히 탐구하지 않았다.

#### C10. Strickland et al. (Environmental Health 2007): 좌표 오차로 인한 행정구역 오배정의 Monte Carlo 분석
- **선택 근거**: 이 과제에서는 라벨이 행정경계로 결정된다. 그래서 적대적 원격탐사나 이미지 지오로케이션 논문보다, "미터 단위 좌표 변위 → 점-폴리곤(point-in-polygon) 행정구역 재배정"을 직접 시뮬레이션한 이 1차 연구가 구조적으로 가장 가깝다고 판단했다.
- **서지**: "Quantifying geocode location error using GIS methods". Matthew J. Strickland, Csaba Siffel, Bennett R. Gardner, Alissa K. Berzen, Adolfo Correa. Environmental Health 6:10(2007), DOI 10.1186/1476-069X-6-10 — [Europe PMC 전문](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1852798/fullTextXML)
- **데이터**: 출처: [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1852798/fullTextXML)
  - 지역은 조지아주 애틀랜타 광역권의 Fulton·Gwinnett 카운티다.
  - MACDP 기록 665건을 무작위로 뽑았고, 카운티 코드 오류를 제외해 599건(Fulton 339, Gwinnett 260)이 남았다.
  - 주소마다 독립 지오코드 2개를 만들었다(조지아 OHIP, 상업 벤더).
  - 기준 위치는 세무 필지 폴리곤 안 건물 위에 찍은 점이다. USGS 정사영상(0.3 m/픽셀, 설계 정확도 RMSE 약 3 m)을 겹쳐 376건(62.8%)을 배치했다.
  - 시뮬레이션은 UTM Zone 16N에서 m 단위로 했다.
- **오차 측정**: 지오코드와 기준점 사이의 거리와 각도를 구면 지구(haversine, 고도 300 m 가정)로 계산했다. 방향 편향은 15° 간격 24-bin 로즈 플롯(Fig. 2)과 Rayleigh 검정으로 확인했다. — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1852798/fullTextXML)
- **교란 모델(Monte Carlo)**: 카운티마다 무작위 지오코드 5,000개를 만들어 point-in-polygon으로 Census 2000 tract를 배정했다. 각 점을 균등 무작위 각도로, 경험적 오차 분포에서 뽑은 거리만큼 이동시켰다. 이를 기관·카운티마다 5,000회 반복해 잘못된 tract에 떨어진 비율을 기록했다. 경계까지 거리별 분석은 하지 않았다. — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1852798/fullTextXML)
- **결과**: 출처: [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1852798/fullTextXML)
  - 중위 오차(Table 2): 전체 벤더 71 m, OHIP 91 m다. Fulton은 61 m와 77 m, Gwinnett은 84 m와 104 m다.
  - 90분위수(Table 2): 벤더 약 281 m, OHIP 약 301 m다. 최대 오차는 벤더 1,500 m, OHIP(Fulton) 20,677 m다.
  - 방향: 균등했다(Rayleigh 검정 모두 p>0.2).
  - tract 오배정률(본문 서술): Fulton은 벤더 4.5%(4.0–5.0), OHIP 5.3%(4.8–5.9)다. Gwinnett은 벤더 4.8%(4.3–5.4), OHIP 5.2%(4.7–5.8)다. 괄호 구간의 정의는 미확인이다.
  - Gwinnett은 오차가 더 큰데도 오배정률이 비슷했다. 저자들은 그 이유를 더 큰 tract 면적으로 설명한다.
- **한계**: 출처: [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1852798/fullTextXML)
  - 위치를 찾지 못한 주소 164건(27.4%)은 오차가 더 클 수 있다.
  - 필지 자료가 있는 카운티가 2곳뿐이다.
  - 오차 원인(도로 자료, 보간, 매칭)을 분리하지 못했다.

### Inferences
아래는 사례별로 우리 실험에 주는 시사점이다. 모두 추론이며 출처가 없다. 우리 실험 조건(17개 시도, WGS84 경위도, 과거 교란 결과)은 과제 배경으로 주어진 정보다.

- **C1 →**
  - Planar Laplace를 무작위 기준선으로 그대로 쓸 수 있다. 반경이 Gamma(2, 1/ε)이므로 평균 변위는 2/ε다(감마분포 평균에서 유도). 예를 들어 평균 100 m를 원하면 ε=0.02 m⁻¹다.
  - 보고는 Fig. 8처럼 "변위 r 이내 확률" 분위수 표 형식으로 한다.
  - 허용 영역 A 밖을 최근접점으로 재매핑하는 절차(Theorem 4.2)는 "같은 시도 안에 머문다"는 라벨 보존 제약의 선례다. 다만 재매핑은 변위 분포를 경계 쪽으로 몰아 왜곡한다. 따라서 우리 기준선에는 기각 표본추출(rejection)을 쓰고 기각률을 보고하는 편이 낫다.
- **C2 →**
  - 탐지 임계값을 "깨끗한 데이터의 자연 오차 분포의 분위수"로 정한 방식이 선례다. 우리 탐지기도 POI 좌표의 자연 오차를 기준으로 해석해야 한다. 미국 지오코딩의 중위 오차는 71–91 m다(C10).
  - 그렇게 보면 0.7–3.6 m 변위가 AUC 0.500인 것은 실패라기보다 "탐지할 수 없는 영역"에 해당할 가능성이 크다.
  - 공격 성공을 km 변위나 면적처럼 물리량으로 정의하는 방식도 따를 만하다.
  - 은닉 제약(도로망에서의 의미적 유사성)은 우리 실험의 "같은 시도 유지 + 업종 코드와의 정합(예: 해상이나 산지 위 음식점 배제)" 같은 타당성 제약을 설계하는 선례다.
- **C3 →**
  - 예산을 정규화 단위로만 정의하면 물리적 의미가 사라진다. 우리도 표준화 좌표 공간에서 ε를 쓰면 같은 문제가 생기므로, 예산은 m로 정의하고 변환식을 명시해야 한다.
  - 무작위 선택 기준선(PGD-Random 대응)을 함께 보고한다.
  - 저하율 공식의 분모를 명시한다.
  - white-box와 전이 공격을 따로 보고한다. Liu et al.에서도 68.65%와 56.67%로 차이가 났다.
  - TDNS의 피해 노드 선택은 우리 실험에서 "경계 근처 POI를 saliency나 경계 거리로 고르는 것"에 대응한다.
- **C4 →**
  - 탐지기 평가에는 AUC 외에 저FPR 구간의 TPR(예: TPR@1%FPR)을 추가한다.
  - Geo-Ind를 m 반경(r=400 m)으로 파라미터화한 사례는 POI 맥락의 선례다.
  - 취약성이 저밀도 위치에 몰리므로, 결과를 국소 POI 밀도별로 층화한다.
- **C5 →**
  - 우리 탐지기의 최단 주기 130–190 km는 Space2Vec 최적 λ_min(50 m)보다 약 2,600–3,800배 거칠다. λ_min을 1 km로만 키워도 Space2Vec 성능이 rbf보다 떨어졌다(0.121).
  - 재설계 인코딩은 m 단위 투영 좌표에 다중 스케일 sin/cos를 적용한다. 후보는 λ_min∈{10, 50, 100 m}, λ_max≈연구 영역 크기(수백 km), S=32–64다.
  - 한국에서는 EPSG:5179(Korea 2000 / Unified CS) 같은 m 단위 투영이 Space2Vec의 EPSG:5070에 대응한다. 이는 일반 측지 지식이며, 이 조사에서 출처로 검증하지는 않았다.
- **C6 →**
  - 전 지구용 인코더(SH의 L 10–30, DFS의 r_min≥1°)의 실용 해상도는 도(°) 단위다. 1°는 약 111 km이므로, 우리 탐지기의 130–190 km 주기는 사실상 "전 지구 인코더 수준의 해상도"였다.
  - 한국처럼 좁은 영역에는 전 지구 인코더보다 지역 투영 기반 다중 스케일 인코딩이 맞다.
  - SirenNet처럼 주파수를 학습하는 방식은 대안이 될 수 있다. 극지 아티팩트는 한국 범위와 무관하다.
- **C7 →**
  - 위상 변화는 2πδ/λ다. δ=3.6 m, λ=130 km이면 약 1.7×10⁻⁴ rad이고, δ=1 km이면 약 0.048 rad다. 따라서 이 인코딩을 쓰는 탐지기의 입력 변화는 거의 0이고, AUC 0.500은 설계에서 예견된다.
  - 반대로 σ나 λ_min을 지나치게 미세하게 잡으면 과적합과 좌표 암기가 생긴다(C9의 RFXY 결과와 연결). 따라서 λ_min은 공간 블록 검증 세트로 스윕해야 한다.
- **C8 →**
  - 테스트 점마다 지리 공간과 특징 공간 각각에서 최근접 학습점까지의 거리를 계산하고, 그 분포를 보고한다.
  - AOA 밖(섬, 희소 지역)의 성능은 따로 보고한다.
  - 도심 POI처럼 군집된 표본에서는 random CV가 낙관적이다(0.021 vs 0.039).
- **C9 →**
  - 좌표만 쓴 모델이 높은 성능을 내면, 모델이 공간 근접성을 이용하고 있다는 신호다.
  - B-LOO처럼 "버퍼 거리별 성능 곡선"을 그리고, 잔차 variogram으로 자기상관 범위를 추정해 블록 크기를 정한다.
- **C10 →**
  - "무작위 변위 → 행정 라벨 변경률" Monte Carlo는 그대로 재현할 수 있다. 균등 각도에 거리 분포(고정 r, 원판 균등, Planar Laplace, 경험적 지오코딩 오차 중 하나)를 조합하고, 17개 시도 폴리곤에 point-in-polygon을 적용하면 된다.
  - 이렇게 얻은 값은 공격 없이 생기는 "기저 경계 교차율"이다. 적대 공격의 성공률은 반드시 이 값과 비교해야 한다.
  - 같은 오차에서도 큰 구역은 오배정률이 낮았다(Gwinnett). 따라서 결과를 시도별 면적과 경계 길이로 층화한다.

### Gaps
- Roberts et al.(2017) 본문은 읽지 못했다(Wiley 403, PDF 파싱 불가, Semantic Scholar 초록 null). 그래서 블록 크기 권고나 시뮬레이션 수치를 인용할 수 없다.
- Crowd-GPS-Sec(S&P 2018)과 Trust the Crowd(NDSS 2021)는 PDF만 있어 본문을 읽지 못했다. 탐지 지연, FPR, 위치추정 오차(m) 같은 수치는 미확인이다.
- POI 분류·추천 모델에 대한 "좌표 교란 evasion 공격"의 1차 논문은 이번 탐색 범위에서 찾지 못했다. LOKI 원문도 미검증이다.
- "Where's Wally?"(Polakis et al., CCS 2015)는 거리 반올림 같은 위치 근접 서비스의 난독화를 스푸핑 좌표 질의로 무력화한 연구로 관련성이 높다. 그러나 PDF만 있어 검색 요약만 봤고 사례에서 제외했다 — [Columbia PDF](https://www.cs.columbia.edu/~angelos/Papers/2015/ccsfp064-polakis.pdf).
- C6(Rußwurm)의 L과 해상도 관계 서술이 공식과 맞지 않는다. 원문 PDF로 재확인이 필요하다.
- C1의 비교 절 ε 단위와 C4의 ε_G 단위가 명시되어 있는지 확인하지 못했다.

## Q1. 좌표 교란 예산을 어떻게 정의하고(국소 투영 m, 측지거리) 보고해야 하는가

### Takeaway
선례는 공통적으로 예산을 평면 유클리드 m 또는 측지 m로 정의한다. 결과는 예산 값 하나가 아니라 변위의 분포(분위수, 방향 분포)로 보고한다. 정규화 단위로만 정의한 예산(C3)은 물리적 해석이 불가능한 반례다.

### Cited Findings
- Geo-Ind의 ε는 거리 단위의 역수로 정의되고, 사용자는 (ℓ, r)로 지정한다(ε=ℓ/r). 결과는 "보고 위치가 1 km/690 m/560 m/390 m 안에 들 확률 0.992/0.95/0.9/0.75"처럼 변위 분위수로 제시된다(Fig. 8). — [C1 ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
- Geo-Ind는 유한 정밀도와 격자 이산화 때문에 보장이 깨질 수 있다고 보고, r_max 범위 안에서 ε′ 보정 조건을 제시한다. — [C1 ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
- Strickland et al.은 다음과 같이 했다. — [C10 Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1852798/fullTextXML)
  - 오차 거리를 haversine(구면 지구)으로 계산했다.
  - 시뮬레이션은 UTM 16N(m)에서 수행했다.
  - 경험적 CDF(중위·90분위·최대, Table 2)와 방향 분포(로즈 플롯, Rayleigh 검정, Fig. 2)를 함께 보고했다.
- Space2Vec은 좌표를 EPSG:5070(m)으로 투영한 뒤 모든 스케일 파라미터를 m로 지정했다. — [C5 ar5iv](https://ar5iv.labs.arxiv.org/html/2003.00824)
- Liu et al.의 예산은 정규화 속도 단위(ε=0.5, [0,1] 정규화)이며 물리 단위로 환산되지 않았다. 탐지 가능성 평가도 없다. — [C3 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.02447)
- Narain et al.은 공격 성공을 의도 목적지로부터의 변위(km)와 도달 가능 면적 비율로, 은닉성을 실측 센서 오차의 분위수 임계값으로 정의했다. — [C2 ar5iv](https://ar5iv.labs.arxiv.org/html/1808.03515)

### Inferences
- **정의**: 예산 δ는 POI마다 국소 접평면(ENU) m에서 L2 원판으로 정의한다. 경위도로의 역변환은 Δφ=δ_N/R_M, Δλ=δ_E/(R_N cosφ)로 한다(일반 측지 지식).
  - 경위도에서 L∞ 상자로 예산을 잡으면 한국 위도(약 33–38.6°N)에서 경도 1°가 위도 1°의 약 0.78–0.84배 길이다. 그래서 상자가 동서 방향으로 찌그러지고 비등방이 된다.
  - 달성 변위는 측지거리(Karney/Vincenty)로 다시 측정한다.
- **표준화 공간 변환**: 경도 std 0.9°는 약 80 km, 위도 std 1.1°는 약 122 km다. 따라서 1 km 예산은 표준화 공간에서 약 0.008–0.0125 std에 불과하다.
  - 과거 실험의 "예산 10–1000 m인데 중위 변위 0.7–3.6 m" 괴리는 다음 중 하나일 수 있다: 스텝 크기를 표준화나 도 단위로 잡은 오류, 첫 성공 시 조기 종료, 거친 인코딩으로 인한 기울기 소실, 투영·클리핑.
  - 재설계 시 "예산 대비 달성 변위 비율"을 반복마다 로깅해 원인을 분리해야 한다.
- **보고 항목(예산별)**:
  - 달성 변위의 중위·90분위·최대값.
  - 예산의 95% 이상을 소진한 표본 비율.
  - 방향 분포.
  - 라벨 변경률.
  - 경계 교차율.
  - 경계 거리가 예산보다 작은 표본에 한정한 성공률.
  - 자연 오차 분포와의 비교(Q5 참조).

### Gaps
- 좌표 특징을 가진 표형(tabular) 분류기에 대해 m 예산을 정의한 1차 적대 공격 논문은 찾지 못했다.
- 한국 POI 데이터의 지오코딩 오차(자연 오차) 분포에 대한 1차 자료는 이번 조사 범위 밖이다.

## Q2. 어떤 무작위 교란 기준선이 쓰이는가 (Planar Laplace, 균등 원판 등)

### Takeaway
1차 문헌에서 확인된 무작위 기준선은 네 가지다. 이번 조사 범위에서 "균등 원판(uniform disk)"을 명시적 기준선으로 쓴 1차 논문은 확인하지 못했다.
- Planar Laplace(C1)
- 균등 각도와 경험적 거리 분포를 결합한 Monte Carlo 변위(C10)
- 무작위 피해 노드 선택과 균등 잡음(C3)
- 무작위 추측 확률(C4)

### Cited Findings
- **Planar Laplace**: 각도는 U[0,2π), 반경은 Gamma(2, 1/ε)이며 Lambert W 역CDF로 표본을 뽑는다. 사전분포에 의존하지 않는 기법 가운데 LP가 가장 좋았고, cloaking보다 우수했다(100 m 셀 9×9 격자). — [C1 ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
- **Geo-Ind를 POI 추천 방어로 적용**: ε_G=0.01, 0.05, r=400 m로 적용하자 LocExtract ASR이 30%에서 1%로 줄고 유틸리티는 약 10% 떨어졌다. — [C4 arXiv HTML](https://arxiv.org/html/2310.18606v2)
- **경험적 오차 기반 Monte Carlo**: 균등 무작위 각도에 경험적 오차 분포에서 뽑은 거리를 결합했다. 카운티당 5,000점 × 5,000회 반복에서 tract 오배정률은 4.5–5.3%였다. — [C10 Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1852798/fullTextXML)
- **무작위 선택 기준선**: PGD-Random(4.9876)과 MIM-Random(5.3645)을 제안 기법(6.1329, PEMS-BAY G-MAE)과 비교했다. METR-LA에서는 PGD-Random이 오히려 STPGD-TDNS보다 G-MAE가 높았다. 대리 라벨에는 U(−ε/10, ε/10) 균등 잡음을 썼다. — [C3 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.02447)
- **무작위 추측 기준선**: LocExtract 0.04%, TrajExtract 약 10⁻⁸%를 기준으로 공격 효과를 판정했다. — [C4 arXiv HTML](https://arxiv.org/html/2310.18606v2)

### Inferences
- 모든 적대 공격 예산 b에 대해, 같은 b를 쓰는 무작위 기준선 세 가지를 같은 지표로 보고할 것을 권고한다.
  1. 고정 반경 링: 변위 =b, 방향 균등. 주어진 최대 변위에서 경계를 넘을 확률이 가장 크다.
  2. 균등 원판: 반경 ≤b.
  3. Planar Laplace: 평균 변위를 b/2 등으로 맞춘다(ε=2/평균).
- 과거 실험에서 적대 공격의 라벨 변경률이 "고정 반경 링" 기준선보다 낮았다면, 그 공격은 무작위보다 못한 것이다.
- C3에서 무작위 선택이 제안 기법을 이긴 경우(METR-LA)는, 무작위 기준선 없이 공격 효과를 주장하면 위험하다는 점을 보여 준다.

### Gaps
- 균등 원판 기준선을 명시적으로 쓴 1차 논문은 이번에 확인하지 못했다.
- Planar Laplace를 적대 공격의 대조군으로 직접 쓴 1차 논문도 확인하지 못했다.

## Q3. m–km 스케일을 포착하는 좌표 인코딩은 무엇이고, 거친 인코딩이 실패한다는 근거는 무엇인가

### Takeaway
과제 스케일에 맞춘 다중 스케일 sinusoid 인코딩이 단일 스케일이나 거친 인코딩보다 일관되게 우수하다. Space2Vec에서 최적 최소 파장은 50 m였다. 근거는 세 가지다.
- 최소 파장을 1 km로 키우기만 해도 성능이 기준선 아래로 떨어진다(C5).
- 스케일 σ가 너무 작으면 과평활된다(C7).
- 전 지구 인코더의 실용 해상도는 도(°) 단위다(C6).

### Cited Findings
- **Space2Vec 수치**: 위치 모델 test MRR은 theory(λ_min=50 m) 0.144, grid 0.139, rbf 0.123, tile 0.120, direct 0.090이다. theory를 λ_min=1 km로 바꾸면 0.121이다. clustered POI(r≤100 m)에서 theory 0.127, tile 0.108, direct 0.080이다. — [C5 ar5iv](https://ar5iv.labs.arxiv.org/html/2003.00824)
- **Space2Vec 설정**: λ_min=50 m, λ_max=40 km, S=64이고, λ_max는 연구 영역 크기로 정한다. 저자들은 단일 스케일 기준선이 "한 스케일의 분포만 잘 처리"한다고 결론지었다. — [C5 ar5iv](https://ar5iv.labs.arxiv.org/html/2003.00824)
- **Tancik의 spectral bias**: MLP는 고주파 성분에 비현실적으로 느리게 수렴한다(NTK 스펙트럼 감쇠). — [C7 프로시딩](https://proceedings.neurips.cc/paper/2020/hash/55053683268957697aa39fba6f231c68-Abstract.html)
- **Tancik의 스케일 효과**: Gaussian Fourier features에서는 분포 형태보다 스케일 σ가 중요하다. σ가 작으면 과평활, 크면 고주파 아티팩트가 생긴다. Table 1에서 Text PSNR은 no mapping 18.40, Gaussian 30.47이다. — [C7 ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)
- **Rußwurm의 비교**: 전 지구 과제에서 SH+SirenNet과 SH+FcNet이 최고였다(checkerboard 95.8, land-ocean 95.9). Direct+Linear는 각각 8.1과 71.4였다. — [C6 arXiv HTML](https://arxiv.org/html/2310.06743)
- **Rußwurm의 해상도 탐색 범위**: DFS의 r_min은 1°–90°에서, SH의 L은 10–30에서 탐색했다. SirenNet도 합성 데이터에서 격자 간격이 약 6°보다 작아지면 정확도가 떨어졌다. — [C6 arXiv HTML](https://arxiv.org/html/2310.06743)
- **좌표만 쓴 모델의 성능**: 좌표만 쓴 RF(RFXY)가 전체 모델과 비슷했다. 이는 고해상도 좌표 정보가 공간 근접성 암기로 이어질 수 있음을 보여 준다. — [C9 PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/)

### Inferences
- 우리 탐지기의 최단 주기 130–190 km는 C6 전 지구 인코더의 최소 해상도(1°≈111 km)와 같은 수준이고, C5 최적 λ_min(50 m)보다 3자릿수 이상 거칠다.
  - 위상 변화(2πδ/λ)로 보면, 관측 변위 0.7–3.6 m에서 인코딩 특징의 변화는 최대 약 2×10⁻⁵–1.7×10⁻⁴다. 따라서 AUC 0.500은 인코딩 단계에서 이미 정해진 결과다.
- **재설계 제안**:
  - (a) 탐지기와 분류기 모두 m 투영 좌표에 Space2Vec식 다중 스케일 인코딩을 적용한다. λ_min은 {10, 50, 100 m}, λ_max는 국토 범위(수백 km), S는 32–64에서 탐색한다.
  - (b) λ_min과 σ는 공간 블록 검증으로 고른다(Q4). C7의 과적합 경고와 C9의 좌표 암기 위험 때문이다.
  - (c) 경계 거리나 경계 방향 같은 기하 특징은 탐지기 입력으로는 유용하다. 다만 분류기에 넣으면 라벨(시도)을 거의 직접 누설하므로 분리해야 한다.
- 탐지 대상 변위가 m 단위라면, 탐지기에서 중요한 것은 인코딩보다 "자연 오차 대비 이상성"일 수 있다. 원본 좌표가 건물이나 도로망 위에 있는지, 같은 주소의 다른 레코드와 일치하는지가 그 예다. 이는 C2의 일관성 검사와 같은 발상이다.

### Gaps
- 국가나 시도 규모(수백 km)에서 m 단위 λ_min의 효과를 직접 검증한 1차 논문은 확인하지 못했다. Space2Vec은 Las Vegas 도심, Rußwurm은 전 지구 규모다.
- Sphere2Vec은 검토하지 않았다.

## Q4. 공간 CV·블로킹은 누수로 인한 성능 과대를 어떻게 보여 주며, 17-region 분류에는 어떤 분할을 써야 하는가

### Takeaway
Ploton et al.에서 random CV의 R²는 0.53이었지만, 150 km 군집 기반 spatial CV에서는 0.14였다. 100 km를 넘는 버퍼에서는 거의 0이었다. 군집 표본에서는 random CV가 오차를 절반 가까이 과소추정했다(RMSE 0.021 vs 0.039, 실제 0.043).

17-region 분류에서는 지역(클래스) 전체를 홀드아웃할 수 없다. 따라서 공간 블록·버퍼 분할과 동일 위치 그룹 분할을 기본으로 하고, random 분할과의 격차를 함께 보고해야 한다.

### Cited Findings
- **Ploton의 검증 비교**: 출처: [C9 PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/)
  - random 10-fold CV: R² 0.53, RMSPE 56.5 Mg/ha.
  - spatial 44-fold CV(150 km 계층 군집): R² 0.14, RMSPE 77.5 Mg/ha. null 모델 RMSPE는 82 Mg/ha다.
  - B-LOO: 0 km에서 R² 약 0.50, 약 50 km에서 약 0.15, 100 km를 넘으면 거의 0이다(Fig. 5a).
- **Ploton의 자기상관 진단**: AGB의 자기상관 범위는 약 120 km다. 잔차 자기상관은 모델에 흡수되어 잔차 진단으로는 보이지 않는다(Fig. 2c). — [C9 PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/)
- **Meyer & Pebesma의 군집 표본 결과**: random CV RMSE 0.021, spatial CV 0.039, 실제 0.043이다. 저자들은 무작위 표본에는 random CV, 군집 표본에는 spatial CV가 맞다고 권고했다. AOA 밖 RMSE는 0.38로 AOA 안(0.07)의 5배 이상이다. — [C8 ar5iv](https://ar5iv.labs.arxiv.org/html/2005.07939)
- **Space2Vec의 분할**: POI 실험은 80/10/10 분할이며, 공간 분할 여부는 확인되지 않는다. — [C5 ar5iv](https://ar5iv.labs.arxiv.org/html/2003.00824)
- **Liu et al.의 분할**: 시간순 70/10/20 분할로 시간 누수를 피했다. — [C3 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.02447)
- **Roberts et al.(2017)**: 서지(Ecography 40:913–929)만 확인했다. 내용은 인용할 수 없다. — [S2 기록](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1111/ecog.02881?fields=title,authors,venue,year,abstract,journal)

### Inferences
17개 시도 분류에 대한 분할 권고안이다.
1. **동일 위치 그룹화**: 같은 좌표나 같은 건물(예: 10 m 격자 셀)의 POI는 하나의 그룹으로 묶어 반드시 같은 fold에 둔다. 좌표가 사실상 라벨을 결정하므로, 같은 건물의 다른 업종이 train과 test에 나뉘면 근접 중복 누수가 생긴다.
2. **기본 분할은 공간 블록 CV**:
   - 블록은 시도보다 작게 잡는다. 지역 홀드아웃은 클래스를 통째로 제거하므로 불가능하다. 세종처럼 작은 시도도 여러 블록을 갖도록 5–20 km 격자를 후보로 둔다.
   - 블록을 할당할 때 각 fold에서 17개 클래스의 비율을 층화한다.
   - test 블록 둘레에 버퍼를 두고 그 안의 학습 표본을 제거한다. 버퍼 폭은 잔차 variogram 범위로 정하거나, 0–50 km 스윕으로 정한다(C9 방식).
3. **random 분할도 함께 보고**: random 분할 성능을 같이 보고해 과대 정도를 정량화한다(C9의 0.53 vs 0.14 비교에 해당).
4. **근접성 지표 보고**: 테스트 점마다 학습점까지의 지리 최근접거리와 특징 공간 DI(C8)를 보고한다. 성능은 경계 거리 구간과 AOA 안팎으로 층화해 보고한다.
5. **적대 실험의 테스트 격리**: 대리모델과 탐지기는 train fold로만 학습한다. 공격 하이퍼파라미터는 validation 블록에서만 고른다. 탐지기 평가용 깨끗한·적대 쌍은 test 블록에서만 만든다.
6. **경계 근처 표본의 비중**: 경계 근처 표본은 블록 분할에서 test 쪽 비중이 달라질 수 있다. 따라서 fold별 "경계 1 km 이내 표본 비율"을 기록해 분할 간 비교 가능성을 확인한다.

### Gaps
- Roberts et al.(2017)의 블록 크기 권고(자기상관 범위 대비)와 시뮬레이션 수치는 원문으로 확인하지 못했다.
- 결정적 기하 규칙(점-폴리곤)이 라벨인 분류 과제에서 spatial CV를 평가한 1차 논문은 찾지 못했다.
- 한국 시도 면적(예: 세종 약 465 km²)은 일반 지식이며, 이 조사에서 출처로 검증하지 않았다.

## Q5. 경계 거리 분석의 선례가 있는가 (경계 근처에 공격이나 오류가 몰리는 현상)

### Takeaway
"미터 단위 무작위 변위 → 점-폴리곤 행정구역 재배정률"을 Monte Carlo로 측정한 1차 선례는 있다(C10, 미국 tract 오배정 4.5–5.3%, 중위 오차 71–91 m). 그러나 이번에 읽은 1차 문헌 가운데 오배정이나 공격 성공을 "경계까지 거리"의 함수로 분해한 연구는 확인하지 못했다. 경계 거리 층화 분석은 우리 실험이 새로 기여할 수 있는 부분이다.

### Cited Findings
- **C10 설계와 결과**: 균등 각도와 경험적 오차 거리로 변위시킨 뒤 point-in-polygon으로 다시 배정했다. Fulton은 4.5%(벤더)와 5.3%(OHIP), Gwinnett은 4.8%와 5.2%가 잘못된 tract로 갔다. 이 연구는 경계 거리별 분석을 하지 않았다. — [C10 Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1852798/fullTextXML)
- **구역 면적 효과**: Gwinnett은 중위 오차가 약 35% 더 큰데도 오배정률이 비슷했다. 저자들은 그 이유를 더 큰 tract 면적으로 설명한다. — [C10 Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1852798/fullTextXML)
- **영역 제약의 선례(C1)**: Geo-Ind는 허용 영역 A 밖의 표본을 A∩G의 최근접점으로 재매핑해도 보장이 유지됨을 보였다(Theorem 4.2). — [C1 ar5iv](https://ar5iv.labs.arxiv.org/html/1212.1984)
- **은닉 제약의 선례(C2)**: Narain et al.은 탐지기를 피하는 제약(도로망 위의 의미적 유사 경로)으로 공격 공간을 정의하고, 그 안에서 도달 가능한 변위와 면적을 쟀다. — [C2 ar5iv](https://ar5iv.labs.arxiv.org/html/1808.03515)
- **저밀도 취약성(C4)**: 방문 사용자나 주변 체크인이 적은 위치가 멤버십 추론에 더 취약했다(Fig. 4). 이는 공간 밀도에 따라 취약성이 달라짐을 보여 준다. — [C4 arXiv HTML](https://arxiv.org/html/2310.18606v2)

### Inferences
- **경계 교차 확률(기하 유도)**: 경계가 국소적으로 직선이고, POI와 가장 가까운 시도 경계까지 거리가 s라고 하자.
  - 정확히 d만큼 균등한 방향으로 이동하면, 교차 확률은 d>s일 때 arccos(s/d)/π이고 그 외에는 0이다.
  - 반경 R 원판에서 균등하게 이동하면, 교차 확률은 원의 활꼴 면적 비율 [R²·arccos(s/R) − s·√(R²−s²)]/(πR²)이다.
  - 따라서 예산 b에서 라벨이 바뀔 수 있는 표본은 s<b인 표본뿐이다. 완벽한 분류기라면 적대 공격의 라벨 변경률 상한은 P(s<b)다.
- **보고**: 공격 성공률은 s/b 구간별로 보고한다. 예: s/b<0.25, 0.25–0.5, 0.5–1, >1. s/b>1인 표본에서 라벨이 바뀌었다면 분류기의 결정 경계가 실제 행정경계와 어긋난 것, 즉 모델 오류다. 이는 공격 성공과 구분해야 한다.
- **라벨 보존 공격**: "같은 시도 유지" 제약을 둔 공격은 정의상 s<b 구간에서만 의미가 있다. 이때 실행 가능 집합은 원판과 폴리곤의 교집합이다. 이 집합으로 사영하는 방식(C1의 재매핑에 대응)과 기각 방식의 차이를 기록한다.
- **좌표 거리의 기준**:
  - s는 공식 시도 경계 폴리곤(해안선 포함)에 대해 측지거리로 계산한다.
  - 섬이나 해상 경계처럼 해안선 기준과 행정 경계 기준이 다른 경우를 플래그로 표시한다.
  - 시도별 면적과 경계 길이로 층화한다. C10에서 큰 구역은 오배정률이 낮았다.
- **기저율 산출**: 기저 경계 교차율은 C10의 Monte Carlo로 계산한다. 고정 반경 링, 원판, Planar Laplace를 각 예산 b에 대해 적용한다. 이것이 Q2 무작위 기준선과 같은 값이 되도록 동일한 경계 데이터와 동일한 지표를 쓴다.

### Gaps
- 경계 거리 구간별 오배정률이나 공격 성공률을 보고한 1차 논문(지오코딩, 지오로케이션, 적대 공격 분야 모두)은 이번 탐색과 독해 범위에서 찾지 못했다. Goldberg & Cockburn(2012, ZIP–카운티 보간)은 검색 요약만 봤고, 점 단위 경계 거리 분석이 아니어서 제외했다 — [CDC Stacks 서지](https://stacks.cdc.gov/view/cdc/33342).
- 한국 행정경계(시도) 데이터의 버전과 갱신 이력이 라벨에 주는 영향(경계 변경)은 조사하지 않았다.
