# Instacart Market Basket — Recommendation System

어떤 유저의, 어떤 아이템에 대한, 재구매 여부 데이터가 있을 때, **재구매 확률을 기반으로 하는 아이템 추천 모델을 만들 수 있는가?**

> 세부 EDA 과정, 장바구니 분석(fp-growth) 전체 결과, MF/KNN/LGB 재정렬 실험 상세 결과는 [docs/DETAILED_ANALYSIS.md](docs/DETAILED_ANALYSIS.md) 참고

---

## 핵심 결과

| 방식 | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| **MF (Optuna 튜닝, 채택)** | - | - | **0.1539** |
| KNN (Optuna 튜닝) | - | - | 0.0596 |
| MF + KNN 앙상블 | 0.0187 | 0.0181 | 0.0854 |
| MF + LGB 재정렬 (3차 실험) | 0.0209 | 0.0203 | 0.0809 |

- MF, KNN, MF+KNN 앙상블, MF+LGB 재정렬까지 총 4가지 방식을 NDCG@10 기준으로 비교한 결과 **Optuna로 튜닝한 MF 단독 모델이 가장 우수**
- **MF+KNN 앙상블은 오히려 MF 단독보다 성능이 낮아짐** — 두 모델의 추천 순위가 서로 간섭해 순위가 뒤섞인 것으로 추정
- **MF 점수를 feature로 쓴 LGB 재정렬**은 3차례 실험(feature 구성·후보 개수 조정)을 거치며 성능이 개선됐으나(0.049 → 0.055 → 0.081) MF 단독을 끝내 넘지 못함
- LGB 1차 실험에서 feature importance상 mf_score 기여도가 66%로 가장 높았음에도, MF 원본 순위와 LGB 재정렬 순위 간 스피어만 상관계수가 0.18에 불과해 **순위가 크게 뒤바뀌는 현상** 확인 — 고카디널리티 user_id를 feature로 쓴 것이 원인으로 추정되나 명확히 규명은 못함

## 데이터

**Kaggle Instacart Market Basket Analysis** — [Kaggle 링크](https://www.kaggle.com/c/instacart-market-basket-analysis/data)

### 주요 변수

| 변수명 | 설명 |
|---|---|
| order_id / user_id | 주문 ID / 유저 ID |
| order_number | 유저의 몇 번째 주문인지 |
| order_dow / order_hour_of_day | 주문 요일(0~6) / 시각(0~23시) |
| days_since_prior_order | 직전 주문 경과일 (첫 주문은 결측) |
| product_id / product_name | 상품 ID / 상품명 |
| add_to_cart_order | 장바구니에 담긴 순서 |
| **reordered** | 재구매 여부 (0/1) — **타깃 변수** |
| department_id / department | 상품이 속한 부서(카테고리) |

## 비교 대상 알고리즘

- **Matrix Factorization**: 유저-아이템 구매횟수 행렬을 유저 잠재요인 행렬 × 아이템 잠재요인 행렬로 근사, 두 벡터의 내적이 추천 점수가 됨
- **K-Nearest Neighbors**: 아이템 간 코사인 유사도 기반, 학습 없이 유저가 구매한 아이템과 유사한 아이템에 가중치를 매겨 점수화
- **LightGBM**: MF 추천 점수를 feature로 활용해 재구매 확률을 예측, 그 확률로 추천 리스트를 재정렬(re-ranking)하는 용도로 사용

## 장바구니 분석 키워드

- **support**: 전체 거래 중 아이템 A를 포함하는 거래 비율, P(A)
- **confidence**: A를 구매했을 때 B도 구매할 확률, P(B|A)
- **lift**: A와 B의 연관성 정도, support(A∪B) / (support(A)×support(B))
- **fp-growth**: Apriori와 달리 데이터를 fp-tree로 한 번만 변환해 패턴을 탐색, 대용량 데이터에서 더 빠름

## 평가 지표

- **Precision / Recall @k**: 추천 리스트 중 실제 구매와 일치하는 비율(precision) / 실제 구매 중 추천이 맞춘 비율(recall)
- **NDCG**: 정답 아이템이 추천 순서상 몇 번째에 있는지에 따라 가중치가 감소하는 지표 (상위에 위치할수록 높은 점수)

## 데이터 분리

- **train**: 유저별 과거 주문 내역 / **val**: 유저별 마지막 주문 내역
- 전체 유저 중 학습 안정성을 위해 6,560명만 샘플링

## 분석 흐름

1. PostgreSQL로 instacart 원본 테이블을 train/validation 용도로 가공 (유저별 과거 주문 = train, 유저별 마지막 주문 = val)
2. 전체 데이터를 대상으로 간단한 EDA와 fp-growth 기반 장바구니 분석 수행
3. train 데이터로 MF, KNN 추천 모델을 각각 학습하고, Optuna로 NDCG 기준 하이퍼파라미터 튜닝
4. val 데이터(유저별 마지막 구매 내역)를 기준으로 MF, KNN의 추천 성능을 Precision/Recall/NDCG로 비교
5. MF와 KNN의 추천 결과를 점수 정규화 후 합산하는 방식으로 앙상블하여 성능 변화 확인
6. MF의 추천 점수를 feature로 활용해 LGBoost로 MF 추천 리스트를 재정렬(re-ranking)하는 실험 진행, 총 3회에 걸쳐 feature 구성과 후보 개수를 바꿔가며 성능 비교

## EDA 핵심 발견

- train 기준 총 주문 2,047,377건, 유저 131,209명, 인당 평균 17개 주문(중앙값 11개, 최대 99회 연속 주문)
- 유저 평균 주문 요일은 화~수요일, 평균 주문 시각은 13시
- 거래량 상위 부서: produce(305,022건) > dairy eggs(174,816건) > snacks > beverages > frozen
- fp-growth 분석 결과 support 최고 아이템은 '바나나', lift 최고 조합은 (Organic Garlic) → (Organic Yellow Onion)

## 결론 

추천 시스템에 처음으로 접해본 프로젝트 이므로, 실습형 프로젝트로 보는것이 타당합니다. 

프로젝트 목적에 대해, ML 모델로 개별 유저에게 아이템을 다중분류하듯 직접 추천하는 모델을 만들기는 어렵지만, 아이템 추천을 목적으로 설계된 KNN이나 MF 모델이 내놓은 추천 리스트를 더욱 정교하게 재배치하는 것은 가능하다고 판단합니다. 다만 이번 프로젝트에서는 재배치에 활용할 파생변수가 부족해 MF 모델의 개별 평가지표를 넘어서는 ML 모델을 만들 수는 없었으며, 재구매 여부를 타깃으로 학습한 모델이 실제로 MF의 추천 리스트를 개선하는 데 도움이 되는지는 여전히 의문으로 남습니다.

## 프로젝트 구조

```
instacart-recommendation/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── DETAILED_ANALYSIS.md      # 상세 EDA, fp-growth 결과, MF/KNN/LGB 실험 상세
├── 01_sql/
├── notebooks/
```
