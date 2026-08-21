## History Selection / Query Rewrite Retrieval Ablation

### 실험 설정

* **Multi-turn:** MultiDoc2Dial, 100 queries
* **Single-turn:** SQuAD, 100 queries
* **Retriever:** `BAAI/bge-small-en-v1.5`
* **Top-K:** 5
* **OpenRouter workers:** 100
* **실제 LLM 동시 호출:** 10
* 모든 전략에서 **Valid 100 / Error 0**
* 따라서 이번 결과에서는 `valid metric = effective metric`

---

## 전체 결과

| Dataset       | Strategy             |        R@1 |        R@5 |        MRR | Avg History | Avg Selected |
| ------------- | -------------------- | ---------: | ---------: | ---------: | ----------: | -----------: |
| MultiDoc2Dial | Current              |     0.1600 |     0.3200 |     0.2110 |        7.72 |         0.00 |
| MultiDoc2Dial | **Rewrite**          | **0.4400** | **0.7300** | **0.5540** |        7.72 |         7.72 |
| MultiDoc2Dial | Select               |     0.3500 |     0.6100 |     0.4510 |        7.72 |     **1.80** |
| MultiDoc2Dial | Select → Rewrite     |     0.3300 |     0.5400 |     0.4145 |        7.72 |     **1.80** |
| SQuAD         | **Current**          | **0.7600** | **0.9700** | **0.8387** |        0.00 |         0.00 |
| SQuAD         | Rewrite              |     0.7300 |     0.9500 |     0.8127 |        0.00 |         0.00 |
| SQuAD         | **Select**           | **0.7600** | **0.9700** | **0.8387** |        0.00 |         0.00 |
| SQuAD         | Rewrite after Select |     0.7300 |     0.9500 |     0.8127 |        0.00 |         0.00 |

---

## MultiDoc2Dial: Multi-turn Retrieval

Multi-turn에서는 **full-history Query Rewrite가 압도적으로 가장 좋았어.**

| Strategy         |       R@1 |       R@5 |       MRR | R@5 Δ vs Current |
| ---------------- | --------: | --------: | --------: | ---------------: |
| Current          |     0.160 |     0.320 |     0.211 |                - |
| **Rewrite**      | **0.440** | **0.730** | **0.554** |       **+0.410** |
| Select           |     0.350 |     0.610 |     0.451 |           +0.290 |
| Select → Rewrite |     0.330 |     0.540 |     0.415 |           +0.220 |

Current query만 사용하면:

[
R@5 = 32%
]

인데 full history를 이용해 rewrite하면:

[
R@5 = 73%
]

까지 올라갔어. 절대값으로 **+41%p**, 상대적으로 약 **2.28배**야.

MRR도:

[
0.211 \rightarrow 0.554
]

로 크게 좋아졌고, R@1도:

[
0.16 \rightarrow 0.44
]

로 거의 3배 가까이 증가했어.

즉 **Multi-turn retrieval에서는 현재 query를 그대로 검색하는 것보다 conversational context를 이용해 standalone query로 만드는 것이 매우 중요하다**는 결과야.

---

## History Selection은 효과가 있지만 Rewrite보다 약함

History Selection도 분명 효과가 있어.

[
Current:R@5=0.32
]

에서

[
Select:R@5=0.61
]

로 **+29%p** 올랐어.

더 흥미로운 건 평균 history가:

[
7.72\text{ turns}
]

인데 selector는 평균:

[
1.80\text{ turns}
]

만 남겼다는 거야.

즉 history를 약:

[
\frac{1.8}{7.72}\approx23%
]

까지 줄이면서도 R@5를 32% → 61%로 올렸어.

그래서 **context compression 관점에서는 History Selection 자체는 꽤 잘 작동한다**고 볼 수 있어.

---

## 그런데 Select → Rewrite가 오히려 떨어짐

예상과 달리:

[
Select \rightarrow Rewrite
]

가 가장 좋지 않았어.

결과는:

[
R@5:
Rewrite;0.73

>

Select;0.61

>

Select\rightarrow Rewrite;0.54

>

Current;0.32
]

이야.

이건 꽤 중요한 결과야.

가능성이 높은 해석은 **selector가 retrieval에 필요한 정보를 너무 공격적으로 제거했다**는 거야.

Full-history Rewrite에서는 LLM이 7.72 turn 전체를 보고:

> 어떤 entity/context가 실제로 query rewrite에 필요한지

스스로 판단할 수 있어.

반면:

[
History
\rightarrow
Selector
\rightarrow
1.8 turns
\rightarrow
Rewrite
]

에서는 selector 단계에서 중요한 정보 하나가 빠지면 **rewrite 모델이 그 정보를 다시 복구할 방법이 없어.**

즉 pipeline이:

[
\text{information bottleneck}
]

을 만든 셈이야.

---

## SQuAD: Single-turn Retrieval

Single-turn에서는 반대 결과가 나왔어.

| Strategy         |       R@1 |       R@5 |       MRR |
| ---------------- | --------: | --------: | --------: |
| **Current**      | **0.760** | **0.970** | **0.839** |
| Rewrite          |     0.730 |     0.950 |     0.813 |
| **Select**       | **0.760** | **0.970** | **0.839** |
| Select → Rewrite |     0.730 |     0.950 |     0.813 |

SQuAD는 애초에 standalone query이기 때문에 현재 query 자체가 이미 충분해.

Rewrite를 추가하면 오히려:

[
R@1:0.76\rightarrow0.73
]

[
R@5:0.97\rightarrow0.95
]

[
MRR:0.839\rightarrow0.813
]

로 조금 떨어졌어.

즉 **이미 완성된 standalone query를 LLM으로 다시 rewrite하면 information drift나 unnecessary paraphrasing 때문에 retrieval이 조금 악화될 수 있다**고 해석할 수 있어.

---

## Select가 SQuAD에서 Current와 완전히 같은 이유

SQuAD에는:

```text
history = []
```

이기 때문에 selector는 아무것도 하지 않아.

그래서:

[
Select = Current
]

가 정확히 나오는 게 정상이고, 이번 실험의 sanity check도 잘 통과한 거야.

마찬가지로 SQuAD에서:

[
Select\rightarrow Rewrite = Rewrite
]

가 나온 것도 구조적으로 당연해.

---

# 핵심 결론

이번 결과는 꽤 명확해.

### Multi-turn query

[
\boxed{\text{Full History} \rightarrow \text{Rewrite} \rightarrow \text{Retrieval}}
]

이 가장 좋음.

MultiDoc2Dial:

[
\boxed{R@5=0.73,\quad MRR=0.554}
]

### Standalone query

[
\boxed{\text{Current Query} \rightarrow \text{Retrieval}}
]

이 가장 좋음.

SQuAD:

[
\boxed{R@5=0.97,\quad MRR=0.839}
]

따라서 production 구조로 보면 **History Selection을 무조건 retrieval 전에 넣는 것보다는 먼저 "현재 query가 history-dependent인가?"를 판단하는 router를 두는 구조**가 더 자연스러워 보여.

[
\text{Query}
\rightarrow
\begin{cases}
\text{Standalone} &\rightarrow \text{Current Retrieval}\
\text{Context-dependent} &\rightarrow \text{Full-history Rewrite}\rightarrow\text{Retrieval}
\end{cases}
]

이번 결과만 놓고 보면 **`History Selection → Rewrite`를 기본 pipeline으로 채택할 근거는 없고**, 오히려 **Full-history Rewrite가 가장 강한 multi-turn retrieval baseline**이라고 보는 게 맞아.
