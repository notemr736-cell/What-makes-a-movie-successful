# EDA Report: What Makes a Movie Successful?

**Data:** `data/processed/movies_merged_clean.csv` (read-only). Produced by `eda.py`; all figures are in `outputs/`, and every number below is in `outputs/eda_stats.json`.

**Scope:** 4,795 released films. Money-based analyses use the **3,210 released films with both budget and revenue known**.

**Success measures used:**
- **Revenue:** worldwide revenue, in USD.
- **Revenue multiple:** revenue ÷ budget.
- **Rating:** TMDB `vote_average`, out of 10.

**Caveats:**
- Money is in **nominal USD**, not adjusted for inflation.
- Revenue is worldwide gross. The studio's actual profit is unknown, because marketing costs and the theatres' share of ticket sales aren't in the data.
- The films with known budget and revenue are skewed toward larger, better-documented releases.

---

## 1. Key findings

1. **Budget is the strongest pre-release driver of revenue.** Budget and revenue have Spearman ρ = 0.67 (r = 0.62 on log scales). Bigger films earn more in absolute terms.
2. **Big budgets don't buy a better *multiple*.** The median revenue multiple is 4.9× for films under $5M, about 2.0× for $20–100M films, and 2.8× for $100M+ films. Budget is slightly *negatively* related to the multiple (ρ = −0.14).
3. **$100M+ films rarely lose money on paper.** Only 8% earned less than their budget, against 23–28% for mid-budget films.
4. **Genre matters for scale.** Animation (median $197M), Adventure, Fantasy and Family (about $128M each) earn the most. Drama, Western and Documentary earn the least. On revenue multiple, Music (3.1×), Horror (2.9×) and Animation (2.8×) lead.
5. **Commercial and critical success are different targets.** Rating barely tracks revenue (ρ = 0.13). Drama, History, War and Documentary rate highest but earn below the median. Horror rates lowest (5.9) but has one of the best multiples.
6. **Release timing matters.** June, July and December releases have about 2.5–4× the median revenue of January and September releases ($91–112M vs $28–37M).
7. **Audience-engagement metrics are the strongest correlates of revenue**: vote count ρ = 0.75 and popularity ρ = 0.70. They are measured **after release**, so they would leak the answer into a pre-release predictor (see §7).

---

## 2. Budget & revenue

![Budget and revenue distributions](outputs/01_budget_revenue_distribution.png)

- Both are heavily right-skewed: budget skew is 2.2 and revenue skew is 3.9.
  - Median budget is **$24M** (mean $37M).
  - Median revenue is **$52M** (mean $118M).
  - On a log scale both are roughly bell-shaped. **Use log(revenue) or log(budget) in models.**
- Revenue is concentrated: the top 10% of films account for **47%** of all revenue.
- **76%** of films out-grossed their budget and **47%** reached at least 2.5×, a common rough break-even point once marketing and the theatres' share are counted. The median multiple is **2.3×**.

![Budget vs revenue](outputs/02_budget_vs_revenue.png)

The scatter plot shows a strong upward trend. Spread is wide at low budgets: small films either break out (*Rocky*, *Saw*, *The Devil Inside* earned about 100×) or vanish. Spread narrows above roughly $50M.

![Budget tiers](outputs/03_budget_tiers.png)

| Budget tier | Films | Median revenue | Median multiple | Earned < budget | Median rating |
|---|---|---|---|---|---|
| < $5M | 482 | $9.2M | 4.9× | 20% | 6.7 |
| $5–20M | 911 | $29.9M | 2.3× | 28% | 6.4 |
| $20–50M | 960 | $65.8M | 2.0× | 28% | 6.2 |
| $50–100M | 579 | $142.0M | 2.0× | 23% | 6.2 |
| $100M+ | 278 | $393.8M | 2.8× | 8% | 6.4 |

The mid-budget range ($5–50M) is the riskiest. Low-budget films have the highest multiples but are also where survivorship bias is strongest: low-budget flops are less likely to have a recorded revenue at all.

## 3. Genres

![Genres](outputs/04_genres.png)

- Films can have several genres, so genre groups overlap. Foreign and TV Movie were left out because each had fewer than 30 films with known money values.
- **Highest median revenue:**
  - Animation: $197M
  - Adventure: $129M
  - Fantasy: $128M
  - Family: $128M
  - Action: $89M

  These are also the most expensive genres (median budget $45–75M).
- **Best median multiple:**
  - Music: 3.1×
  - Horror: 2.9×
  - Animation: 2.8×
  - Documentary: 2.7×

  Horror is the classic low-cost, high-return genre: median budget $14M.
- **Weakest multiple:** Western (1.8×) and History (1.9×).
- **Highest rated:** Documentary (6.9), then History, War and Western (6.8 each). **Lowest rated:** Horror (5.9) and Comedy (6.1).

## 4. Runtime

![Runtime](outputs/05_runtime.png)

- The median runtime is 104 min, and the middle half of films run 94–118 min.
- Longer films earn more: median revenue is $36M for films under 90 min and $128M for 135–149 min (ρ = 0.22).
- Longer films are also rated higher: from 5.9 to 7.2 (ρ = 0.39). This is the strongest link to rating among the features examined.
- This is likely confounded. Prestige dramas and franchise blockbusters both tend to run long, so runtime may stand in for "type of production" rather than cause success itself.

## 5. Release date

![Release year](outputs/06_release_year.png)

- The dataset spans 1916–2017, but **73% of films were released from 2000 onwards**; the peak is 2009 with 246 films. Pre-1980 films are sparse and mostly famous survivors, which is why they have very high multiples (*Gone with the Wind*, *Snow White*).
- 2016 is partly covered and 2017 has only one film.
- Median budget and revenue both rose after 1980, partly because of inflation, since values are nominal.

![Release month](outputs/07_release_month.png)

- **Summer** (May to July) and the **holiday season** (November and December) have the highest median revenue, $81–112M.
- **September** ($28M, despite the most releases) and **January** ($37M) have the lowest.
- Revenue multiples follow the same pattern: 2.6–2.9× in peak months and 1.75× in September.

## 6. Correlations

![Correlation heatmap](outputs/08_correlation_heatmap.png)

Spearman ρ with **log revenue**:

| Feature | ρ | Known before release? |
|---|---|---|
| Vote count | 0.75 | ✗ (post-release) |
| Popularity | 0.70 | ✗ (post-release) |
| Budget (log) | 0.67 | ✓ |
| Crew size | 0.41 | ✓ (mostly) |
| Cast size | 0.37 | ✓ (mostly) |
| No. of keywords | 0.25 | ~ (metadata completeness) |
| Runtime | 0.22 | ✓ |
| Has homepage / tagline | 0.21 | ~ |
| Rating | 0.13 | ✗ (post-release) |

- Vote count and popularity are almost the same signal (ρ = 0.94).
- Crew size, cast size, keyword count and homepage/tagline partly measure **how well-documented a film is on TMDB**, which itself tracks how famous the film is.

![Votes and rating vs revenue](outputs/09_votes_rating_vs_revenue.png)

## 7. Implications for modelling (next stage)

- **Define the target explicitly.** Options:
  - log(revenue)
  - a hit or flop class, for example revenue ≥ 2.5× budget, which 47% of films meet
  - rating

  They behave differently. Rating is nearly independent of revenue.
- **Exclude post-release variables** (`vote_count`, `popularity`, `vote_average`) from features if the predictor is meant to work before release, otherwise the model sees the answer.
- **Strongest pre-release features:**
  - log(budget)
  - genre, as multi-hot
  - release month or season
  - runtime
  - release year
  - cast and crew size

  Director and cast name lists are worth testing as encoded features.
- **Train on the 3,210 films with known budget and revenue.** Don't impute the target. Use log-transformed money values and consider adjusting for inflation.
- Use a time-based train/test split, or at least check for one, because budgets and data coverage change a lot over the years.
