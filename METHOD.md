# Method: Undervisited Radar (Roblox breakout ranking)

## What the data showed (12 practice snapshots + reference outcomes)

Every practice snapshot holds 240–340 games with 14 daily visit counts, and
the reference gives each game's visits 30 days later. A game breaks out iff
it is eligible (visits < 25,000) and visits + next-30-days ≥ 100,000.
68 of 2,325 eligible games broke out. The regularities below were read off
those 12 snapshots, not assumed.

### 1. The week kind is visible in the platform total
Sum all games' daily visits per day. The ratio last-day / first-day separates
the four week kinds cleanly:

| week kind | breakouts | platform ratio |
|---|---|---|
| nothing breaks out | 0 | 0.93–0.99 |
| quiet | 2–4 | 1.17–1.40 |
| normal | 4–8 | 1.39–1.61 |
| viral | 11–18 | 1.78–2.42 |

Rule: ratio < 1.05 → answer `[]` (any pick scores 0 when nothing broke out).
This alone passes all 3 no-breakout practice weeks at score 1.0.

### 2. Age: old games never break out
Breakout ages run 1–59 days; 0 of 744 eligible games aged 91+ broke out.
Rule: never pick a game older than 70 days (margin above the observed max 59).

### 3. Sustained growth vs a single-day spike
The trap is a game that is flat for days, then has ONE huge day
(e.g. 210/day for 13 days, then 10,918 on the last day). It does not break
out — the spike fades within days. A steady grower rises a little every day
(e.g. 46, 48, 93, 110, 116, 197, …, 1,375) and keeps rising.

Two spike-robust features separate them:
- **Level** = median of the last 7 days with the largest day removed.
  A spike day cannot fake a high level; a steady grower's median is its
  real level.
- **Slope** = log-linear slope of the 14 daily counts after replacing the
  single largest day by the median of the positive days, shrunk by
  `min(1, (nonzero_days − 1) / 6)` — a slope from 2 days of history is
  noise and is shrunk toward 0.
- **Spike ratio** = last day / median positive day (capped at 20) is a
  feature, not a filter: 9% of spiky games do break out, so spikes are
  penalised, not banned.

Measured: for games aged 8–30, corr(slope, log future-daily/level) is
+0.81…+0.86 and the slope coefficient is +9…+12 — the future really does
compound the observed slope. For age 1–3 the slope is noise (corr +0.26).

### 4. Launches have a sweet spot
New launches (age ≤ 7) break out at 13.6% when their level is 700–1,500,
but 0 of 29 launches with level > 1,500 broke out (launch spike already
spent), and only 1.7% below 300. Favorites ratio and session length matter
for launches: fav ≥ 0.07 → 11.1% vs 3.6%; session ≥ 15 min → 9.6% vs 2.9%.

### 5. The predictor
Per age group (young ≤ 7, mid 8–30, old 31–70) a linear regression predicts
`log(future daily visits / level)` from: log level, slope, slope (last 7d),
favorites ratio (capped 0.12), session minutes (capped 30), platform ratio,
log spike ratio, and rise (log level / first-week level). Residual σ per
group converts the prediction into P(visits + 30-day future ≥ 100,000)
via a normal CDF. R² of the log-future regression is 0.735.

### 6. How many to list (the score punishes extra picks)
Score weights are 1/log2(rank+1); the denominator covers
max(#picks, #breakouts) ranks. In a quiet week (2 breakouts) listing 10
caps the score at ~0.36 even with both picks right. So the list length
follows the week kind: quiet → 3, normal → 5, viral → 10, and only picks
with P ≥ 0.1 are listed. (Some breakouts are flat "sleepers" that start
rising only after the snapshot — the rules say so, and no signal predicts
them; they are accepted as misses.)

## Darwin log (leave-one-case-out score on the 12 practice weeks, bar 0.4)

| version | change | total /12 | passed |
|---|---|---|---|
| v1 | exponential projection of the last-3-day level | 2.06 | 1–2 |
| v2 | logistic regression on raw features | 5.20 | 5 |
| v3 | LR + age interactions for the slope | 6.57 | 6 |
| v4 | per-age-group regression on log future ratio, spike-robust level/slope | **7.56** | **10** |
| v5 | v4 + trend-R², recent-boost, nonzero-count features | 7.51 | 8 — rolled back |
| v4+launch cap | young launches with level > 1,800 get P = 0 | 7.56 | 10 — no gain, rolled back |
| v4+max-age 65 | age cap 70 → 65 | 7.56 | 10 — no gain, rolled back |
| v4+viral cap 8 | viral list cap 10 → 8 | 7.37 | 9 — regression, rolled back |

Final: v4. LOOCV per-case scores: p01 0.47, p02 0.53, p03 0.77, p04 0.47,
p05 0.51, p06 0.26, p07 0.31, p08 0.80, p09 0.45, p10–p12 1.00.
The two misses (p06, p07) are weeks where most breakouts are sleepers or
1-day launches the snapshot cannot show. Reference comparison: the oracle
ranking (by true future visits) scores 1.0 everywhere by construction;
v4's ranking puts 9 of 12 cases' top picks inside the true breakouts.
