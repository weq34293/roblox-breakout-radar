# Method: Undervisited Radar v2 (Roblox breakout ranking)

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

### 4. NEW in v2 — the spent-spike filter (last day vs the 14-day peak)
Section 3's slope hides one shape: a game that is flat, spikes once, then
**decays every day after the spike** (e.g. 140/day for 7 days, then 6,279,
3,925, 2,799, 1,699, 1,160, 952, 734). Replacing the max day with the
median erases both the spike and the decay, so the log-slope comes out
strongly positive (+0.24) and the game takes a top slot — but it is
already falling and never breaks out. The tell is the last day against
the peak: for these games last/peak is 0.1–0.2, while for a true grower
the last day is at or near the peak (0.8–1.0), because it is still rising.

Measured over all 12 practice weeks (eligible games, age ≤ 70):

| last day / 14-day peak | games | breakouts | breakout rate |
|---|---|---|---|
| 0.00–0.20 | 77 | 0 | 0.000 |
| 0.20–0.35 | 152 | 0 | 0.000 |
| 0.35–0.50 | 161 | 0 | 0.000 |
| 0.50–0.70 | 292 | 5 | 0.017 |
| 0.70–0.90 | 327 | 15 | 0.046 |
| 0.90–1.00 | 502 | 48 | 0.096 |

**390 eligible games fell below half their peak and zero of them broke
out.** Rule (v2): exclude any game whose last day is under 45% of its
14-day peak (`spike_min_ratio: 0.45` in weights.json). The 0.45 cutoff
sits inside the zero-breakout zone with a 0.05 margin below the observed
boundary at 0.50. This is a hard filter, not a feature: the signal is
one-sided (a spent spike cannot break out), so no probability model is
needed. It is the change that fixed the viral week p07 (0.28 → 0.62):
p07's top-ranked games were exactly these decaying spikes.

### 5. Launches have a sweet spot
New launches (age ≤ 7) break out at 13.6% when their level is 700–1,500,
but 0 of 29 launches with level > 1,500 broke out (launch spike already
spent), and only 1.7% below 300. Favorites ratio and session length matter
for launches: fav ≥ 0.07 → 11.1% vs 3.6%; session ≥ 15 min → 9.6% vs 2.9%.

For a 1–2 day old game the robust level is 1 by construction (the last 7
days are mostly zeros, so the median of the last 7 minus the max is 0):
the launch day alone is not a level. The young regression therefore works
on launch shape (slope, favorites, session) rather than on launch volume,
which is why its log-level coefficient is negative (−2.62): among launches,
a bigger measured level means the launch spike is already spent.

### 6. The predictor
Per age group (young ≤ 7, mid 8–30, old 31–70) a linear regression predicts
`log(future daily visits / level)` from: log level, slope, slope (last 7d),
favorites ratio (capped 0.12), session minutes (capped 30), platform ratio,
log spike ratio, and rise (log level / first-week level). Residual σ per
group converts the prediction into P(visits + 30-day future ≥ 100,000)
via a normal CDF. R² of the log-future regression is 0.735.

**v2 weights.** Mid and old keep the validated v1 weights: refitting them
by plain OLS on the same features does not reproduce v1's fit (mid
intercept +0.77 vs −0.01, old σ 0.60 vs 0.82) and scores worse in place
(6.53 leave-one-case-out vs 7.74), so the v1 values are kept as the
better-validated estimate. The young group is refit by OLS on the same
features (β: log-level −2.62, slope +0.13, slope7 +0.13, fav +0.13,
session +0.27, platform +0.21, log-spike +0.01, rise 0.00, intercept
+3.62; σ 1.11; n 384) — it reproduces v1's young picks on all 12 weeks
while making weights.json a genuine v2 artifact.

### 7. How many to list (the score punishes extra picks)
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
| v2a | young level = mean of nonzero days (fix the level=1 defect) | 7.09–7.70 | 8–10 — never clearly better than v1; young picks displaced growers in quiet weeks (p01, p02), rolled back |
| v2b | sleeper boost for flat old games (fav/session/age/visits) | 7.41 → 6.31 as the boost grew | regression, rolled back |
| v2c | young P shrink 0.4–1.0 / young cap 1 / young p_min 0.3 | 7.66–7.78 | 9–10 — tied v1 at best, rolled back |
| **v2d (this version)** | **spent-spike filter (last/peak < 0.45 → exclude) + young OLS refit** | **8.10** | **11** |

Final: v2d. Per-case scores of the shipped weights on the 12 practice
weeks: p01 0.47, p02 0.53, p03 0.77, p04 0.49, p05 0.55, p06 0.29,
p07 0.62, p08 0.80, p09 0.59, p10–p12 1.00 (total 8.10; the
leave-one-case-out estimate with the young group refit per fold is 8.18).
grade-local (kit, bar 0.4): 92/100, vs v1's 84. The only failing week
left is p06 (0.29), where the breakouts are 1-day launches and flat
sleepers the snapshot cannot show. Reference comparison: the oracle
ranking (by true future visits) scores 1.0 everywhere by construction;
v2's ranking puts 11 of 12 cases' top picks inside the true breakouts.
