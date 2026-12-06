# Undervisited Radar v3

## Task and score

Each snapshot lists 240-340 Roblox games with 14 days of daily visits. A
game breaks out when its snapshot visits are under 25,000 and its total
reaches 100,000 within 30 days. The answer is a ranked list of at most 10
ids. A hit at rank i earns 1/log2(i+1); the sum is divided by the same
weights summed to max(len(list), min(breakouts, 10)). An empty list scores
1 exactly when no game breaks out, and any pick scores 0 then. The final
runs 17 hidden weeks (quiet, normal and viral weeks with bars at 0.2, 0.4
and 0.6, plus two no-breakout weeks), ranked by bars passed.

## What the practice data shows

Across the 12 practice snapshots, 68 of 2,325 eligible games broke out.

- No game older than 70 days broke out (814 such games), and no game whose
  last day fell below 45% of its 14-day peak broke out (473 spent spikes).
  Both are hard filters.
- The platform ratio (all games' last-day visits over first-day visits)
  separates the weeks cleanly: the three no-breakout weeks sit at
  0.93-0.99, every week with breakouts at 1.17 or above. A ratio under
  1.05 means an empty answer.
- Viral weeks (ratio 1.8-2.4) hold 14-16 breakouts, so the denominator is
  pinned at 10 and every slot should be filled.
- Games seen on at most two nonzero days still break out sometimes
  (9 of 68), so they are shrunk, not dropped.

## Model

Two ridge models per age group (young <= 7 days, mid 8-30, old 31-70),
fitted on the practice snapshots and combined by geometric mean:

1. Ridge logistic regression on the breakout label.
2. Ridge regression on log(future daily visits / level); a normal CDF with
   the group's residual sigma turns it into P(30-day visits cover the gap
   to 100k).

Features (25) describe the 14-day series in a spike-resistant way: level
(median of the last 7 days with the best day dropped), 14-day and 7-day
log trends computed after replacing the peak day with the typical day and
shrunk when few days carry signal, acceleration, rise from the first week,
launch volume (mean nonzero day -- a one-day launch's volume is otherwise
invisible), last-day and last-3-day levels, last/peak, recent share,
up-fraction, nonzero-day count, the growth multiple still needed
log(gap/30/level), favorites ratio and session length with their
interaction, flat-sleeper terms for trendless older games with strong
staying power, and the week's platform ratio.

Games with at most two nonzero days get their probability halved.

## List length

The breakout count follows a Poisson-binomial over the candidate games'
probabilities. E[score(k)] is computed exactly for k = 0..10: by
linearity each pick contributes its rank weight times its probability
times E[1/ideal | that pick breaks out], with the conditional expectation
taken over the other games' Poisson-binomial law. k = 0 is the empty list,
worth P(no breakout). The best k wins; in viral weeks the optimum fills
all ten slots on its own because the denominator stops growing at 10
breakouts.

## Validation

Leave-one-case-out over the 12 practice weeks, refitting both models per
fold: total 8.25/12, 7 weeks at 0.6 or above, 10 at 0.4 or above
(per case: p01 .47, p02 .30, p03 .77, p04 .55, p05 .64, p06 .31, p07 .51,
p08 1.00, p09 .72, p10-p12 1.00). The shipped weights are fitted on all
12 snapshots. Two runs on the same inputs produce byte-identical outputs.
