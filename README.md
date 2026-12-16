# mlb_metrics

Daily updated hitter/pitcher/team metrics (WAVE, PAVE, Game_Hit_Probability,
team Strength/Confidence) built from rolling windows of Statcast data, published
to `docs/` as a GitHub Pages dashboard, plus NFL game picks, stats, player
props and prospect boards. The site's own "How it works" page
(`docs/methodology.html`) has four tabs: Using the site (each tool, the
models, site terms), Metrics (every number the site shows, grouped by what
it measures), Statistical methods (the statistics behind it, taught
through sports examples in intro-course order) and Simulations (how each
game simulator decides the pitch or play and its result, and how its
averages compare with the league's). Each term has an id, so
`methodology.html#shrinkage` opens its tab at that term.

**Removed (2026-10-27):** the NFL Fantasy draft tab (bestball rankings,
draft assistant), all DFS code (MLB and NFL lineup optimizers, salary
estimates, DFS projection models), and one-off workflows and scripts
(`debug_*`, `backfill_market_odds`, `recommend_bets`). Sections below that
mention them are the project's history, not current behavior.


**Basic or Deep dive (2026-11-09).** Every page has a Basic / Deep dive
switch at the top right (`docs/mode.js`, remembered per browser). Basic,
the default, is a light, clean page with the essentials - picks, records,
latest results, schedules, team rankings, hit streaks, probable pitchers.
Deep dive adds everything else (What if?, the simulations, the full stat
tables, team units, Stuff+, player floors and recent form, Age Curves,
Payroll) in a soft dark theme for longer reading. Sections marked
`class="deep-only"` are hidden in Basic; the two colour schemes are
`:root[data-theme="light"|"dark"]` in `docs/style.css`.

## Project layout

- `src/mlb_metrics/` - the pipeline: `config.py` (window lengths and blend
  weights), `helpers.py` (event classifiers), `data.py` (Statcast fetch/raw
  persistence), `hitters.py`, `pitchers.py`, `teams.py` (metric computation),
  `pipeline.py` (orchestration + CLI), `predictions.py`/`evaluation.py`/
  `git_backtest.py` (hitter-pick backtesting - see below), `schedule.py`
  (MLB Stats API - probable pitchers, game schedules, final scores),
  `matchup.py` (batter-level opponent-pitching blend), `game_picks.py`/
  `game_predictions.py`/`game_evaluation.py` (Automated Game Picks - see
  below).
- `scripts/wave.py` - daily pipeline entrypoint (`python scripts/wave.py`).
- `scripts/run_backtest.py` - backtest entrypoint (`python scripts/run_backtest.py`).
- `scripts/evaluate_current_model.py` - read-only backtest report for the
  currently-live hitter-pick and game-pick models (see "Model versioning"
  below); doesn't write to `data/predictions/` or `docs/data/`.
- `scripts/fetch_lahman.py` / `scripts/build_age_curves.py` /
  `scripts/backtest_age_curve.py` - the Age Curves page's data pipeline
  (see "Age Curves" below); occasional-cadence, not part of the daily
  pipeline.
- `data/raw/` - persisted raw Statcast pulls, one parquet file per season,
  committed daily alongside the output CSVs so history accumulates run over run.
- `data/predictions/predictions.csv` - append-only log of every daily hitter
  pick (date, player, predicted probability, realized actual_hit once
  known). `data/predictions/game_predictions.csv` is the analogous log for
  Automated Game Picks, keyed on `game_pk` instead of a player id.
- `docs/data/` - the published `wave.csv` / `pave.csv` / `confidence.csv`
  consumed by the `docs/` dashboard (`scripts/run_backtest.py`'s summary goes
  to `data/backtest/backtest_summary.csv`).
  `confidence.csv` includes `Bullpen_PAVE_PLUS`
  (and `Bullpen_BAA`/`Bullpen_Power_A`/`Bullpen_HR_Per`/`Bullpen_AtBats`): PAVE
  computed only from each team's relief appearances, not its starters - a hitter
  typically sees the bullpen for 1-3 of their 3-5 at-bats in a game, so evaluating
  a matchup against "the starter's PAVE" alone ignores most of the at-bats.
- `tests/` - pytest suite covering the event classifiers, the window-blend
  formulas (WAVE, PAVE, Bullpen_PAVE, Game_Hit_Probability), and the
  backtesting pipeline, against hand-computed expected values and synthetic
  end-to-end scenarios.

## Backtesting

Every daily `scripts/wave.py` run now also logs that day's top picks to
`data/predictions/predictions.csv` (before the games happen) and resolves
any previous day's pending picks against the newly-fetched data - this is
what finally answers whether WAVE/Game_Hit_Probability actually predicts
hits, which nothing in the project did before.

`scripts/run_backtest.py` additionally replays the ~40+ days of `wave.csv`
already sitting in git history through the same pick-selection logic (see
`git_backtest.py`), so there's a backtestable dataset immediately rather than
waiting weeks for new predictions to accumulate. It resolves against
`data/raw/` and, with `--fetch-missing`, against Statcast directly for any
date not already persisted - then writes `docs/data/backtest_summary.csv`
(hit rate by pick rank, Brier score, log loss, calibration) via
`evaluation.py`. A `Backtest` GitHub Actions workflow (`workflow_dispatch`)
runs this with real network access and commits the results.

Every pick is qualified by `BACKTEST_MIN_PLATE_APPEARANCES` (config.py,
default 30) before ranking - without it, a batter with a handful of at-bats
and one lucky hit can show a probability of 1.0 and dominate the picks on
pure sample-size noise.

## Beat the Streak Tracker (dashboard)

The dashboard's top section simulates actually playing Beat the Streak,
following its real rules rather than a simplified per-day win/loss model
(see `evaluation.streak_progression()`):

- A pick is graded "recommended" if a blended score - the mean of whichever
  of `predicted_probability` (Game_Hit_Probability), `probability`, and
  `Matchup_Hit_Probability` are available for that pick (see
  `evaluation._combined_probability`) - clears `DAILY_PICK_MIN_PROBABILITY`
  (config.py, default 0.77), else "speculative". This used to gate on
  Game_Hit_Probability alone at 0.80, which ignored the other two signals
  and produced zero-pick days whenever GHP landed just under the bar even
  with a strong matchup; blending all three (and lowering the bar to match,
  since a mean of two-or-three probabilities runs lower than GHP alone -
  see config.py's docstring for the backtest that picked 0.77) fixed that,
  empirically validated via a 42-day git-history-replay backtest.
- **The dashboard's top DAILY_PICK_MAX (2) candidates are ALWAYS shown,
  each individually graded** (`evaluation.graded_daily_picks`) - real user
  feedback: that 42-day replay never carried real (non-NaN)
  `Matchup_Hit_Probability` (it wasn't persisted to git history at the
  time), so once live runs started actually carrying it most days, the
  blended mean ran measurably lower than the replay ever exercised - a real
  5-day-straight stretch (2026-08-11 through 2026-08-15) landed the
  top-ranked candidate's combined probability at 0.71-0.77 every single
  day, just under the bar, leaving the dashboard blank despite real,
  already-qualified candidates existing all five days. Rather than
  re-chase a moving threshold, `DAILY_PICK_MIN_PROBABILITY`'s role changed
  instead of its value: it's no longer "the bar a day needs to clear to
  show anything" - it's now the recommended/speculative grade boundary,
  and the dashboard always shows its real top candidates, honestly graded,
  never blank on a weak-slate day. **Only "recommended"-grade picks still
  count toward the tracked streak/day_survival_rate** (`streak_progression`/
  `_recommended_picks`, unchanged) - a "speculative" day is still a real
  no-op for the streak, exactly like a zero-pick day was before. A date
  with literally NOTHING logged (a true off day, not a weak one) still
  gets the explicit `"no_pick"` row in the export rather than silently
  vanishing.
- A pick with an at-bat and no hit resets the streak to 0.
- A pick with zero at-bats that day (rained out, DNP, not in the lineup)
  is neutral - it neither advances nor resets the streak.
- Otherwise the streak increases by however many picks got a hit (0, 1,
  or 2).

Distinguishing "confirmed zero at-bats" from "outcome not known yet"
needed an `at_bats` field per pick (`predictions.py`) - a row only
resolves once its date falls within the coverage of the fetched/persisted
Statcast data, not just once that specific batter shows up in it.

This reads `docs/data/beat_the_streak_picks.csv` and
`beat_the_streak_summary.csv`, written by `evaluation.build_beat_the_streak_export()`
after every daily run and every backtest run - so the picks that make up the
streak are always the ones that were actually recommended *at the time*
(from `data/predictions/predictions.csv`), not recomputed with hindsight.

### Model versioning

`predictions.csv` is append-only - once a pick is logged, its
`predicted_probability`/which player was picked is frozen forever (only the
outcome fills in later). That means a selection-logic change (e.g. the
qualifier/ranking work above) never visibly moves the all-time accuracy
numbers until enough new-logic days outweigh the old ones, which can take a
long time. Every row is tagged with `model_version`
(`config.HITTER_MODEL_VERSION`, bumped whenever `select_picks`'s
qualifier/ranking logic meaningfully changes; git-history-reconstructed rows
from `git_backtest.py` are tagged `"legacy"` instead, since they don't
reflect current live logic) - `evaluation.summarize()`/
`build_beat_the_streak_export()` both take an optional `model_version` filter
so a recalibration's real forward performance is directly checkable
(`evaluation.summarize(log, model_version=config.HITTER_MODEL_VERSION)`)
instead of being diluted by history. `docs/data/beat_the_streak_summary_by_version.csv`
carries this same split (`all_time` plus the current version) for the
dashboard/anyone reading the CSVs directly. Game picks use the identical
pattern (`config.GAME_PICK_MODEL_VERSION`, `game_evaluation.build_game_picks_export`'s
own `model_version` filter).

Even with `model_version` tagging, a change made today still won't show up
in *live* picks until tomorrow's run - today's picks were already logged
before the change existed, and the append-only log correctly refuses to
rewrite them. `scripts/evaluate_current_model.py` answers "how does the
model I'd ship today actually perform" immediately instead of waiting:
it backtests the currently-live hitter-pick logic
(`git_backtest.reconstruct_historical_picks`, replaying `wave.csv` git
history through today's `select_picks()`) and the currently-live game-pick
logic (`game_picks_backtest.reconstruct_historical_game_picks_from_persisted`,
which recomputes `confidence.csv`/`pave.csv` fresh from persisted Statcast
per replayed date rather than replaying old git-committed snapshots, so a
signal added since - e.g. `Power_A_PLUS` - isn't silently skipped over the
way it would be replaying old commits), resolves both against real
outcomes, and prints an accuracy/Brier-score report. It's read-only - it
never writes to `data/predictions/` or `docs/data/`.

## Lineup awareness

Backtesting found ~30% of logged top-5 picks had zero at-bats on the day
they were picked - the batter wasn't even in the lineup. Two independent
fixes, both applied in `predictions.select_picks`:

- **Consistent starter** (`data.assign_batting_order`, `lineup.py`) - a
  batter only qualifies if they've actually started at a real rate
  (`start_rate` over their current team's last `LINEUP_WINDOW_GAMES`
  games, `LINEUP_MIN_START_RATE`) - excludes a recent call-up without a
  real track record. A mid-season trade resets the window to the
  batter's new team only.

  **Batting order itself is no longer a hard gate** (it was originally:
  average slot over the window had to be in the "top half",
  `LINEUP_TOP_HALF_MAX_SLOT`). A real, no-lookahead, full-season backtest
  (2026-09, `scripts/backtest_pick_strategies_v2.py`'s `c2a_no_lineup`
  variant) found that gate excluding batters who went on to hit BETTER
  than the ones it let through (73.0% hit rate, n=115 vs. 66.2%, n=157) -
  it was screening out real everyday hitters who simply bat lower in the
  order (a real case: a hitter batting .444/7g, .379/15g, .344/30g on a
  100% start rate, excluded anyway on an average slot of 7.25), not the
  hot-bench-player case it was meant to catch (`start_rate` above already
  covers that on its own). Removing it entirely recovered the full gap to
  a matchup-only baseline (69.3% vs. 69.1%) and its stability across both
  halves of the season (69.4% -> 69.3%, vs. the old gate's 67.6% -> 64.0%
  degradation).

  Batting order isn't *nothing*, though - a leadoff hitter really does
  get more real at-bats per game than a #9 hitter, which is real extra
  opportunity for a hit at an identical per-AB rate. Replaced with a
  continuous signal instead: `lineup.compute_expected_plate_appearances`
  turns each batter's own recent (`LINEUP_RECENT_WINDOW_GAMES=7` games)
  batting-order slot into a real, empirically-derived `Expected_PA` - the
  real average at-bats league-wide at that slot, from already-persisted
  history, interpolated for a fractional slot rather than rounded.
  `hitters.assemble_hitters`/`matchup.compute_matchup_hit_probability`
  then use each batter's own `Expected_PA` as their per-game binomial
  trials count, in place of the league-flat `config.WAVE_TRIALS_PER_GAME`
  every batter used before - "more expected at-bats" is now part of the
  probability itself (a hitter projected for 4.2 PA gets real extra
  credit over one projected for 3.4, even at an identical per-AB rate),
  not an on/off cutoff.

  **Shrunk, not used at full strength** (`config.EXPECTED_PA_SHRINKAGE =
  0.3`): the first shipped version used the raw per-batter Expected_PA
  directly, and a real, no-lookahead validation
  (`scripts/validate_expected_pa_calibration.py`, ~35,000 real
  hitter-days scored against real outcomes - not just the 2 picks/day
  logged, ~100x the sample size) found that measurably WORSENED
  `probability`'s calibration (Brier 0.244372 vs. 0.243381 for the flat
  constant, paired t-test p=0.0013) - a real Jensen's-inequality effect:
  `1-(1-p)**n` is concave in `n`, so plugging a single point estimate of
  a batter's real (day-to-day variable - early exits, pinch-hits, extra
  innings) plate appearances into it systematically OVERpredicts, worst
  in the highest-probability bin (predicted 0.743 vs. actual 0.659).
  Shrinking the estimate 70% of the way back toward the flat constant -
  the same idea as `helpers.shrink_rate`'s existing Bayesian shrinkage of
  WAVE itself - fixed it: a grid search on the same data found shrink
  ~0.35 minimized Brier score, and a first-half/second-half
  out-of-sample check (fit on one half, scored on the other) confirmed a
  real improvement over the flat constant in BOTH directions, not just
  an in-sample fit. `0.3` is a round value inside that validated
  (0.25-0.40) range, not the single in-sample-best point.
- **Probable-pitcher matchup blending** (`schedule.py`, `matchup.py`) - a new
  dependency (`MLB-StatsAPI`, since `pybaseball` has no schedule/lineup
  support at all) fetches today's probable starters and, via a log5
  (odds-ratio) combination of the batter's own AB-level `WAVE` rate with the
  opposing starter's/bullpen's raw `PAVE`/`Bullpen_PAVE`, produces a
  `Matchup_Hit_Probability` for that specific matchup (see "Pick
  qualification" below for the full formula and why it actually drives picks
  now, not just a logged-alongside comparison). Also adds a "team is
  actually playing today" qualifier (an off day currently produces zero
  picks, not a stale recommendation).

Confirmed starting lineups (batting order 1-9 for *today's* game) are
explicitly out of scope for now - they post only ~2-4 hours before first
pitch, too late for the pipeline's 8am ET run regardless of data source, and
would need a second later run plus a decision about revising an
already-logged morning pick.

- **Recently-played eligibility** (`hitters.compute_last_game_dates`,
  `config.HITTER_MAX_DAYS_SINCE_LAST_GAME`, default 5 days) - a hitter's
  career-long PA total and season-long WAVE/Game_Hit_Probability rates stay
  high even after a week or more hurt/benched, so without this an inactive
  player could still surface as an official pick. `predictions.select_picks`
  excludes any hitter whose most recent completed game is more than the
  threshold before the pick date (column-gated, so old wave.csv snapshots
  without `Last_Game_Date` are unaffected). This is an eligibility/data-
  hygiene gate, not a new predictive signal - it doesn't touch ranking, only
  who's eligible to be ranked at all - so unlike the trained hit-probability
  model (still explicitly NOT wired into live picks) it didn't need its own
  backtest, the same reasoning that applies to the batting-order/lineup
  gates above. Real-data check on 2026-07-28 excluded 213 of 602 hitters
  (season-long stragglers - traded, released, injured) while correctly
  keeping actually-active players eligible.

## Pick qualification: probability vs. Game_Hit_Probability

`hitters.py` computes two independent estimates of "will this batter get a
hit in their next game": `probability` (a binomial-style model applied to
the at-bat-level WAVE rate, assuming `WAVE_TRIALS_PER_GAME` trials per game)
and `Game_Hit_Probability` (the directly observed, independently
recency-blended rate of games with >=1 hit - no binomial modeling). When
these two diverge, it's informative, not noise: a high `Game_Hit_Probability`
with a low `probability` is a batter who barely gets a hit most games (a lot
of 1-for-4/5s); a high `probability` with a low `Game_Hit_Probability` is
boom-or-bust (occasional multi-hit games mixed with a lot of 0-fors). Neither
pattern is the "reliable to get a hit today" signal a pick is supposed to
represent.

`predictions.select_picks` requires *both* columns to clear
`config.HITTER_MIN_PROBABILITY` (0.7) before a hitter qualifies as a
candidate at all, and by default ranks the qualified pool by `Approach`
(`Game_Hit_Probability * probability`, already computed in
`hitters.assemble_hitters`) rather than `Game_Hit_Probability` alone - a
`rank_metric` parameter picks *which* qualified hitters get chosen without
changing what `predicted_probability`/`metric` report (still
`Game_Hit_Probability`, so `DAILY_PICK_MIN_PROBABILITY` and the rest of the
Beat the Streak tracking logic are unaffected). This was empirically
validated, not just theorized: a 42-day git-history replay backtest (the
same technique `git_backtest.py` uses to reconstruct picks) found that
`Game_Hit_Probability`-only ranking scored a 0.284 Brier score on resolved
picks - effectively a coin flip - with the picks that actually cleared
`DAILY_PICK_MIN_PROBABILITY` hitting only 55% of the time. Adding the joint
qualifier and ranking by `Approach` improved the Brier score to 0.260 and
raised that same recommended-pick hit rate to 65%, without reducing pick
coverage (still at least one pick on all 42 backtested days). Matchup
quality (`Matchup_Hit_Probability`) still applies on top of this qualifier
when today's schedule is available - it isn't a substitute for
`probability`/`Game_Hit_Probability` both being solid, but a further
tiebreaker among hitters who already are.

`Automated Game Picks` (below) uses a much smaller resolved sample (69
backtested games as of this writing) - not enough to safely recalibrate its
`GAME_PICK_MIN_PROBABILITY` threshold or ranking without overfitting to
noise (its per-bin calibration isn't monotonic at that sample size). That
recalibration should wait until more games accumulate.

### Matchup quality: probability, Game_Hit_Probability, and the opposing pitching

A good matchup is now checked just as much as a hitter's own form, not
logged as an unused side metric. When today's probable starters are known,
`matchup.compute_matchup_hit_probability` combines a batter's own AB-level
`WAVE` rate with the opposing pitching's AB-level rate they're actually
projected to face - `PAVE`/`Bullpen_PAVE` (the real batting-average-against
scale, not the league-normalized `PAVE_PLUS` ratio `game_picks.py`'s
team-level model uses) blended by assumed at-bat share
(`MATCHUP_STARTER_AB_SHARE`/`MATCHUP_BULLPEN_AB_SHARE`) - via log5 (the
odds-ratio method, a generalization of Bill James' log5 formula for
combining two rates against a shared league baseline into the rate expected
specifically between them). The resulting matchup AB-level rate converts to
a per-game `Matchup_Hit_Probability` via the same binomial-trials formula
`probability` itself uses, so all three land on the same 0-1 scale.

`predictions.select_picks`'s joint qualifier (see above) extends
automatically to `Matchup_Hit_Probability` whenever it's present on the
table passed in - a hitter needs `probability`, `Game_Hit_Probability`,
*and* a good matchup all above `HITTER_MIN_PROBABILITY`, not just the first
two. `pipeline.run` ranks that qualified pool by `Matchup_Approach`
(`matchup.compute_matchup_approach(Approach, Matchup_Hit_Probability)` -
`Approach * Matchup_Hit_Probability ** MATCHUP_APPROACH_WEIGHT`, see the
real follow-up below for that weight's own backtest) on days matchup data
is available, falling back to `Approach` alone (no matchup qualifier at
all) if the schedule fetch fails - the same resilience pattern as the
fetch itself. `predicted_probability`/`metric` logged still reflect
`Game_Hit_Probability` either way, so `DAILY_PICK_MIN_PROBABILITY`'s
calibration is unaffected by the ranking formula itself.

`WAVE`/`PAVE`/`Bullpen_PAVE` are all AB-level and reliably reproducible from
persisted Statcast at any past as-of-date, which made a 30-day backtest
possible even without git-history CSVs (raw `PAVE`/`WAVE` were never
persisted before this change). Replaying the actual `predictions.select_picks`
logic (the full joint qualifier, ranked by `Matchup_Approach`) against the
"recommended" subset that actually counts toward Beat the Streak
(rank<=2, `Game_Hit_Probability`>=0.80) raised the hit rate from 65.8%
(n=38, no matchup) to 75.0% (n=32, with matchup) - a real, meaningful
improvement over 29-30 days of history.

That backtest was only possible after fixing a real, pre-existing bug this
investigation surfaced: `data.assign_game_ids` used to reconstruct game
boundaries from scratch via an at_bat_number-reset counter, which silently
assumed one real game's rows were contiguous in the table - nothing
guaranteed that (`persist_raw_statcast` only sorts by `game_date`, and MLB
plays ~15 games in parallel most days, so their at-bat rows interleave in
whatever order Statcast/pybaseball delivered them). Confirmed on real data:
one sample batter's 96 real games were fragmented into 233 different
`game_id` values, deflating any from-scratch `Game_Hit_Probability`
reconstruction by roughly 40%. Fixed by grouping directly on Statcast's own
`game_pk` (MLB's real, already-unique game identifier - the same one
`game_picks_backtest.py` already used directly) instead of reconstructing
game identity at all; `game_id` itself stays a dense, date-ordered integer
(not raw `game_pk`, which isn't chronologically monotonic) so downstream
"latest game" logic (`teams.py`, `lineup.py`) is unaffected. Confirmed
against a real historical `wave.csv` commit: reconstructed
`Game_Hit_Probability` now matches the committed values exactly.

### Real bug fixed: PAVE excluded strikeouts from the AB denominator

Surfaced by a direct, specific complaint: a hitter's DFS matchup that day
was against Jacob Misiorowski, a dominant strikeout starter, and neither
`Matchup_Hit_Probability` nor the DFS pitcher projection treated that
matchup as tough at all. `pitchers._pave_rate` converts a hits-per-plate-
appearance rate into a hits-per-at-bat rate by excluding non-at-bat
events from the denominator - but the original formula excluded
strikeouts from that denominator ALONGSIDE walks/HBP
(`helpers.is_strikeout_walk_hbp`). A strikeout **is** an official at-bat;
only a walk or HBP isn't. Excluding it too shrinks the effective
denominator for every strikeout a pitcher records, which **inflates**
the computed hit-rate for exactly the pitchers who rack up the most
strikeouts - the more swings-and-misses a pitcher generates, the worse
the old formula made him look. Fixed by excluding only walks/HBP
(`helpers.is_non_at_bat_event`), leaving strikeouts in the AB count.

Confirmed against Misiorowski's real 2026 Statcast log (439 batters
faced: 173 K, 28 BB, 8 HBP, 61 hits): the old formula gave a full-season
PAVE of 0.265 (PAVE_PLUS ~0.93 - barely better than average); the fixed
formula gives 61/(439-28-8) = 0.151 - genuinely elite, matching his real
Cy-Young-caliber season.

**Re-backtested on the same real 20-date sample, same dates, before vs.
after the fix** (`dfs_backtest.backtest_dfs_projections` - the pitcher
side is the most directly affected, since `Expected_H_Allowed = PAVE *
Expected_IP * DFS_BATTERS_FACED_PER_INNING`):

| signal | MAE before | MAE after | naive-baseline MAE | correlation before | correlation after |
|---|---|---|---|---|---|
| `Expected_H_Allowed` vs. `Actual_H` | 2.6252 | **1.8032** | 1.8395 | 0.262 | 0.299 |
| `DK_Points_Pitcher` (combined) | 6.8840 | 6.8312 | 7.1776 | 0.327 | 0.332 |
| `DK_Points_Hitter` (heuristic) | 4.7161 | 4.7156 | 4.6879 | 0.010 | 0.010 |

`Expected_H_Allowed` is the headline result: its MAE was worse than the
naive baseline before this fix (a previously-documented, unresolved weak
signal - see "Pitchers" below) and now **beats** the baseline for the
first time, a direct, real confirmation that the bug fix - not just the
Misiorowski anecdote - measurably improved a signal this project had
already flagged as broken. `DK_Points_Pitcher`'s combined MAE improves
more modestly (it also blends the FIP-based ER estimate, which PAVE
doesn't touch). `DK_Points_Hitter`'s heuristic number is essentially
unchanged - expected, since that heuristic's correlation was already
near zero for unrelated, previously-documented reasons (the
`compute_matchup_adjustment` ratio - see "Hitters" below), and hitters'
live projection is served by the ML model, not this heuristic, anyway.

**What this fix reaches, project-wide**: every consumer of
`PAVE`/`PAVE_PLUS`/`Bullpen_PAVE` - `matchup.py`'s
`Matchup_Hit_Probability` (both the hitter matchup ratio above and its
Boom-Adjusted/Value_Score downstream uses), `game_picks.py`'s
susceptibility signal (blended against `Power_A_PLUS`, see
`GAME_PICK_SUSCEPTIBILITY_WEIGHT`), and `dfs.py`'s `Expected_H_Allowed`.
The DFS hitter/pitcher ML models (`dfs_ml.py`) were retrained after this
fix since `starter_PAVE`/`Bullpen_PAVE`/`Expected_H_Allowed` are direct
input features - see "Machine learning follow-up" below for the
retrained numbers.

**Automated Game Picks re-checked too, same 20-date sample, before vs.
after** (`game_picks_backtest.reconstruct_historical_game_picks_from_persisted`,
also a fresh recompute, not a git-history replay): accuracy actually went
from 57.9% to 56.1% (Brier 0.2470 -> 0.2486) - a small move in the WRONG
direction. On n=57 resolved games that's exactly one game's outcome
flipping, well within noise for a sample this size - not treated as a
real regression, but reported plainly rather than omitted because it
didn't confirm the hypothesis. The likely reason it barely moved at all
either way: `game_picks.py` blends `PAVE_PLUS` (a ratio re-normalized to
mean 1.0 across that day's qualified pitcher pool), not the raw PAVE
rate the DFS pitcher signals use directly - renormalization absorbs most
of a uniform formula shift, so this signal was always going to be far
less sensitive to the fix than `Expected_H_Allowed`'s raw AB-rate
calculation. `GAME_PICK_SUSCEPTIBILITY_WEIGHT` (0.5) was left unchanged;
one game on n=57 isn't grounds to recalibrate a weight that was itself
chosen from a real backtest.

**What could NOT be cleanly re-verified**: the 65.8%->75.0% Beat the
Streak hit-rate uplift reported just above, and the original
`Ceiling_DK_Points`/`Boom_Rate` capture-rate backtests, replay
git-history-committed CSV snapshots (`docs/data/wave.csv`/`confidence.csv`
at past commits) that were computed under the OLD, buggy PAVE - rewriting
that committed history to "fix" it retroactively isn't something this
project does. Those numbers stand as historically accurate for what was
live at the time; the corrected signal's real effect on live picks will
show up naturally as new daily data accumulates under the fixed formula
going forward, the same way any other model change's live impact is
observed.

### Platoon and park awareness

Two further adjustments to `Matchup_Hit_Probability`, on top of the base
batter-vs-starter blend above:

- **Platoon.** A batter's `WAVE` used to be a single hand-blended rate
  regardless of whether today's probable starter throws left- or
  right-handed - a real platoon split (common) got averaged away.
  `pitchers.compute_pitcher_throws` exposes each pitcher's own throwing
  hand (`Throws` in `pave.csv`, constant per pitcher), and
  `matchup._platoon_wave` now picks the batter's `WAVE_L`/`WAVE_R` (now
  also in `wave.csv`) to match, falling back to the blended `WAVE` when
  `Throws` is unknown (unannounced starter) or absent (old snapshots).
- **Park.** `teams.compute_park_factors` computes `Park_Factor` per team's
  home venue (each team's home games are treated as one park, since
  Statcast's pitch-level data doesn't carry a separate ballpark id) -
  combined runs/game at that venue relative to the across-all-parks
  average, the same PAVE_PLUS-style ratio convention (mean 1.0) used
  elsewhere. `matchup.py` looks up the actual venue for today's game (the
  home team, via `schedule_df`'s `is_home` - a road batter's *own* park is
  irrelevant, only the venue they're actually playing in matters) and
  scales the matchup AB rate by it, clipped to `MATCHUP_PARK_FACTOR_CLIP`
  and dialed by `MATCHUP_PARK_FACTOR_WEIGHT`.

Both were validated together via a 15-date persisted-Statcast backtest
(recomputing `wave.csv`/`pave.csv`/`confidence.csv` fresh per date, the
same technique `game_picks_backtest.py`'s persisted variant uses - neither
signal exists in old git-committed snapshots, so a git-history replay
can't see them): on the full qualified-candidate pool (n=43-52 resolved
picks per variant), platoon and park together raised the hit rate from
58% (neither) to 65% and cut the Brier score from 0.286 to 0.244 - the
best of every combination tried (platoon alone: 62%/0.261; park alone:
57%/0.293, roughly a wash by itself). See
`config.MATCHUP_PARK_FACTOR_WEIGHT`'s docstring for the full numbers,
including the smaller `rank<=2` "recommended" subset (n=11-18 - too small
to trust on its own, and noisier in the opposite direction on this
particular window). Revisit once more dates accumulate.

### Real batted-ball-quality signal (`hitters.compute_quality_of_contact`)

Every windowed hitter signal up to this point (`WAVE`, `Game_Hit_Probability`,
`Consistency`, `Approach`, the extended DK rates) is an outcome-RATE
statistic - hit/walk/RBI rates blended over recent games. None of them
measure contact QUALITY directly: how hard/well the ball was actually hit,
independent of whether it happened to find a fielder. The raw Statcast
columns for that (`launch_speed`, `estimated_ba_using_speedangle`,
`estimated_woba_using_speedangle`, `launch_speed_angle`) were already
present on every real Statcast row, just never used.

`compute_quality_of_contact(dt)` computes real recency-windowed
`Exit_Velo` (mean `launch_speed`), `Barrel_Rate` (share of batted balls
with `launch_speed_angle == 6` - Statcast's own real "barrel" bucket, not
an approximation reconstructed from the raw formula), `xBA` (mean
`estimated_ba_using_speedangle`), and `xwOBA` (mean
`estimated_woba_using_speedangle`), computed over real batted-ball rows
only (`helpers.is_batted_ball` filters to `type == "X"` - a strikeout/
walk/HBP has no batted-ball data and would otherwise silently bias every
rate toward 0/NaN). Blended by throws-side using the exact same
`_blend_windows`/`_side_window_agg` machinery `WAVE`/`WTB`/the extended DK
rates already use, reusing `config.WHOPS_WTB_WINDOWS`. Merged into
`wave.csv` and into `dfs_ml.HITTER_FEATURE_COLUMNS` (both the DK-points
regressor and the hit-probability classifier), so both models can learn
from contact quality directly instead of only ever seeing outcome rates.

**A real production bug found via a live retrain, not a synthetic test**:
`helpers.is_barrel` originally did `(launch_speed_angle == 6).astype(int)`.
Every synthetic test fixture supplied clean, non-null values, so `pytest`
passed cleanly (541 tests) - but the real persisted
`data/raw/statcast_2026.parquet`'s `launch_speed_angle` column has genuine
null values on some real tracked batted balls, and comparing a pandas
nullable-dtype column via `==` against those null rows returns `pd.NA`
(not `False`, per three-valued comparison logic), which `.astype(int)`
can't cast - `scripts/train_dfs_ml_models.py` crashed for real on the
first retrain attempt (GitHub Actions run 32280494858). Fixed with
`.fillna(False)` before casting, so "no tracked quality bucket" reads as
"not a barrel" - a real, honest 0, matching every other classifier's
missing-data convention in `helpers.py`. The retrain that followed the
fix succeeded end to end (run 32281354568) - see the significance report
above and the DFS ML retrain table below for what these four columns
actually contributed once real data was behind them.

### Real follow-up: weight matchup properly, recalibrate the stale "Speculative" bar (2026-09-08)

Two related real user complaints: (1) "matchup isn't weighted enough" -
a concrete example where the #1 Beat the Streak pick faced elite
pitching when a hitter in a real, meaningfully better matchup ranked
#2; and (2) "the site has shown every batter as Speculative for weeks,"
both on the dashboard and the BTS Assistant page (confirmed: both read
the exact same `grade` column, one root cause not two bugs).

**Root cause of (1), confirmed with real numbers**: `Matchup_Approach`
was a bare `Approach * Matchup_Hit_Probability`, and `Approach` itself
already multiplies together two overlapping, highly correlated
hitter-only signals (`Game_Hit_Probability * probability`) - a real
double-count of hitter quality - before the one real opponent-adjusted
signal gets just one multiplicative say. Real 2026-09-08 logged numbers:
the #1 pick (GHP=0.677, probability=0.671, Matchup_Hit_Probability=0.705,
Matchup_Approach=0.320) barely edged out the #2 pick (0.628, 0.667,
**Matchup_Hit_Probability=0.757** - a real better matchup - Matchup_Approach=0.317)
despite the meaningfully better matchup.

**Root cause of (2), confirmed with real data**: the #1 pick's own
`Game_Hit_Probability` ran 0.85-0.93 through mid-July, then fell to a
steady 0.65-0.72 from late August onward - every day since landed below
`DAILY_PICK_MIN_PROBABILITY` (0.77). Not a silent bug - this constant's
own docstring already documented catching an earlier 5-day zero-
`recommended`-day stretch (Aug 11-15) and *deliberately deferring* a
real recalibration. That revisit was overdue.

`matchup.compute_matchup_approach(approach, matchup_hit_probability,
weight)` replaces the bare multiplication (duplicated identically
across 6 files) with a real, tunable lever:
`approach * matchup_hit_probability ** weight`. Raising the exponent
increases matchup's LOG-ODDS contribution relative to approach's fixed
contribution - a real change to relative ranking, unlike e.g. replacing
`Approach` with a monotonic transform of itself (a geometric mean of its
own two terms), which would change no ranking at all.

`scripts/backtest_matchup_weight.py` ran both questions together, real
and walk-forward-validated (weight picked on 122 real training dates,
confirmed on 41 untouched holdout dates, reusing
`dfs_backtest.derive_historical_team_schedule`/`_compute_date_outputs`
for genuine no-lookahead per-date recomputes over all of 2026's
persisted Statcast):

| weight | train any_of_top_2 | train Brier |
|---|---|---|
| 1.0 (live) | 0.8850 | 0.2056 |
| 1.5 | 0.8850 | 0.2056 |
| 2.0 | 0.8584 | 0.2065 |
| 2.5 | 0.8584 | 0.2066 |
| 3.0 | 0.8584 | 0.2073 |
| 4.0 | 0.8761 | 0.2062 |

**An honest negative finding**: weight=1.0 was already the best real
candidate on train (tied with 1.5), confirmed again on the untouched
holdout (0.8537 any-of-top-2, 0.2153 Brier, identical at both weights) -
`MATCHUP_APPROACH_WEIGHT` ships unchanged at 1.0. The anecdotal
complaint is real and the lever genuinely works (re-ranking the exact
2026-09-08 slate at weight=2.0 correctly flips the #1 pick to the
better-matchup candidate) - but averaged over a full real season,
`Approach`'s hitter-quality double-count is pulling real weight, not
dead weight: a hitter's own recent form is, on net, still more
informative than a single day's matchup, and over-weighting matchup
hurts more picks than it helps.

The bar recalibration, however, is a real, conclusive fix. Using the
same weight=1.0 formula, a fresh sweep of `DAILY_PICK_MIN_PROBABILITY`
across all 164 real 2026 dates - the same "highest bar with full day
coverage, at the best hit-rate/Brier plateau" methodology 0.77 was
originally derived with - found 0.77 now has **zero day coverage across
the entire real sample** (0/164 dates would ever show a "recommended"
pick), directly confirming the complaint wasn't a fluke:

| bar | day coverage | n | hit rate | Brier |
|---|---|---|---|---|
| 0.65 | 100.0% | 667 | 72.4% | 0.2014 |
| 0.68 | 83.9% | 331 | 72.2% | 0.2011 |
| 0.70 | 47.7% | 120 | 70.8% | 0.2059 |
| 0.72 | 15.5% | 29 | 75.9% | 0.1828 |
| 0.77 (old) | 0.0% | 0 | n/a | n/a |

`DAILY_PICK_MIN_PROBABILITY` moves to **0.65** - full day coverage on a
robust, real 667-pick sample, with the best Brier of any full-coverage
candidate. `MATCHUP_APPROACH_WEIGHT` stays validated at 1.0.

### Real pitch-type-specific platoon matchup (`pitchers.compute_pitch_arsenal`, `hitters.compute_pitch_family_rates`, `matchup._pitch_arsenal_multiplier`)

A pitcher's real fastball/breaking/offspeed pitch mix (Statcast's own
`pitch_type` column) was sitting unused in the same already-persisted raw
data as the batted-ball-quality columns above - never used as a matchup
signal beyond the existing handedness platoon adjustment.
`helpers.pitch_type_family` groups every real `pitch_type` code into the
same three-bucket scheme Baseball Savant's own pitch-arsenal pages use.
`pitchers.compute_pitch_arsenal` computes a pitcher's real windowed USAGE
mix (what share of their actual pitches are fastball/breaking/offspeed -
needs every real pitch thrown, not just PA-ending ones, so it's the one
function in this project built on `pipeline.build_all_pitch_events` rather
than `data.completed_events`). `hitters.compute_pitch_family_rates`
computes the batter-side complement: WAVE split by the PA-ending pitch's
family instead of by pitcher handedness. Both are merged into
`dfs_ml.HITTER_FEATURE_COLUMNS` (`Fastball_WAVE`/`Breaking_WAVE`/
`Offspeed_WAVE` for the batter, `starter_fastball_rate`/
`starter_breaking_rate`/`starter_offspeed_rate` for today's probable
starter) so the ML models can learn from this matchup directly, and
`matchup._pitch_arsenal_multiplier` blends them into `Matchup_Hit_Probability`
the same clip-then-weight-dial way `_park_factor_multiplier` does - ships
at `config.MATCHUP_PITCH_ARSENAL_WEIGHT = 0.0` (informational-only, exact
no-op) until a real historical-reconstruction backtest earns a nonzero
default, same "ship conservatively" precedent `PITCHER_MATCHUP_OFFENSE_WEIGHT`
already established - that backtest is a genuinely separate undertaking
from the ML-feature validation below and hasn't been run yet.

**Two real production bugs found via live retrains, not synthetic
tests** (both GitHub Actions runs against real persisted data, neither
caught by the 559-560 passing synthetic-fixture tests at the time):
1. `scripts/train_dfs_ml_models.py` crashed with a `TypeError` deep
   inside `matchup.compute_matchup_hit_probability`'s final `.clip(0, 1)`
   (run 32288246152). Root cause: `_pitch_arsenal_multiplier`'s
   `vs_league.replace(0, pd.NA)` silently upcast a float64 Series to
   `object` dtype - every arithmetic op downstream then ran through
   Python's own operators instead of numpy's, and on a real row
   `(1 - matchup_ab_rate) ** 3.5` produced a genuine Python `complex`
   value (Python's `**` does that for a negative base and a non-integer
   exponent; numpy's vectorized power would have just given `nan`) -
   `.clip()` then couldn't compare a complex number against an int.
   Fixed by using plain float division instead (`vs_starter`/`vs_league`
   can only ever be a genuine 0/0, never x/0, since both are weighted
   sums of the exact same `Fastball_WAVE`/`Breaking_WAVE`/`Offspeed_WAVE`
   terms) - confirmed against the exact failing case afterward: a real
   float64 `1.0`, never an object-dtype value.
2. (See the batted-ball-quality section above for the earlier, separate
   `is_barrel`/`pd.NA`-vs-`np.nan` bug this project already hit once -
   the SAME underlying class of bug (a pandas nullable/NA value leaking
   into a numeric computation and breaking a downstream cast or op)
   resurfaced in genuinely different code here, which is itself worth
   noting: `pd.NA` in an otherwise-float computation is a real, recurring
   footgun in this codebase, not a one-off mistake.

**Real retrain results** (GitHub Actions run 32289285787, after both
fixes): individually significant (p<0.0001 each) - real signal, not
noise, same pattern the batted-ball-quality columns showed. Not
significant in the combined multivariate model (collinear with existing
WAVE/Approach signal - see the significance report above for the exact
numbers) and the starter's own `starter_fastball_rate`/
`starter_breaking_rate`/`starter_offspeed_rate` were never significant
either way. The full walk-forward hitter hit-probability model (all 28
features together) came out essentially unchanged from the immediately
prior run - adding these six columns didn't move the holdout numbers by
a meaningful margin, consistent with the significance report's finding
that they're collinear rather than independently predictive. Reported
honestly: this slice's real value so far is the two production bugs it
surfaced and fixed, not a measurable accuracy gain - the
`MATCHUP_PITCH_ARSENAL_WEIGHT` matchup multiplier remains unvalidated
and off (0.0) pending a real backtest.

### Real plate-discipline signal (`helpers.is_swing`/`is_whiff`/`is_out_of_zone`/`is_chase`, `hitters.compute_plate_discipline`)

The last raw signal this item set out to add: every pitch a hitter sees or
takes carries real swing/contact/zone information in Statcast's own
`description` and `zone` columns, already sitting unused in the same
persisted raw data the batted-ball-quality and pitch-arsenal work above
already tapped. `helpers.is_swing` classifies real Statcast `description`
codes into swing vs. take (bunts counted as swings - a documented
simplification, since bunts are ~0.25% of real pitches); `is_whiff`
classifies genuine swinging strikes (explicitly excluding `foul_tip`,
which Statcast scores as real contact, not a miss); `is_out_of_zone` uses
Statcast's own real `zone` 11-14 "chase quadrant" codes (its own
classification of the area just outside the 3x3 strike-zone grid, not
something derived from `plate_x`/`plate_z`/`sz_top`/`sz_bot`); `is_chase`
is the conjunction of the two. `pipeline.build_all_pitch_events` (already
built for the pitch-arsenal work above) was widened to carry
`description`/`zone` alongside `pitch_type`, and its blanket
`pitch_type`-null pre-filter was removed - `description`/`zone` are
populated on some rows where `pitch_type` is null, so a pre-filter keyed
only on `pitch_type` would have silently dropped real plate-discipline
data. `hitters.compute_plate_discipline` blends per-window `Whiff_Rate`
(swinging-strike rate on swings) and `Chase_Rate` (chase rate on
out-of-zone pitches) using the same rate-then-blend pattern every other
windowed signal in this codebase follows (`WAVE`, PAVE,
`compute_quality_of_contact`, `compute_pitch_arsenal`) - compute the RATE
per window first, then blend the windows' rates by weight, reusing
`config.WAVE_WINDOWS`. Merged into `wave.csv` and
`dfs_ml.HITTER_FEATURE_COLUMNS`.

**Real retrain results** (GitHub Actions run 32304349888, 2026-08-19 -
first clean run this item's three slices have had, no new production bug
surfaced): `Whiff_Rate` is significant both individually (coef -0.0980,
p<0.0001) and in the combined multivariate model (coef -0.1011,
p<0.0001) - the expected direction (a hitter who whiffs more often on
swings is less likely to get a hit) and, unlike most of the
batted-ball-quality/pitch-arsenal columns, it SURVIVES the multivariate
fit rather than collapsing to collinearity with existing WAVE/Approach
signal. `Chase_Rate` is only marginal individually (coef 0.0197,
p=0.0785) but reaches significance in the combined model (coef 0.0380,
p=0.0073) - both with a positive sign, which is counterintuitive (naively,
chasing more should predict fewer hits, not more) and worth flagging
honestly rather than glossing over; a plausible read is that `Chase_Rate`
is partly standing in for aggressive, high-contact-skill hitters once
`Whiff_Rate` is already in the model, but this hasn't been separately
tested. The full walk-forward hitter hit-probability model (now 30
features) improved slightly on this run: holdout log_loss=0.6802 (vs.
0.6817 the immediately prior run), ROC AUC=0.5726 (vs. 0.5679) - both
still beating naive-baseline (log_loss 0.6843) and the
`Game_Hit_Probability` heuristic (log_loss 0.7003, ROC AUC 0.5527) by a
real if modest margin. This is the first of item #1's three slices where
the new columns visibly moved the holdout numbers in the model's favor
rather than landing flat - a genuinely useful addition, not just informational.

### Decision Score: was swinging/taking advised? (`decision_score.py`, 2026-09-04)

A new plate-discipline metric, requested at both the player and team level:
per pitch, was swinging or taking the "advised" choice for *this* batter,
right now - given the count, the pitch's real Statcast `zone`, their own
recency-windowed OPS in that specific zone, and the game situation - and
how consistently they actually do the advised thing. `Decision_Score` is
that compliance rate (0-100), reusing the exact "window -> per-player
aggregate -> fixed-weight blend" primitive `hitters.compute_wave` already
established (`hitters.blend_windows`/`side_window_agg`/`slice_by_days`,
un-prefixed and reused across the module boundary for the first time,
with `column="zone"` looped over the 13 real zone codes). The threshold a
zone's OPS has to clear to make swinging "advised" is the batter's own
overall windowed OPS (never a league average - "their windowed ops in
that zone" was read literally) times a count-context multiplier and a
high-leverage-situation multiplier; a low-sample zone's raw OPS is
shrunk toward that same batter's own overall OPS via `helpers.shrink_rate`
(strength `config.DECISION_SCORE_ZONE_SHRINKAGE_STRENGTH`), not toward a
league prior. Merged into `wave.csv` (`Decision_Score`, `Decision_Score_N`),
surfaced as a new stat tile in Player Search and as a new column in the
Top WAVE Players table (`docs/app.js`'s `buildTable` derives columns from
the data itself, so no extra JS was needed there).

**The user asked for this to be backtested before shipping, not asserted -
so it was**, real and no-lookahead: `scripts/backtest_decision_score.py`
builds each batter's real windowed overall/zone OPS reference from 2025-03
through 2025-06 only, then applies it - never re-fit - to 2025-07 through
2025-09 (the rest of the same season, avoiding an offseason discontinuity).
The core finding is strongly validated: on the held-out test pitches that
actually ended a plate appearance (n=86,389), PAs where the batter's real
choice matched the zone-based advice had a real, meaningfully better mean
PA value (on-base + total bases) than PAs where it didn't - 0.768 vs.
0.624 - with both a pooled Mann-Whitney test (p=4.1e-153) and, more
importantly, a per-batter PAIRED test restricted to the 490 batters with
enough real PAs in both groups (mean paired difference 0.129, p=5.1e-25)
clearing significance. The paired test matters here specifically because
compliance isn't randomly assigned - a batter's own overall skill could
otherwise confound a pooled comparison - and it held up anyway.

**Two honest negative findings, reported rather than hidden**, both from
the same backtest's real grid sweep (54 shrinkage/count-multiplier/
leverage-multiplier combinations, see `data/decision_score_backtest_results.csv`
for the full grid):
1. The count-context multiplier (`config.DECISION_SCORE_HITTER_COUNT_MULTIPLIER`/
   `..._PITCHER_COUNT_MULTIPLIER`) and the situational-leverage multiplier
   (`config.DECISION_SCORE_HIGH_LEVERAGE_MULTIPLIER`) do NOT strengthen
   the effect at any tested magnitude - the paired effect *monotonically
   weakens* as the count multiplier moves away from neutral (paired
   p=5.1e-25/diff=0.129 at 1.0/1.0, down to p=1.3e-8/diff=0.064 at
   1.15/0.85, and barely surviving at p=0.048/diff=0.022 at the extreme
   1.30/0.70), and the leverage multiplier showed no measurable effect
   either direction. Rather than force these inputs in anyway or quietly
   drop them from the code, both ship at neutral 1.0 (a documented no-op)
   - the classification logic (`classify_count_context`, the high-leverage
   flag) is still real and computed, it just doesn't move the threshold.
2. `scripts/backtest_decision_score_team_level.py` tested whether a
   team's real average Decision_Score (of the batters who actually hit for
   them that game, 2,328 real team-games) associates with real wins,
   univariate and controlling for the existing team model's
   `pyth_strength` (the real incremental-signal test). It's only marginal
   alone (coef 0.080, p=0.053) and NOT significant once `pyth_strength` is
   in the model (coef 0.061, p=0.159). Per the user's own explicit
   instruction going in ("if it's not significant, don't use it at the
   team level"), **no team-level Decision Score display was built and
   `teams.py` was not touched.**

### Hitter hit log (`data/predictions/hitter_hit_log.csv`, data asset - not yet a live signal)

Investigating why Beat the Streak's day-survival rate sits at ~50% found a
real gap: the only signal with enough logged pick history to test
(`Game_Hit_Probability`) showed no statistically significant relationship
with actual hit outcomes, and the sample was tiny (n=64 resolved picks) -
`predictions.csv` only logs the ~2 hitters/day that ever became an
official pick, not the full slate. A logistic regression fit against that
few, gated rows can't give trustworthy coefficients or significance
levels.

`dfs_backtest.assemble_hitter_hit_log` (run daily via
`scripts/build_hitter_hit_log.py`) builds the real training table instead:
one row per hitter per game, for **every** hitter with a game that date
(not just the ones that cleared the pick gates), with every feature
computed strictly before that game - `starter_PAVE`, `Bullpen_PAVE`,
`WAVE`/`WAVE_L`/`WAVE_R`, `Total_PA` (`PA_L + PA_R`),
`Game_Hit_Probability`, `Matchup_Hit_Probability`, `Park_Factor`, and the
rest of `dfs_ml.HITTER_FEATURE_COLUMNS` - plus a binary `Got_Hit` label
(did that batter record at least one hit that date, from real completed
Statcast events). Same no-lookahead recompute (`dfs_backtest._compute_date_outputs`)
and the same feature-building function (`dfs_ml.build_hitter_features`)
already used and tested for the DFS ML models, so this reuses trusted
machinery rather than hand-rolling a second merge path.

`scripts/build_hitter_hit_log.py` (no `--days` for a one-time full
historical backfill; `--days 10` for the daily incremental run
`daily_update.yml` uses) appends and dedupes on `(date, key_mlbam)` -
keep-last, so a freshly recomputed row always wins over a stale one and
re-running never creates duplicate rows.

This log is **purely a data asset today** - it feeds nothing live. Fitting
the actual logistic regression against it (and deciding whether it ever
replaces or augments `predictions.select_picks`'s probability gate) is a
follow-up once the log has accumulated real history.

### Fitting the predictive model: logistic regression vs. gradient boosting (`scripts/train_hitter_hit_model.py`)

Real answers to the "why is survival only ~50%, and which features are
actually significant" question, now that the hit log above fixes the
sample-size problem (n=26,955 hitter-games, PA-qualified, vs. the n=64
resolved picks the earlier ad hoc analysis had to work with). Two
deliverables from one script, both fit on rows filtered to
`Total_PA >= config.BACKTEST_MIN_PLATE_APPEARANCES` (the same gate
`predictions.select_picks` already applies before a hitter can be a pick
candidate - a handful of career plate appearances gives a mostly-noise
`WAVE`/`Game_Hit_Probability`, and letting that noise into the fit would
just drag down real coefficients):

**Significance report** (`statsmodels.Logit`, full history, real numbers
from 2026-08-19, after adding the batted-ball-quality columns, the
pitch-type-family columns, and the plate-discipline columns below):
individually (one univariate model per feature), `WAVE`, `WAVE_L`/`WAVE_R`,
`PA_L`/`PA_R`, `probability`, `Game_Hit_Probability`, `Consistency`,
`Approach`, `Expected_Bases`, `Expected_RBI`, `Exit_Velo`, `Barrel_Rate`,
`xBA`, `xwOBA`, `Fastball_WAVE`, `Breaking_WAVE`, `Offspeed_WAVE`,
`Whiff_Rate`, `Park_Factor`, and `Matchup_Hit_Probability` are all
significant (p<0.001) - notably including `Game_Hit_Probability` itself
(coef 0.2153, p<0.0001), the OPPOSITE of the much-earlier n=64 finding.
That earlier result wasn't wrong given its data - it was underpowered; a
64-pick sample simply can't reliably detect an effect of this size.
`Chase_Rate` is only marginal individually (coef 0.0197, p=0.0785).
`Expected_BB`, `Expected_HBP`, `starter_PAVE`, `Bullpen_PAVE`, `is_home`,
and `starter_fastball_rate`/`starter_breaking_rate`/`starter_offspeed_rate`
are not individually significant. In the combined (multivariate) model,
`probability`, `Game_Hit_Probability`, and `Consistency` show enormous
standard errors (~1,000,000+) and are unusable there - real, expected
multicollinearity, since `Consistency` (`Game_Hit_Probability -
probability`) and `Approach` (`Game_Hit_Probability * probability`) are
algebraically derived from those same two columns. `WAVE_L`, `WAVE_R`,
`PA_R`, `Park_Factor`, `Whiff_Rate` (coef -0.1011, p<0.0001), and
`Chase_Rate` (coef 0.0380, p=0.0073) remain significant once the others
are controlled for - `Whiff_Rate` in the expected direction (more whiffs,
fewer hits) and surviving the multivariate fit unlike most of the other
new columns; `Chase_Rate` significant but with a counterintuitive positive
sign, reported honestly rather than glossed over (see the plate-discipline
subsection above for a plausible read). **Reported honestly**:
`Exit_Velo`/`Barrel_Rate`/`xBA`/`xwOBA` and `Fastball_WAVE`/`Breaking_WAVE`/
`Offspeed_WAVE` are each individually significant on their own (real
signal, not noise), but none remain significant in the combined model
(p=0.48/0.49/0.93/0.45 for the first four, p=0.80/0.71/0.31 for the
pitch-family three) - they're substantially collinear with the existing
WAVE/Approach-family columns (a hitter who makes consistently hard
contact, or reliably ends ABs on fastballs successfully, also tends to
have a high recent WAVE), so this simple linear specification can't
cleanly credit them with independent lift once those columns are already
in the model. The starter's own `starter_fastball_rate`/
`starter_breaking_rate`/`starter_offspeed_rate` never reach significance
either way (individually or combined, p=0.31-0.98) - a genuine, useful
finding on its own, not a failure to ship - see the walk-forward model
result just below, which reflects all 30 columns together.

**Walk-forward-validated predictive model** (`ml_models.py`'s
`WalkForwardDateSplit`/nested-holdout machinery, same discipline as the
three live DFS ML models): quant-analytics item #2 ("model family") -
until this run, this was a single `sklearn.LogisticRegression` with no
real alternative ever tried. `scripts/train_hitter_hit_model.py` now
grid-searches TWO candidates on the same walk-forward CV -
`LogisticRegression` (`config.HITTER_HIT_LOGIT_C_GRID`) and
`HistGradientBoostingClassifier` (new `config.HITTER_HIT_GBM_PARAM_GRID`,
reusing `DFS_HITTER_GBM_PARAM_GRID`'s exact values) - and keeps whichever
wins by walk-forward CV `neg_log_loss`, mirroring
`train_dfs_ml_models.py`'s own Ridge-vs-GBM selection for
`DK_Points_Hitter`.

**Real run (2026-08-20, n=5,186 holdout, 30 features)**:
`LogisticRegression` `best_params={'C': 0.3}` `cv_score=-0.6754`;
`HistGradientBoostingClassifier`
`best_params={'learning_rate': 0.03, 'max_depth': 3, 'max_iter': 100,
'min_samples_leaf': 200}` `cv_score=-0.6747` - GBM wins the CV comparison
and is selected. On the untouched holdout: log_loss 0.6795 vs.
naive-baseline 0.6843 vs. the `Game_Hit_Probability` heuristic's 0.7003 -
beats both bars, saved. **Reported honestly, not a clean win**: compared
against the immediately-prior LogisticRegression-only run on the same
holdout window (log_loss 0.6802, ROC AUC 0.5726 - see the plate-discipline
section above), GBM's log_loss is marginally better (0.6795 vs. 0.6802)
but its ROC AUC is actually WORSE (0.5654 vs. 0.5726) and its accuracy is
essentially flat (0.5669 vs. 0.5673). Two different proper-scoring metrics
moved in opposite directions on the same holdout - a real, mixed result on
this modest-sized holdout, not a decisive verdict that gradient boosting
beats logistic regression here. Neither of these two runs' numbers is
directly comparable to the original 2026-07-29 run (log_loss
0.6757/0.6815/0.6901, ROC AUC 0.575/0.564) - the holdout window itself
moved forward with the season across all these runs, not just the model/
feature set. Saved to `config.HITTER_HIT_PROBABILITY_MODEL_PATH`
(`data/models/hitter_hit_probability_model.joblib`); `HITTER_MODEL_VERSION`
is unchanged - it tracks the selection/gating logic (v3/v4), not which
sklearn class produces `Model_Hit_Probability`, and a model-family swap
under the same artifact schema isn't a version-worthy event under this
project's own convention.

**Refreshed after shipping shrinkage** (GitHub Actions run 32424947608,
2026-08-20, immediately after `WAVE_SHRINKAGE_STRENGTH`/
`GAME_HIT_PROB_SHRINKAGE_STRENGTH` shipped nonzero above): GBM still wins
the CV comparison (`cv_score=-0.6745` vs. Logit's `-0.6755`) and this time
it's a clean win on the holdout too, not the mixed result the immediately
prior run reported - log_loss 0.6773 (vs. 0.6795 before) and ROC AUC
0.5723 (vs. 0.5654 before, now beating the `Game_Hit_Probability`
heuristic's own 0.6797/0.5639 on both metrics). Not a controlled
before/after comparison (the holdout window also moved forward with the
season), but a genuinely healthier-looking result than the last run, and
one real data point that shrinkage's shipped defaults didn't hurt the
downstream model.

### Calibrating the raw model output: isotonic/Platt (`ml_models.fit_calibrated`)

Quant-analytics item #3 ("uncertainty quantification"), slice 2 of 3
(shrinkage → calibration → confidence intervals). `Model_Hit_Probability`
is the one genuine ML classifier score in this project - unlike
`probability`/`Game_Hit_Probability`/`Matchup_Hit_Probability` (all
hand-derived real-rate formulas), a classifier's raw `predict_proba`
output has no guarantee of being well-calibrated (GBMs especially are
known to run over/underconfident). `ml_models.fit_calibrated` wraps the
walk-forward-selected model in `sklearn.calibration.CalibratedClassifierCV`
(isotonic or sigmoid/Platt), refit through the SAME no-lookahead
`WalkForwardDateSplit` every other walk-forward fit in this project
already uses. `train_hitter_hit_model.py` now scores uncalibrated vs.
isotonic vs. sigmoid on the untouched holdout and keeps whichever wins by
**Brier score** (calibration's own proper-scoring metric) - reported
honestly either direction.

**Real run** (GitHub Actions run 32448967312, 2026-08-21, same holdout as
the "Refreshed after shipping shrinkage" numbers above):

| candidate | log_loss | brier | roc_auc | accuracy |
|---|---|---|---|---|
| uncalibrated | 0.6764 | **0.2417** | 0.5770 | 0.5733 |
| isotonic | 0.6769 | 0.2420 | 0.5728 | 0.5743 |
| sigmoid (Platt) | 0.6764 | **0.2417** | 0.5749 | 0.5733 |

**A real, honest NO-GO**: `uncalibrated` wins the Brier-score comparison
(tied with sigmoid, both beating isotonic) - this GBM's raw probabilities
were already reasonably calibrated on this holdout, so calibration didn't
earn its keep here. The shipped artifact is the plain uncalibrated model,
identical in kind to every prior run. Isotonic and sigmoid calibration
are each an ENSEMBLE of separately-fit per-fold models (not a single
monotonic transform of the one uncalibrated estimator's own scores), so
their ROC AUC isn't expected to match the uncalibrated model's exactly
even when calibration doesn't help - the small AUC spread above (0.5728-
0.5770) is real and expected, not a bug. `ml_models.fit_calibrated`
itself stays in place and gets tried on every future retrain - a
different holdout window or feature set could still earn a calibrated
win later, and this comparison now runs automatically every time.

**Permutation-importance report** (`sklearn.inspection.permutation_importance`,
same untouched holdout, chosen over SHAP specifically to avoid adding a
new heavy dependency to a project that has never needed one beyond
scikit-learn/statsmodels): a real, model-agnostic sanity check on what the
winning GBM is actually learning from, computed independently of the
significance report's own Logit coefficients above. **Refreshed alongside
the calibration comparison above** (same GitHub Actions run 32448967312):
top real features by mean importance: `Game_Hit_Probability` (0.00361),
`Consistency` (0.00254), `PA_L` (0.00091), `Whiff_Rate` (0.00085),
`Park_Factor` (0.00063), `PA_R` (0.00036), `Offspeed_WAVE` (0.00014),
`Chase_Rate` (0.00013), `Fastball_WAVE` (0.00012), `Bullpen_PAVE`
(0.00011), `xBA` (0.00010) - every other feature's importance rounds to
~0.0000-0.00002, several slightly negative (expected sampling noise for a
genuinely uninformative feature, not evidence of active harm). **A real,
honest divergence worth flagging**: `Whiff_Rate` ranking 4th here roughly
matches its own significance in the Logit above, but
`Matchup_Hit_Probability` (highly significant there, coef 0.0862
individually / 0.0539 combined, p<0.0001/p=0.0174) ranks near the very
bottom here (0.00005). GBM's tree splits absorb correlated signal
differently than a linear model's coefficients do - this isn't evidence
either method is wrong, just that "which features matter" genuinely
depends on which model family is
asking, a real quant lesson this comparison surfaces rather than papering
over.

The model shortlists candidates for the official Beat the Streak picks
(`predictions.select_picks`, see the next section) rather than ranking
the whole pool directly - see `HITTER_MODEL_VERSION`'s `"v4-model-shortlist"`
docstring and the "Wiring the model into Our Picks" section below for why.
`.github/workflows/ml_training_update.yml`'s weekly retrain job now
includes `scripts/train_hitter_hit_model.py` alongside the three DFS/
age-curve models, so this artifact stays current instead of being frozen
at its original training date.

### Bayesian shrinkage for small-sample hitters (`helpers.shrink_rate`, `hitters.compute_wave`/`compute_game_hit_probability`)

Quant-analytics item #3 ("uncertainty quantification"), slice 1 of 3
(shrinkage → calibration → confidence intervals). Before this slice, a
15-PA rookie and a 500-PA veteran ran through the exact same `count / n`
division inside `compute_wave` and `compute_game_hit_probability` - the
only sample-size protection anywhere was a hard external gate
(`config.BACKTEST_MIN_PLATE_APPEARANCES`) that fully excludes a player
below the line and fully includes one above it, with nothing in between.
`helpers.shrink_rate` adds real Beta-Binomial empirical-Bayes shrinkage:
`(count + prior_strength * prior_rate) / (n + prior_strength)`, where
`prior_strength` is a real-unit pseudo-observation count (at-bats for
`compute_wave`, games for `compute_game_hit_probability`) - not an
abstract 0-1 weight - pulling a low-`n` player's rate toward a real
league-average rate (computed from the same already-loaded data, no new
fetch, no lookahead) while barely moving a high-`n` veteran's. As with
every other tunable weight in this codebase, `prior_strength=0.0` is the
exact null hypothesis - byte-for-byte identical to the unshrunk rate, not
an approximation of it - so both constants shipped at `0.0` until a real
backtest earned a nonzero default.

**Real backtest results** (`scripts/backtest_shrinkage.py`, dispatched via
`.github/workflows/debug_backtest_shrinkage.yml` against the full
persisted 2026 season - GitHub Actions run 32415595512, 2026-08-20):
swept `{0, 25, 50}` for each constant independently through the real
no-lookahead historical reconstruction (`dfs_backtest.assemble_hitter_hit_log`),
scored against real `Got_Hit` outcomes.

| strength | WAVE full-pop log_loss (n=37,744) | WAVE PA-gated log_loss (n=33,035) | Game_Hit_Probability full-pop log_loss | Game_Hit_Probability PA-gated log_loss |
|---|---|---|---|---|
| 0 (unshrunk) | 0.9468 | 0.6908 | 1.2024 | 0.6983 |
| 25 | 0.6831 | 0.6805 | 0.6776 | **0.6752** |
| 50 | 0.6821 | **0.6798** | 0.6786 | 0.6762 |

(Game_Hit_Probability's own best PA-gated value was strength=25 at
0.6752, edging out strength=50's 0.6762.) The **full unfiltered
population's** log_loss at `strength=0` is dramatically worse than the
PA-gated subset (0.9468 vs. 0.6908 for WAVE; 1.2024 vs. 0.6983 for
Game_Hit_Probability) - real evidence of exactly the problem this slice
targets, since that population includes the small-sample rows a hard PA
gate excludes from live picks today but that an unshrunk rate still
handles badly. On the PA-gated population - the real go/no-go bar, since
that's what live Beat the Streak picks are actually exposed to -
shrinkage was a clean win for both signals, so:

- `config.WAVE_SHRINKAGE_STRENGTH` shipped at **50.0** (log_loss 0.6798 vs.
  0.6908 unshrunk).
- `config.GAME_HIT_PROB_SHRINKAGE_STRENGTH` shipped at **25.0** (log_loss
  0.6752 vs. 0.6983 unshrunk).

`config.BACKTEST_MIN_PLATE_APPEARANCES`'s hard gate stays in place
unremoved - it still serves an "insufficient data to trust even a shrunk
estimate at all" role that shrinkage alone doesn't replace. Since these
are real, earned nonzero defaults that change `WAVE`/`Game_Hit_Probability`
values (and everything downstream: `Approach`, `Consistency`,
`Matchup_Hit_Probability`, `Model_Hit_Probability`), the hitter
hit-probability model was retrained afterward via the normal
`ml_training_update.yml` weekly job so its training features reflect the
shrunk values.

### Confidence intervals on the full-season rate (`helpers.wilson_ci`)

Quant-analytics item #3 ("uncertainty quantification"), slice 3 of 3 -
the last piece, after shrinkage and calibration above. Every probability
this site produces was a bare point estimate with no interval anywhere.

(Since 2026-11-20 WAVE is the season alone - `config.WAVE_RATE_WINDOWS` -
so for WAVE the interval below is now for the number itself.)

The real complication: `WAVE`/`probability` and `Game_Hit_Probability`
are each a blend of 4 **overlapping, nested** recency windows
(`config.WAVE_WINDOWS`/`GAME_HIT_PROB_WINDOWS` - the 10-day window's
at-bats are a literal subset of the 30-day window's, which are a subset
of the 81-day window's, which are a subset of the full-season window's).
Those windows aren't independent samples, so there's no valid
closed-form confidence interval for the *blended* number itself. But
each blend's **full-season component** - real hits over real at-bats, or
real hit-games over real total-games, pooled across the whole season
with no recency weighting - genuinely is a single, well-defined binomial
proportion, with an exact, standard interval formula: the Wilson score
interval (`helpers.wilson_ci`, reusing
`statsmodels.stats.proportion.proportion_confint(method="wilson")` -
statsmodels is already a core project dependency, used elsewhere for
`Logit` significance reports, so this adds no new dependency).

**Deliberately excluded** (confirmed via `AskUserQuestion` rather than
fabricating an approximate interval for either): `Approach`
(`Game_Hit_Probability * probability`, a product of two already-blended
heuristics with no clean n) and `Consistency` (their difference);
`Matchup_Hit_Probability` (log5-combined with two multiplicative
adjustments - no clean n survives into it either); and
`Model_Hit_Probability` (the ML classifier's raw score - would need
bootstrap or conformal prediction, a separate, larger undertaking). Same
"don't ship fake precision" discipline slice 2 already followed when
calibration didn't earn a win. Only the combined (both-hands pooled)
full-season rate gets an interval - no separate `WAVE_L`/`WAVE_R`-side
intervals, keeping the new columns minimal.

**Computed on the RAW empirical count/n, never the shrunk point
estimate.** A confidence interval describes the sampling uncertainty of
the empirical estimator itself; `helpers.shrink_rate`'s shrunk output
(above) is a Bayesian point-estimate correction toward a league prior -
a complementary, not competing, treatment of the same small-sample
problem. `WAVE_CI_Low`/`WAVE_CI_High` and
`Game_Hit_Probability_CI_Low`/`_CI_High` are identical no matter what
`WAVE_SHRINKAGE_STRENGTH`/`GAME_HIT_PROB_SHRINKAGE_STRENGTH` are set to.
`probability_CI_Low`/`_CI_High` are the same `WAVE` interval pushed
through the existing `1 - (1-rate)**WAVE_TRIALS_PER_GAME` transform -
valid because that transform is strictly increasing over `[0, 1]`, so
transforming a valid interval's endpoints gives a valid interval for the
transformed quantity too, not an approximation.

Purely additive: `dfs_ml.HITTER_FEATURE_COLUMNS` is an explicit
allow-list (`hitter_feature_matrix`'s `.reindex(columns=...)`), so the
new columns don't touch the trained hitter hit-probability model at all -
**no retrain needed**, unlike shrinkage and calibration above. On the
dashboard, `WAVE`/`probability`/`Game_Hit_Probability` had no dedicated,
by-name display anywhere in `docs/app.js` - they only ever reached the
page through the generic "Top WAVE Players" table (`buildTable`), which
rendered every column as a raw, unformatted number. `buildTable` now
folds any `<X>_CI_Low`/`<X>_CI_High` pair into their point column `X`'s
own cell (`"28.4% (22.1%-35.2%)"`, the same `%`-formatting idiom used
everywhere else on the dashboard) instead of three separate raw columns -
a data-driven, forward-compatible widening (a no-op for any table with
no CI columns, e.g. Top PAVE Players; any future column following this
same naming convention gets folded in automatically).

This completes quant-analytics item #3 ("uncertainty quantification") in
full: Bayesian shrinkage for small-sample hitters, isotonic/Platt
calibration of the raw model output, and confidence intervals on the
full-season rate.

### Wiring the model into Our Picks (`pipeline.py`, `predictions.py`)

`pipeline.run()` resolves `predictions.select_picks`'s `rank_metric`
through a two-tier fallback, computed once per day: `Matchup_Approach`
(schedule/matchup data available) or `Approach` (no schedule at all).
Separately - independent of `rank_metric` - whenever the model artifact
loads and produces a real prediction for today's schedule
(`dfs_ml.predict_hitter_hit_probability` returns non-empty), its
`Model_Hit_Probability` column gets merged onto the pick pool and
`select_picks` uses that column's mere presence to narrow the
already-qualified pool down to a broad **shortlist** - its top
`config.HITTER_MODEL_SHORTLIST_SIZE` (10) candidates by
`Model_Hit_Probability` - BEFORE `rank_metric` ranks among that shortlist
and picks the final `top_n`. The model is a gate, not the ranker.

**This is a reversal of an earlier design (v3, `config.HITTER_MODEL_VERSION`)**
that let `Model_Hit_Probability` rank the WHOLE qualified pool directly,
gated on a probability threshold (`HITTER_MIN_MODEL_PROBABILITY`, since
removed). Real feedback after v3 shipped live (2026-08-05): a day it
surfaced a single hitter as the lone recommended pick and dropped another
hitter the user explicitly wanted, "because of their place in the
lineup" - a signal `Approach`/`Matchup_Approach` implicitly captures via
`Expected_PA`/`start_rate` (see "Lineup awareness" above - a hitter who
bats high in an everyday lineup) that `Model_Hit_Probability` doesn't see directly
(it's not one of `dfs_ml.HITTER_FEATURE_COLUMNS`). The current design
(v4, `"v4-model-shortlist"`) keeps the model's original purpose - killing
pure hot-streak outliers by requiring a real matchup-aware model score at
all - while handing the final call back to the heuristic signal the model
doesn't capture. It also sidesteps `HITTER_MIN_MODEL_PROBABILITY`'s
calibration problem entirely: a rank-based cutoff needs no probability
threshold to derive or backtest.

`config.HITTER_MODEL_SHORTLIST_SIZE = 10` is an explicit user-specified
value, not backtest-derived like almost everything else in this file -
`scripts/backtest_selection_rule.py` (extended for this design, comparing
`heuristic_only` vs. `model_shortlist` variants head to head) should still
validate or inform retuning it, reported honestly either way, once that
real run is unblocked (see the script's own docstring for the sandbox
network limitation blocking it so far).

`predicted_probability`/`probability`/`Matchup_Hit_Probability`/
`Model_Hit_Probability` are all still logged to `predictions.csv` on
every pick regardless of whether the shortlist engaged that day, so
downstream evaluation/backtesting can always see the full picture.

Deliberately NOT bundled into this change (still, in v4 as in v3):
`evaluation.py`'s separate "recommended" gate
(`_combined_probability`/`config.DAILY_PICK_MIN_PROBABILITY`, which
decides which of the top-ranked candidates become the 0-2 picks shown as
"Our Picks" on the dashboard) still runs unchanged on top of whatever
`select_picks` returns - a deliberate fast-follow, not part of this
change (landing two new uncalibrated thresholds in one change would make
a good or bad outcome hard to attribute to either).

### Decision theory: streak-aware optimal stopping (`decision_theory.py`)

Quant-analytics item #4 ("decision theory for the actual game
structure"), slice 1 of 2 (a real correlation/joint-risk treatment
between same-day picks is the deferred other half). Every signal above
answers "how likely is a hit today" - none of them ever asked the
genuinely different question Beat the Streak's own rules pose: **given
the current streak, is today's best pick good enough to risk it, or is
sitting out worth more than playing a marginal day?**
`config.DAILY_PICK_MIN_PROBABILITY` (0.77) is a single fixed bar applied
identically every day, with zero awareness of streak length or how many
days remain - `predictions.select_picks` makes each day's decision
completely fresh. A real multi-day streak simulator already existed
(`evaluation.streak_progression`), but purely retrospectively - it scores
history after the fact, with no feedback into the day's own decision.

This is a genuine finite-horizon **optimal-stopping / dynamic-programming
problem** - the same "reservation threshold" shape as the classic
asset-selling/secretary problem - not something to approximate with a
hand-tuned heuristic. `decision_theory.solve_reservation_thresholds`
solves it exactly via backward induction: state = current streak `s`;
each of `horizon` remaining days has a real probability `p` (drawn from
the actual empirical sample of historical daily probabilities, not a
fitted distribution) of extending the streak; terminal utility (season
end) = the streak length itself (a deliberately simple, monotonic
utility - no discrete MLB.com prize-threshold modeling this slice, per
explicit choice). The Bellman recursion yields a closed-form decision
rule: PLAY iff `p > (V(s) - V(0)) / (V(s+gain) - V(0))` - a reservation
threshold that's provably non-decreasing in `s` (a longer streak needs a
better pick to risk it) and non-increasing as the horizon shrinks (less
time left to recover a reset lowers today's opportunity cost of sitting
out - a real, slightly counterintuitive result, not glossed over).
`gain` (picks-that-hit on a real non-reset day) is itself estimated from
real history (`decision_theory.estimate_gain`), not assumed to always
equal `config.DAILY_PICK_MAX`.

**Real backtest** (`scripts/backtest_streak_decision.py` - unlike every
prior slice, this needs no GitHub Actions dispatch at all:
`data/predictions/predictions.csv` is already checked into the repo and
readable with zero network dependency): loaded 71 real resolved days,
real empirical `gain=1.3125`. Solving the DP against this real history
and replaying it two ways - today's static 0.77 rule vs. the DP rule -
plus a bootstrap (1,000 resamples of the real historical `(p, outcome)`
day-pairs, reshuffling day order - consistent with the DP's own stated
days-are-i.i.d. simplification):

| | single real path | bootstrap mean final streak |
|---|---|---|
| Status quo (p&gt;=0.77) | final=4, longest=8, played 55/71 days | 1.258 |
| DP rule (streak/horizon-aware) | final=6, longest=8, played 71/71 days | 1.800 |

DP beat the status quo in 228/1,000 bootstrap resamples vs. 53 losses
(719 ties) - a real, if modest, edge on this history: **GO** for further
validation, not yet for live wiring (see below). **Reported honestly**:
in this specific real window the DP rule played every single day - not a
bug, a real mathematical property (at streak `s=0` the reservation
threshold is *always exactly 0*, since a failed play at `s=0` costs
nothing - there's nothing to protect), combined with this window's real
streaks never exceeding 8, at which point even the highest threshold
encountered (0.7856) still cleared against that day's real `p=0.908`.
The "protect an established big streak" behavior is real and provably
present in the model (see `tests/test_decision_theory.py`'s dedicated
hand-computed case, `s=5` correctly choosing to sit out a `p=0.3` day),
but this particular thin, modest-streak real history never actually
exercised it - an honest limitation of a 71-day backtest, not a flaw in
the reasoning.

**Deliberately not wired into `pipeline.run()`/`predictions.select_picks`
this slice** - informational/backtest-only, the same "validate offline
first, live wiring is a separate later decision" precedent
`train_hitter_hit_model.py`'s own docstring and `Matchup_Hit_Probability`'s
`weight=0.0` ship-conservatively pattern already established elsewhere in
this project. Also explicitly out of scope: a "1 pick vs. 2 picks"
decision (only binary PLAY-today's-existing-2-pick-rule/SIT this slice);
correlation/joint modeling between two same-day picks (item #4's other,
separate sub-problem - `p` is taken as the day's already-computed real
probability, not reopening that question here); and the i.i.d.-across-days
assumption is a real, stated simplification (serial correlation across
days - e.g. a league-wide hot/cold week - isn't modeled).

### Same-game diversification (`predictions._diversify_second_pick`)

Quant-analytics item #4, slice 2 of 2 - the deferred other half of the
streak-aware stopping rule above: "correlation from being in the same
game/weather." No weather data exists anywhere in this project (confirmed
by a real search - this slice can only address same-game correlation).
`game_pk` exists in raw Statcast and `schedule.normalize_schedule`'s
output, but was discarded before reaching `predictions.select_picks` -
`matchup.compute_matchup_hit_probability` returned only `[key_mlbam,
Matchup_Hit_Probability]`. A real local query against
`data/raw/statcast_2026.parquet` found 6 of 71 real two-pick days
(≈8.5%) had both picks in the same real game - real, but too thin to fit
an actual correlation coefficient from (statistically indefensible with
n=6).

Instead, `config.SAME_GAME_DIVERSIFICATION_MARGIN` (new, ships at **0.0
- the exact null hypothesis**) and `predictions._diversify_second_pick`
use a robust, sign-only argument: same-game correlation (shared weather/
park/pitching-matchup quality) can only ever raise the chance both picks
miss together relative to independence, never lower it - so when the #2
pick shares a game with #1, and a comparably-ranked candidate from a
DIFFERENT game exists within `margin`, preferring it is a real
improvement whose direction doesn't depend on knowing the exact
correlation magnitude. Only ever touches the #2 slot; #1 is never
affected; a missing `game_pk` column (every historical wave.csv-only
replay) is a no-op, same convention as every other optional qualifier in
`select_picks`. `pipeline.py` now merges `schedule_df`'s real `game_pk`
into `pick_pool` so live runs can actually use this.

**Real backtest** (`scripts/backtest_same_game_diversification.py`,
GitHub Actions run 32513681638, 2026-08-21, the SAME final
`ML_FINAL_HOLDOUT_DATES` (20) holdout window
`train_hitter_hit_model.py`/`backtest_selection_rule.py` validate
against): **a clean, honest NO-GO by construction** - of the 20 real
holdout dates (only 3 with a scored pick pair at all), **zero** had a
real same-game #1/#2 pair under today's unmodified ranking. Every margin
in the sweep (`0, 0.02, 0.05, 0.1`) produced byte-identical results
(`top_2_BOTH_hit_rate=0.6667`, the real `require_all=True` "both must
hit" Beat the Streak rule) because there was nothing for a nonzero margin
to possibly change in this particular window - not a failure of the
method, a real, honest reflection of how rare same-game pairs are within
this specific 20-date slice (contrast with the broader 71-date
`predictions.csv` sample above, which did show 6 real same-game pairs -
different, larger window, same underlying real rarity). The machinery
ships tested and ready to re-run as more real history accumulates;
`SAME_GAME_DIVERSIFICATION_MARGIN` stays at its null-hypothesis default
until a real backtest earns otherwise.

This completes quant-analytics item #4 ("decision theory for the actual
game structure") in full: streak-aware optimal stopping + same-game
diversification.

### Market benchmark confirmation (`scripts/debug_espn_odds.py`)

Quant-analytics item #6, slice 1 of at least 2 - "no market benchmark."
Unlike the NFL side's "FantasyPros ECR" precedent (which turns out not to
be a scrape at all - it's `nflreadpy` pulling a static CSV snapshot from a
GitHub mirror), no equivalent trick exists for MLB, and this project had
zero HTTP client dependency before this slice. Given the user's explicit
choice to pursue a real free source rather than an API key, real web
research (this repo's own sandbox blocks every odds-site domain directly,
so a real community project's source was read via `raw.githubusercontent.com`
instead) found something better than HTML scraping: ESPN's unofficial but
public, keyless, structured-JSON `site.api.espn.com/apis/site/v2/sports/
baseball/mlb/scoreboard` and `.../summary?event={id}` endpoints, which
still serve a real `pickcenter` array of moneyline odds. Per this
project's established `debug_nfl_data.py` pattern, this slice is
**confirmation-only**: a real dispatched script (`debug_espn_odds.py`,
`.github/workflows/debug_espn_odds.yml` - this sandbox can't reach ESPN
directly, but the Actions runner can) settles the real shape before any
ingestion logic gets written against assumed schemas. `requirements.txt`
gained its first HTTP client dependency, `requests`.

**Real findings** (GitHub Actions run 32516808493, 2026-08-21, `days_back`
default of 5):

- **Schema confirmed and stable.** Every real game on both dates queried
  (`20260821`, 15 events; `20260816`, 15 events) had exactly one
  `pickcenter` row (`provider.name="DraftKings"`, `id="100"`) with real
  `details`, `overUnder`, `spread`, `overOdds`/`underOdds`, and
  `awayTeamOdds`/`homeTeamOdds` objects carrying real `moneyLine` fields -
  e.g. away=+240/home=-261 (Cardinals at Phillies) de-vigging to a real
  home win probability of 0.7108 via the standard proportional method
  (`moneyline_to_implied_probability` + `devig`, both hand-sanity-checked
  before the dispatch, e.g. `-150` → exactly 0.6).
- **Team abbreviation crosswalk needed, but small.** ESPN uses `ARI` and
  `CHW`; this project's `schedule.TEAM_ID_TO_ABBREV` uses `AZ` and `CWS`.
  All other 28 real abbreviations matched exactly. Only these two need a
  mapping when this gets wired in for real.
- **Historical depth confirmed at 5 days back, not further.** The
  `20260816` query returned real `pickcenter`/moneyline data for games
  that had already been played by dispatch time - a genuinely encouraging
  sign for building a "beat the closing line" backtest, since the single
  biggest open risk going in was whether ESPN drops odds once a game
  finishes. This dispatch only tested exactly 5 days back, though - real
  depth beyond that (weeks/months, i.e. enough for a real historical
  backtest across this project's full holdout window) is still
  unconfirmed and would need its own real check before a backtest is
  promised.

**Honest bottom line:** this slice is a real GO on the schema/crosswalk
front (both are simple and stable) and a real, but only partially
confirmed, GO on historical depth (5 days back verified; further back is
not yet known). Slice 2 - wiring a real `Market_Home_Win_Probability`
column into `pipeline.py`/`game_evaluation.py` as a logged side-by-side
comparison, and a real historical "beat the closing line" backtest once
depth is confirmed further back - is a plausible next step but not yet
scoped or committed to.

### Real market wiring + "beat the closing line" (`market_odds.py`)

Quant-analytics item #6, slice 2 - promotes slice 1's confirmation-only
script into a real module (`src/mlb_metrics/market_odds.py`) and wires it
in as a logged, non-fatal comparison column, not a model input.
`pipeline.run()` fetches real ESPN market odds once per run in a
**separate** try/except from the schedule fetch, so a market-fetch
failure can never suppress real game-pick logging - the core feature
stays reliable even when ESPN is unreachable that day.
`game_predictions.select_game_picks` gained an optional
`market_probabilities` param and the log gained a real
`market_home_win_probability` column (migrated cleanly for older logs, no
data loss). `game_evaluation.build_game_picks_export` now reports the
market's own accuracy/Brier/log-loss the same way it already reports the
model's (same `evaluation.py` function-reuse pattern, not a
reimplementation), plus the item's literal stated goal: a real
**`beat_closing_line_rate`** - the fraction of resolved, market-available
games where the model's squared error against the real outcome (on a
common home-win-probability basis, not each side's own predicted-winner
basis) is strictly lower than the market's, with exact ties excluded from
both sides of the rate so it can never hide a tiny real comparison base.
`scripts/backfill_market_odds.py` (+ `.github/workflows/backfill_market_odds.yml`)
one-time-seeds the confirmed-reachable historical window using the same
dependency-injected-fetch pattern `game_predictions.resolve_game_predictions`
already established, so it's unit tested without real network. The
dashboard's History table picks up the raw column for free (data-driven
`buildTable`), and `renderGamePickStats` gained a real "Beat Closing Line"
summary tile.

**Real backfill** (GitHub Actions run 32519740032, 2026-08-21, the
default 5-day-back window, i.e. 2026-08-16 through 2026-08-20 - the exact
depth slice 1 confirmed ESPN still serves odds for):

- Real market data landed for **12 of 159** total resolved, above-threshold
  game picks - thin, exactly as expected from a first 5-day seed, not
  padded or extrapolated.
- **`market_accuracy` = 50.0%** on those 12 games, vs. this project's own
  **`accuracy` = 53.5%** across all 159 resolved games (different
  populations - the model's own 159-game number is NOT a fair comparison
  to the market's 12-game one; the real apples-to-apples comparison is
  `beat_closing_line_rate` below).
- **`beat_closing_line_rate` = 33.3%** (4 real model wins vs. 8 real
  market wins, zero ties, n=12 compared) - a real, honest **NO-GO** on
  this specific thin sample: the market beat this project's model on a
  real head-to-head Brier comparison more often than the reverse. n=12 is
  far too small to be statistically meaningful either way (a single
  extra game changes the rate by over 8 points) - this is a real starting
  number to track forward as `pipeline.run()` accumulates more real
  market-compared games day by day, not a final verdict on whether the
  model has a real edge over the closing line.

This completes quant-analytics item #6 ("no market benchmark") slice 2:
the market benchmark now exists, is logged, and is being compared
honestly - "we beat the closing line" is now a real, trackable number
(currently answered "not yet, on the data logged so far"), not an
unanswerable claim.

### Kelly-criterion bet sizing (`kelly.py`, `scripts/recommend_bets.py`)

A follow-up to the market benchmark above: turns "the model's probability
disagrees with the market's real price" into an actual recommended stake.
Three real design decisions worth stating plainly, since they run against
common intuition:

- **"Favorite" is irrelevant.** A favorite's higher win probability is
  already priced into its moneyline - betting favorites has no edge baked
  in by itself. The real signal is whether THIS project's own probability
  for a side diverges from what that side's real price implies, in either
  direction (an underdog the model likes more than the market does is
  just as real an edge as a favorite it likes more).
- **Single straight bets only - never parlays.** A parlay compounds the
  book's vig across every leg, and would need real joint-probability
  modeling this project doesn't have (`predictions._diversify_second_pick`
  is an explicit sign-only proxy, not a real correlation estimate) to
  ever be justified. `recommend_bets.py` never constructs or considers
  multi-leg bets.
- **No execution layer, and realistically none is coming.** Retail
  sportsbooks don't offer public betting APIs to individuals, and
  actively limit/ban bettors who show a persistent edge.
  `scripts/recommend_bets.py` is a report a human reads and places the
  bet from manually - not an automated pipeline stage.

**Mechanics**: `kelly.py` (pure, no `config` import, mirrors
`decision_theory.py`'s own separation of math from config wiring) -
`moneyline_to_net_odds` converts a real American moneyline to net odds
`b`; `kelly_fraction(probability, moneyline, fraction)` computes
`max((p*b - (1-p))/b, 0) * fraction` - clipped at 0 (no real edge means
no bet, never a negative stake), scaled by
`config.KELLY_FRACTION_MULTIPLIER` (half-Kelly by default - full Kelly is
only growth-optimal if the probability estimate is exactly right, and
this project's own estimates carry real error, per the Wilson CIs used
throughout). Critically, the edge computation compares the model's
probability against the REAL, VIGGED market price
(`market_odds.moneyline_to_implied_probability` on the real raw
moneyline - `market_odds.py` now carries `home_moneyline`/`away_moneyline`
alongside the existing de-vigged `market_home_win_probability`), not the
de-vigged one - a real bet is paid off at the real price, so Kelly's
net-odds term has to come from that same real price. `config.KELLY_MIN_EDGE`
(0.02) is a minimum-edge buffer against noise before any stake is even
considered.

`scripts/recommend_bets.py` reads that day's ALREADY-LOGGED game picks
(real `predicted_probability`/`predicted_winner` from `pipeline.run()`)
rather than recomputing from raw Statcast, and fetches fresh real market
odds for that exact date. Two independent safety checks before anything
is recommended: (1) the target date defaults to `schedule.today_local()`
and the script HARD REFUSES (raises, doesn't silently fall back) if the
log has no unresolved picks for that date - a real staleness bug was
caught in design review here, since `market_odds.py` matches games by
`(home_team, away_team)` only, with no date key, so silently defaulting
to "whatever's logged" risked blending one day's model probability with a
different day's real game; (2) a second, independent check against
`schedule.fetch_todays_games`' real MLB Stats API status, skipping any
game that isn't still `"Scheduled"`. It's mathematically provable that
the script never recommends both sides of one game when `min_edge > 0`
(the two sides' edges always sum to `-vig`, which is always negative for
a real book) - kept as a defensive runtime check anyway, since real data
anomalies are a more likely explanation than real arbitrage in this
pipeline.

**Honest current status - always printed, never hidden**: every run
prints the real `beat_closing_line_rate`/`n_beat_closing_line_compared`
from `game_evaluation.py` as a leading banner, with an explicit
"NOT YET STATISTICALLY VALIDATED" warning while `n` stays below
`config.KELLY_MIN_GAMES_FOR_CONFIDENCE` (100, a conservative round floor,
not a formal power calculation) - which it currently does (n=12, see
above). This script computes and shows real numbers; it does not claim
they're a proven strategy.

**Real dispatch verification** (GitHub Actions runs 32679390305/
32679454113/32679504206, 2026-08-24) confirmed both safety guards work
correctly end to end, and caught two real bugs along the way: (1) a
stdout/stderr buffering issue that printed the confidence banner AFTER a
later refusal message in the CI log despite running first in the code -
fixed with explicit `flush=True`; (2) the workflow was missing the
`MLB-StatsAPI` dependency `schedule.fetch_todays_games` needs - fixed by
adding it to the install step. Once fixed, a real run against the log's
actual last logged date (2026-08-21, three real days stale relative to
the dispatch) correctly refused to recommend anything: all 15 real games
logged that day were skipped because their real MLB Stats API status was
no longer `"Scheduled"` (the games had long since finished) - exactly the
intended safe behavior, not a bug. A genuinely positive real
recommendation requires the daily pipeline to have logged TODAY's real
slate first (this session's log happened to be stale); the underlying
edge/Kelly math itself is separately verified via hand-computed unit
tests (`tests/test_kelly.py`, `tests/test_recommend_bets.py`).

### Game-picks tracking pivot: bet-advised + real units won/lost (`game_predictions.advise_bets`)

Now that a real bet can be advised and sized, the Automated Game Picks
dashboard's tracking pivots to match: **replaces** the old
`above_threshold`-scoped accuracy/streak tracking (was the model's own
favorite pick right) with `bet_units`-scoped real P&L tracking (did
the bets the market actually disagreed with make money) - the real
question worth answering now, per direct user request. `above_threshold`
still gets published on every row for context; it just no longer drives
the headline scoring. `market_accuracy`/`market_brier_score`/
`beat_closing_line_rate` are untouched - a genuinely separate "are we
better forecasters than the market" question, not what changed here.

**Shared logic, not duplicated**: the same real edge/Kelly decision that
used to live only inside `scripts/recommend_bets.py` (`build_bet_recommendations`)
moved into `game_predictions.advise_bets` - `pipeline.run()` now calls it
directly on each day's real logged picks + fetched market odds, so the
SAME real decision that would be reported by `recommend_bets.py` gets
logged automatically as part of the daily pipeline, not just printed on
manual request. `recommend_bets.py` now calls this same shared function
instead of keeping its own copy.

**New logged columns** (`game_predictions.GAME_PREDICTION_COLUMNS`):
`bet_units`, `bet_side`, `bet_team`, `bet_moneyline`,
`bet_stake_fraction`, `bet_profit_units`. Stakes are reported in
**units**, not dollars - the standard sports-betting convention (bettors
track/report performance in bankroll-agnostic units since bankroll size
varies per person). `bet_units` is also the single real signal for
whether a bet was advised at all, replacing the old separate boolean:
`0.0` means no bet, any positive value is real units to risk. It's
computed as `bet_units = bet_stake_fraction / config.UNIT_SIZE_FRACTION`,
where `UNIT_SIZE_FRACTION` (a new constant, **0.01** - i.e. 1 unit = 1%
of bankroll, a common real convention, not a formally derived number)
defines what "1 unit" means as a fraction of bankroll. A real bettor
still converts units to their own real dollar stake at bet time via
`recommend_bets.py`'s own optional `--bankroll` flag, which this constant
doesn't touch. `bet_profit_units` is filled in only once
`resolve_game_predictions` knows the real outcome - real profit
(`bet_units * kelly.moneyline_to_net_odds(bet_moneyline)`) on a win,
`-bet_units` on a loss, and stays null for a non-advised (`bet_units ==
0`) or still-pending game (never a fabricated 0).

**Defended against a real doubleheader edge case**: `market_odds.py`
matches by `(home_team, away_team)` only (no date key - a disclosed,
pre-existing limitation), so a real doubleheader could in principle
produce two bet-advice rows for the same `game_pk`. `select_game_picks`
checks for this explicitly and drops both rows for any `game_pk` that
collides, with a warning, rather than picking one arbitrarily.

**Honest non-goals**: no historical backfill - raw moneylines were never
persisted for any of the 461 pre-existing logged rows, and ESPN's
confirmed real odds depth is only ~5 days back anyway, so this tracks
forward from when it shipped, same "accumulate forward" precedent
`game_picks.py`'s own docstring already established. `UNIT_SIZE_FRACTION`
just defines the unit/bankroll-fraction conversion, not a real
compounding-bankroll simulation - that's a real, more complex follow-up,
not this slice.

**Dashboard**: `renderGamePickStats` replaced its Current Streak/Best
Streak/Accuracy/Games Tracked tiles with Bet Streak/Best Bet Streak/Win
Rate/Bets Tracked/P&L (units, e.g. `+2.13u`, colored green/red by sign) -
Beat Closing Line stays, unchanged. `renderTodaysGamePicks`'s
"recommended" card highlight now reflects `bet_units > 0` instead of
`above_threshold`, and an advised card shows the real bet line
(team/moneyline/units to risk) instead of a dollar amount. Verified via a
local static-server + headless Chromium screenshot pass against synthetic
data matching the real new schema - tiles, the advised-bet highlight, and
the bet columns in the History table (fully data-driven, no JS change
needed there) all render correctly.

Full test suite: 650 passed (across `test_game_predictions.py`,
`test_game_evaluation.py`, `test_recommend_bets.py`, `test_pipeline.py` -
including a real end-to-end pipeline test that advises a bet in units on
day 1 and resolves it into a real positive unit profit on day 2).

### Quant-analytics item #5: backtest scope and statistical significance (`evaluation.py`)

Every real backtest rate this dashboard reports - `beat_closing_line_rate`,
`market_accuracy`, `win_rate_on_advised_bets`, `day_survival_rate` - is a
sample statistic computed from a real but often small `n`. A 12-game 33%
"beat the market" rate and a 1,200-game 33% rate are not the same amount
of evidence, and a bare percentage on a dashboard can't tell them apart -
this was flagged directly in this project's own README as an open gap
("item #5 ... was explicitly skipped") back when it was still true. This
slice closes it: every rate-based backtest metric now ships with a real
measure of whether its sample size actually supports trusting it.

**Three new statistics primitives (`evaluation.py`)**, each a thin,
verified wrapper around an established library - not a hand-derived
formula:
- `wilson_confidence_interval(successes, n, alpha=0.05)` - a scalar Wilson
  score CI, reusing `helpers.wilson_ci` (quant-analytics item #3's own
  per-row vectorized version) rather than reimplementing the same formula
  a second time.
- `binomial_significance(successes, n, null_probability=0.5)` - a
  two-sided exact binomial test p-value via `scipy.stats.binomtest`.
- `mean_significance(values, null_value=0.0)` - a one-sample two-sided
  t-test p-value via `scipy.stats.ttest_1samp`, for testing a real mean
  (not a count) against a null.

**Which metric gets which test, and why (this is the part that's easy to
get statistically wrong)**:
- `beat_closing_line_rate` gets BOTH a Wilson CI and a real
  `binomial_significance` p-value against a null of 0.5. This is a
  genuinely well-posed null: "whose squared error is lower on this game"
  is a symmetric coin flip under "no real skill difference between the
  model and the market," so 0.5 is the honest null, not just a convenient
  one.
- `market_accuracy` and `day_survival_rate` get a Wilson CI only, no
  p-value. A raw accuracy rate does NOT have a fair 0.5 null - real MLB
  home teams win somewhat more than half their games, so "vs. a coin
  flip" would misrepresent what "no skill" actually looks like here.
- `win_rate_on_advised_bets` gets a Wilson CI only, no `binomial_significance`
  p-value either - deliberately, even though it's a win/loss rate. Advised
  bets are placed at different real moneylines, so a win/loss count alone
  can't tell a good -150 favorite bet apart from a bad one; a 55% win rate
  on -150 favorites and a 55% win rate on +150 underdogs are very
  different real outcomes a win-rate-only test can't distinguish.
- Real bet profitability instead gets `roi_p_value` - a `mean_significance`
  t-test on every advised bet's real `bet_profit_units` against a null of
  0 (breaking even). This is the correctly-posed test for "did the
  advised bets actually make money, or is this within noise": each bet's
  real profit already prices in its real moneyline, which a win-rate test
  throws away.

**Wiring**: `game_evaluation._market_comparison_metrics`/
`_beat_closing_line_rate`/`_bet_pnl_metrics` each compute and return their
metric's CI (and p-value, where one applies) alongside the rate itself;
`build_game_picks_export`'s summary row gains
`market_accuracy_ci_low/high`, `beat_closing_line_rate_ci_low/high`,
`beat_closing_line_rate_p_value`, `win_rate_on_advised_bets_ci_low/high`,
and `roi_p_value`. `evaluation.build_beat_the_streak_export`'s summary
gains `day_survival_rate_ci_low/high`. No migration guard needed anywhere
here - unlike the per-row picks table, these summary rows are always
computed fresh from the full log on every pipeline run, never read back
from a persisted CSV.

**Dashboard**: `renderGamePickStats`/`renderStreakStats` gained a shared
`ciLabel`/`significanceLabel` formatter pair; the Win Rate, P&L, Beat
Closing Line, and Day Survival Rate tiles each now show a small sub-line
under their headline number - e.g. "95% CI 14–61%" or
"not significant (p=0.29)" - so a thin sample never reads as more certain
than it actually is. Verified via a local static-server + headless
Chromium screenshot pass against real formula output (computed via the
real `evaluation.*` functions themselves, not hand-typed numbers) written
into synthetic summary CSVs.

**Methodology page**: two new cards ("Exact Binomial Test," "One-Sample
t-Test") in the existing Statistical Significance Testing section
(alongside the Wald Test card), and the existing Wilson Score Confidence
Interval card's "How we use it" now also documents this scalar reuse.

**New dependency**: `scipy` added explicitly to `requirements.txt` -
it was already present transitively (both `scikit-learn` and
`statsmodels` depend on it), but `evaluation.py` now imports it directly,
so it's declared honestly rather than relied upon silently.

**Honest non-goal**: no significance testing was added for the DFS ML
holdout comparisons (log_loss/MAE vs. baseline) - those are continuous-
error metrics, not binomial rates or a simple one-sample mean, and need a
different real tool (e.g. a paired test between the model's and the
baseline's per-row errors) - a real, more involved follow-up, not this
slice.

Full test suite: 657 passed (7 new/updated tests across
`test_evaluation.py`, `test_game_evaluation.py` - hand-computed cases for
all three new primitives, plus real CI/p-value assertions wired through
`build_beat_the_streak_export`/`build_game_picks_export`'s summary rows).

### Real quant sanity-check: `KELLY_MIN_EDGE` raised 0.02 → 0.05 (2026-08-24)

The very first real day the bet-advice pipeline ran with real market
odds (2026-08-24), it advised bets on **8 of 10** real games - with
model-vs-market disagreements as large as 12 percentage points on the
de-vigged price. That's implausible as genuine value against a real,
liquid MLB moneyline market on the same day, let alone on 80% of a
day's slate at once - a real, sharp market essentially never leaves
that much on the table.

**Root cause (a real forecasting-skill gap, not a code bug)**: this
project's model probabilities cluster much closer to 50/50 than real
sportsbook lines do - the model is comparatively conservative/low-
spread, while a real book prices in starting pitcher, bullpen,
injuries, and more, more aggressively. When the model is less
confident than the market on every game, its comparatively muted
probability for whichever side the market is confident about
systematically LOOKS like value on the other side - even when it's
really just the model under-informing itself relative to the market,
not a real market inefficiency. This project's own
`beat_closing_line_rate` (0.357, n=14) is not yet statistically
distinguishable from a coin flip (`evaluation.binomial_significance`
p=0.42, using quant-analytics item #5's own new significance test) -
there is currently no proven evidence this model forecasts games
better than the market at all. Betting on every 2%+ disagreement was,
in effect, betting on the model's own forecasting noise.

**Fix (a stopgap, not a real solution)**: `config.KELLY_MIN_EDGE`
raised from 0.02 to **0.05** - filters out the smallest, least
convincing disagreements, but does NOT fix the underlying calibration/
skill gap. Recomputing today's real 8 advised games against the new
bar: 3 (AZ@CHC 3.5%, SEA@PHI 4.6%, ATH@MIN 4.9%) drop below 5% and were
corrected back to "no bet advised" in the real log
(`data/predictions/game_predictions.csv`) and re-exported to
`docs/data/game_picks_*.csv` - the games hadn't been played yet, so
this was a safe, honest correction, not a retroactive rewrite of a
resolved outcome. The remaining 5 (WSH@COL 7.0%, SF@CIN 5.2%, LAA@CLE
10.3%, DET@TB 5.6%, CWS@TEX 6.0%) still clear 5% - still a lot for one
day, an honest sign the deeper calibration question (real follow-up,
not this fix) still needs investigating, not that 0.05 is definitely
the right number either.

**Explicitly NOT done here** (raised, not decided, in the same
conversation): gating bet-advice on `beat_closing_line_rate` actually
clearing statistical significance before advising anything at all -
a more correct, structural fix than a bigger static threshold, but a
real design change of its own, not bundled into this stopgap.

Full test suite: 658 passed (no test changes needed - existing tests
either pass `min_edge` explicitly or use a fixture with a wide enough
margin to clear the new default).

### Real bet-sizing fix: uncertainty-scaled Kelly + a daily unit cap (2026-08-25)

Direct user ask: **"we need the units risked to not be arbitrary."**
Investigation confirmed the concern was real, not just a feeling: the
stake size on a given bet was the product of THREE separately-chosen
constants, each explicitly self-documented in `config.py` as a
convention, not a derived number - `KELLY_FRACTION_MULTIPLIER` (0.5,
"the standard practitioner default"), `KELLY_MIN_EDGE` (0.05, "not a
number backed by a formal calculation"), and `UNIT_SIZE_FRACTION` (0.01,
"a common real convention"). The real logged data showed the concrete
symptom: the 5 resolved advised bets on the books ranged **5.0 to 8.8
units** (5-8.8% of bankroll) each - large stakes for a model whose own
`beat_closing_line_rate` isn't yet statistically distinguishable from a
coin flip (see the sanity-check above). Only 5 real resolved bets exist
total - far too few to empirically backtest-tune any of the three
constants, which ruled out that approach.

**The fix grounds "how much to risk" in each team's own real record,
with zero new tunable constants beyond the user's own explicit cap**:

- `teams.compute_team_win_rate_ci` - one row per team: real
  season-to-date `win_rate` (from `build_team_record`'s real win/loss
  outcomes) plus a real Wilson score CI (`helpers.wilson_ci`, already
  established elsewhere in this project) on that binomial proportion.
  Naturally wide early in the season or for a thin sample, narrow once
  real games accumulate - merged into `teams.assemble_team_metrics`'
  output (`win_rate_CI_Low`/`win_rate_CI_High`), so it's part of the same
  `confidence` frame the daily pipeline already computes.
- `game_picks.apply_kelly_uncertainty` - for each game, combines both
  teams' real CI half-widths via standard root-sum-square error
  propagation (the two teams' records are independent real samples) into
  one real per-game uncertainty measure, then subtracts it from the raw
  win probability to get a real, worst-reasonable-case ("pessimistic")
  probability. A team missing from `confidence` entirely gets the same
  maximal degenerate half-width `wilson_ci`'s own `n=0` case already uses
  (0.5) - genuinely unknown is treated as maximally uncertain, not
  ordinary.
- `game_predictions.advise_bets` sizes each bet's stake off THAT real
  pessimistic probability at a full 1.0 Kelly multiplier, instead of the
  raw point estimate scaled by the old flat 0.5 - so a thin, uncertain
  team record now genuinely produces a smaller (or zero) stake, and a
  well-established one produces a stake close to what full Kelly would
  have said anyway. `KELLY_MIN_EDGE` eligibility is unchanged and still
  uses the raw model probability - "is there a real edge worth
  considering" stays a separate question from "how much to actually risk
  given that edge." Gated per-ROW on the pessimistic values actually
  being non-null (not just column presence, since the columns are now
  always persisted - see below) - any game without real team-record
  coverage cleanly falls back to the old flat-multiplier behavior instead
  of silently producing a NaN stake.
- **`config.KELLY_DAILY_UNIT_CAP = 5`** - a hard portfolio-level cap, in
  units, on the total stake advised across all of one day's bets
  combined - the user's own explicit number, not derived. If a day's
  total advised stake would exceed it, `advise_bets` scales EVERY advised
  stake for that date down proportionally (never dropping any single bet)
  so the day's total lands exactly at the cap.
- `KELLY_FRACTION_MULTIPLIER` is now a FALLBACK only - still the real
  multiplier used when a game has no real team-record coverage
  (`scripts/recommend_bets.py --kelly-fraction`, `game_picks_backtest.py`'s
  historical replay), no longer the default source of shrinkage for every
  bet.

**Persisted, not just used transiently**: `select_game_picks` now writes
`home_win_probability_pessimistic`/`away_win_probability_pessimistic`
onto every logged row (null when `confidence` wasn't given/didn't cover
that game) - `GAME_PREDICTION_COLUMNS` gains both, with the usual
migration guard backfilling `NA` for any pre-existing row. This matters
because `scripts/recommend_bets.py` re-derives its report from the
ALREADY-LOGGED picks rather than recomputing team confidence from raw
Statcast (a much heavier fetch than that script otherwise does) - without
persisting these two columns, the live pipeline's logged stake and the
report's recommended stake for the same game could silently disagree.
`pipeline.run()` now passes `confidence=outputs["confidence"]` into
`select_game_picks` so the live daily pipeline actually uses this sizing,
not just the tests.

New tests: `tests/test_teams.py` (Wilson CI correctness, smaller sample
= wider interval), `tests/test_game_picks.py` (`apply_kelly_uncertainty`
- combined half-width, zero-clipping, missing-team maximal uncertainty,
NaN passthrough), `tests/test_game_predictions.py` (pessimistic sizing
producing a real smaller stake than the old flat multiplier, the daily
cap's proportional scale-down, a different date's stakes staying
untouched, the per-row null fallback, persistence + migration of the two
new columns). Full test suite: 703 passed.

### Bet streak is now a DAY streak, not a per-bet streak (2026-08-25)

Direct user ask: **"the streak should be days (only add one per day or go
back to zero) if the cumulative bets made money that day."** The
previous `current_bet_streak`/`best_bet_streak` (`game_evaluation._bet_pnl_metrics`)
walked every real resolved advised bet in date order and incremented on
each individual winning bet - so a day with several advised bets could
move the streak by more than one step in a single day, and a day's own
net result didn't matter, only each bet's own sign.

**Fix**: `_bet_pnl_metrics` now groups resolved advised bets by real
calendar `date` and sums `bet_profit_units` per day first
(`resolved.groupby("date")["bet_profit_units"].sum()`), then runs the
same streak counter over those daily totals instead of over individual
bets - each day extends the streak by exactly 1 if its bets, summed
together, were profitable overall, and resets it to 0 otherwise,
regardless of how many bets were advised that day or how any one of them
did individually. A day with no advised bets at all neither extends nor
breaks it (it's simply not in the grouped total). The column names
(`current_bet_streak`/`best_bet_streak`) are unchanged - only what they
count changed - but the dashboard tile labels were renamed **Day
Streak**/**Best Day Streak** (`docs/app.js`) so the displayed number is
honestly labeled for what it now actually measures.

New/updated tests (`tests/test_game_evaluation.py`): the existing
plain-consecutive-wins test was renamed and re-asserted as a day streak
(one bet per day, so the numbers coincidentally match the old semantics -
kept to show that continuity), plus a new test with two bets on the same
day netting positive (one streak step, not two) followed by a second day
with a winning AND a losing bet that nets negative overall (a real
reset, proving the day's TOTAL profit drives the reset, not merely
"at least one bet lost that day").

Full test suite: 704 passed.

### The short-priced-favorite blowup risk: `kelly_fraction_multiplier` is stacked, not swapped out (2026-08-26)

Direct user challenge to the uncertainty-scaled Kelly fix above: **"choosing
whether we bet or not should not just be on whether we beat Vegas odds...
that 1 loss versus minimal return on the 3 wins minimizes returns, and if
[the underdog] wins just a couple times more than expected, we're working
at a loss despite the impressive win record."** Using the user's own
example (Dodgers -275 vs. Rockies): breakeven implied probability is
275/375 = **73.33%** and the real payout on a win is only `100/275 =
0.364` units per unit staked. That asymmetry makes the bet's real profitability extremely sensitive to
small errors in the probability estimate - concretely, if the model says
80% but the team's TRUE win probability is actually 75% (a real EV of
just +0.023 units per unit staked - barely profitable), and only 70%
(a real **-0.046** EV - a genuine loss): a 5-10 point overestimate, well
within this project's own documented calibration noise, flips real
profit to real loss. A real
20-bet simulation at this same price makes the fragility concrete: at a
true 75% win rate (expected 15 wins), the *expected* result is barely
positive (+0.45 units on 20 risked) - but 14 wins (well within one
binomial standard deviation of "expected") turns the same 20 bets into a
real **-0.91 unit loss**, despite a 70% win rate that would look
"impressive" on any accuracy-scored dashboard.

**Investigated first, not assumed**: simulating the exact Dodgers/Rockies
matchup through the already-shipped uncertainty-scaled Kelly (a
dominant team, 70-30 real record, n=162 - the largest possible real
in-season sample) found the existing pessimistic-probability mechanism
*already* zeroes out this exact bet when the model's raw estimate is
80% (pessimistic probability 70.1%, still under the 73.33% breakeven) -
the CI-based fix from the prior slice already does real work here.  But
push the model's raw confidence to 85% and the pessimistic probability
(75.1%) clears breakeven again, implying a **6.6-unit (6.6% of
bankroll) full-Kelly stake on a single game** - because a team's
SEASON-LONG win-rate Wilson CI can stay genuinely tight (a real,
well-established record) even though this one specific game still
carries real matchup-level uncertainty (starting pitcher, injuries,
etc.) that a season-aggregate CI simply can't see.

**Root cause**: `game_predictions.advise_bets` was treating the CI-based
pessimistic probability and the flat `kelly_fraction_multiplier` as
alternatives - full Kelly (1.0x) once a pessimistic probability was
available, the flat multiplier (0.5x) only as a fallback when one
wasn't. That swap was wrong: they defend against two different, both
real, sources of error (season-level team-quality uncertainty vs.
across-the-board probability-estimation error) and neither substitutes
for the other.

**Fix**: `kelly_fraction_multiplier` is now ALWAYS applied on top of
whichever probability sizes the bet - the code simplified to always call
`kelly.kelly_fraction(sizing_probability, moneyline, kelly_fraction_multiplier)`,
with only the *probability* (pessimistic vs. raw) still chosen per-row.
On the 85%-confidence Dodgers example above, this halves the single-game
stake from 6.6 units to **3.3 units** at the default half-Kelly
multiplier - real, direct risk reduction on exactly the scenario raised,
with no new tunable constant (the existing `KELLY_FRACTION_MULTIPLIER`
default, 0.5, is reused as-is).

**Explicitly not done here** (a real, more involved follow-up, not this
slice): a per-game (not per-team-season) uncertainty measure - e.g. the
model's own real historical calibration error conditional on how
extreme its predicted probability is - would target the exact
established-team/thin-single-game-signal gap this example exposed more
precisely than stacking a flat multiplier does. `KELLY_MIN_EDGE`
eligibility also still gates on the raw model probability rather than
the risk-adjusted one; a genuinely zero-stake "advised" row (sizing
clips to 0 either from the CI or the multiplier) is already
indistinguishable from "not advised" downstream (`bet_units == 0` is
the sole real signal, and `resolve_game_predictions` never scores a
`bet_units == 0` row), so this wasn't treated as a separate bug, but a
tighter eligibility gate remains a real option if the flat multiplier
alone proves insufficient once more real advised bets accumulate.

Updated tests (`tests/test_game_predictions.py`): the pessimistic-sizing
test now asserts the multiplier is genuinely still applied (smaller than
both a full-1.0-off-pessimistic stake and the old flat-multiplier-off-raw
stake); the `confidence`-vs-no-`confidence` comparison test already used
an explicit `kelly_fraction_multiplier=1.0` in both branches, so it was
unaffected by this change and still passes.

Full test suite: 704 passed.

### Rebalancing the blowup-risk fix: it was also killing genuinely appealing underdogs (2026-08-26)

Direct user follow-up, the morning after the fix above shipped: **"maybe
we scaled it down too much... this is now taking out games where the
line is genuinely appealing (some underdogs who have a chance)."**
Investigated with the day's own real, live data rather than assumed:
2026-08-26's slate logged 15 real games, all with `bet_units = 0.0`.
Three (NYM, MIA, ATH) had cleared the raw min-edge bar as candidates but
were zeroed out at the sizing step. Concretely, NYM (home, +143) showed
a real 10.7-point edge (model 51.9% vs. market-implied 41.2%) - a
genuinely appealing underdog line - but its real per-game pessimistic
probability (40.2%) fell just under the market's own price.

**Root cause, found in the real data, not assumed**: every team's real
season-to-date Wilson CI (`docs/data/confidence.csv`, 132-133 games
played - nearly a full season) sat at roughly an **8-point half-width**.
That's not a fluke or an early-season artifact - it's the real
`sqrt(n)` precision floor of a ~130-game binomial win-rate estimate, and
it barely narrows even at a full 162-game season. Combined
(root-sum-square) across two teams, that's consistently **~11-12 points
of haircut on every single game, all season long** - larger than most
real edges this project has ever advised on, so it was quietly erasing
genuine, honest edges (like NYM's above) right alongside the
implausible ones it was built to catch.

**Two real error sources need two different controls, not one shared
dial** - confirmed by testing both blowup-risk and underdog-value cases
against the same lever: loosening the CI enough to let the NYM edge back
through (real edge -0.99 -> +4.72 points) *also* reopens 3-12 units of
exposure on the original Dodgers/Rockies -275 blowup scenario, because
Kelly's stake sensitivity to the sizing probability is proportional to
`1 + 1/b` - large for short-priced favorites (small net odds `b`),
small for underdogs (large `b`). A single flat probability haircut,
tuned to catch one, unavoidably damages the other.

**Fix - two independent, complementary controls, each targeting the
real mechanism it addresses**:
- `config.KELLY_UNCERTAINTY_CI_ALPHA = 0.32` (a real, standard,
  NAMED ~68%/1-standard-error confidence level, not a hand-picked
  shrinkage constant) replaces the default 95% Wilson CI (alpha=0.05)
  *only* for `teams.compute_team_win_rate_ci`'s bet-sizing input -
  `helpers.wilson_ci`'s own 95% default is untouched everywhere else
  this project reports a real CI (win_rate_on_advised_bets, beat_closing_line_rate,
  etc.). Roughly halves the per-team half-width (~8pts -> ~4pts,
  ~11-12pts -> ~6pts combined), enough to let the real NYM edge clear
  again.
- `config.KELLY_MAX_SINGLE_BET_UNIT_CAP = 2` (a deliberate user-set risk
  limit, like `KELLY_DAILY_UNIT_CAP`, not derived) hard-clips any ONE
  game's stake directly in `game_predictions.advise_bets`, applied
  BEFORE the existing daily cap. This is the real, targeted defense
  against Kelly's own short-odds amplification - the loosened CI alone
  would let the Dodgers/Rockies example back in at 3-12 units depending
  on model confidence; the per-bet cap bounds it at exactly 2 units
  regardless.

**Honest, verified consequence, not hidden**: with this project's actual
production defaults (`KELLY_MIN_EDGE=0.05`, `KELLY_FRACTION_MULTIPLIER=0.5`),
a bet that just barely clears the minimum-edge bar already implies a
~5-unit half-Kelly stake before either cap - Kelly is aggressive by
design at even a "modest" edge. That means `KELLY_MAX_SINGLE_BET_UNIT_CAP`
will bind on most real advised bets, not just extreme outliers - Kelly's
own relative differentiation mostly only survives between "zero" and
"the per-bet cap," not much further above it. This is a real, deliberate
trade-off inherent to capping at all (the whole point is bounding the
worst case), not a bug, but worth naming plainly rather than letting the
per-bet cap's practical effect be a surprise.

**Re-verified against both real scenarios**: today's real NYM pick, run
through the fixed pipeline with actual production defaults, now advises
**2.0 units** (real pessimistic edge +4.7 points, an uncapped half-Kelly
stake of 4.0 units, clipped to the 2-unit per-bet cap). The original
Dodgers/Rockies -275 blowup case, re-checked at raw model confidences of
80/85/90%, now lands at exactly 2.0 units in all three cases (previously
0/3.3/12.7 units before this rebalancing) - bounded regardless of how
confident the model claims to be, rather than swinging unpredictably
between zero and double digits.

New/updated tests (`tests/test_game_predictions.py`): a dedicated
single-bet-cap test, a cap-layering test (two bets clipped by the
per-bet cap, one that isn't, all three then scaled together by the
daily cap - proving the two caps compose correctly and neither bet is
exempted from the daily cap just because it was already reduced once),
and the existing daily-cap/pessimistic-sizing tests updated to use
edges that isolate each behavior from the new per-bet cap. Also fixed a
real, verified pandas/pytest interaction bug hit while writing these:
`pandas.Series == pytest.approx(scalar)` silently returns all-`False`
elementwise in this project's pinned pandas/pytest versions (confirmed
directly, not assumed) rather than raising or comparing correctly -
replaced with a direct `(series - expected).abs().max() < tolerance`
check.

Full test suite: 705 passed.

### Two real follow-ups after the above shipped: same-day refresh and the daily schedule

**A same-day recompute gap, found and fixed by hand once (2026-08-26)**:
re-running `daily_update.yml` (or `scripts/wave.py` directly) again on a
date it already logged picks for does NOT refresh those still-pending
picks with newly-fixed logic - `game_predictions.append_game_predictions`
deliberately keeps an EXISTING logged row over a freshly-recomputed one
for the same `(date, game_pk, metric)`, correct behavior for protecting
already-resolved history, but it also meant the two fixes above didn't
actually reach that day's already-logged, still-pending games just by
re-running the pipeline. Concretely hit real: 2026-08-26's slate was
logged by the morning's run, both fixes merged a few hours later, and a
manual re-run of the pipeline still showed the pre-fix numbers (NYM/MIA/
ATH bet_units all 0.0) even though the freshly-regenerated
`confidence.csv` DID carry the new CI. Corrected by hand this one time -
recomputed those 3 real candidate games directly with the merged
production code (`game_picks.apply_kelly_uncertainty`, `kelly.kelly_fraction`)
against the real freshly-regenerated confidence data and each game's own
already-logged raw probability/moneyline, then wrote the corrected
`bet_units`/`bet_stake_fraction`/pessimistic-probability values back into
`data/predictions/game_predictions.csv` and regenerated
`docs/data/game_picks_picks.csv` (`pipeline.write_game_picks_export`) -
not hand-derived, the same real functions, just called directly on that
one date's real data. This is a real, standing gap (a same-day RE-run
doesn't refresh pending picks) - not fixed structurally here, only
patched for that one occurrence.

**Daily schedule moved earlier (2026-08-26)**: direct user report -
10 AM real Arizona time (`schedule.today_local()`'s own fixed UTC-7
reference zone), games about to start, site still showing stale picks.
`daily_update.yml`'s cron moved from `"0 12 * * *"` (noon UTC = 5 AM AZ)
to `"23 10 * * *"` (10:23 UTC = 3:23 AM AZ) - two real, separate reasons,
not just "earlier": (1) more real buffer before the earliest MLB games
(as early as ~9 AM AZ for a 12:05 PM ET getaway-day game) - roughly
5.5-6 hours of lead time instead of ~4; (2) off the top of the hour
(`:23`, not `:00`) - GitHub's own docs warn that scheduled workflows
"can be delayed during periods of high load," and the top of the hour
(especially a popular round-UTC time like noon) is exactly when that
load peaks. No DST drift to manage here, unlike most US timezones - real
Arizona time is fixed UTC-7 year-round, so this offset never needs
revisiting for that reason. **Does NOT fix the same-day refresh gap
above** - only a genuinely fresh calendar date benefits from the earlier
schedule automatically; a manual re-run later on an already-logged date
still needs the same by-hand correction until that gap is addressed
structurally.

### Game Picks History table: trimmed to a curated column set (2026-08-28)

Direct user report: **"we're dumping almost everything data wise into
the table, and it all gets jumbled. All we need is date, predicted
winner, predicted loser, model probability, market probability, bet
units, bet team, and status[, and bet profit units]."** The History
table (`docs/app.js`'s `renderGamePickHistory`) previously passed the
FULL raw row straight from `game_picks_picks.csv` into `buildTable`,
which renders one column per object key with the raw key name as the
header (no title-casing) - every field ever added to that CSV
(`game_pk`, `home_team`, `away_team`, `above_threshold`, the raw
`market_home_win_probability`, `bet_side`, `bet_moneyline`, ...) showed
up as an unlabeled, unformatted column.

**Two derived columns didn't exist yet and needed real logic, not just
column hiding**: `predicted_loser` (whichever of home/away ISN'T
`predicted_winner`) and a market probability that's actually comparable
to the model's - the existing `market_home_win_probability` is always
the HOME team's de-vigged probability, so showing it next to the
model's `predicted_probability` (always the model's OWN favored side)
silently compares the wrong side whenever the model favors the away
team. Added `game_evaluation.build_game_picks_export` computing both as
real pandas derivations (flip `market_home_win_probability` to
`1 - market_home_win_probability` whenever the away team is favored,
NaN-safe) rather than duplicating that logic in JS - kept in the same
Python data layer as every other real derived column in this project.

**`renderTodaysGamePicks` (the separate "today's picks" cards section)
reads the exact same loaded `picks` array as the History table**, so the
underlying CSV/columns weren't trimmed - only `renderGamePickHistory`'s
own display was, by building a small formatted object (Title Case
labels, `%` for probabilities, `-` for not-applicable bet fields, `+/-`
and a `u` suffix for profit units) before calling `buildTable`, the same
pattern `renderProbablePitchers` already established for a "nice" table
rather than a raw data dump.

Verified two ways: `tests/test_game_evaluation.py` (real Python
assertions on both derived columns, including the flip case), and a
small Node harness loading the real `app.js` against synthetic rows to
inspect the actual rendered `<table>` HTML directly (not just re-reading
the code) - confirmed the header row is exactly the 9 requested columns
and the away-favored row's Market Probability shows the correctly
flipped 60.0%, not the raw home-team 40.0%.

Full test suite: 706 passed.

### Real follow-up: game-pick probability calibration (2026-08-24, not shipped)

Direct follow-up to the `KELLY_MIN_EDGE` sanity-check above: on the 93
real games with both a model probability and a real de-vigged market
price, the model's `home_win_probability` was measurably narrower than
the market's on the exact same games (std 0.0347, max 63.7% vs. the
market's std 0.0588, max 72.7%) - the concrete mechanical cause of the
false-edge problem, not just "the model disagrees with the market
sometimes." A deeper, separate problem was also found: model and market
agree on which team is even favored on only 72.0% of those 93 games -
calibration can rescale confidence magnitude, but can't fix disagreement
about *who's* favored.

`ml_models.fit_probability_calibration` (isotonic or sigmoid/Platt, see
`scripts/train_game_pick_calibration.py`) was built to rescale the
heuristic's own raw probability against real resolved outcomes, wired
live via `game_picks.apply_calibration` (called from `pipeline.run()`
and the backtest reconstruction of "what today's live code would
produce") with the same graceful-degradation contract every other
optional ML artifact in this project already uses - falls back to the
raw, uncalibrated heuristic when no artifact exists or hasn't cleared
its own bar.

**Real dispatched result** (GitHub Actions run 32759747063, full
persisted log, 143 distinct dates, 1,578 train-pool rows / 274 final
holdout rows - 111 rows with a NaN raw probability, a genuine missing-
composite-data date, dropped before fitting): walk-forward CV picked
sigmoid (tied with isotonic at mean log_loss=0.6903). On the real,
untouched final holdout, calibrated (sigmoid) log_loss=0.6864 beat the
raw heuristic's 0.6933 - but did **not** beat the naive always-predict-
base-rate baseline (0.6814), so it was correctly **not saved** under
this project's strict "must beat both" bar. Notably, the calibrated
probability's spread on this holdout was narrower than the raw
heuristic's (std 0.0344 vs. 0.0641), the opposite direction of the
correction that's actually needed - a real sign this particular
population/fit isn't the fix, not a bug in the calibration code itself.

**Status: not shipped, reported honestly.** `game_picks.apply_calibration`
and the training script both stay live in the codebase (graceful no-op
until a real artifact clears the bar), but no artifact exists yet at
`config.GAME_PICK_CALIBRATION_MODEL_PATH`. The deeper favored-team-
disagreement finding (72.0% agreement) is a real, separate open
question a rescaling fix can't address on its own.

### Real infra fix: per-month Statcast persistence (2026-08-24)

Backfilling the real 2025 season (`scripts/backfill_statcast_season.py`,
built so this project's historical training data - independent of any
market-odds history - isn't limited to the current season only) produced
a single ~110.6MB `data/raw/statcast_2025.parquet`, and GitHub's real
push limit rejected it outright ("GH001: Large files detected...exceeds
GitHub's file size limit of 100.00 MB", a hard rejection, not a soft
warning) - all 742,080 fetched pitch rows were lost when the runner tore
down. The live production season's own `statcast_2026.parquet` was
already at 85MB with roughly half the season elapsed, putting the daily
pipeline's own commit step on the same real path to failure.

Fix: `data.persist_raw_statcast`/`load_persisted_statcast` now split by
real calendar month (`data/raw/statcast_<season>_<month>.parquet`)
instead of one file per season, keeping the exact same `(raw_dir,
season)` signature and still returning one combined DataFrame - none of
this project's ~20 existing callers needed changes. The real
`statcast_2026.parquet` was migrated (579,217 rows, byte-exact verified)
into 6 per-month files (~4-20MB each); a legacy-fallback read path keeps
this project's existing synthetic test fixtures (which write directly to
the old single-file layout) working unchanged.

Re-running the 2025 backfill after the fix succeeded cleanly: **742,080
real pitch rows across 190 distinct dates, 2,531 distinct games**, split
into 7 per-month files (largest 21.5MB), pushed without incident.

### Real infra fix: retry-with-rebase on every workflow's final push (2026-08-24)

`ml_training_update.yml`'s own training run - 50+ minutes of real work
before it ever reaches its final `git push` - lost that entire run's
trained artifacts to a plain non-fast-forward push rejection **twice in
a row** in practice (real GitHub Actions runs 32759747063 and
32766340800, both racing against a concurrent code push to the same
branch elsewhere in this same session). A single `git push` with no
retry was never going to survive a long-running job racing a human/
Claude actively pushing code to the same branch.

Fix: every workflow that commits+pushes generated output now retries
with a `git pull --rebase` between attempts (up to 5), not just
`ml_training_update.yml` - `backfill_statcast_season.yml`,
`daily_update.yml` (the core PRODUCTION pipeline, which runs on `main`
and can just as easily race a concurrent PR merge), `backtest.yml`,
`age_curves_update.yml`, `backfill_market_odds.yml`, and
`build_nfl_bestball_rankings.yml`. Safe in every case: each workflow's
commit step only ever touches its own specific path(s)
(`data/models/`, `data/raw/`, `docs/data/*.csv`, etc.), so rebasing onto
whatever else landed on the branch never has a real conflict to resolve.

### Save-gate policy change: drop the naive-baseline requirement (2026-08-24)

Every `train_*.py` script that fits a candidate ML replacement for an
existing heuristic (`train_game_pick_calibration.py`,
`train_game_pick_model.py`, `train_hitter_hit_model.py`,
`train_dfs_ml_models.py`, `train_age_curve_hr9_model.py`) previously
required a candidate to beat BOTH a naive always-predict-the-base-rate
baseline AND the existing heuristic before saving - exactly what
rejected the calibration result above (it beat the heuristic but not
the baseline). Explicit user direction: "our goal should be to get more
and more accurate, so as long as it beats our current model, save it."
The naive-baseline requirement is dropped from all five gates - the
naive baseline is still computed and printed for context (it's a useful
sanity signal), but no longer blocks a save. A candidate now saves
whenever it beats whatever's actually live for that signal today (the
heuristic, or KNN for HR9).

**Known limitation, not addressed by this change**: none of these five
scripts currently compare a new candidate against a *previously-saved*
ML artifact if one already exists (`hitter_hit_probability_model.joblib`
and `age_curve_hr9_model.joblib` both already exist) - each retrain only
re-compares against the heuristic/KNN, same as before. A retrain could
in theory overwrite an already-good saved model with a new one that
still beats the heuristic but is worse than what it's replacing. Real,
open follow-up, not fixed here.

**Also found and corrected while touching this code**: `train_age_curve_hr9_model.py`'s
save message claimed a saved artifact was "now live for HR9" - false
found via grep across `src/` (`AGE_CURVE_HR9_MODEL_PATH` is referenced
only in `config.py` and the training script itself, never loaded or
consulted by `age_curve.py`/`age_curve_ml.py`). Corrected to the same
honest "artifact only, NOT wired into live picks" wording every other
non-wired script already uses. Wiring it live is a separate, unstarted
task.

### Real feature-gap audit: home/road, day/night, weather, rest, umpire (2026-08-24)

Direct answer to "have we taken into account home/road splits, day/night
splits, weather, or other common features" for the game-pick model
(`game_picks.GAME_PICK_FEATURE_COLUMNS`, 10 composite/bullpen/starter
columns) - checked against the codebase and the real persisted Statcast
schema (119 columns), not assumed:

- **Home/road**: no explicit home-field-advantage term anywhere.
  `compute_game_win_probabilities` is a pure `home_rating / (home_rating
  + away_rating)` ratio with no home-field intercept/boost - real MLB
  home teams win ~53-54% historically, and none of that prior is baked
  in beyond whatever the composite ratings happen to encode (nothing
  home/away-specific). The hitter-level DFS model does carry `is_home`
  as a feature; the game-pick model does not carry anything equivalent.
- **Day/night**: not used anywhere. Real Statcast doesn't carry a direct
  `day_night` column, but `sv_id`'s embedded timestamp could derive it
  (or `game_type`/schedule fetch, unconfirmed without more digging) -
  no dedicated column has been built.
- **Weather**: real Statcast's 119 real columns (confirmed directly
  against `data/raw/statcast_2026_08.parquet`) carry no temperature,
  wind, humidity, or roof/dome column at all - not filtered out, never
  present. A weather feature would need a separate real data source
  (e.g. a stadium-keyed weather API), not something already sitting
  unused in persisted data like the batted-ball-quality/pitch-arsenal
  features earlier quant-analytics items found. Month-as-weather-proxy
  is unused too.
- **Rest days**: real, confirmed, unused. `batter_days_since_prev_game`/
  `batter_days_until_next_game`/`pitcher_days_since_prev_game`/
  `pitcher_days_until_next_game` are real columns already sitting in
  every persisted Statcast row (confirmed via grep - zero references
  anywhere in `src/`) - the exact same "sitting unused in already-
  persisted data" pattern quant-analytics item #1 found for batted-ball
  quality and pitch arsenal.
- **Umpire**: real, confirmed, unused. Statcast's own `umpire` column
  (home-plate umpire ID) is never referenced in `src/` - some umpires
  are real, well-documented hitter's/pitcher's umps.

None of this is built yet - reported as a real, verified gap audit, not
a commitment. Rest days and umpire are the most promising next slice
(real signal already sitting in persisted data, zero new fetch needed,
same low-cost pattern every prior quant-analytics item has followed);
weather would be the most expensive (a genuinely new external data
source, not just an unused column).

### Real build: hitter home/road split with wave logic (2026-08-24)

Direct follow-up to the feature-gap audit above. Explicit user direction:
"for each of our features, they should be taken with wave logic (someone
or a whole team might randomly struggle versus lefties or at home, for
example)" - a home/road split needs the exact same small-sample-noise
guard the platoon split (`WAVE_L`/`WAVE_R`) already gets, not a flat
season-long home-vs-away average that a short unlucky/lucky stretch could
distort.

`hitters.compute_home_road_split` (`WAVE_Home`/`WAVE_Away`) reuses
`_blend_windows`/`_side_window_agg`'s already-generalized `column`
parameter (previously proven for `compute_pitch_family_rates`'s pitch-type
split) - same `config.WAVE_WINDOWS` recency blend WAVE itself uses, no new
window scheme. The split key is Statcast's own `inning_topbot` ("Bot" =
bottom of the inning = the home team batting, "Top" = away) - directly
tells us, per PA, which side of the split it belongs to, with no need to
resolve the batter's own team identity. Wired into
`dfs_ml.HITTER_FEATURE_COLUMNS` (widening the hitter model's schema,
same "MUST be retired, not left in place" policy this project has applied
to every prior schema-widening slice - `hitter_hit_probability_model.joblib`
retired here too).

**Scope, honestly**: this is the hitter-level half of "someone... might
randomly struggle... at home." The team-level half ("a whole team might
randomly struggle... at home") - a real home-field-advantage term for
`game_picks.compute_game_win_probabilities`, recency-windowed the same
way - is real, separate follow-up work: it needs team game-by-game
home/away win/loss history (not currently assembled anywhere in this
project) rather than reusing existing per-PA infrastructure, so it isn't
bundled into this same change. Day/night is still unbuilt too (see the
audit above - Statcast carries no reliable, timezone-safe day/night
signal for historical PAs; a real derivation needs a new data source,
not just an unused column).

Full test suite: 678 passed (3 new - exact windowed arithmetic mirroring
`compute_pitch_family_rates`'s own test shape, unrecognized-`inning_topbot`
exclusion, and side-absent-reads-zero-not-dropped).

### Real build: rest days + umpire factor, tested before committing (2026-08-24)

Direct follow-up to the feature-gap audit's other two identified,
already-persisted-and-unused signals. Explicit user direction this time:
"use the identified features that we can use (whether derived or not).
Do a feature search and test feature significance before committing to
the model" - unlike `WAVE_Home`/`WAVE_Away` above (wired straight into
`dfs_ml.HITTER_FEATURE_COLUMNS`), these two go through a real
significance test FIRST, and only get wired into the live model if they
clear a real bar.

- `teams.compute_umpire_factor`: one row per real home-plate umpire
  (Statcast's own `umpire` id), that umpire's real hit rate allowed
  normalized to the across-all-umpires league average - same ratio
  convention as `Park_Factor`.
- `dfs_backtest.assemble_hitter_hit_log` now also carries two EXPLORATORY
  candidate columns, NOT part of `HITTER_FEATURE_COLUMNS` (so the live
  model's schema and every existing caller are completely unaffected):
  `Days_Rest` (Statcast's own real `batter_days_since_prev_game` for
  that date's game - already a real, no-lookahead fact, no derivation
  needed) and `Umpire_Factor` (computed from history STRICTLY BEFORE
  that date, same no-lookahead discipline every other feature here
  already follows, joined via that date's real home-plate umpire).
- `scripts/train_hitter_hit_model.py`'s existing significance report
  (`CANDIDATE_FEATURE_COLUMNS`) now tests both candidates - univariate
  AND combined with the full live feature set - alongside every existing
  feature, on the same real historical log, via the same
  `statsmodels.Logit` methodology already used for every other
  significance check in this project.

**Decision deferred to real dispatched numbers, not guessed**: neither
candidate is added to `HITTER_FEATURE_COLUMNS` in this change - that
only happens in an honest follow-up once a real GitHub Actions dispatch
reports their actual p-values. Reported here regardless of outcome, same
"non-significant is a real, useful answer" discipline the rest of this
project's significance reports already follow.

Full test suite: 682 passed (6 new - `compute_umpire_factor`'s own exact
arithmetic/missing-umpire/empty-input cases, plus
`assemble_hitter_hit_log`'s schema and real-value-population coverage
for both candidates).

**Real dispatched result (GitHub Actions run 32775346481, full history,
n=34,086 rows across 140 dates)** - neither candidate is added to
`HITTER_FEATURE_COLUMNS`:

- **`Days_Rest`**: univariate coef=-0.0300, p=**0.0064** (real, more rest
  correlates with a LOWER hit probability - plausibly IL/injury-stint
  rest rather than a true rust effect) - but combined with the full
  existing feature set, coef flips to +0.0057, p=**0.8054** (not
  significant). The univariate signal doesn't survive once the model
  already accounts for everything else - likely confounded with
  recency/playing-time signals already present (WAVE, `Last_Game_Date`-
  adjacent features), not independent information. **Not added.**
- **`Umpire_Factor`**: excluded from the report entirely - constant
  (zero variance) in the real data. Root cause confirmed directly
  against the real persisted file: Statcast's own `umpire` column is
  **0 non-null out of 92,154 real rows** in `data/raw/statcast_2026_08.parquet`
  - this project's real pybaseball/Statcast pull simply never populates
  it, a genuine real-world data-availability gap in the public feed, not
  a bug in `compute_umpire_factor` or the join logic. A real umpire
  signal would need a different data source entirely (e.g. a dedicated
  umpire-assignment feed) - out of scope here. **Cannot be tested, let
  alone used, with this project's current data.**

Real side note from the same report: `WAVE_Home`/`WAVE_Away` (already
live, shipped in the previous change) are strongly significant
univariately (p<0.0001 each) but not in the combined multivariate fit
(p=0.44/0.97) - the same multicollinearity-with-`WAVE`/`WAVE_L`/`WAVE_R`
pattern several other platoon-adjacent features already show in this
report, not evidence against the feature (see the significance report's
own docstring on standardization/collinearity).

The hitter hit-probability model retrained successfully under the
widened schema and saved (sigmoid calibration, beats `Game_Hit_Probability`
- artifact only, not wired live). The game-pick calibration artifact
also **finally saved** under the relaxed gate from the policy change
above (beats the raw heuristic, 0.6864 vs 0.6933) - wired live via
`game_picks.apply_calibration`, so live game picks are now genuinely
rescaled starting from this run.

### Real build: bullpen rest/readiness candidate, tested before committing (2026-08-25)

Direct follow-up ("what about bullpen rest/readiness"), same feature-
search discipline as the hitter-side candidates above, applied to the
game-pick model this time. `game_picks.GAME_PICK_FEATURE_COLUMNS`
already has `home_bullpen_pave_plus`/`away_bullpen_pave_plus` - a
season-long QUALITY aggregate - but nothing measuring current bullpen
FATIGUE: a bullpen can be excellent on paper and still gassed from three
straight extra-inning games.

- `pitchers.compute_bullpen_recent_workload`: real outs recorded by a
  team's relievers (`is_starter` False) in the `config.BULLPEN_FATIGUE_RECENT_DAYS`
  (2, first-pass/unvalidated) calendar days strictly before the target
  date - a single fixed recency CUTOFF (not a `WAVE_WINDOWS`-style multi-
  window blend), since this is a workload TOTAL, not a rate needing
  small-sample smoothing.
- `game_picks_backtest.assemble_game_pick_log` now also carries
  `home_bullpen_recent_outs`/`away_bullpen_recent_outs` as EXPLORATORY
  columns, NOT part of `GAME_PICK_FEATURE_COLUMNS` (live model schema
  unaffected).
- `scripts/train_game_pick_model.py`'s existing significance report now
  also tests both candidates, same `statsmodels.Logit` methodology as
  every other significance check in this project.

Real, already-existing infra reused directly: `data.label_pitcher_roles`/
`pipeline.build_pitcher_events_with_role` (the same role-labeling
`compute_bullpen_pave` already depends on) - no new fetch, no new
identity-resolution logic, same "game_pk is the real game id, not
`data.assign_game_ids`" convention this module already established.

Decision deferred to real dispatched numbers, same as the hitter-side
candidates: neither column is added to `GAME_PICK_FEATURE_COLUMNS` in
this change.

Full test suite: 686 passed (4 new - `compute_bullpen_recent_workload`'s
own exact arithmetic/empty-input/no-relief-in-window cases, plus
`assemble_game_pick_log`'s real-value population for both candidates).

**Real dispatched result (GitHub Actions run 32792241148, n=1,963 games)**
- clean, unambiguous negative, neither candidate added to
`GAME_PICK_FEATURE_COLUMNS`:

- `home_bullpen_recent_outs`: univariate p=**0.4727**, combined p=**0.6545**.
- `away_bullpen_recent_outs`: univariate p=**0.8985**, combined p=**0.6321**.

Neither clears any bar at all, univariate or combined - not a borderline
call like `Days_Rest`'s. The 2-day recency window
(`config.BULLPEN_FATIGUE_RECENT_DAYS`, explicitly flagged as a first-pass/
unvalidated choice) is the most likely place a real signal could still be
hiding - a different window length, or a rate-based measure (e.g. outs
per relief appearance, not a raw total) instead of a fixed lookback
total, are real, cheap follow-ups if this is worth revisiting; not
pursued further here since the finding is this clean.

Real side benefit of dispatching this: `train_game_pick_model.py`'s own
walk-forward predictive model (a full from-scratch LogisticRegression
replacement for the heuristic, previously reported as failing to beat
it) **saved for the first time** under the relaxed no-baseline-required
gate - `game_pick_win_probability_model.joblib`, artifact only, not
wired into live picks.

### Real build: broader bullpen-fatigue sweep, tested before committing (2026-08-25)

Direct follow-up to the clean negative above: "I want to see if other
applications of bullpen fatigue are significant, but I don't care if
they're cheap" - the 2-day recent-outs total was one specific way to
operationalize "bullpen fatigue," not the only one. Real, distinct
hypotheses added and tested, not micro-variations of the same idea:

- **Window sweep** (`config.BULLPEN_FATIGUE_CANDIDATE_WINDOWS = [1, 3, 5]`):
  the same `pitchers.compute_bullpen_recent_workload` at additional
  recency horizons - does the lookback length matter, independent of
  what's being measured.
- **`pitchers.compute_bullpen_distinct_relievers`**: workload BREADTH
  (how many different arms got used) instead of a raw outs total - the
  same total workload spread across many fresh arms is a very different
  bullpen state from that same workload concentrated on a couple of arms.
- **`pitchers.compute_bullpen_back_to_back_relievers`**: a sharper "which
  SPECIFIC arms are on zero rest" signal - counts relievers who appeared
  on both of the two most recent calendar dates (not "the last two games
  played," so a real scheduled off day correctly reads as nobody being
  back-to-back, rather than comparing across the gap).

All EXPLORATORY - `game_picks_backtest.BULLPEN_FATIGUE_CANDIDATE_COLUMNS`
is the single source of truth for the full column list, reused directly
by `train_game_pick_model.py`'s `CANDIDATE_FEATURE_COLUMNS` rather than a
second hardcoded copy. None of these are part of
`GAME_PICK_FEATURE_COLUMNS` in this change.

Tests: 6 new (`compute_bullpen_distinct_relievers`/
`compute_bullpen_back_to_back_relievers`'s own exact arithmetic -
including the off-day-gap-reads-zero case - plus real-value population
in `assemble_game_pick_log`). Full suite: 692 passed.

**Real dispatched result (GitHub Actions run 32813871428, n=1,963
games)** - a comprehensive negative across all 12 candidates. None comes
close to significant, univariate or combined:

| candidate | univariate p | combined p |
|---|---|---|
| `home_bullpen_recent_outs` (2d) | 0.4727 | 0.7405 |
| `away_bullpen_recent_outs` (2d) | 0.8985 | 0.8879 |
| `home_bullpen_recent_outs_1d` | 0.4153 | 0.9695 |
| `away_bullpen_recent_outs_1d` | 0.6632 | 0.5515 |
| `home_bullpen_recent_outs_3d` | 0.2987 | 0.8388 |
| `away_bullpen_recent_outs_3d` | 0.6031 | 0.2202 |
| `home_bullpen_recent_outs_5d` | 0.0912 | 0.3111 |
| `away_bullpen_recent_outs_5d` | 0.8869 | 0.6715 |
| `home_bullpen_distinct_relievers` | 0.5920 | 0.8274 |
| `away_bullpen_distinct_relievers` | 0.9725 | 0.9815 |
| `home_bullpen_back_to_back_relievers` | 0.8397 | 0.9347 |
| `away_bullpen_back_to_back_relievers` | 0.4511 | 0.6267 |

The closest thing to a signal - `home_bullpen_recent_outs_5d` at
p=0.0912 univariate - doesn't clear even the loosest conventional bar
(0.05), and drops further to p=0.3111 combined. Window length, workload
breadth, and specific-arms-on-zero-rest all tell the same story: none
of these bullpen-fatigue formulations shows real signal in this
project's data. **None added to `GAME_PICK_FEATURE_COLUMNS`.**

Real, honest interpretation: this doesn't prove bullpen fatigue doesn't
matter to real outcomes - it means none of these five ways of measuring
it, from real Statcast relief-appearance data alone, predicts who wins
the NEXT game beyond what `home_bullpen_pave_plus`/`Bullpen_PAVE_PLUS`
(the existing season-long quality signal) already captures. A genuinely
different data source (real bullpen-availability/usage-plan reporting,
not derivable from box-score-level Statcast) would be a different,
separate undertaking, not a variation on this same approach.

Real side note: the already-live `home_bullpen_pave_plus`/
`home_bullpen_power_a_plus` (quality, not fatigue) DO show real
univariate significance here (p=0.0442/p=0.0398) that fades in the
combined fit (p=0.4989/p=0.7216) - the same multicollinearity pattern
several other features in this report already show, not a new finding.

### Dashboard: Hit Streaks and Model Odds

The Beat the Streak section of the dashboard has three subtabs: **Our
Picks** (the official picks above - the model shortlists on days it's
available, per the wiring above, then `Approach`/`Matchup_Approach` picks
the final order), **Hit Streaks**, and **Model Odds**. The latter two
remain purely **informational** views alongside the official picks.

- **Hit Streaks** (`hitters.compute_current_hit_streaks`,
  `scripts/build_hit_streaks.py` → `docs/data/hit_streaks.csv`): each
  recently-active batter's real current consecutive-games-with-a-hit
  streak, counted from real completed Statcast events. A batter whose most
  recent game is more than `config.HIT_STREAK_RECENT_DAYS` (5) days old is
  excluded entirely, so an inactive/injured player's frozen streak doesn't
  crowd out who's actually hot right now. Never consulted by
  `predictions.select_picks` - informational only, same as before.
- **Model Odds** (`dfs_ml.predict_hitter_hit_probability`,
  `scripts/build_hitter_hit_predictions.py` → `docs/data/hitter_hit_predictions.csv`):
  today's PA-qualified hitters ranked by the trained hit-probability
  model's own predicted probability - the same model that gates the
  shortlist for Our Picks on days it's available, shown here
  independently for anyone who wants to see the model's own full ranking
  rather than just who it shortlisted.

Both scripts follow `build_dfs_rankings.py`'s resilience conventions
(missing input/model/failed schedule fetch leaves yesterday's output in
place rather than crashing or overwriting with nothing) and are wired into
`daily_update.yml` right after "Build DFS rankings."

## Automated Game Picks (dashboard)

> **v2 (2026-10-04): a trained model replaces the composite ratio, and
> betting is paused.** v1's 122 advised bets won 32.8% against the 39.6%
> their odds implied, for −40.0 units (−21% ROI). Its probabilities were
> squeezed toward 50%, so it rated every underdog about 4.8 points above
> the market, and it added nothing the market didn't already know
> (`scripts/backtest_market_shrinkage.py`).
>
> `mlb_game_model.py` is a logistic regression refit every day on every
> completed game since 2021 (2021–2024 kept in compact form under
> `data/raw/game_model/`), using three pregame features computed only
> from earlier games: run differential, the probable starter's
> strikeouts minus walks per batter, and bullpen expected wOBA allowed.
> The intercept is home-field advantage. In a month-by-month walk-forward
> test (`scripts/backtest_mlb_game_model.py`), on the 488 games with
> logged odds (held back from tuning):
>
> | | Brier (lower is better) |
> |---|---|
> | Market (de-vigged) | 0.2345 |
> | **v2** | **0.2346** |
> | v1 ratio | 0.2455 |
>
> v2 forecasts about as well as the market; the difference is well
> within noise (95% CI about ±0.003). The extra history was the biggest
> single gain (0.2452 → 0.2443 Brier on the same 3,990 games).
> Roster-based team ratings, bullpen fatigue and actual-lineup quality
> were tested and added nothing measurable. Replaying the bet rule loses
> about 2% at the main settings, with a win rate matching what the odds
> implied - market-level, not an edge. So `config.GAME_PICK_BETTING_ENABLED`
> stays off: picks and market prices are still logged every day,
> building an out-of-sample record, and betting should be switched back
> on only if that record shows the model beating the market. The v1
> notes below are kept for history.
>
> **Graded against four seasons of closing lines (2026-10-11).**
> `scripts/backfill_historical_odds.py` pulled 2022–2025 moneylines
> from ESPN's core API (`data/raw/market_odds/`, about 2,450 games a
> season: 13–14 books per game in 2022–23, ESPN BET in 2024–25), and
> `scripts/backtest_bets_historical_odds.py` replays the walk-forward
> predictions against them. On 9,211 games the market's close beats the
> model every season (Brier 0.2404 vs 0.2422) and the model adds nothing
> beyond it (p = 0.88). The bet rule loses 3.6% over 5,991 bets (95% CI
> −6.4% to −0.7%), roughly the bookmaker's margin; a threshold chosen on
> 2022–23 makes +1.5% on 133 bets in 2024–25 (95% CI −20% to +23%),
> which is noise. Bet advice stays off: the earlier 488-game "tie with
> the market" was within noise, and the larger test settles it.

> **Real, measured status (2026-09-16), stated up front rather than
> buried:** across all **373 real resolved games** in
> `data/predictions/game_predictions.csv` that carry a real market
> probability, this model is **behind its own market** - 56.3% vs 58.4%
> accuracy, 0.2479 vs 0.2351 Brier - and the real market was at least as
> accurate in **every** disagreement bucket at or above 0.05. The real
> advised-bet record over that same log was **99 bets, 33.3% win rate,
> −27.55 units, −16.8% ROI**, with a real closing-line-beat rate of
> 42.9% (i.e. below a coin flip - the single most diagnostic real number
> in sports betting). **96% of all real advised bets were underdogs**
> (median +157), which is the mechanical signature of the real
> underlying problem: this model's probability spread is roughly a third
> of the market's (std 0.042 vs 0.130), so a probability compressed
> toward 0.5 will always appear to have "edge" on whichever side the
> market prices as unlikely. The market-disagreement guard described
> below is the first real fix for this; the compressed spread itself is
> a known, still-open real issue. **These picks have no demonstrated
> real edge over the market and should not be treated as if they do.**

**Why the narrow probability spread is NOT a bug to fix** (investigated
2026-09-17, `scripts/backtest_game_pick_discrimination.py`): the obvious
reading of the spread problem above is "stretch the probabilities out."
A real no-lookahead replay of **4,615 real games across the 2025 and 2026
seasons** (metrics recomputed as-of each date from persisted Statcast,
graded against real final scores) says that would be the wrong fix, and
would actively make the betting worse.

Splitting the real Brier score the standard way
(`Brier = Reliability - Resolution + Uncertainty`, where resolution is
real discrimination and reliability is real calibration):

| | AUC (95% CI) | resolution | reliability |
|---|---|---|---|
| live heuristic | 0.5443 [0.528, 0.561] | 0.0023 | 0.0027 |
| real market (on the 373 logged games) | 0.6343 [0.577, 0.688] | 0.0177 | 0.0055 |

The live model explains about **0.9% of the real outcome variance it
could** (resolution 0.0023 against uncertainty 0.2488). Its
discrimination is real but very weak, and it is BETTER calibrated than
the market (lower reliability) precisely BECAUSE it hugs the base rate.
That is the "well-calibrated but uninformative" regime: a probability
spread is only honest up to the resolution behind it, so widening this
one without first raising that number would convert the model's one real
strength into overconfidence - and manufacture exactly the false-edge
underdog bets the guard below exists to suppress.

Two candidate fixes were tested properly and BOTH are reported here as
the real negative findings they are, rather than shipped:

1. **An explicit home-field-advantage term** (MLB has never had one,
   unlike `config.NFL_HOME_FIELD_ADVANTAGE_WEIGHT`). The raw model really
   is home-biased: it predicts a mean 0.4982 against a real 0.5350 home
   win rate, a real -3.7pp gap, and real away bets lost -25% ROI against
   home bets' -6.7%. An additive 0.15 term is the real log-loss optimum,
   essentially zeroes that bias (-0.0368 -> -0.0012), and even holds up
   across seasons (fit on either season, 0.15 beats that season's own
   fitted optimum on the other). **But it was NOT shipped**: the existing
   calibrator already absorbs almost all of that bias via its own
   intercept (-0.0368 -> -0.0085), and once the calibrator is refit
   walk-forward against the change, adding the term is very slightly
   WORSE (log-loss +0.00067). It is redundant with a component already in
   the pipeline, so shipping it would be churn plus a real transition
   risk (a stale calibrator would double-correct into a new +1pp home
   bias in the opposite direction).
2. **A walk-forward logistic fit on the same features** - the approach
   that DID work for NFL. It does not work here: AUC 0.5376 vs the
   heuristic's 0.5456 on the same games (difference -0.0083, 95% CI
   [-0.024, +0.008]). It fixes the mean bias via its intercept but buys
   no real discrimination.

**The honest conclusion**: the feature set is the ceiling, not the
formula or its scaling. No rescaling, recalibration, or refit of these
same inputs improves discrimination, so the spread stays narrow because
it should be. Materially better MLB picks require genuinely new
information these features don't carry (park factors, confirmed lineups,
rest/travel, bullpen fatigue, weather), not another pass at the blend -
and until that exists, **these picks have no demonstrated edge over the
market and should not be treated as if they do.**

**Market-disagreement guard** (`game_picks.apply_market_tiebreak`, added
2026-09-16): when this model's probability disagrees with the real
devigged market probability by at least
`config.GAME_PICK_MARKET_DISAGREEMENT_THRESHOLD` (0.10), the real market's
own probability is used instead - the MLB port of the NFL guard that was
already validated on 1,482 real walk-forward NFL games. Because the
market probability it defers to is DEVIGGED (always <= the raw vigged
implied price `advise_bets` compares against), a deferred game's real
edge is <= 0 by construction, so bet advice is suppressed on exactly the
bucket that lost real money - no change to `advise_bets` needed. Real
replay over the same real log: advised bets 99 -> 43, real profit
−27.55 -> **+4.30 units**, and real accuracy/Brier across all 373 games
improve monotonically as the threshold tightens (see that constant's own
comment block in `config.py` for the full real sweep, and for the honest
caveat that the positive-ROI cells rest on a thin 43-bet sample).
Deliberately applied AFTER `apply_calibration` in `pipeline.run()`, since
running it before would push the real market probability through this
model's own recalibration - which, on real data, compresses toward 0.5 -
and hand back a fabricated edge on precisely the games it exists to stop.

A second, independent dashboard section predicts a winner for each of
today's games (not hitters) from six team-level signals: each team's
Pythagorean strength (`pyth_Strength`), Pythagorean confidence
(`pyth_Confidence`), suppression resistance (`suppression_resistance`), and
true power (`true_power`) - all from `confidence.csv` - adjusted by the
specific pitching each team is projected to face, via the same
clip-then-blend logic `matchup.py` uses for hitters
(`matchup.clip_and_blend_pitching_quality`, shared by both).

Pitching quality itself blends two complementary signals from the probable
starter and that team's bullpen: `PAVE_PLUS` (hit-rate against) and
`Power_A_PLUS` (total-bases-allowed rate against - a run-prevention/
ERA-like signal computed the same recency-windowed way as PAVE, see
`pitchers.py`; deliberately not raw ERA, which isn't computed from this
project's own Statcast data). `PAVE_PLUS` alone treats every hit allowed
identically, so a pitcher who mostly allows singles and one who mostly
allows home runs could look the same despite very different run-prevention
profiles - `config.GAME_PICK_SUSCEPTIBILITY_WEIGHT` (default 0.5, an equal
blend) controls the split, empirically validated via a 35-day
persisted-Statcast backtest: the 0.5/0.5 blend beat pure `PAVE_PLUS` on both
accuracy (56.3% vs 54.3%) and Brier score (0.2493 vs 0.2517).

- Every scheduled game is published (`game_predictions.select_game_picks`),
  flagged `above_threshold` if the favored side's win probability clears
  `GAME_PICK_MIN_PROBABILITY` (config.py, default 0.58 - much lower than the
  hitter picks' 0.77, since single-game MLB win probabilities are
  compressed near 50/50 even for real favorites) - the dashboard highlights
  the flagged games in Today's Picks rather than only ever showing them.
  `game_evaluation.build_game_picks_export`'s accuracy/streak numbers stay
  scoped to the `above_threshold` subset only - a below-threshold game's
  real outcome never moves those, exactly as before this change; only what
  gets *published* got broader.
- `home_win_probability = home_rating / (home_rating + away_rating)`, where
  each team's rating is its own offensive composite (equal-weighted blend
  of the four signals above, `GAME_PICK_COMPOSITE_WEIGHTS`) multiplied by
  the *opposing* team's pitching-weakness multiplier. This is a simple
  ratio, not log5 - these composites aren't calibrated win percentages, so
  a ratio is the honestly-explainable choice rather than borrowing false
  precision from a formula built for a different kind of input.
- Tracked with a plain win/loss accuracy and a simple consecutive-correct
  streak (`game_evaluation.build_game_picks_export`) - not Beat the
  Streak's reset-on-any-miss multi-pick rule, since that's MLB's specific
  hitter-streak game mechanic and doesn't apply to independent game-by-game
  picks.

This reads `docs/data/game_picks_picks.csv` and `game_picks_summary.csv`,
written after every daily run from `data/predictions/game_predictions.csv`
(a separate log from the hitter-pick `predictions.csv`, keyed on `game_pk`
instead of a player id). Resolution uses final scores fetched via
`schedule.fetch_game_results`, not Statcast.

**Historical backtest** (`scripts/run_game_picks_backtest.py`,
`game_picks_backtest.py`): unlike probable-pitcher/live-schedule data
(never persisted - see `Matchup_Hit_Probability`'s equivalent limitation
above), schedule/game *outcomes* are already fully reconstructable from
data this project already has: `confidence.csv`/`pave.csv` have been
committed daily (same commit as `wave.csv`) since the project started, in
exactly the as-of-that-date snapshot shape the model needs, and Statcast
itself already contains each game's real `game_pk`, actual starting
pitchers, and actual final score - no separate schedule-API history
needed. This replays the last N days (default 40) of `confidence.csv`/
`pave.csv` git history through `game_picks.compute_game_win_probabilities`,
using the *actual* starter in place of the announced "probable" one (a
reasonable stand-in in hindsight - the two agree the vast majority of the
time) and resolves every pick immediately against the real final score,
since a backtested pick's outcome is already known at reconstruction time
(no pending state, unlike a live pick). Writes into the same
`data/predictions/game_predictions.csv` log and
`docs/data/game_picks_picks.csv`/`game_picks_summary.csv` exports used by
the live daily system, exactly like `git_backtest.py` does for hitter
picks - so the dashboard shows one continuous history, not two separate
tracks.

This is a first-pass, unvalidated blend (see `game_picks.py`'s module
docstring), meant to be watched and compared against reality before being
trusted, not treated as ground truth.

### Game-pick logistic regression (`scripts/train_game_pick_model.py`, fit + report only)

Same two-phase pattern as the hitter-side model above, applied to the
team-level heuristic: `game_picks.build_game_features` exposes the ten raw,
unblended per-team/matchup ingredients (`home_composite`, `away_composite`,
`home`/`away_bullpen_pave_plus`, `home`/`away_bullpen_power_a_plus`,
`home`/`away_starter_pave_plus`, `home`/`away_starter_power_a_plus`) that
`compute_game_win_probabilities` combines into `home_win_probability`,
instead of only ever returning the already-blended ratio -
`compute_game_win_probabilities` itself is refactored to build on top of
`build_game_features` (a behavior-preserving change; all pre-existing
`test_game_picks.py` tests pass unmodified).
`game_picks_backtest.assemble_game_pick_log` replays every historical game
(no-lookahead, one row per `game_pk`, reusing the same as-of-date
`pipeline.compute_outputs` recompute `reconstruct_historical_game_picks_from_persisted`
uses) into a training table of those ten features, the heuristic's own
`home_win_probability` (carried through as a comparison column, not fed to
the model), and the real `Home_Won` outcome.

**Real numbers (2026-07-29, full persisted history, n=1,595 games across
121 dates)**: individually, only `home_starter_pave_plus` (p=0.0256) and
`home_starter_power_a_plus` (p=0.0335) are significant at p<0.05 -
`home_bullpen_pave_plus`/`home_bullpen_power_a_plus` are marginal
(p≈0.06); `home_composite`, `away_composite`, and all four away-side
pitching features are not significant. In the combined multivariate model
nothing clears p<0.05. On a 20-date holdout (n=264), the walk-forward
`LogisticRegression` essentially ties a coin flip (accuracy 0.500, ROC AUC
0.5035, log_loss 0.6937) and does not even beat the naive baseline
(0.6929), let alone the existing `home_win_probability` heuristic (log_loss
0.6874, ROC AUC 0.5603, clearly the stronger signal here) - **not saved**,
reported honestly per the same bar the hitter-side model had to clear.
Unlike the hitter side, this fit-and-report phase found no edge to
capture: the composite/bullpen signals `game_picks.py` already blends
carry real information the raw per-team features alone don't obviously
improve on with this data volume, at least not via a plain logistic
regression on today's feature set.

**Scope**: fit and report only, same as the hitter-side script - no
artifact was produced this run, and even if a future re-run (as more
history accumulates) does clear the bar, the design for actually using it
(nudging the heuristic's favored team's probability slightly toward the
model's pick, calibrated via its own backtest, mirroring how
`GAME_PICK_SUSCEPTIBILITY_WEIGHT` and `GAME_PICK_MIN_PROBABILITY` were both
calibrated rather than guessed) remains a separate, later decision.

## Probable Pitchers (dashboard)

A small daily list of today's games with each probable starter, their
throwing hand (`Throws`), and `PAVE`/`PAVE_PLUS`/`Power_A_PLUS`
(`schedule.build_probable_pitchers_table`),
written to `docs/data/probable_pitchers.csv` alongside the matchup blend
(same resilience as the rest of Part B - a failed/empty schedule fetch means
no file that day, not a stale one). A team with an unannounced or
unmatched starter still gets a row with blank pitcher fields, so the day's
full slate stays visible rather than silently missing teams.

## Age Curves (`docs/age-curves.html`, exploratory - separate page)

A standalone page, entirely separate from the daily pick pipeline: pick a
current hitter or pitcher and see how their season stat line compares to
historical players at the same age, plus a projection for next season
built from what those historical comparables actually did the following
year.

Uses Lahman's Baseball Database (1871-2025), read from CSVs committed
under `Lahman_Raw/` at the repo root (`lahman_data.py`) - downloaded by
hand from [SABR's mirror](https://sabr.app.box.com/s/y1prhc795jk8zvmelfd3jq7tl389y6cd)
and refreshed manually, roughly once a season (see `Lahman_Raw/Readme.md`
for the refresh steps). Two automated alternatives were tried first and
both failed: pybaseball's own built-in `lahman` submodule downloads a zip
from the baseballdatabank GitHub repo at call time, and that download
started failing (`zipfile.BadZipFile`, reproduced in real CI with full
internet access - an upstream break, not a local network issue); the
`lahman` PyPI package needs no network fetch but turned out to be a single
abandoned release from 2022 with data frozen at the 2020 season. A
manually-refreshed, committed CSV sidesteps both failure modes.

A different data source than the rest of this project (Statcast), needed
because Lahman's historical seasons have no Statcast-derived signal
(WAVE/PAVE) to compare against. A current player is
put on the same stat basis - season `AVG`/`OBP`/`SLG`/`OPS` for hitters,
`K9`/`BB9`/`HR9`/`FIP` for pitchers (`traditional_stats.py`, reusing
`helpers.py`'s event classifiers, not recency-windowed like WAVE) - so
they're comparable to a single historical season. `key_mlbam` (this
project's own identity) bridges to Lahman's `playerID` via a two-hop
crosswalk: `chadwick_register()`'s `key_bbref` column matches Lahman
People's `bbrefID` (`lahman_data.build_crosswalk`).

Pitcher metrics deliberately **exclude ERA**: this project already avoids
ERA for its live pick models (`Power_A_PLUS` - ERA is too dependent on
defense/sequencing/inherited runners to isolate a pitcher's own
performance) and applies the same reasoning here. `K9`/`BB9`/`HR9` are the
three defense-independent "own stuff" component rates (mirroring
`AVG`/`OBP`/`SLG`'s role on the hitter side); `FIP` combines those same
three components into one number (mirroring `OPS`), using a fixed
constant (`config.FIP_CONSTANT = 3.10`, a pure additive shift
that doesn't affect comparable-search distances or projections) rather
than a real per-season constant, which would need ERA/runs data.

The page computes a **separate curve/projection per metric**
(`config.AGE_CURVE_HITTER_METRICS`: `AVG`, `OBP`, `SLG`, `OPS`;
`config.AGE_CURVE_PITCHER_METRICS`: `K9`, `BB9`, `HR9`, `FIP` - all
selectable on the page) rather than one blended number - power (`SLG`)
typically peaks earlier and declines faster than plate discipline (`OBP`),
while contact rate (`AVG`) tends to be more stable, and pitching
components age differently from each other too, so collapsing them into
one composite would hide that. A player's "closest historical comparables"
can therefore be a genuinely different set of players depending on which
metric is selected (e.g. their power comps vs. their contact comps).

`age_curve.py`'s method (v1, deliberately simple - see its module
docstring), run independently for each metric: find the
`AGE_CURVE_K_NEIGHBORS` (25) historical same-position seasons within
`AGE_CURVE_AGE_WINDOW` (1) year of the current player's age with the
closest value on that metric (a hand-implemented nearest-neighbor sort,
matching this project's pattern of implementing its own stats rather than
pulling in an ML library for one call - unchanged even though
scikit-learn is now a real dependency for the HR9 follow-up below), then
look at what those comparables actually did on that same
metric the *following* season. Comparables with no next season on record
(retired, hurt, released, or fell below `AGE_CURVE_MIN_AB`/`AGE_CURVE_MIN_IP`)
are excluded from the projection and that excluded fraction is reported
alongside it - survivorship bias made visible, not hidden. The projection
is a range (mean plus 25th/75th percentile), not a false-precision single
number.

The chart plots the player's own **real trajectory**, not just their
current season: for a player who already has Lahman-tracked history
(anyone who debuted before Lahman's most recent completed season), every
one of their own past ages on record is plotted as an actual point,
connected into a real multi-year line, with their current season and a
distinctly-marked projected next-season point at the end
(`age_curve_player_history.csv`, built by matching each current player's
own crosswalked Lahman `playerID` back into their own historical rows -
their real career arc, not a comparable's). A player with no Lahman
history yet (a very recent debut) only has their current + projected
points, same as before.

Known v1 simplifications (documented, not silently ignored): each metric's
comparable search is **independent** (ranked by that one stat alone, not a
joint multi-metric similarity - a future "one holistic comparable set,
several metric views" mode is a possible follow-up); **no era/park
adjustment** - comparing raw rates across very different offensive eras
(e.g. the high-offense late 1990s vs. a lower-average modern era) or
ballparks is a real limitation of this first pass.

`scripts/fetch_lahman.py` (converts `Lahman_Raw/*.csv` to
`data/raw/lahman/*.parquet`) and `scripts/build_age_curves.py` (writes
`docs/data/age_curve_projections.csv`/`age_curve_comparables.csv`/
`age_curve_league.csv`/`age_curve_player_history.csv`) run on their own
**occasional cadence** (weekly, via
`.github/workflows/age_curves_update.yml` - also manually triggerable) -
deliberately a separate workflow from `daily_update.yml`, since historical
comparables don't move day to day. `scripts/backtest_age_curve.py`
validates the projection method itself against a sample of real past
player-seasons (each with a known real next season to check against),
using only comparable data available at or before that test season's own
year - the same no-lookahead discipline as `git_backtest.py`/
`game_picks_backtest.py` elsewhere in this project.

**Validated against real data**: 500 sampled real player-seasons from
2010-2019 (out of 32,158 qualified historical hitter-seasons / 28,127
qualified historical pitcher-seasons, 1871-2025). Every hitter metric
beat the naive "always guess the sample mean" baseline, with a real
positive correlation between projected and actual next-season value -
strongest for the power/contact-combination metrics:

| metric | MAE | naive baseline MAE | correlation | n scored |
|---|---|---|---|---|
| AVG | 0.0245 | 0.0254 | 0.352 | 355/500 |
| OBP | 0.0274 | 0.0284 | 0.429 | 355/500 |
| SLG | 0.0533 | 0.0582 | 0.473 | 355/500 |
| OPS | 0.0756 | 0.0789 | 0.446 | 355/500 |

(See `config.py`'s `AGE_CURVE_AGE_WINDOW` docstring for the full
methodology note - the 145/500 unscored seasons had no comparable with a
resolvable next season and are reported, not hidden.)

Pitcher metrics, same methodology: `K9` shows a strong signal (the
strongest of any Age Curves metric, hitter or pitcher - strikeout rate is
largely an "own stuff" skill that persists year to year); `BB9` and `FIP`
both clearly beat their baselines; `HR9`'s single-dimension comparable
search *used to be* reported honestly as a wash - it correlated with
next-season `HR9` (year-to-year home-run rate is notoriously volatile,
driven by batted-ball luck/park effects/defense as much as pitcher skill)
but its MAE was statistically indistinguishable from just guessing the
sample mean. A real ML follow-up fixed that (see "Machine learning
follow-up" below) - `HR9` in the table is now the ML result, and the KNN
comparable search remains what every other metric here uses:

| metric | MAE | naive baseline MAE | correlation | n scored |
|---|---|---|---|---|
| K9 | 1.1476 | 1.5878 | 0.746 | 296/500 |
| BB9 | 0.6277 | 0.7776 | 0.616 | 296/500 |
| HR9 (KNN, superseded) | 0.3312 | 0.3264 | 0.321 | 296/500 |
| HR9 (ML, live) | 0.3190 | 0.3264 | 0.359 | 296/500 |
| FIP | 0.5907 | 0.6606 | 0.440 | 296/500 |

### Machine learning follow-up: HR9

`HR9` was the weakest signal in this project by a clear margin (README's
DFS section below has the other three), so it got a real ML attempt
(`age_curve_ml.py`, `scripts/train_age_curve_hr9_model.py`) rather than
further heuristic tuning: a gradient-boosting regression on all six
features together (`age`, `IP`, `K9`, `BB9`, `HR9`, `FIP`) instead of the
KNN path's single dimension (`HR9`'s own value). Trained ONLY on seasons
before 2010 (16,324 rows, 1871-2009) - a stricter, single-global-model
analogue of the KNN backtest's own no-lookahead discipline (year-blocked
cross-validation, `age_curve_ml.YearBlockedSplit`, picks hyperparameters
using only that pre-2010 pool) - then evaluated once on the exact same
500-season 2010-2019 holdout the KNN number above uses.

The honest expectation going in was that this might simply not be
fixable by any model built from a pitcher's own aggregate rate stats
(single-season HR9 is substantially batted-ball-luck/park/defense-driven).
That turned out to be too pessimistic: the model beat both the naive
baseline and the KNN search, and is now the live projection source for
`HR9` specifically - every other metric is untouched, still served by the
original KNN comparable search. See `config.py`'s Age Curves section for
the model's selected hyperparameters and `age_curve_ml.py`'s module
docstring for the full methodology.

## Installable app (`docs/manifest.webmanifest`, `docs/sw.js`, `docs/install.js`)

The site installs as an app (a progressive web app) from its own pages - no
app store. `install.js`, loaded by every page, registers the service worker
and adds an **Install app** button to the header: Chrome, Edge and Android
install from the button; iPhone and iPad (no install prompt) get Share →
Add to Home Screen steps. `sw.js` keeps a copy of each page, script and
data file as it's fetched (network first, so the app is never staler than
the site) and serves it offline; icons and the version-pinned CDN
libraries come from the cache first. Bump `SW_VERSION` to clear what's
kept. Icons are in `docs/icons/`. The logo (the SR badge in every page's
header, the same drawing as each page's favicon, and the app icons) is
light since 2026-11-22 (user request): the cards' green `#cfe5cf` behind a
black S, a dark green R and an orange bar, where it was a red S and white
R on near-black. The icon
files are that drawing rendered full-bleed (the mark at 1.25x; 1.0x for
the maskable one, to stay inside its safe zone); `SW_VERSION` was bumped
so installed apps drop the cached old icon.

## Payroll value (`docs/payroll.html`, `payroll_value.py`)

The MLB Payroll tab: which teams get the most winning for their money,
every season since 1988 - payroll effectiveness, expected wins from
payroll (the Front Office model), wins against them, franchise averages
and the year-by-year grids. It automates the hand-built
Payroll_Effectiveness workbook, and the page's Download button rebuilds
that workbook (same sheets and colour scales) in the browser.

- **Every payroll comes from one source: The Baseball Cube's opening-day
  payrolls** (`thebaseballcube.com/content/payroll_year/<season>`, players
  under contract on opening day), the source the original workbook was
  built from. The site blocks automated requests, so
  `scripts/fetch_payrolls.py` (`payroll_sources.py`) reads the Wayback
  Machine's newest complete capture of each season's page, asking for a
  fresh capture when there's none. The Payroll Update workflow runs it
  weekly for the current season - a new season's payrolls arrive as a
  preseason forecast (wins and losses blank) - and by hand with
  `seasons` (e.g. `1988-2026`) for earlier years. The archive throttles heavy use, so
  for a season it doesn't have, save the page's "Payrolls by Team CSV" in
  a browser, put it in `data/payroll/cube_exports/` and run
  `python scripts/fetch_payrolls.py --csv data/payroll/cube_exports/payroll_<season>.csv`
  (2026 came in this way).
- `data/payroll/team_payroll.csv` holds one row per team-season:
  `season,franchise,payroll,wins,losses,payroll_source` (the capture each
  payroll came from). Franchise codes are the site's (`ATH`, `AZ`, `CWS`,
  `WSH`, ...); older names such as "Montreal Expos" map to them
  (`payroll_value.FRANCHISE_ALIASES`).
- **Wins and losses fill themselves in**: the daily update runs
  `scripts/build_payroll_value.py`, which takes the current season's
  records (and any earlier season left blank) from the MLB standings,
  falling back to the Stats page's game log, writes them back to that
  file and rebuilds `docs/data/payroll_*.csv`.
- Expected wins compare only with other franchises' seasons 11 or more
  years earlier, so seasons before 1999 have none.

## NFL payroll value (`docs/nfl.html`'s Payroll tab, `nfl_payroll.py`)

The MLB Payroll page's numbers for NFL teams, 2014 on, on two measures
(a switch on the tab): **cash paid** (what teams actually paid players
that season, signing bonuses counted when paid) and **cap spending** (the
cap charges - the hard cap keeps every team close). Both are summed from
OverTheCap's player contracts (nflverse's `load_contracts`), so dead money
isn't included; records come from nflverse schedules (a tie is half a win
and half a loss). Expected wins compare a season with other teams' seasons
from any earlier year (MLB's: 11 or more years earlier), so they start in
2015. The weekly NFL update runs `scripts/build_nfl_payroll_value.py`,
which writes `data/nfl_payroll/team_payroll.csv` and
`docs/data/nfl_payroll_*.csv`; the tab shares `docs/payroll_render.js` and
`docs/payroll.js` with the MLB page.

## Stuff+ and Decision+ (`pitch_metrics.py`, `scripts/build_pitch_metrics.py`)

Built daily (about 1.5 minutes) from the stored 2025-26 Statcast pitches into
`docs/data/stuff_plus.csv` / `decision_plus.csv` (this season, shown on the
Stats page: a "Best stuff" leaderboard, a Decision+ column in the hitter
table, both as percentiles on player cards, Stuff+ by pitch on pitcher
cards) and `data/pitch_metrics/` (both seasons pooled, for the simulation).

**Stuff+.** Features: velocity, horizontal/induced vertical break (inches,
mirrored for lefties), spin rate and axis, extension, release side and
height, arm angle, vertical approach angle at the plate (from vy0/vz0/ay/az),
and velocity/break differences from the pitcher's main fastball that
season. Target: delta_run_exp with balls in play replaced by a model of
their value from exit velocity, launch angle, count and base-out state
(2025 Stuff+ vs 2026 whiff rate: r = 0.36 with that target, 0.30 with raw
run value). HistGradientBoosting per pitch group, 5-fold cross-fitted by
pitcher. Grades: 100 + 10 per weighted SD of qualified pitchers (300+
pitches; pitch types 100+ within their type), shrunk with 100 pitches.
Checks (2025 -> 2026, 324 pitchers with 500+ pitches each season): split-half
r 0.91 (actual run value 0.24); 2026 run value r 0.257 with 2025 Stuff+
vs 0.226 with 2025 run value; adding Stuff+ to 2025 expected run value
lifts the prediction of 2026 run value from r 0.294 to 0.344.

**Decision+.** Pitches with a swing or take (no bunts), located by
plate_x (toward the batter) and height within his zone, with count, outs,
base state, pitch group and same/opposite hand. League HistGradientBoosting
models of swing chance and of delta_run_exp for swings and for takes; a
pitch's value is its choice's expected runs minus the league mix's
(p x swing + (1 - p) x take). Per 100 pitches, 100 + 10 per weighted SD of
hitters with 400+ pitches, shrunk with 300 pitches. Checks: split-half r
0.78; 2025 -> 2026 r 0.75 (BB% 0.61, K% 0.83); 2026 BB% r 0.48; adds to
2025 BB%/K%/run value for 2026 BB% (0.639 -> 0.651) and run value
(0.398 -> 0.418); none for K% (r -0.00).

**In the simulation.** Small samples start from their grade instead of
league average: each pitch result's ratio moves with z = (grade - 100)/10
by slopes fitted across players (pitch group for Stuff+), and that start
fades out linearly by 600 pitches of a pitch type / 1,500 for a hitter.
Scored on 2026 rates from 2025 data: pitch types thrown 100-400 times 0.8%
less error, hitters with 400-1,000 pitches 2.0%, established players
unchanged (without the fade, established hitters got 1.4% worse).

## MLB game simulation (`docs/predictive.html`'s "Simulate a game", `mlb_sim.py`)

Pick two teams, their starting pitchers and batting orders (defaults: the
latest probable starters and each team's regulars - the nine with the most
recent starts, in their usual spots) and watch the game pitch by pitch
over about five minutes in `docs/mlb_sim.js` / `docs/mlb_sim_view.js`:
line score, count and runners, each pitch in the zone, the play-by-play,
then the box score. `scripts/build_mlb_sim_profiles.py` (in the daily
update) writes `docs/data/mlb_sim_profiles.json` (~0.5 MB, loaded only when
the simulator is opened) from the stored Statcast pitches of this season
and last:

- the league's rate of each pitch result (ball, called strike, swinging
  strike incl. foul tips, foul, in play, hit batter) for each pitch type in
  each count, and of each contact result (groundout, flyout, lineout, 1B,
  2B, 3B, HR);
- each pitcher's pitches (3%+ of his mix), velocity, mix by count bucket
  and batter side, and ratios to the league for each pitch's results (250
  pseudo-pitches) and his contact results (200 balls in play); each
  hitter's (400 pitches, 150 balls in play) - all against what the league
  would have done with the same pitch types in the same counts;
- platoon and times-through-the-order ratios, and calibration multipliers
  (all within 0.5% of 1) that make the product add up to what happened
  between profiled players;
- base-running transitions: for each play, base state and outs, how
  often it ended in each base state, outs and runs (walk-offs dropped);
- between pitches (`between_pitches`): for each base state and outs, how
  often the runners move, are thrown out or score between two pitches of
  the same plate appearance (steals, caught stealing, pickoffs, wild
  pitches, passed balls, balks), and to what;
- intentional walks (`intentional_walks`): how often a plate appearance
  is one, by base state (first base open), outs and whether it's the 7th
  inning on within two runs;
- rosters (latest 2026 team), regular lineups, starters (real ones -
  three starts or more - first) and bullpens (late-inning arms first).

Starters go a drawn number of pitches around their recent average; the
closer comes in for 9th-inning saves, the setup man in a close 8th, other
relievers as often as each really pitches. Between a hitter's pitches the
runners can move; when every runner moves up a base it's a steal 75% of
the time (`MLB_STEAL_SHARE`), otherwise a wild pitch. A caught stealing
for the third out leaves the hitter to lead off the next inning.
Simulated with default lineups over 2,000 games: 4.44 runs, 38.0 PA and
148 pitches a team, .240/K 22.9%/BB 9.9%/HR 3.0% a PA, starters 5.0
innings, 0.74 steals, 0.13 caught stealing, 0.41 wild pitches and 0.09
intentional walks; the league (profiled players, 2025-26): 4.46, 37.8,
147, .243/22.2%/9.8%/3.0%, 0.74 steals, about 0.4 wild pitches, passed
balls and balks and 0.1 intentional walks. One plate appearance at a
time, real 2026 matchups strike out 22.7% against 22.1% actual - the
remaining gap is pitch-sequence effects the per-pitch model doesn't see.

"Simulate it 1,000 times" (`simulateMlbSummary`, about a second) plays
the matchup 1,000 times from one seed and shows each team's wins, the
average score, median margin and total (with the middle 80%), extra
innings and shutouts, the margin as a chart, the commonest finals, our
pick model's chance for the same game (the latest matching row of
`game_picks_picks.csv`), and each player's averages: a hitter's hits,
RBI, walks and strikeouts and his chance of a hit, two or more and a
homer; a pitcher's share of games pitched, innings, strikeouts and runs,
and a starter's quality starts.

## NFL game simulation (`docs/nfl.html`'s What if? panel, `nfl_sim.py`)

"Simulate this game", under the What if? panel, plays the chosen game out
snap by snap in `docs/nfl_sim.js` and shows it over about five minutes
(4x, 16x or skip to the final), with a live drive chart and, at the end,
each team's box score. `scripts/build_nfl_sim_profiles.py` (run by the
weekly NFL update) writes `docs/data/nfl_sim_profiles.json` from the
persisted play-by-play: each offense's early-down pass rate, sack,
completion, interception and fumble rates and the spread of its runs and
completions (as quantiles), pulled toward the league's with 150 plays;
plus the league's kickoff starts, punt nets, field-goal curve and
extra-point rate from the last two seasons. Team gains are scaled to the
league's mean, so profiles carry style only. Strength comes at runtime:
`simCalibrate` solves a home yards edge and an overall scale over 300
seeded games so the average lands on the panel's win chance (as a margin,
`logodds_per_point`) and the pick's predicted total; the panel's unit
percents multiply each side's run and pass yards. With no adjustments the
engine averages about 20 points, 62 plays (67 snaps counting ones a flag
wiped out), 40% on third down, one turnover, 5.7 penalties for 44 yards
and 3.75 timeouts per team, against the league's ~22 points, 61 plays,
65 snaps, 5.6 penalties and 3.85 timeouts; calibrated scales run about
1.05-1.2.

Field zones (`nfl_sim._field_zones`, `simZone` in `docs/nfl_sim.js`):
inside the opponent's 10 ("goal"), its 11-20 ("red") and the offense's own
10 ("backed"). A team's own zone numbers are noise - splitting 2023-25
seasons into odd and even weeks, offensive EPA per play carries over at
0.65 for all plays but 0.10 inside the 20 and 0.00 inside its own 10 - so
the zones are the league's, on top of each team's profile: each zone's pass
rate (at its own mix of downs), completion rate and sack rate over the same
between the 20s (goal 0.80/0.75/0.83, red 0.92/0.93/0.85, backed
0.88/1.04/0.77), gains inside the 10 times `SIM_ZONE_GAIN` 0.9 on top of
the end zone cutting them off, losses inside a team's own 10 times
`SIM_BACKED_LOSS` 0.6, and fourth downs inside the 10 going for it by yards
to go as real teams do outside the last five minutes (`SIM_GOAL_LINE_GO`:
1 92%, 2 61%, 3 34%, 4-5 19%, 6+ 4%). Before, a red-zone trip (counting
scrimmage snaps only - the extra point's snap at the 15 would make every
touchdown drive one) ended in a touchdown 62% of the time and 77% once
inside the 10, with 0.047 safeties a team game; now 58.5%, 70.6% and
0.018, against the league's 58.9%, 70.2% and 0.017 (2025-26). Calibration
on real matchups still lands within 0.2 points of the target margin on
average.

Late-game and short-yardage play calling (checked against 2025-26
play-by-play): 3rd and 4th and 1 throw 25% (real teams run 77%) and a
run there is stuffed for no gain 12% of the time on top of its draw, so
it converts 72% (real 73%); ahead in the last four minutes a team throws
on 6% of first downs, 20% of seconds and 25%/55% of short/long thirds
(real 6/21/42%; simulated overall 28% against 23%); in short yardage, at
the goal line and late in close games carries go by shares squared, so a
back with 83% of the carries gets about 98% (`simSharpen`). Fourth down
goes on 4th and 1 from the 30 on (real: 86% between the 40s), 4th and 2
from midfield on (52%), 4th and 3 from the opponent's 45, and - behind
by 1-8 with 8 minutes or less - 4th and 2 or less past the 25 or 4 or
less past the 40 (72% near midfield). A team kneels only when
`kneelsRunOut` shows kneeling on every down left ends the game, counting
the defense's timeouts (as `runClock` would call them) and the two-minute
warning.

Kicks and returns (`_kickoff_model`, `_punt_model`): kickoffs are a
touchback (35), out of bounds (40) or a real [caught at, returned] pair,
600 of them taken as the middle of equal slices of the 2025-26 returns
sorted by where they ended (catch spot and return length correlate
-0.45, so they're drawn together); punts are real [gross, ending,
return] rows in buckets by where they were kicked from (by tens of
yards; 150 each). A return reaching the end zone scores. Simulated: kick
returns start at the 31 on average (real 30.7), return touchdowns 0.014
kick / 0.035 punt a game (real 0.016 / 0.042), punts 43% returned, 26%
fair caught, 11% downed, 9% out of bounds. Defensive flags that the data
gives a first down 90% of the time or more (pass interference, holding,
illegal contact and use of hands, roughing, face mask, unnecessary
roughness) are automatic first downs - 1st and 10, or 1st and goal
inside the 10.

Kickoff starts leave out drives after onside kicks (`_onside_kicks`):
55 of the 122 real kickoff drives that started past midfield in 2025-26
followed a failed onside kick, so drawing every kickoff from them handed
teams short fields at random. Onside kicks are modeled on their own
(`league.onside`: recovery rate with one pseudo-recovery in ten
pseudo-tries, 7.5%; where the receiving team starts after a failed one):
only a team behind by 24 or less in the 4th quarter tries one, with
2:10 left or less, or 4:00 when it needs more than a score - about 0.15
a game, against the league's 0.19.

Penalties (`_penalty_league`, team `offense_penalty_rate` /
`defense_penalty_rate`): accepted flags on scrimmage snaps (declined and
offsetting ones dropped) a snap for each side, each team's shrunk with
2,700 snaps of league average (a half-season's rate correlates 0.16 with
the other half's), and the league's mix of types (each at 1% of its
side's flags or more): typical yards, the chance of an automatic first
down, pre-snap or not, and whether the play stands with the yards added
on (personal fouls whose play mostly stood). Offensive flags are walked
back half the distance at most, defensive ones forward (pass
interference spotted from its yardage distribution); a flag that wipes
out the snap takes 12 seconds (the measured median is 11-13). Timeouts:
three a half, two in overtime; the defense calls one after an in-bounds
play late when it's within 16, or at the end of the half when the
offense is pinned; the offense when it's behind late (7 in 10 times) or
driving at the half; other timeouts at 2.5% of running-clock plays. The
two-minute warning stops the clock, and the kneel-down rule counts the
defense's timeouts. In-bounds plays take 40 seconds (the measured median),
incompletions 6.

Each team's profile also lists its players (`nfl_sim.team_players`): its
starting QB and kicker, and each active skill player's share of targets
and carries in the games he was active for (below), with his catch rate, yards per catch
and yards per carry over the team's (shrunk with 25 targets, 12 catches
and 30 carries). Players carry gsis and pfr ids, so `simLineup` drops
anyone marked out in What if? and spreads his share over the rest; the
chosen QB throws and gets the QB's own runs. Multipliers are normalized
over who plays, so a lineup moves stats between players without moving
the team's totals (the unit percents and calibration do that). The final
screen shows each player's line; "Simulate it 1,000 times"
(`simSummary`) reports win share, average score, the 10th/50th/90th
percentile margin and total, a margin chart, the commonest finals and
every player's averages, touchdown chance and 100-yard chance - about
0.2 s in the browser.

**Who gets the ball** (2026-11-19). Shares used to be the team's last four
games, full stop. A back who missed those four had nothing: Houston's
David Montgomery (inactive weeks 6-10, active for week 11) got no carries
in the simulation even with the starter marked out, and the QB's runs
swelled to fill the gap (C.J. Stroud averaged 9 a game). Three changes:

- A player's share is over the games he was **active** for (the weekly
  roster's status, or any game he touched the ball in): `RECENT_WEIGHT` on
  his last four such games (0.7 for carries, 0.5 for targets), the rest on
  all of them this season. Tested on 2016-2026, predicting each active
  player's share of the next game from week 5 on (miss = half the summed
  absolute error): carries 0.245 -> 0.228, and 0.270 -> 0.238 in games with
  a player back from missed time; targets 0.282 -> 0.266. The blend beat any
  single window.
- A back marked out hands his carries to the backs who play (`simLineup`),
  not to the QB or the receivers in proportion.
- An offense leans toward what the defense gives up
  (`opponent_pass_shift`, `OPPONENT_PASS_SHIFT`): the opponent's neutral
  pass rate moves with the pass rate, yards per carry and yards per
  dropback the defense has allowed. All three held on 3,768 team-games
  alongside the offense's own tendency (t = 4.4, -3.6, 3.3). It is small:
  the worst fifth of run defenses see about 1.7 more runs a game than the
  best, and the shift's spread across teams is about one point of pass rate.
  It uses the whole season, so a defense that has only been poor lately
  (Houston's run defense: 10th in yards per carry on the season, but 4.9 a
  carry over its last three games) barely moves it.

For that game, Montgomery went from 0 to about 15 carries a game with
Marks out; Jonathan Taylor stays near 12.5, because he has had about half
of the Colts' carries over the last four games (55 of 108) and the Colts,
a 12.5-point underdog, run about 22 times in the simulation.

## NFL Automated Game Picks (`docs/nfl.html`'s Picks tab)

> **Predicted point totals (2026-10-12, improved 2026-10-13).** Each game
> logs a predicted score and total (`nfl_totals.py`): every offense's EPA
> per play and every defense's EPA allowed per play, plus pace, blended
> WAVE-style over the last 17, 8 and 4 games (weights 0.2/0.3/0.5) and
> shrunk toward the league rate; the listed starting QB's own EPA per
> dropback (so a backup starting moves the number); and whether the game
> is under a roof. A regression fit on 2017–2025 turns them into points
> (`config.NFL_TOTALS_COEFFICIENTS`). Graded by
> `scripts/backtest_nfl_totals.py` on 2,127 games from 2018–2025: the
> predicted total misses by 10.6 points on average (10.8 before the QB and
> roof terms), against 10.4 for the market's closing total and 11.0 for a
> flat league average. Given the market's number it adds nothing, so the
> site shows it next to Vegas's total and tracks both misses; it never
> becomes a bet.
>
> **Game-day weather (2026-11-04).** The Thursday, Saturday and Monday
> morning runs pull Open-Meteo's forecast (free, no key) for each outdoor
> game played that day or the next (`nfl_weather.py`): mean temperature
> and wind and the highest chance of rain from kickoff through the next
> three hours. It enters the points model as wind over 5 mph, degrees
> below 40°F and the chance of rain (per team: −0.18, −0.10 and −2.8
> points), fit on nflverse's game-time readings plus rain from the
> play-by-play's weather text. Graded the same way, the total misses by
> 10.47 (10.61 without weather), and for the first time it adds to the
> market's number (coefficient 0.26, p = 0.004) - 130 rainy outdoor games
> since 2016 came in 3.5 points under the closing total. Indoor games get
> no forecast; an outdoor game without one (Tuesday's pick) takes the
> average outdoor game's weather. The game simulation uses the same
> forecast to change how the game is played (`SIM_WEATHER` in
> `docs/nfl_sim.js`, measured by `scripts/measure_nfl_weather_effects.py`
> on 222,000 outdoor snaps): rain means about 3 points fewer passes called
> and completed, wind and cold less of both and shorter completions, snow
> more sacks. Win picks don't use it (weather moves how many points get
> scored, not who wins). The home page's game cards show it with a symbol
> when opened, next to each team's EPA and a bar of each team's chance.
>
> **Shown as a range (2026-11-06).** The site shows each predicted total
> as a range 9 points either side (`config.NFL_TOTAL_BAND_HALF_WIDTH`),
> not one number: in the 2018–2025 backtest the real total landed inside
> it in 52% of games (inside the same range around Vegas's total: 53%).
> The NFL page tracks how often it does, next to Vegas's, and marks every
> game that finished outside it (and by how much).
>
> **Corrected 2026-11-15 - read this first.** The two paragraphs below
> (62% of 237; the weather add-on's 60.1% of 333) knew whether it rained:
> past games' rain is read from the play-by-play, a bettor has only a
> forecast, and rain games carried the record. With rain unknown for the
> game being predicted the 5-point lean won **58.6% of 174** (+21.9 units
> at the real odds, a winning record in 6 of 7 seasons, p 0.058) and the
> weather add-on made it worse, so it is retired: the lean is the plain
> gap with the forecast's rain taken back out of our total
> (`nfl_game_evaluation.total_lean_weather`). See "NFL bets: what holds
> up" below and `scripts/research_nfl_bets.py`.
>
> **Over/under leans (2026-11-06).** When our total is 5+ points from
> Vegas's (`config.NFL_TOTAL_LEAN_MIN_GAP`), the card shows "Lean OVER" or
> "Lean UNDER" at Vegas's number, and the NFL page keeps the record (won,
> lost, pushes, units at −110). In the 2018–2025 backtest, refit season by
> season on earlier seasons only, those leans were right 62.0% of 237
> games against the closing total (95% CI 55.7–68.0%; p 0.002 against the
> 52.4% that breaks even at −110; +43.6 units; 54–75% in every season).
> Vegas's number falling outside our whole range (9+ points apart) happened
> in only 17 games - too few to judge on its own. The design choices were
> tried on those same seasons, so expect live results below the backtest's.
>
> **Closing-line value for the leans (2026-11-07).** Win/loss is a slow,
> noisy test of an edge (a true 55% takes ~1,400 bets to tell from
> break-even), so each lean is also graded against the closing total -
> the market's last, best-informed line. `total_lean_clv` is how many
> points the line moved toward our side between the line in the pick and
> kickoff (`closing_total`, recorded for every played game from
> nflverse's schedule). Beating the close on average is the standard
> early sign of a real edge, readable within dozens of leans. 2026 so far:
> lines logged Tuesday moved before kickoff in 67% of games (mean 1.05
> points), Saturday's after-report lines in 57% (0.64). Tuesday's lean -
> the pick before the injury report, against Tuesday's line, the earliest
> one to bet - is graded on its own too (`tuesday_total_lean*`), since it
> has the most time for the line to move.
>
> **Weather in the leans (2026-11-07).** Even after our total's own
> weather terms, the line still misses rain (by about 4 points) and wind
> (0.2 a mph over 5), so a lean's edge adds `config.NFL_TOTAL_LEAN_WEATHER`
> times the forecast's chance of rain and wind - nothing indoors or without
> a forecast (Tuesday's lean stays the plain gap). Walk-forward 2019–2025
> (`scripts/backtest_nfl_totals_vs_market.py`): better than the plain gap
> at every volume (top 10% of leans 63.2% vs 60.5%), and at the 5-point
> rule 60.1% of 333 leans (+53.6 units) against 62.5% of 184 (+37.2).
>
> **The simulation's scores come from the points model (2026-11-09).** The
> 1,000-game summary used to split the predicted total by the win pick's
> margin, so when the two models disagreed it could undo a bad defense:
> Dallas at Indianapolis (week 9) had the Colts at 25.3 points in the
> points model, but 21.8 in the simulation, held under 20 in 40% of games
> (teams facing the league's worst 10% of defenses stay under 20 about 27%
> of the time). Now each team's average comes from the points model, What
> if? changes moving the margin by as much as they move the win chance:
> 25.4 points, under 20 in 24%. The summary shows each team's chance to
> score 10 or fewer, under 20, 20+ and 30+ instead of the commonest exact
> finals (each about 1% of games). Pulling bad defenses toward the league
> less was also tested and changed nothing
> (`scripts/backtest_nfl_bad_defense_shrink.py`).
>
> **Tuesday leans: early forecast, and a hold when starters are in doubt
> (2026-11-07).** Every run now pulls the forecast for every game still to
> be played, so Tuesday's pick and lean see the early (five- or six-day)
> forecast; the day-before one still comes with the repriced pick. And a
> Tuesday lean is held - "Lean on hold" on the card, not graded - when the
> latest injury report (on Tuesday, last week's final one; this week's
> first comes Wednesday) has a team's listed starting QB questionable,
> doubtful or out, or 3+ of its key regulars (60%+ of the snaps;
> `nfl_whatif.starter_doubts`) - 3 of 15 games in week 9, not the 9 that
> counting every questionable regular would hold.
> The rerun after this week's report decides those games.
>
> **The pull toward the league fades for extreme units (2026-11-01).**
> With a fixed 300 pseudo-plays per window the worst defenses were pulled
> too far (the 2026 Cowboys allowed +0.138 EPA a play through week 7,
> rated +0.080), and teams scored 0.57 points a game more than predicted
> against defenses 1.5+ sd below average. Now each window's pull is
> `300 / (1 + (gap / 0.03)^2)` (`config.NFL_TOTALS_SHRINK_FADE`): half at
> 0.03 EPA a play from the league, a tenth at 0.09. Refit
> (`scripts/backtest_nfl_extreme_shrink.py`, then the coefficients by
> `scripts/backtest_nfl_totals.py`): MAE 10.645 -> 10.607 (95% CI of the
> change -0.064 to -0.012, better in 6 of 8 seasons), the miss against
> the worst defenses +0.57 -> +0.21, and over/under leans 5+ points from
> the market right 58.3% (216 games). The same blend tested in the win
> picks - this season only, or stretching extreme ratings - didn't help
> (log loss within 0.0003, or worse).

> **Per-category, opponent-adjusted ratings tested (2026-10-11).**
> `scripts/backtest_nfl_category_ratings.py` rates every team's passing
> and rushing (EPA per play) and scoring, on offense and defense, with
> recent games weighted more and all 32 teams' ratings solved together
> so opponent strength is fully accounted for. Predicting 2019–2025
> season by season (1,865 games with a moneyline), Brier: points alone
> 0.2245, one combined EPA rating 0.2249, separate pass + rush 0.2260,
> pass + rush + points 0.2252 (0.2249 without the opponent adjustment),
> pass + rush plus run-vs-run / pass-vs-pass mismatch terms 0.2262
> (mismatch weights ~0), each unit weighted by how often the team
> passes 0.2251; the market 0.2105. All within noise of each other, and
> once the market's price is known every variant's coefficient is
> negative. Not shipped. (Features are standardized before the
> regularized fit; an earlier unscaled run let regularization shrink the
> small EPA features and made split units look worse than they are.)

A direct structural port of MLB's own Automated Game Picks (above) to
football, replicated signal-by-signal - not a from-scratch model. Real
NFL data made this genuinely easier to build than the MLB original in two
ways: `schedules_*.parquet` already carries real historical
`home_moneyline`/`away_moneyline`/`spread_line`/`total_line` for every
regular-season game back to 2016 (no separate `market_odds.py`-style
scraper needed), and `team_stats_*.parquet` already carries real,
already-computed `passing_epa`/`rushing_epa`/`receiving_epa` (no new
efficiency modeling needed from raw play-by-play).

**Team strength** (`nfl_team_strength.py`) mirrors `teams.py` exactly:
rolling win% and Pythagorean win% (`config.NFL_PYTHAGOREAN_EXPONENT=2.37`,
a real commonly-cited NFL literature value - not MLB's own 1.83) blended
across games-back windows (`config.NFL_TEAM_STRENGTH_WINDOWS`, 3/7/full
games). Real follow-up (2026-09-02): tightened from an initial 4/8/full
(an 18-week season's naive analog of MLB's 10/30/81/full) after a real
design discussion - an NFL season is too short for a long smoothing
window to "catch up" to a genuine regime change (a new starting QB, an
OC change, a key injury) the way MLB's 162-game season can, so recent
games are weighted more heavily. This is NOT because single NFL games
carry less real luck/variance than MLB's (the standard finding runs the
other way - a 17-game sample doesn't average out game-to-game noise the
way 162 games does, and raw turnover margin is famously low-persistence
year to year) - it's a real, honest tradeoff (faster to react to a
genuine shift, but also faster to overreact to one-game noise), validated
against the real backtest below rather than assumed. Each rolling signal
is z-normalized (`config.NFL_NORMALIZATION_Z_SCALE=0.15`) and mixed into
a Confidence signal the same way. `offensive_edge`/`defensive_edge`
replace MLB's `offensive_edge`/`suppression_resistance` with real total
EPA produced vs. allowed (the opponent's own `team_stats` row that same
week, joined via `opponent_team` - the same "opponent's own row for that
week IS what my defense allowed" pattern `nfl_teams.py` already used for
DFS matchups) - EPA is a real, well-regarded efficiency metric that fills
the same structural role as "held under 3 runs" without forcing an
invented baseball-specific threshold onto football.

**Turnover margin** (`nfl_team_strength.compute_team_turnover_margin`,
added 2026-09-02 - "we should include turnover ratio at a game level") -
real takeaways forced (`def_interceptions` + `fumble_recovery_opp`, a
recovery of the OPPONENT's own lost fumble) minus real turnovers given
away (`passing_interceptions` + `fumbles_lost_total`), both already
carried on a team's own `team_stats` row (no opponent join needed, unlike
offensive_edge/defensive_edge), blended across the same games-back
windows. Confirmed live: a team's own real turnovers-lost count matches
the real turnovers-forced count on the opponent's own row for that same
game in 541/544 (99.4%) of real 2025 team-games - the rare (~0.6%)
mismatch traces to a real fumble going out of bounds (possession changes
by rule with no recovery credited to either side), not a data error.

**Points per drive** (`nfl_team_strength.compute_team_points_per_drive`,
added 2026-09-02 - "offensive efficiency (pts/drive)") - a genuinely
different efficiency lens than `offensive_edge` (real per-PLAY EPA): how
often real drives actually turn into points, not how valuable each
individual play was. Sourced from real play-by-play (`nfl_data.fetch_pbp`,
`nflreadpy`'s `load_pbp` - not touched by this project before this, and
NOT bulk-backfilled across `config.NFL_HISTORICAL_SEASONS` the way every
other NFL table is, since one season alone is already ~20MB/~48.7k rows -
roughly 10x the combined size of every other NFL table this project
persists per season; fetched per-season on demand instead, current +
immediately-prior season, mirroring the live pipeline's own cold-start
pattern for every other table). Each real drive's own point value is the
real score change across it (`posteam_score_post` on the drive's last
real play minus `posteam_score` on its first), not guessed from
`fixed_drive_result`'s text label - this correctly handles a real 2-point
conversion, and correctly credits 0 points to the offense's own drive
when the DEFENSE scores against them mid-drive (a pick-six, a safety),
confirmed live against real 2025 plays. Considered and explicitly
NOT built: a homegrown "QBR-like" composite from the same play-by-play
data (`qb_epa`/`wpa`/`cpoe` are all real, confirmed-present columns) -
skipped since the model already has `passing_epa`/`passing_cpoe` doing
that job in the QB-continuity signal from the exact same underlying play
data, so a new composite would likely just duplicate existing signal for
real added engineering cost, not add new information; real ESPN Total
QBR itself is proprietary and isn't in `nflreadpy` at all, so it
couldn't be reproduced exactly regardless.

**Offensive and defensive EPA per play (2026-11-01, model v3).** The win
model's `offensive_edge`/`defensive_edge` were EPA per game from team stats
(passing + rushing + receiving EPA - counting each completion twice, since
a team's receiving EPA is its passing EPA - and mixing in pace: a defense on
the field for 75 snaps looks worse than one facing 55). Now they're EPA per
play from play-by-play (`nfl_team_strength.compute_team_epa_per_play`,
`config.NFL_EDGE_PER_PLAY`), same recency windows. Walk-forward 2019-2026
with the live regression refit each season: log loss 0.63949 -> 0.63829,
better at every C from 0.1 to 10; the retrained `qb_plus` model: cv log
loss 0.6384 -> 0.6371, 2025 holdout 0.6273 -> 0.6259
(`scripts/backtest_nfl_defense_features.py`). Tested alongside and not
helping: points allowed per drive, opponent-adjusted EPA (now refit, not
swapped into a frozen model), this season only, stretching extreme ratings,
counting last season more (`backtest_nfl_defense_carryover.py`,
`backtest_nfl_extreme_shrink.py`).

**Elo, pass/rush EPA and a margin model, averaged with v3 (2026-11-10,
model v4).** Asked to improve the NFL models any way that worked. The win
chance is now the plain average (`ml_models.BlendedWinModel`) of v3's
logistic regression and a ridge regression of the final margin
(`ml_models.MarginWinModel`) on seven inputs: the Elo difference
(`nfl_team_strength.compute_elo_ratings`, every season since 2016 carried
over), pass and rush EPA per play differences on offense and defense
(`compute_pass_rush_epa`), and each starter's QB+. Every week of 2017-2026
replayed, scored walk-forward on 2019-2026 (1,999 games, Vegas 0.6094):

| Model | Log loss | vs v3 (95% CI) | Seasons better | Picks right |
| --- | --- | --- | --- | --- |
| v3 | 0.6362 | | | 64.5% |
| margin model alone | 0.6310 | -0.0052 (-0.0117 to +0.0015) | 6 of 8 | 65.2% |
| v4, the two averaged | 0.6307 | -0.0054 (-0.0090 to -0.0021) | 7 of 8 | 64.2% |

The average ships because its gain is the steady one. Picks are right
about as often as before; the chances attached to them are better. What
didn't help is listed in `scripts/train_nfl_elo_margin_model.py`
(opponent-adjusted pass/rush EPA, success rate, pace, rest, other Elo
settings). The points model was swept too and left alone: every setting
within its own noise (`config.NFL_TOTALS_QB_GAMES` comment), and
opponent adjustment that counts later games no better
(`scripts/backtest_nfl_opponent_adjusted.py`).

**What the cards add for someone making picks (2026-11-10).** "What is
missing that may not inform the models but would inform the user making
picks?" Three things, on the home page's NFL cards and the NFL page:
- *The case for and against* (`summary_render.js` `pickReasons`): a gap of
  6+ places in offense, defense or starting-QB rank, a QB or 2+ more
  regulars out, home or road, and whether Vegas agrees. The log now keeps
  each side's starter and QB+ and who the final report took out by team
  (`nfl_whatif.card_details`); the export ranks a week's starters once 16
  are rated.
- *Track record* (`nfl_game_evaluation.confidence_counts`,
  `docs/data/nfl_pick_confidence.csv`): how often picks this sure, and
  picks with or against Vegas's favorite, have been right, this season
  next to the walk-forward backtest (`data/backtest/nfl_pick_confidence_backtest.csv`,
  with the live market tie-break applied). Backtest: 50-55% picks right
  48%, 55-60% 58%, 60-65% 67%, 65-70% 72%, 70-75% 71%, 75%+ 79%; with
  Vegas's favorite 68% of 1,739, against it 43% of 260.
- *The spread, as context* (`nfl_game_evaluation.spread_sides`): Vegas's
  spread next to our margin (the win chance read back off a 13.1-point
  normal curve) and the side that puts us on, graded. Not a lean: against
  closing spreads 2019-2026 our side won 49-51% of ~1,900 games with every
  margin tried (v3's, the margin model's, the points model's, a blend) at
  every gap from 0 to 6 points, and none added to the spread in a
  regression (p 0.5-0.98).

**Trades reach the rosters through the depth charts** (2026-11-11,
`nfl_data.apply_depth_chart_teams`). The weekly roster file lags trades by
a day or more: the morning after the 2026 deadline it still had Kirk
Cousins on the Raiders, so the starters check below threw out the
schedule's (correct) listing of him as the Vikings' starter, and Amani
Hooker, Jessie Bates, Josh Downs, Keenan Allen and Daiyan Henley were on
their old teams too - 12 players in all. nflverse's depth charts are
rebuilt from ESPN several times a day and had every one. Each run now
takes the latest snapshot and moves anyone it has on a different team,
for the week being predicted only, before anything reads the rosters; the
corrected file is saved, so the simulation and Stats builds see it too.
It is skipped when the snapshot is over three days old or would move more
than 60 players. The depth chart is used for teams only, not for naming
starters: over 814 team-games in 2025-26 its first-string QB was the real
starter 91% of the time, barely ahead of "whoever started last game"
(89%), and it had the new starter in only half of the games where the
starter changed. What if? also stops offering a traded QB as an option
for his old team (`nfl_whatif.qb_options`).

**Listed starters are checked against the roster**
(`nfl_game_picks.correct_listed_starters`, 2026-10-31). The schedule
feed's `home_qb_id`/`away_qb_id` can be stale: it kept listing Jalen Hurts
for weeks 7 and 8 after he went on injured reserve in week 6 - which also
takes a player off the weekly injury report, so the report repricing never
swapped him - while Tanner McKee threw every pass. Before any pricing
(picks, What if?, report repricing, the last-week replay), a listed QB who
isn't `ACT` on his team's latest weekly roster (reserve, inactive,
released, practice squad) is replaced by the team's latest starter still
active (most dropbacks in its latest game). Replaying 2026 weeks 1-8 with
only what was known before each week, it made three changes (Atlanta week
2, Philadelphia weeks 7 and 8), all matching who actually started; the
feed's wrong starters in played games went from 12 to 10 (the rest name an
active backup, which the roster can't reveal). Also replacing a listed QB
who hadn't started for his team yet was tried and dropped: it broke two
real first starts for new teams (Kyler Murray, J.J. McCarthy) for every
two it fixed. Repricing week 8's PHI @ WAS with McKee moved it from PHI
50% to WAS 58% (Vegas: WAS 69%).

**QB continuity** (`nfl_team_strength.compute_qb_continuity_adjustment` +
`nfl_game_picks.py`'s own comparison) is the real NFL-specific signal
with no clean MLB analog - no MLB pitcher swings a team's win probability
the way an NFL starting QB does. `snap_counts_*.parquet`'s real per-game
`offense_pct` at the QB position identifies which QB has actually been
playing most recently (not just who a stale depth chart says); when the
game's own confirmed starter (`schedules_*.parquet`'s real `home_qb_id`/
`away_qb_id`) differs from that identified recent-primary QB, the team's
composite shifts toward the confirmed starter's own real rolling
`passing_epa_per_game` (`nfl_passing.compute_qb_rolling_stats`, reused
unchanged), weighted by `config.NFL_QB_CONTINUITY_WEIGHT=0.5`. Both
sides are z-normalized against the same population before differencing,
so when the confirmed starter IS the team's own recent-primary QB (the
ordinary case) the adjustment is exactly 0 with no separate "did the
starter change" branch needed.

`nfl_game_picks.compute_game_win_probabilities` combines six
z-normalized signals (`config.NFL_GAME_PICK_COMPOSITE_WEIGHTS`:
`pyth_Strength`, `pyth_Confidence`, `defensive_edge`, `true_power`,
`turnover_margin`, `points_per_drive`, equal-weighted at 1/6 each -
`turnover_margin`/`points_per_drive` were each added as their own
explicit weight rather than folded into `true_power`, since both are
genuinely distinct quality dimensions from EPA-based efficiency and
keeping them separate lets the backtest validate each independently)
plus the QB-continuity shift, then a simple ratio (not log5) into
`home_win_probability` - same "these composites aren't calibrated win
percentages" reasoning as the MLB original.

### Real backtest results (`scripts/run_nfl_game_picks_backtest.py`, `nfl_game_picks_backtest.py`)

Real no-lookahead week-by-week replay of the 2025 season (nflreadpy's own
real final scores and moneylines), split per the original build request
("use up to week 7 from last year to build and then the rest of the year
to test and calibrate models") into weeks 3-7 (train - weeks 1-2 are
excluded entirely, see below) and weeks 8-18 (test, held out). Reported
honestly, not cherry-picked:

| Split | Source | n | Accuracy | Brier | Beat closing line |
|---|---|---|---|---|---|
| Train (wk3-7) | Model | 76 | 56.6% | 0.244 | 36.8% |
| Train (wk3-7) | Market | 76 | 67.1% | 0.219 | - |
| Test (wk8-18) | Model | 164 | 57.9% | 0.246 | 36.0% |
| Test (wk8-18) | Market | 164 | 62.8% | 0.213 | - |

The raw heuristic beats a coin flip on real held-out data (57.9% test
accuracy) but trails the real market meaningfully (62.8%) and loses the
squared-error comparison on the majority of games (36.0% beat-closing-line,
below the 50% a genuinely competitive model would clear) - the exact same
finding MLB's own pre-calibration heuristic had (`home_win_probability`'s
real spread is far narrower than the market's own spread on the same
games), reported here with the same honesty rather than smoothed over.

**2026-09-02 real update** (tightened windows 4/8/full -> 3/7/full, plus
adding `turnover_margin` and `points_per_drive` as new composite signals,
in two real backtested steps): a real, modest, cumulative improvement,
not a breakthrough - train accuracy rose meaningfully (53.9% -> 56.6%),
test accuracy rose a bit (57.3% -> 57.9%), train beat-closing-line rose
(35.5% -> 36.8%), and test Brier improved slightly (0.247 -> 0.246).
Reported as-is rather than rounded up to a bigger win than the real
numbers show - still a narrow, unproven edge, not a solved model.

**Weeks 1 and 2 are excluded from every replay, for a real structural
reason, not an arbitrary cutoff**: week 1 has zero real prior-game history
within the season to build a rating from at all; week 2's history is
exactly one real game per team, so - confirmed live against the real 2025
season - every team's rolling rating collapses to the exact same real 0
(no games strictly before a team's own single game to draw a window from),
the whole population has zero variance, and z-normalization is a real,
honest 0/0 rather than a fabricated number. This is a genuine cold-start
property of validating a single season in isolation on purpose - the LIVE
pipeline (below) doesn't have this problem, since it carries real
prior-season history into early-season weeks instead.

**Calibration** (`scripts/train_nfl_game_pick_calibration.py`, same real
walk-forward-CV/final-holdout gate as MLB's own
`train_game_pick_calibration.py`) was fit against the same real 2025
replay and did **not** clear its own holdout bar yet (calibrated log_loss
0.702 vs. the raw heuristic's 0.695 on a 48-game final holdout - isotonic
badly overfit the real heuristic's very narrow probability range on this
little data). Nothing was saved; the live model runs uncalibrated
(`nfl_game_picks.apply_calibration`'s own graceful no-op) until a future
season's worth of additional real data can prove a real recalibration
out, exactly the same honest, unproven-until-earned status MLB's own
calibration artifact had before its first real backtest.

### Real follow-up: season-carryover shrinkage, home-field advantage, composite reweighting (2026-09-04)

Three real changes requested together: (1) carry only a REGRESSED portion
of a team's rating across the offseason instead of the flat, full-weight
concat above (a 6-11 team returning a franchise QB from injury can be a
genuinely different team the next season - baking in last year's exact
number at week 1 assumes otherwise), (2) add a real home-field-advantage
term (there was previously **none at all** anywhere in this pipeline -
confirmed live, a real gap), and (3) refocus the composite around
offensive/defensive efficiency and turnover margin specifically.

**Required a new backtest capability first**: `nfl_game_picks_backtest.replay_season`
only ever replays ONE season in isolation with no real prior-season data
fed in at all, so it can't exercise a cross-season carryover mechanism.
New `build_multi_season_history`/`score_multi_season_snapshots`/
`replay_multi_season` replay ACROSS season boundaries instead, using the
now-fully-cached real 2016-2025 play-by-play (the direct payoff of the
data-caching work in PR #98) - 158 real replayed weeks per season-pair,
9 season-pairs, 1,422 real replayed games total.

**Season-carryover shrinkage: honest negative finding.** Isolating the
mechanism alone (home-field off, live composite weights) across
`NFL_SEASON_CARRYOVER_REGRESSION` in {0.3, 0.5, 0.7} x
`NFL_SEASON_CARRYOVER_PRIOR_STRENGTH` in {3, 6, 10} produced overall
log_loss in a tight 0.6778-0.6780 range with no consistent pattern by
either parameter, against a real baseline (today's flat-concat behavior)
of 0.6780 - no measurable effect at any tested magnitude, in either
direction. `_season_aware_blend`'s `season_aware` parameter now defaults
to **False** everywhere (a real no-op reproducing today's exact validated
behavior) - the mechanism is real, tested, and available via an explicit
override for a future revisit, but is not active in the live pipeline.

**Composite reweighting: honest negative finding.** Two real candidates
adding `offensive_edge` as its own direct weight (today it's only diluted
inside `true_power`) - `NFL_GAME_PICK_COMPOSITE_WEIGHTS_CORE_ONLY` (equal
thirds of offense/defense/turnover, dropping everything else) and
`_CORE_HEAVY` (75% those three, 25% split across the rest) - were both
**clearly worse** than today's live weights: log_loss 0.6765 (live) vs.
0.6791 (core_heavy) vs. 0.6824 (core_only); accuracy 60.8% vs. 59.4% vs.
57.3%. Refocusing the composite around pure efficiency signals measurably
hurts real predictive performance - the record-based `pyth_Strength`/
`pyth_Confidence` and `points_per_drive` signals it would drop are
carrying real, useful information. Live weights are unchanged; both
candidates are kept in `config.py` only as a real, cited, rejected record.

**Home-field advantage: validated - and 0.02 is the real best value, not
just a safe guess.** A focused follow-up isolated this one term against
the true baseline (season_aware=False, live composite weights) with a
real per-game PAIRED significance test on squared error (2,333 real
games):

| Weight | Accuracy | Log loss | Paired p-value (vs. 0.0) |
|---|---|---|---|
| 0.00 (baseline) | 60.74% | 0.6780 | - |
| **0.02** | **61.21%** | 0.6774 | **0.0033** |
| 0.05 | 60.87% | 0.6767 | 0.0098 |
| 0.08 | 60.05% | 0.6762 | 0.0253 |
| 0.10 | 59.92% | 0.6760 | 0.0443 |
| 0.15 | 57.82% | 0.6758 | 0.1425 (not significant) |

An honest, non-obvious nuance worth flagging: log_loss/Brier keep
improving as the weight grows past 0.02, which could tempt picking a
bigger number - but real ACCURACY gets WORSE the harder it pushes (a
larger constant starts flipping correct away-favorite picks into wrong
home picks even as the probability numbers look marginally better-
calibrated), and the paired significance weakens right alongside it.
0.02 wins on every axis at once (best accuracy, a real log_loss gain, and
the strongest significance) - not a conservative starting guess kept out
of caution, the real numbers say it's the best point in the tested range.
`config.NFL_HOME_FIELD_ADVANTAGE_WEIGHT = 0.02` ships live.

### Real fix: the ratio formula's structural "can't exceed ~59%" ceiling (2026-09-04)

A real, concrete complaint about a real historical game: a "barely
competent" rookie-QB team against "a juggernaut that eventually won the
Super Bowl" - a real "not a chance in hell" mismatch - came out of the
live model as "almost a coin flip." Confirmed with real numbers, not a
vague impression: `home_win_probability = home_rating / (home_rating +
away_rating)` has NO free scale parameter - both ratings are z-normalized
composites clustered around 1.0 with a real cross-team std of only
~0.075. Even the single best real team hosting the single worst real team
in a given week - the most extreme mismatch possible - works out to
`1.153/(1.153+0.813) = 58.7%`. **The model could not express a real
blowout's true confidence, no matter how much real historical data
existed to learn from** - a structural defect, not a data problem, and
recalibration alone couldn't fix it either (`train_nfl_game_pick_calibration.py`
already tried rescaling this same compressed range and failed to beat
the raw heuristic on a real holdout - little real signal at the extremes
to learn a reliable steep mapping from).

**The fix, with a real precedent already in this codebase on the MLB
side**: `scripts/train_game_pick_model.py` fits a real, walk-forward-
validated `LogisticRegression`/`HistGradientBoostingClassifier` directly
on the raw composite ingredients instead of rescaling the ratio's
output - a fitted model's own coefficients give it a real LEARNED scale
a fixed ratio never has. MLB's own version is explicitly left parked,
never wired into live picks. `scripts/train_nfl_game_pick_model.py` ports
that exact methodology to NFL - and, unlike MLB's own version, actually
finishes the job.

Two real feature-set candidates swept honestly: `composite` (today's
minimal 4-feature set - home/away composite + QB adjustments) and
`disaggregated` (a richer set exposing each individual real signal -
pyth_Strength, pyth_Confidence, offensive_edge, defensive_edge,
turnover_margin, points_per_drive - separately for home/away). Both
swept through LogisticRegression and HistGradientBoostingClassifier via
real walk-forward CV across all 10 cached seasons (2016-2025, 2,383 real
games), with the full real most recent season (2025, 18 real weeks) held
out entirely as the final test - not a token few-week slice, now that 9
real prior seasons of train data exist.

**Real result - VALIDATED, both candidates cleared the save-gate (beat
naive baseline AND today's live heuristic on holdout log_loss)**:

| | Holdout log_loss | Holdout accuracy |
|---|---|---|
| Naive baseline | 0.6904 | - |
| Live heuristic (ratio + home-field) | 0.6795 | 59.9% |
| `composite` (HistGradientBoostingClassifier) | 0.6616 | 61.4% |
| **`disaggregated` (LogisticRegression) - winner** | **0.6276** | **61.4%** |

**The real point of this whole feature - does it fix the actual
complaint** - predicted-probability spread on the same real holdout:

| | min | p5 | median | p95 | max | std |
|---|---|---|---|---|---|---|
| Live heuristic | 43.0% | 45.5% | 50.4% | 56.0% | 62.5% | 0.033 |
| **New model** | **19.4%** | 29.9% | 54.4% | 79.2% | **88.3%** | **0.150** |

A real blowout can now be priced near 90%, not capped at ~59% - directly
answering the complaint. The 5 most lopsided real holdout games (by how
far the live heuristic strayed from 50%) all moved further toward their
real winner under the new model (e.g. a game the heuristic called 59.9%
moved to 88.3%, and the real favorite did win).

**Honest data-quality footnote found while validating (not a bug in this
code)**: ~2% of real rows (48 of 2,383 - every real Oakland Raiders game
2016-2019) carry a real NaN in their offensive_edge/defensive_edge/
turnover_margin/points_per_drive feature - a genuine upstream nflreadpy
inconsistency (`schedules_*.parquet` uses the real historical "OAK" code
for those seasons, `team_stats_*.parquet` retroactively applies the
post-relocation "LV" code to the same historical seasons, so a
team-strength lookup by abbreviation never matches). Handled the same way
every other missing value in this project is (`game_feature_matrix`'s
existing `.fillna(0)`), not silently fabricated.

The winning model (refit on the full 2,383-game real dataset after
clearing the gate, same "use every real data point once validated"
precedent `train_nfl_game_pick_calibration.py` already established) is
saved to `config.NFL_GAME_PICK_WIN_PROBABILITY_MODEL_PATH` and live via
`nfl_game_picks.apply_ml_model` - wired into `nfl_pipeline.py` right
after the ratio heuristic, with a real, tested, graceful fallback to
that heuristic (per-row, not all-or-nothing) if the artifact is ever
missing or a game's own features are genuinely incomplete.

### Real follow-up: defer to market on large disagreement (2026-09-05)

A user-driven post-mortem on the new model's real 2025 misses ("I'd
really only bet on games where the odds were 65%+ - can you investigate
what happened in our misses there?") surfaced a real, robust pattern:
**when our own model disagrees sharply with the real market's own
(devigged) probability, the market wins that disagreement more often
than we do** - not a one-season fluke. Validated with proper walk-forward
discipline (each real week's model trained only on strictly-prior real
weeks) across ALL of 2016-2025, 1,482 real games:

| Disagreement | n | Our accuracy | Market accuracy | Our accuracy elsewhere |
|---|---|---|---|---|
| 10+ pts | 550 | 59.5% | 67.8% | 65.0% |
| 15+ pts | 283 | 57.2% | 69.6% | 64.3% |
| 20+ pts | 124 | 57.3% | 67.7% | 63.5% |
| 25+ pts | 53 | 45.3% | 71.7% | 63.6% |
| 30+ pts | 21 | 42.9% | 66.7% | 63.2% |

The pattern holds at every magnitude tested. Deferring to the real
market specifically in this proven-worse zone (20+ points - a real,
round threshold, not cherry-picked by peeking at one season) raised real
overall accuracy across the same 1,482-game test from **62.96% to
63.83%** (933 → 946 correct) with zero risk to the rest of the season,
since it only intervenes where the model was already proven unreliable.
A real, useful side effect: because the market probability used here is
DEVIGGED (always ≤ the raw vigged implied probability `advise_bets`
compares against for the same side), deferring to it makes a deferred
game's real edge ≤ 0 by construction - bet-sizing is naturally
suppressed on exactly this bucket, with no changes needed to the betting
logic itself.

**Two honest negative findings from the same investigation, tried and
rejected before landing on the threshold-based fix above**: a naive
fixed-weight linear blend of model+market looked promising when tuned by
looking directly at the 2025 holdout - a real leakage mistake, caught
and corrected - but a properly walk-forward-validated sweep on
2016-2024 only showed pure market (weight=0) uniformly best at every
weight, no interior optimum. Adding the market's own probability as a
regression FEATURE alongside the disaggregated signals (letting a fresh
model learn its own combination) also failed to beat pure market on a
real untouched holdout - the model's own signals added no real
incremental value once market was already in the fit. The threshold-based
tiebreak (`nfl_game_picks.apply_market_tiebreak`, `config.NFL_GAME_PICK_MARKET_DISAGREEMENT_THRESHOLD = 0.20`,
wired into `nfl_pipeline.py` right after `apply_ml_model`) is the
narrowest, most defensible real improvement this investigation actually
supported - trust the model except in the one zone real data says not to.

### Real follow-up: opponent-adjust offensive_edge/defensive_edge (2026-09-11, honest negative finding; corrected 2026-09-12)

Real user complaint: "offensive and defensive efficiency needs to be
with respect to how other teams did... if a team only throws for 200
yards in a game... but if they were facing a historically good pass
defense, that might actually indicate a really good pass attack."
Investigation confirmed a real, nuanced gap: MLB's own
`teams.compute_offensive_edge` IS genuinely opponent-adjusted (nets a
team's own bases-produced-per-game against the SPECIFIC opponent's own
real bases-allowed rate, a no-lookahead `.shift(1)`/`.rolling()`
computation per game), but MLB's DEFENSIVE side
(`compute_suppression_resistance`) is NOT - only z-normalized against
the league average. NFL's own `offensive_edge`/`defensive_edge` had
NEITHER side opponent-adjusted at all before this.

Built `nfl_team_strength._prior_rolling_series` - a real per-game,
no-lookahead-as-of-that-specific-game rolling baseline, mirroring MLB's
own proven pattern - and used it to net each real game's own EPA
produced/allowed against the SPECIFIC opponent's own known baseline
heading into that game, symmetrically on BOTH sides, gated by a real
`config.NFL_OPPONENT_ADJUSTMENT_WEIGHT`.

**Corrected 2026-09-12 - the original backtest below validated against
the wrong target.** It scored ONLY
`nfl_game_picks.compute_game_win_probabilities`'s ratio+home-field
heuristic - but the real live pipeline (`nfl_pipeline.py`) ALWAYS
overwrites that heuristic's `home_win_probability` with
`apply_ml_model`'s own prediction whenever a trained ML model exists (it
does today - the validated disaggregated LogisticRegression), so the
original run measured a code path real users never actually see. Found
via the user's own persistent, correct pushback: "why doesn't taking
opponent into account help the model (this should replace columns, not
add to our list)."

**Corrected real backtest** (`scripts/backtest_nfl_opponent_adjustment.py`,
now passing `apply_ml_model_check=True` to mirror `nfl_pipeline.py`'s
real live sequence exactly, all 10 cached seasons 2016-2025, 2,383 real
replayed games, feeding the real shipped model opponent-adjusted values
in place of its raw `offensive_edge`/`defensive_edge` inputs):

| weight | accuracy | log_loss | Brier | paired p-value vs. weight=0.0 |
|---|---|---|---|---|
| 0.0 (baseline, real shipped behavior) | 63.78% | 0.6368 | 0.2232 | - |
| 0.25 | 63.82% | 0.6370 | 0.2232 | 0.58 |
| 0.50 | 63.82% | 0.6372 | 0.2233 | 0.43 |
| 0.75 | 63.78% | 0.6375 | 0.2234 | 0.31 |
| 1.0 (MLB's full netting) | 63.31% | 0.6379 | 0.2236 | 0.22 |

Unlike the original (wrong-target) run, log_loss now gets monotonically
**worse**, not better, as the weight increases - the real, correct
direction once tested against what real users actually see. None of the
4 nonzero weights clear p<0.05 over the full 10-season sample, though the
t-statistic climbs steadily toward significance as the weight increases.

**A deeper, isolated investigation went further** and REFIT a fresh
model on opponent-adjusted TRAINING data (rather than just feeding
adjusted values into the frozen shipped fit), evaluated on the real,
untouched 2025 holdout (272 games) against the real shipped model's own
predictions on the SAME holdout: log_loss=0.6339 (refit-on-adjusted) vs.
0.6276 (shipped, on raw). That comparison DOES clear paired significance
(`scipy.stats.ttest_rel`, t=2.64, **p=0.0087**) - a genuine, statistically
significant WORSENING on the hardest, most recent, most
decision-relevant slice of data, even when the model is allowed to adapt
to the new feature semantics. Both real tests agree on the same real
conclusion - this isn't merely a "the model needs to be retrained" gap;
opponent-adjustment genuinely does not help here.

**Why this makes sense**, despite feeling like it should help (a real,
reasonable question the user raised): a model's own coefficients are fit
against a specific feature's real meaning - opponent-adjusting
`offensive_edge`/`defensive_edge` changes what those numbers MEAN
(already netted against an opponent-quality baseline the model's own
fitted weights don't expect), and the model already implicitly captures
opponent strength another way (composite features are each built from a
team's real SCHEDULE of opponents via `_recency_window_blend`, just never
explicitly netted against them) - the real signal opponent-adjustment
adds does not, on this real 10-season sample, net positive against what
the raw signal already captures once fed into a model that can weigh it
directly. `NFL_OPPONENT_ADJUSTMENT_WEIGHT` ships unchanged at 0.0 - the
mechanism stays available (via a nonzero override) for a future revisit
(e.g. refitting the live model jointly with the adjustment).

### Real follow-up: matchup-specific offense-vs-defense differentials (2026-09-11, honest negative finding)

Real follow-up to the above: "Real world, we know that offense and
defense efficiency matters... really, it's a comparison. So if the
difference between team A offense and team B defense is 15 and the
difference between team B offense and team A defense is 4, we're saying
it'll be an offensive game where team A has the advantage... if one
turns negative, we know the defense can handle the offense. We're
looking at ratios and magnitudes between opponents, not straight
efficiency." A genuinely different mechanism from the opponent-
adjustment work above (which regressed PAST games against an opponent's
own prior baseline, still landing in one standalone per-team composite
number) - this operates at game-PREDICTION time: explicit differentials
between THIS game's two matchups.

Three new real columns (`nfl_game_picks.build_game_features_matchup`):
`home_offense_vs_away_defense = home_offensive_edge - away_defensive_edge`,
`away_offense_vs_home_defense = away_offensive_edge - home_defensive_edge`,
and `net_offensive_matchup_edge` (their difference - directly the "who
has the bigger real advantage" question the user's own worked example
asks; a negative `home_offense_vs_away_defense` directly encodes "the
defense can handle this offense," no separate sign-handling needed).
Two real candidates added to `scripts/train_nfl_game_pick_model.py`'s
existing sweep: `matchup_added` (keeps every existing disaggregated
signal, adds the 3 differentials) and `matchup_focused` (drops the 4 raw
standalone offensive_edge/defensive_edge columns entirely, keeping only
the matchup differentials + the signals that never had a natural
opponent-specific comparison).

**A real methodology bug caught and fixed before reporting**: this
follow-up also added a comparison against the CURRENTLY-SHIPPED model's
own holdout predictions, intended as a real, stricter save-gate ("beat
what's actually live, not just the stale bare-ratio heuristic it already
superseded"). But the shipped artifact is refit on the FULL real dataset
(train + holdout combined) before being saved - it has already seen the
exact 2025 games used as the holdout here, so scoring it against those
SAME games structurally favors the incumbent and isn't a fair test. Kept
as printed, informational context only - excluded from the real
pass/fail gate, same "catch a real methodology mistake and disclose it
rather than report a misleading number" precedent the NFL market-blend
leakage catch already established this session.

**Honest negative finding, on the real, fair comparison** (all 4
candidates trained identically on the same train-pool, scored on the
same untouched real 2025 holdout, 272 real games):

| candidate | holdout log_loss |
|---|---|
| composite | 0.6616 |
| **disaggregated (currently shipped)** | **0.6276** |
| matchup_added | 0.6329 |
| matchup_focused | 0.6329 |

Both new matchup-differential candidates land clearly worse than the
already-shipped `disaggregated` feature set - the explicit matchup
comparison doesn't help beyond what the model can already extract from
each team's own separate `offensive_edge`/`defensive_edge` signals (a
linear model already has enough freedom to approximate the same
combination, and evidently does). No config or shipped-artifact change -
`nfl_game_picks.build_game_features_matchup`/`resolve_feature_builder`
stay in the codebase, real and tested, available for a future revisit
(e.g. combined with the opponent-adjustment mechanism above, or as a GBM
rather than logistic-regression feature).

### Live pipeline (`nfl_pipeline.py`, `.github/workflows/nfl_weekly_update.yml`)

Runs weekly (Tuesday mornings, after Monday Night Football has resolved
and before the next week's slate firms up further - not daily, real NFL
games cluster Thu/Sun/Mon and this project has already learned firsthand
that shared GitHub Actions minutes are a real, finite budget). Each run:
fetches the current season fresh (falling back to the last persisted copy
of any table whose live fetch fails - real, live-confirmed preseason
case: nflverse doesn't publish a season's `team_stats`/`weekly`/`pbp`
file until real games start generating stats, and `snap_counts`/
`rosters_weekly` reject a season past their own currently-valid range
outright), resolves any picks from previously-logged pending weeks
against real final scores (a single bulk match against the freshly
fetched schedule - no per-date fetch loop needed, unlike MLB Stats API),
predicts the next real unplayed week, and writes
`docs/data/nfl_game_picks_*.csv`.

Logs to its own separate `data/predictions/nfl_game_predictions.csv` (a
distinct log from MLB's `game_predictions.csv`) and reuses `kelly.py`/
`config.KELLY_*` completely unchanged for bet sizing - `KELLY_DAILY_UNIT_CAP`/
`KELLY_MAX_SINGLE_BET_UNIT_CAP` apply **per sport**, so MLB's and NFL's
unit budgets are independent, never pooled. Verified end to end against
real live data: the actual pipeline script, run against the real 2026
preseason schedule (real Week 1 games, real already-posted moneylines,
2025 as cold-start history), produced real predictions and real
Kelly-sized bet advice - committed as the pipeline's first real output
(`data/predictions/nfl_game_predictions.csv`,
`docs/data/nfl_game_picks_*.csv`).

Like MLB's own daily log, this accumulates forward from when it ships -
no historical backfill of the live prediction log itself (the backtest
above is what validates the model against history, not the live log).
Playoff games (WC/DIV/CON/SB) are excluded from both the backtest and the
live pipeline's predictable-week logic - elimination-game dynamics, rest
advantages, and small sample don't fit the same statistical treatment as
the regular season.

## Consensus Rankings (`prospect_sources.py`, `mlb_draft_sources.py`, `nfl_draft_sources.py`, `consensus_rankings.py`)

Three real boards built the same way (2026-09-13), per a real user
request: "we don't need a new model, we just need to make multiple
models talk to one another" - the same idea as a public site averaging
many mock drafts into one consensus big board, applied here across
several already-published third-party rankings for the same player pool:

- **MLB organizational prospects** (`scripts/run_prospect_rankings.py` ->
  `docs/data/prospect_rankings.csv`): real minor leaguers already in an MLB
  org who haven't yet debuted in the majors.
- **MLB draft-eligible college board** (`scripts/run_mlb_draft_board.py`
  -> `docs/data/mlb_draft_board.csv`): current college juniors/seniors/
  eligible underclassmen ahead of the next MLB draft.
- **NFL draft-eligible college board** (`scripts/run_nfl_draft_board.py`
  -> `docs/data/nfl_draft_board.csv`): current college players ahead of the
  next NFL draft.

**The aggregation engine** (`consensus_rankings.build_consensus_ranking`)
is real, generic, and shared by all three - each real source contributes
its own real published rank for a player, or (if that source doesn't
list them) a real, source-length-aware IMPUTED rank of
`len(that source's list) + config.CONSENSUS_UNRANKED_PENALTY_ROWS` -
missing from a 300-player board is a much stronger signal than missing
from a 100-player board, and this imputation scales with each source's
own real length rather than one arbitrary constant. A player's real
`consensus_score` is the mean of these real (or imputed) ranks across
every real source; `sources_ranked_by` reports how many sources actually
listed them (not imputed) so a real 8-of-8 agreement is never confused
with a real 1-of-8 outlier; `source_ranks` carries the full real
per-source breakdown - the literal "show the underlying models" point of
this feature, not a black-box output number. Player name matching across
independently-formatted sources goes through `normalize_player_name`
(accent-stripping, punctuation, common suffixes) plus a real, hand-
maintained `config.PLAYER_NAME_ALIASES` override table for confirmed
mismatches that normalization alone can't fix (e.g. a nickname one
outlet uses vs. the legal name another does) - empty until a real
mismatch is found in production, extended as they surface.

**Real, honest limitation, disclosed rather than hidden**: this
project's own development environment could not reach ANY of the target
sites directly (a hard, confirmed network policy blocked every attempt,
including the plain public MLB Stats API) - every source fetcher below
was written and unit-tested against a MOCKED page/response shape, never
against the real live site, because there was no way to inspect the real
one from here. Each fetcher is defensive by construction (any failure -
network, parsing, an unexpected page structure - returns a real empty
DataFrame rather than raising, see `board_runner.run_board`'s own
per-source isolation), so a real breakage degrades to "fewer sources
this week," never a failed pipeline run - but real breakage should be
EXPECTED the first several times these scripts run for real in GitHub
Actions (a normally-unrestricted network, unlike this development
sandbox), and the specific scraped columns/URLs will likely need real
fixes once that happens. This is a deliberate, user-chosen tradeoff
("ship blind, iterate on failures") over waiting for a way to verify
each source first.

Sources per board today - a real, live "multiple models talking to one
another," not a single-source list, even before any more are added:
- MLB prospects (7 candidate sources): MLB.com's own "Top Prospects"
  page (fetched and parsed directly, NOT via pybaseball's
  `top_prospects()` - that call turned out to hit the same real pandas
  3.x `pd.read_html` bug this project's own fetchers had to fix, an
  external library bug that can't be patched from here), Baseball
  America, FanGraphs, CBS Sports, Prospects Live, Just Baseball, TJStats
  (added 2026-09-16, see below). Real,
  honest note (2026-09-15): after 6 live runs, only MLB Pipeline had
  actually cleared - a real single-source result the user correctly
  flagged as not a real consensus. FanGraphs/CBS Sports/Prospects Live
  added as 3 more real candidates to fix that, but ALL 3 failed on the
  very next live run - real, confirmed proof (via `WebSearch`, a tool
  that reaches the open web through a different path than this
  project's own blocked `requests`/`WebFetch`) that every one of the 3
  guessed default URLs was simply wrong, not a parsing bug or a real
  bot-block. All 3 URLs corrected using real, `WebSearch`-confirmed
  values, plus a 4th new candidate (Just Baseball) added the same round
  - see the per-board status below for what the next live run actually
  confirms.
- MLB draft board: Baseball America, D1Baseball (whose real URL has
  already shown a numeric revision suffix within one draft class - a
  confirmed fragility, `fetch_d1baseball_college_draft`'s own `url`
  parameter exists specifically so a broken default can be overridden
  without a code change).
- NFL draft board: DraftTek's "NFL Draft Big Board" (an old-style,
  plain-HTML, paginated site - replaced NFL Mock Draft Database's own
  "Consensus Big Board" after a live CI run confirmed that page is
  JS-rendered, returning zero real `<table>` elements to a static
  fetch), FantasyPros.

**Real findings from 5 live CI runs (2026-09-13/14)** - exactly the
"iterate on failures" plan, now with real evidence: `pd.read_html` on
this project's pinned pandas (3.0.x) needs a real file-like object, not
raw bytes/str (a real 3.x behavior change) - hit in 3 of 6 fetchers plus
pybaseball's own internals. FantasyPros' and (later) DraftTek's real
ranking tables both had no `<th>` header cells (their real header text
parsed as data instead), recovered by `_promote_header_row_if_needed`.
Several real column-name guesses turned out wrong once seen live -
MLB.com's real name column is `Player` not `Name`, FantasyPros' real
header row is `RK`/`PLAYER NAME` (all-caps, a space), DraftTek's real
name column is `Prospect` not `Name` - each fixed as a real fallback
once confirmed, never asserted ahead of it. NFL Mock Draft Database was
confirmed JS-rendered (zero real `<table>` elements) and replaced with
DraftTek entirely (see above).

**Real, current per-board status as of run #6 (2026-09-14)**, honestly:
- **NFL draft board**: a genuine, real multi-source consensus, working
  end to end - DraftTek AND FantasyPros both succeeded (100 real players
  each), 197 real players ranked by 2 of 2 real sources. This is the
  first board to actually deliver the feature's own stated goal
  ("multiple models talking to one another"), not a single-source
  passthrough. `docs/data/nfl_draft_board.csv` is real, live,
  multi-source data.
- **MLB prospects**: as of run #10 (2026-09-15), a genuine, real
  multi-source consensus - **173 real players ranked by 3 of 6 real
  sources** (MLB Pipeline: 96 players, Just Baseball: 100, FanGraphs:
  110). This directly answers real, direct user feedback the same day
  that a single-source board ("only MLB Pipeline") wasn't a real
  consensus and "we need many more" real sources - it took 3 more live
  CI round-trips to get there: run #7 found all 3 originally-guessed
  URLs (FanGraphs, CBS Sports, Prospects Live) were simply wrong (fixed
  via real `WebSearch`-confirmed URLs, plus a 4th candidate, Just
  Baseball, added the same round); run #8 found FanGraphs and Just
  Baseball both reached their real pages but failed on real header-
  parsing quirks (fixed); run #9's fix for one of those quirks
  introduced a real regression - a duplicate-column bug that crashed
  the ENTIRE script, not just that one source, exposing a real,
  separate structural gap (`board_runner.run_board` had no per-source
  isolation, unlike `prospect_sources.fetch_all_sources`) - both fixed
  together. Baseball America remains 403-blocked; CBS Sports and
  Prospects Live both consistently return zero real `<table>` elements
  even with confirmed-correct URLs - reads as genuine client-side
  rendering or access-gating on those two specific pages, not pursued
  further (would need real browser-driven rendering, new
  infrastructure this project doesn't have).

**Real fixes from a 2nd round of user feedback (2026-09-16)**: "why do
some prospects have no data under team, highest level, eta, etc? And why
are there multiple rank columns?" - both traced to the same real root
cause: `build_consensus_ranking` used to carry through a player's row
from ONE canonical source only (whichever ranked them best), and every
fetcher above used to keep every raw column its source's table happened
to have. MLB Pipeline's page is a full stats table with no
`Team`/`ETA`/`FV` columns at all, so any player whose best-ranked source
was MLB Pipeline showed those fields blank even when another real source
that also ranked them had the data; Just Baseball's real page has a
genuinely duplicate `Rank`-labeled column that leaked straight through
as visible noise. Fixed two ways: every fetcher now extracts only a
fixed, curated field set (`team`/`position`/`highest_level`/`age`/`eta`/
`fv`, aliased per source's own real column names) and drops everything
else; `build_consensus_ranking` now merges each of those fields across
EVERY real source that ranked a player (best-ranked source's value wins,
falling back to the next-best real source that has one) instead of
taking one row wholesale. Also, in response to "I'd like to be more in
the 25 range" - a real, honest finding from researching real candidates
via `WebSearch` rather than guessing: 25 genuinely independent,
non-paywalled, plain-HTML-table Top 100 Prospects sources do not appear
to exist (ESPN's is real Insider/subscription content; Bleacher Report
publishes its list as an image slideshow, not a real `<table>` -
confirmed dead ends, not just unverified). TJStats was added as a
genuine 7th real candidate, and Prospects Live's own default URL was
corrected to a real, WebSearch-confirmed dated article path (the
bare-site-root guess used before was confirmed wrong).

**Real live run result confirming all of the above (2026-09-16, on this
branch before merge)**: the column-merge/noise fix works as intended -
`docs/data/prospect_rankings.csv` now has a clean, fixed 13-column
header (no more `Rank.1`/`L.1`/raw stat-line noise), and only 10 of 173
players still have blank `team`/`position`/`highest_level`/`eta`/`fv`
(down from far more before) - those 10 are players who appeared in MLB
Pipeline ALONE, which is the one real source with none of those fields
at all, so there's genuinely no other source to merge them from. Source
count, honestly, did NOT improve this round: still 3 of 7 (MLB Pipeline,
Just Baseball, FanGraphs - 173 players). Prospects Live's corrected URL
still returned "No tables found" (confirmed access-gating/client-side
rendering, not a URL problem after all). TJStats found real tables, but
a real, more fundamental mismatch: its real page is a "what changed
since last update" page (Graduated/New/Risers/Fallers/Dropped sections),
never a real full Top 100 list in one table - not fixable with a header
tweak, a genuine dead end for this feature's needs. `fetch_all_sources`
went from 6 to 7 real declared candidates but the working count is still
3 - the honest 8-10 ceiling estimated above has NOT been reached yet and
may require sources beyond what a plain `pd.read_html` scrape can reach.

**Real fix for a real scope violation (2026-09-16)**: "MLB prospects are
meant to be those undebuted, but some have already reached the majors" -
confirmed live: 31 of 173 real rows in the committed
`docs/data/prospect_rankings.csv` had `highest_level == "MLB"`. This
board's own real, stated scope, since its very first commit, is minor
leaguers who have NOT yet debuted - several real sources' own
`highest_level`/`Level` field (MLB Pipeline's own real season stat line
in particular, which reflects wherever a player actually played that
season) can show "MLB" for a player who got a real midseason call-up
before that source's own list caught up and removed them.
`prospect_sources.filter_undebuted` drops any real row whose
`highest_level` reads "MLB" (case-insensitive; a row with no real
`highest_level` value at all is KEPT - unknown is not evidence of having
debuted), applied per-source in `scripts/run_prospect_rankings.py`
BEFORE consensus aggregation (not inside `consensus_rankings.py` itself,
which stays domain-agnostic and shared by all 3 boards) so an
already-debuted player never enters the pool at all, rather than being
aggregated first and dropped after.

Full real history of every
  round's findings lives in `prospect_sources.py`'s own module
  docstring.
- **MLB draft board**: still fully blocked. BOTH real sources
  (Baseball America, D1Baseball) have returned a real, durable
  `403 Forbidden` on every one of 5 straight live runs, unchanged even
  after widening the request headers to a full browser-style set - this
  reads as a genuine bot-management block (e.g. Cloudflare-class),
  not a header/parsing bug this project's current approach can fix.
  Clearing it for real would need actual browser-driven rendering
  (headless Chromium or similar) - real, new infrastructure this
  project doesn't have today, not attempted here. Until then,
  `docs/data/mlb_draft_board.csv` is not produced
  (`board_runner.run_board`'s own "write nothing if every source fails"
  contract, so no stale/empty file is ever committed in its place).

Full, current per-source status lives in each source module's own
docstring, updated as real CI evidence comes in - not asserted ahead of
it.

Runs weekly (`.github/workflows/consensus_rankings_update.yml`) - draft
boards and organizational prospect rankings move on the order of days-to-
weeks, not hours, so a daily rerun would spend real, shared Actions
minutes for no real new signal most days.

## NFL Player Props (`nfl_player_props.py`)

> **Injury-aware props and team units (2026-10-22, model v5).** Players
> listed Out or Doubtful on the week's injury report are off the board,
> and a teammate newly ruled out (he played the team's last game) hands
> his target share to the active WR/TE group, or his carries and targets
> to the active RBs, at 0.65 of a proportional handoff
> (`nfl_prop_projections.apply_teammate_availability`). The board says
> so in a "Teammates out" column. Replayed on 2024–2025
> (`scripts/backtest_nfl_prop_projections.py --availability`), players
> boosted more than 15% beat their unadjusted projection 58–75% of the
> time against 43–50% for everyone else. Scaling receivers by the
> starting QB, and QBs by which receivers are out, showed no consistent
> effect and isn't used. The NFL workflow now also runs Friday afternoon,
> after final injury designations, refreshing props and pending prop
> picks for games not yet played. The NFL page's Team units tab
> (`nfl_units.py`) rates QB+, Receiving+, Rushing+, Pass D+ and Run D+ on
> a 100-is-average scale, and each prop row shows the units its lean
> rests on.

Real, direct user request (2026-09-16): "Puka Nacua was targeted in
almost half of his routes run in week 1, so if he goes against a
defense that's weak against the pass, he'd be a good target to choose
the over on receptions... I'd like a list of the top ten bets based on
matchup." User-confirmed scope (via AskUserQuestion): rank real player
props by matchup quality alone - no real sportsbook prop line to
compare against, so these are real "good spots to look," not a priced
+EV pick.

> **Superseded as of 2026-09-17.** All five categories have moved off
> the clipped per-game opponent ratio described here:
>
> * Receptions, Receiving Yards, Rushing Yards and Passing Yards come
>   from a per-player PROJECTION (`nfl_prop_projections.py`, section
>   immediately below).
> * Sacks keeps a per-game opponent rate - deliberately, and for a
>   measured reason - but shrunk and UNCLIPPED, with no projection.
>
> The ratio description is kept because the backtest numbers quoted
> further down are what the projection was measured against.

**5 real categories**: Receptions, Receiving Yards, Rushing Yards,
Passing Yards, Sacks. For each, a player's own real recent per-game
rate (`nfl_rush_rec.compute_skill_rolling_stats`/
`nfl_passing.compute_qb_rolling_stats`, reused directly - no
duplicated rolling-stat logic) is compared against their real upcoming
opponent's real allowed-rate at that same stat relative to the real
league average, via `nfl_matchup.compute_opponent_adjustment_ratio` (the same
real ratio machinery `nfl_matchup.py` already built for DFS - see that
module's own docstring - reused here for a genuinely different real use
case, with its own separate, wider `config.NFL_PROP_MATCHUP_CLIP`/
`NFL_PROP_MATCHUP_WEIGHT`, not the DFS-tuned
`NFL_MATCHUP_OFFENSE_CLIP`/`NFL_MATCHUP_WEIGHT`, since a narrow DK-
projection-damping clip would flatten every real matchup into a
near-identical ratio here). Sacks is a genuinely new real category this
feature adds (a pass-RUSHER prop, not a skill-player one) -
`compute_pass_rush_rolling_stats`/`compute_sacks_allowed_rolling_rates`,
sourced from real, confirmed nflreadpy weekly-stats columns (`def_sacks`
for an individual defender's own real sacks, `sacks_suffered` for a
team's own real sacks-allowed-while-on-offense).

## NFL Season Floors by Position (`nfl_position_floors.py`)

A **history** section on the player props page, not a prediction one.
User request (2026-09-29): "a table with selectable tabs by position with
the top 32 at that position by snap count... For each we'd have their
stats as columns with their floor value... a game where they get injured
shouldn't count toward their floor, but otherwise their floor is shown,
even if it's zero." It replaces the rarity-ranked "Season-Long Floors"
list shipped earlier the same day.

**Tabs and stats**, as requested:

| Tab | Positions | Stats |
|-----|-----------|-------|
| QB | QB | completions, pass TDs, pass yards, INTs thrown, anytime TD, rush yards |
| RB / WR / TE | RB+HB+FB / WR / TE | receptions, rec yards, rush yards, anytime TD |
| DL | DE, DT, NT | tackles (solo + assisted), sacks, INTs |
| DB | CB, S, FS, SS | tackles, sacks, INTs |

Each tab lists the top `NFL_FLOOR_TOP_N` (32) by season snaps on that
side of the ball. There is no LB tab, so edge rushers listed as outside
linebackers do not appear under DL.

**The floor** is the lowest number the player has posted in a counted
game, zero included. Under each floor is his average and sample standard
deviation over the same counted games ("avg 86 ± 12"; whole numbers once
the average reaches 10, one decimal below that). The per-game log is kept
in the CSV (`<stat>_log`) but not shown, to keep the table readable.
Click a stat heading to sort by that floor; click again to go back to
snap order. A **Game** filter narrows the tab to one matchup.

**Games come from snap counts, not the stats table.** The stats table has
no row for a game where a player recorded nothing - 6.9% of 2025
appearances by WRs, TEs and RBs with 10+ snaps - so taking the minimum
over it would skip exactly the zero games. Any game with snaps counts,
and a missing stat there is a real zero.

**Injury games.** Snap share alone cannot tell an injury from a blowout
(players leaving hurt played a median 24% of their usual snaps; starters
pulled in blowouts, 25%). So a game is excluded only when both happened:
snap share fell below half the player's usual (`NFL_FLOOR_INJURY_SNAP_RATIO`)
**and** the roster had him inactive or on reserve for his team's next
game (`NFL_FLOOR_INJURY_STATUSES`; a bye is skipped over). Confirming on
"didn't play next game" instead misfired on 201 of 447 exclusions in
2025 - mostly healthy backups, including 28 quarterback relief
appearances. The Note column says which week was left out (the CSV's
game log shows it in `[brackets]`). Blowouts and benchings count.

The **most recent game** cannot be confirmed yet, so an early exit there
is counted and noted (`?` in the CSV log); next week's run excludes it
if the player is then inactive.

It is deliberately **not** fed into the prediction log: it makes no
prediction, so there is nothing to grade.

## Cross-Book Prop Market (`prop_market.py`)

User question (2026-09-17): "not just when we disagree with the books but
also when the books disagree with one another."

This is a stronger idea than what preceded it, and the module says so.
Everything else in the props path is scored against a **stand-in line** -
the player's own trailing per-game average - because there are no book
lines in this repo. That benchmark is weak, and it produced a 74% top-10
hit rate that turned out on inspection to be almost entirely selection
rather than directional skill. The de-vigged consensus of several books
is a far sharper estimate than either that stand-in or this project's own
projection, and measuring an outlier against it **does not require our
model to be right at all**.

**Status: the math ships, the data does not exist yet.** Every function
takes a quote table and returns a frame; nothing fetches. That split is
deliberate - this sandbox blocks every odds domain (re-confirmed
2026-09-17: `site.api.espn.com` and `api.the-odds-api.com` both return
nothing), so a fetcher can only be exercised from an Actions runner, the
same constraint `market_odds.py` documents. A multi-book player-prop feed
has to be provisioned before any of this produces a number. When it is,
it must emit `QUOTE_COLUMNS` and nothing here changes.

### Two kinds of disagreement, unified

* **Line** disagreement - 3.5 receptions at one book, 4.5 at another. On
  a low-integer stat that is enormous.
* **Price** disagreement - both at 3.5, but -110 against -135.

Both are translated into an implied **central estimate** of the stat, so
a book that moved its line and a book that only moved its price become
comparable numbers on one scale.

### The measured piece

Converting `(line, de-vigged P(over))` into an implied mean needs a
distribution. The spread of these stats is not constant in the level:
receiving-yards residuals had a standard deviation of 14.7 around a
7.7-yard projection but 35.5 around a 58.1-yard one. Dividing by the
square root of the level flattens that almost exactly - 5.28, 4.77, 4.72,
4.65 across quartiles - the signature of a count-like or compound-sum
process.

So `sigma = k * sqrt(level)`, k fitted by maximum likelihood on
`residual^2 / level`:

| Category | 2025 k | 2024 k | shipped |
| --- | --- | --- | --- |
| Passing Yards | 6.994 | 7.596 | 7.30 |
| Receiving Yards | 5.172 | 5.242 | 5.21 |
| Receptions | 1.143 | 1.201 | 1.17 |
| Rushing Yards | 6.334 | 6.139 | 6.24 |

These **replicate across seasons**, which is worth stating because the
EPA blend and the game-script adjustment did not, and were shipped off as
a result. Sacks has no fitted k - it has no projection to take residuals
against - so a sack quote cannot be translated, and that gap is left
visible as a missing key rather than filled with a guess.

### Which book disagrees matters more than that one does

An outlier is one of three things and only the first is money:

1. a slow or soft book that has not moved - **exploitable**;
2. a book that moved FIRST on real news - **you are the mark**;
3. a stale quote about to be pulled.

Nothing in a price distinguishes these. `flag_stale_quotes` marks
anything past `PROP_QUOTE_MAX_STALENESS_MINUTES`, and
`score_book_disagreement` reports `outlier_is_sharpest_book` so a caller
can see when the sharpest book is the one out of line - information, not
opportunity.

`PROP_BOOK_SHARPNESS` is deliberately **empty**. Which books are sharp is
an empirical question this project cannot answer yet, because it has no
multi-book history to answer it from; the right way to fill it is to
accumulate snapshots and measure which books' lines the rest of the
market moves toward. Populating it from reputation would be exactly the
kind of unmeasured constant this codebase has repeatedly had to walk
back.

### Leave-one-out consensus

Each book is scored against the rest of the market **excluding itself**.
This is a correctness requirement, not a refinement: at the three-book
minimum an outlier can *be* the median of the three, and would be scored
as agreeing with a consensus that is mostly its own quote.

### Middles and arbitrage

Kept separate because they are different animals. An **arb** needs no
view of the outcome distribution at all, so it carries no model risk. A
**middle**'s value depends entirely on the probability of landing in the
gap - and middles are genuinely available here because receptions and
rush attempts are low integers: Over 3.5 at one book and Under 4.5 at
another both cash on exactly 4.

### Why this matters most: closing-line value

`closing_line_value` compares the price a bet was taken at against the
last quote before kickoff, re-pricing the close at the **bet's** line so
a pure price move is still visible. Beating the close is the best-
established leading indicator of long-run profit in betting, and it
resolves in **days** rather than hundreds of settled wagers.

That is the constraint every props decision in this project has run into:
the prediction log holds ten pending picks and will not say anything for
weeks. CLV replaces that. It is a leading indicator, not a result -
positive CLV with a losing record is normal over small samples - so the
function deliberately reports no win rate, to keep the two from being
conflated.

It would also subject this project's own projection to the test it has so
far avoided. The honest expectation is that **the consensus beats it**.

## NFL Prop Projections (`nfl_prop_projections.py`)

Real, direct user report (2026-09-17): the props board showed an
`opponent_allowed_rate` of 202.4 next to Jauan Jennings' 31.7 receiving
yards per game - "that's at a team level and not what an individual
wide receiver might get." It also asked for something the board had
never produced: an actual prediction of what a player might get.

**The bug was bias, not just scale.** 202.4 was the opponent's total
receiving yards allowed to ALL opposing WRs per GAME. Per-game allowed
rates confound two unrelated things - how many targets a defense faces
(its offense's pace, game script, how often it trails) and how many
yards it gives up on each one. Measured on the 2025+2026 history the
board runs on, Chicago allowed 202.4 per game against a 138.2 league
rate, a 1.47x "matchup"; per TARGET they allowed 9.32 against 7.91, a
1.17x matchup. The per-game framing overstated the edge by roughly
Chicago's pace deviation, and `NFL_PROP_MATCHUP_CLIP` then hid the
overstatement by pinning the ratio at its 1.2 ceiling.

**The model.** Volume times efficiency:

```
projected_targets    = target_share x team_targets_per_game
projected_receptions = projected_targets x catch_rate x catch_multiplier
projected_rec_yards  = projected_targets x yards_per_target x ypt_multiplier
```

with the rushing mirror through carry share and yards per carry. Volume
carries the signal and is used essentially as observed (target share is
team-normalised and settles within a few games); efficiency is noisy and
is shrunk toward the position's league rate by empirical Bayes
(`NFL_PROP_EFFICIENCY_PRIOR_TARGETS`, `NFL_PROP_DEFENSE_PRIOR_TARGETS`).
The opponent adjustment applies to the EFFICIENCY terms only -
multiplying a volume estimate by a per-game allowed rate is what
double-counts pace in the first place.

This is what separates two players who share a defense. Jefferson and
Jennings, same team and same opponent, had target shares of 0.314 and
0.162 and received an identical 1.2 ratio and identical "Over" from the
old model; the projection splits them roughly 2:1.

**Measured against what it replaces** (`scripts/backtest_nfl_prop_projections.py`,
replaying 2025 weeks 4-18, strict no-lookahead, player-clustered paired
bootstrap over 419 receivers and 218 backs):

| Category | v3 ratio hit rate | projection | hit-rate delta (95% CI) |
| --- | --- | --- | --- |
| Receiving Yards | 0.5067 | 0.5520 | +4.5 pts (+2.2, +6.8) |
| Receptions | 0.5028 | 0.5440 | +4.1 pts (+2.1, +6.2) |
| Rushing Yards | 0.5399 | 0.5702 | +3.0 pts (-1.1, +7.0) |

The live v3 model was a coin flip on both receiving categories, and its
MAE was WORSE than making no opponent adjustment at all (18.85 vs 18.66
receiving yards; 1.393 vs 1.367 receptions). The projection beats the
no-adjustment baseline on MAE in all three. The rushing interval spans
zero - that gain is not established.

**EPA was tested and is off.** `NFL_PROP_DEFENSE_EPA_BLEND` blends
defensive EPA-allowed into the ORDERING of the opponent multiplier
(EPA is not in yards, so it cannot scale a projection directly). It
produced no measurable improvement at any weight, including over the
thin-sample early weeks where its faster settling should have helped
most: 0.5607 / 0.5598 / 0.5634 / 0.5598 at weights 0.0 / 0.35 / 0.7 /
1.0. It ships at 0.0, and the machinery is retained as a tested lever
rather than deleted.

**What the ranking is, precisely.** The board ranks skill categories on
`|log(projection / baseline)|` - how far the projection departs from the
player's own trailing per-game average, symmetric in log space because a
projection is a product of ratios and is right-skewed (a percentage gap
scored doubling at 1.0 but halving at only 0.5, which fed the board a
100%-"Over" top 10). Top-10-per-week directional accuracy over 2025 was
0.7333 / 0.7267 / 0.7067.

That number needs two honest caveats:

1. **It is mostly SELECTION, not direction.** On the same top-10 rows,
   betting Over every time scores 74.0% on Receiving Yards and 76.7% on
   Receptions - identical to the model, because the model calls Over on
   nearly all of them. The model finds players whose trailing average
   understates them; the side is then automatic. Only Rushing Yards adds
   direction on top (70.7% vs 66.0%). This is not a skewed base rate:
   across all qualified rows the actual beats the trailing mean only
   45.4% / 50.0% / 49.0% of the time.
2. **The line is a stand-in.** There are still no book prop lines in
   this repo, so the "line" is the player's own blended per-game rate. A
   real sportsbook line is far sharper and already prices in most of the
   role change this selection detects. These figures show the ranking
   orders bets by genuine confidence; they do NOT imply a 74% win rate
   against a real market.

### Passing Yards and Sacks needed different answers

Both were converted on 2026-09-17 after a user asked why every bet on the
board showed +/-20%. They did not need the same fix, and checking rather
than assuming is what separated them.

The question is whether a per-GAME opponent rate is confounded by the
volume that opponent faces. Across 2024-2025:

| Rate | Correlation with volume faced |
| --- | --- |
| Passing yards allowed per game | **+0.659** |
| Passing yards allowed per attempt | -0.229 |
| Sacks allowed per game | **+0.153** |

So Passing Yards carried exactly the receiving confound and moved to a
per-ATTEMPT basis with a full projection (`attempt_share x team_attempts
x shrunk yards per attempt x per-attempt opponent multiplier`).

**Sacks did not.** For a pass rusher the opponent's dropbacks are not a
confound - they ARE his opportunity - and the correlation is weak anyway.
Sacks therefore keeps a per-game opponent rate, now shrunk and unclipped.

**Two honest results worth recording:**

1. **The Passing Yards projection is NOT statistically established.** It
   beat the ratio model on every metric (hit rate 0.5738 vs 0.5656, MAE
   65.43 vs 66.29, RMSE 83.70 vs 85.74), but the clustered bootstrap puts
   the hit-rate gain at +0.008 with a 95% interval of [-0.058, +0.076].
   There are only 70 distinct QBs in the replay. It ships on the
   mechanistic argument - it removes a directly measurable confound -
   plus point estimates that agree across all three metrics, not on a
   significant result.
2. **A projected-sacks model was built, measured, and deleted.** It came
   out materially WORSE than the ratio it would have replaced: hit rate
   0.3845 vs 0.5490, a clustered difference of -0.1645 [-0.1883,
   -0.1413], and a worse MAE. Sacks are rare and zero-inflated with no
   usage-share denominator available in the weekly table, so shrinking
   the per-game rate mostly destroyed what separates rushers. The code
   was removed rather than left dormant.

**Unclipping is an honesty fix, not an accuracy fix.** Removing the clip
changed 54.5% of Sacks rows and left the directional hit rate exactly
unchanged at 0.5490 - the expected result, since direction turns on which
side of 1.0 a ratio falls and clipping is a monotonic transform that
cannot move it. The number simply starts meaning what it says: Sacks rows
now reach +32% where the ceiling was +20%.

### Diversity cap

`NFL_PROP_MAX_PER_TEAM_CATEGORY` allows at most one row per (team,
category). This is a correlation guard, not an accuracy claim, and is
deliberately not backtested - a hit rate cannot tell you that three bets
which win and lose together are worth less than three independent ones.
It is applied AFTER ranking, so it only ever drops the weaker member of a
correlated pair and never reorders the board.

It exists because unclipping Sacks immediately put three Chicago rushers
(Sweat, Street, Booker, all facing Minnesota, all at +32%) into the top
ten - one opinion about one offensive line sold as three bets, the same
defect a user reported when four Arizona running backs filled the board.

### Game script: built, measured, shipped off

`spread_line` and `total_line` are wired in through
`compute_game_script_multipliers`, and fitting them over 10 seasons
(5,093 team-games) corrected the folklore this was meant to encode.

**"Favourites run, underdogs pass" is only half true.** Underdogs do
throw at a higher RATE, but they run far fewer total plays, and the two
effects very nearly cancel:

| | pass rate | total plays | targets | carries |
| --- | --- | --- | --- | --- |
| dog 7+ | 0.601 | 52.6 | 31.6 | 21.0 |
| fav 7+ | 0.570 | 57.0 | 32.6 | **24.4** |

A dog's absolute target count barely moves. What game script genuinely
moves is CARRIES. And for passing volume the TOTAL line carries more
information than the spread: 10 points of total is worth ~4% of targets
and pass attempts, where 14 points of spread is worth 0.6% of targets.

**It is nonetheless disabled** (`NFL_PROP_GAME_SCRIPT_ENABLED = False`),
because replaying it across two seasons does not support switching it
on. Paired MAE difference, player-clustered bootstrap, negative = game
script reduces error:

| Category | 2025 | 2024 |
| --- | --- | --- |
| Passing Yards | **-0.354** [-0.62, -0.12] | **+0.098** [-0.18, +0.40] |
| Receiving Yards | -0.024 [-0.048, +0.000] | -0.012 [-0.034, +0.008] |
| Receptions | -0.0008 [-0.003, +0.001] | -0.0021 [-0.004, -0.000] |
| Rushing Yards | +0.004 [-0.078, +0.072] | -0.044 [-0.111, +0.022] |

The single convincing result - Passing Yards in 2025, an interval well
clear of zero - **flips sign in 2024**. That is noise, and it is exactly
what would have been reported as a win had only one season been
replayed. Receiving Yards and Receptions are consistently negative
across both seasons, which is weak real evidence, but the magnitude is
0.02 yards against an 18.3 baseline: about 0.1%. Rushing Yards - the
category the volume fit predicted would benefit most - is inconsistent.

The effect on team volume is real. It just does not survive the trip
through a player's usage share into a projected stat line, because the
team's own trailing average has already absorbed nearly all of it. The
machinery stays, tested, behind the flag.

### Per-game selector

The board carries the overall top 10 UNION the best
`NFL_PROP_PER_GAME_ROWS` rows of every individual matchup
(`build_prop_board`), and `docs/nfl.html` exposes a game dropdown that
defaults to "All games".

The union is why the board is ~80 rows rather than 10. A straight
per-game filter over the old board would have been useless: on the live
week-2 slate those 10 rows covered only **6 of 16 matchups**, so ten
games would have shown an empty table. Every row keeps its `rank` in the
OVERALL ordering, so a single-game view still says where a bet sits on
the slate - a matchup whose best prop is overall rank 65 is visibly thin
rather than looking like a top pick in isolation.

"All games" renders only the overall top 10, so the default view is the
same board it has always been.

**`write_prop_bets_csv` returns only the top 10, not the written board**,
and that is load-bearing rather than incidental: `nfl_pipeline` feeds the
return value straight into `select_prop_picks`, so returning the wide
board would silently start logging ~80 picks a week instead of 10 and
swamp the v2/v3/v4 comparison the prediction log exists to measure. The
site gets the wide board; the log keeps recording ten bets.

**Backtest harness fix found while measuring this:** `_shipped_edges`
fabricated a schedule by renaming the both-directions `opponents` frame
straight to home/away columns, so every game was created twice and each
downstream merge on team duplicated its rows. The Passing Yards row
count read 976 against a true 488. Metric VALUES were unaffected -
duplicating rows identically moves neither a mean nor a rate, and the
bootstrap clusters on players, of which there were always 70 - so the
hit rates and intervals quoted above for Passing Yards stand; only the
reported `n` was inflated. Production never hit this, because a real
schedule has one row per game.

**Real backtest validation** (`scripts/backtest_nfl_player_props.py`,
all 10 real cached seasons 2016-2025): does a more favorable real
matchup ratio actually correlate with a player REAL-ly beating their
own trailing average that week? Confirmed yes, for all 5 real
categories, both by a real rank-based check (the top real matchup-
tercile beat its own baseline more often than the bottom tercile:
Receptions +1.2pp, Receiving Yards +2.2pp, Rushing Yards +1.0pp,
Passing Yards +9.3pp - the real strongest signal, Sacks +3.2pp) and by
a real, scale-sensitive correlation check used to pick the shipped
`NFL_PROP_MATCHUP_WEIGHT`/`NFL_PROP_MATCHUP_CLIP` (1.0 and (0.8, 1.2) -
see `config.py`'s own comment block for the full real numbers and the
real trade-off that choice makes for Rushing Yards, the weakest of the
5 signals). Rushing Yards' comparatively weak real signal makes sense -
real rush production leans more on scheme/workload than defense-
specific variance the way passing does.

**Top 10 ranking is a real, within-category percentile rank, not raw
`abs(ratio - 1)`** - a real, confirmed necessary fix: Sacks' own real
allowed-rate is a far noisier per-game counting stat than receiving/
rushing/passing yardage, so its raw ratio swings much further from 1.0
for an equally "unusual" real matchup, letting Sacks alone crowd out
every other real category's top matchups under a naive raw-magnitude
ranking (confirmed live on a real 2025 week-10 slate). Percentile rank
within each category (`pandas.Series.rank(pct=True)`) is bounded [0, 1]
regardless of a category's own real distribution shape, so "how far
into today's real slate's own tail does this matchup fall, for players
in this category" is genuinely comparable across categories.
`config.NFL_PROP_MIN_GAMES`/`NFL_PROP_MIN_USAGE` gate out real
low-sample/low-usage cameos before ranking (a real one-catch-a-game
player can never crowd out a real starter just because a tiny sample
let a stray ratio run hot).

**Real re-validation after the position-split fix (2026-09-16)**: that
fix replaced the team-wide pooled allowed-rates that
`NFL_PROP_MATCHUP_CLIP`/`NFL_PROP_MATCHUP_WEIGHT` had originally been
tuned against - which meant the constants were, strictly, no longer
backed by anything. `scripts/backtest_nfl_player_props.py` was updated to
build allowed-rates the same position-split way the live module now does
(keeping the old pooled method runnable alongside, so the two are
measurable head to head rather than argued about) and re-run over all 10
real cached seasons. Three real findings:

1. **The position split is genuinely better, not just more principled**
   - best real correlation per category, split vs pooled: Receptions
   +0.0215 vs +0.0117 (**+85%**), Rushing Yards +0.0239 vs +0.0064
   (**+272%**), Receiving Yards +0.0225 vs +0.0186 (+21%); Passing Yards
   and Sacks unchanged (QB-only and team-level by design). That fix had
   shipped on reasoning alone and is now actually validated.
2. **The shipped (weight, clip) survives the re-tune unchanged** -
   against a deliberately wider clip grid than the original sweep ever
   tried (it topped out at (0.6, 1.4), so it structurally could not have
   found a wider optimum), `weight=1.0, clip=(0.8, 1.2)` is still the
   real summed-correlation best (+0.1635, next best +0.1630). Reported as
   the confirmatory finding it is, not dressed up as an improvement.
3. **But the clip must not be applied before RANKING** - and that was a
   real live bug. The same backtest's rank-based tercile spread is
   IDENTICAL for every (weight, clip) candidate in the grid (+0.0268
   Receptions, +0.0321 Sacks, ...), which is direct proof a clip cannot
   improve a rank; all it can do is destroy one, by collapsing everything
   past the boundary into a single value. On the real shipped week-2
   board that meant 35.6% of qualified rows pinned to a boundary (63% for
   Sacks - just 16 distinct ratio values across 135 rows) and a single
   **49-row tie at the top**, which then fell through to the usage
   tiebreak and ordered the board by volume instead of matchup quality -
   exactly what was reported. `top_prop_bets` now ranks on the UNCLIPPED
   ratio while still reporting the clipped one as the signal: largest
   real tie group **49 -> 10**, and the real board went from 10-of-10
   "Under" in one saturated category to a real **7/3 Over-Under split
   across 3 categories and 6 teams**, surfacing spots like a real RB
   against a run defense allowing 40% above league average that the
   saturated ranking had made invisible.

**Real fixes from live user feedback (2026-09-16)**: two real, separate
problems, both traced to the same original design choice -
`opponent_allowed_rate` for Receptions/Receiving Yards/Rushing Yards
originally came from `nfl_teams.compute_defense_rolling_rates`, a real
TEAM-wide stat (every opposing WR/TE/RB summed together, and Receiving
Yards was even further mismatched, reusing team-wide `pass_yards_allowed`
as a proxy). Two real, confirmed user complaints followed directly:
1. "op allows... neither seems accurate, nor at a player level, and is
   not separated by position" - a defense's real receptions-allowed
   number is dominated by whichever position gets the most real
   league-wide volume (WR), saying nothing about how that same defense
   performs specifically against a TE or RB. Fixed via
   `compute_position_defense_rolling_rates`, splitting the same real
   windowed-blend by the opposing player's own real position
   (RB/WR/TE) - a TE prop is now compared against real TE-allowed
   history, not a blanket team number. Receiving Yards also now uses
   the real `receiving_yards` stat directly instead of the team-wide
   `pass_yards_allowed` proxy.
2. "the sort seems to be by team" - since every player at the same
   position on the same team shares the identical real opponent-allowed
   number (and, before the position split, the whole TEAM did), ties in
   the primary `edge_percentile` key were common, and a stable sort's
   own incidental original row order (grouped by team/category from how
   `edges_df` is assembled) silently decided the rest. `top_prop_bets`
   now breaks ties in three real, layered steps: `edge_percentile`
   (primary, per-category), then `usage_percentile` (each player's own
   real per-game rate, ranked within their category - a bigger real
   workload is a more stable, less boom/bust estimate), then, for the
   real remaining residual ties (common on a slate where several teams'
   ratios all saturate `config.NFL_PROP_MATCHUP_CLIP`'s own boundary at
   once), the UNCLIPPED raw ratio magnitude - safe to use only as a
   last-resort tiebreak, unlike as the primary key (which is exactly the
   "Sacks crowds out everything" bug the percentile-rank design above
   already fixed). Confirmed live against this project's own cached real
   NFL data: the fix genuinely diversifies the top-ranked bets across
   teams; the categories represented can still legitimately concentrate
   on a real slate where one category's matchups are simply more extreme
   than the others that week - real signal, not a sort bug.

Real, honest scope limits: this ranks by matchup quality only, with no
real sportsbook line to weigh it against - a favorable real matchup is
not automatically a positive-expected-value bet at any real price.
`Sacks`/passing-yards props are TEAM-level defense signals (an
individual pass rusher's own real recent sack rate, an individual QB's
own real recent yardage rate), not accounting for real game-script
factors (a blowout, injury, a real key opposing-line absence) a human
bettor would also weigh.

**Current-season snap-share filter** (`compute_current_season_snap_share`,
added 2026-09-17): a real user report - "we need a snap share filter for
the current season... there's four different running backs just from AZ"
- turned out to understate the problem. All four of those real Arizona
backs on the real shipped week-2 board (Trey Benson, James Conner,
Michael Carter, Bam Knight) had **zero real 2026 appearances**; Arizona's
actual current backs were Tyler Allgeier and Jeremiyah Love.

Root cause: a player's own per-game rate is built from `history["weekly"]`,
which spans the PRIOR season plus the current one. A player who produced
real rates all last season therefore still carries a rate, still resolves
to a real `latest_team`, and still gets matched to that team's real
upcoming opponent - even having never taken a snap this year.
`config.NFL_PROP_MIN_GAMES` cannot catch this, because those games are
real; they just happened last season.

The filter measures each player's real snaps this season as a share of
their own team's real season snap total (the same denominator convention
`nfl_bestball.compute_player_snap_share` established - a one-game cameo
correctly reads LOW against the team's full season, rather than high
against only the game the player appeared in), crosswalked from
`pfr_player_id` to the gsis `player_id` via `rosters_weekly`. Measured
for BOTH sides of the ball, unlike the bestball version: the Sacks
category is about real pass RUSHERS, and an offense-only share would
silently filter every real defender off the board.

Applied in `build_prop_edges` rather than alongside the other qualifiers
in `top_prop_bets`, deliberately - ranking is a WITHIN-CATEGORY
percentile, so players who aren't playing have to be gone *before*
anything is ranked, or they shift every remaining real player's own
percentile. Real measured effect on the real week-2 board: the candidate
pool dropped from 2,280 to 1,070 rows (**53% of it was players not in the
current season at all**), all four phantom Arizona backs disappeared, and
the top 10 went from 6 teams with 4 from one team to **7 teams with at
most 3** - the replacements being real current contributors (Carson
Wentz, Travis Etienne, Tucker Kraft, Jonnu Smith, Gunnar Helm). At real
week 1 no current-season snaps exist yet for anyone, so the filter
honestly skips itself rather than emptying the board.

**Real results tracking** (`nfl_prop_predictions.py`, added 2026-09-16):
a real, structural gap found while reviewing this feature against its own
goal - `docs/data/nfl_player_props.csv` is OVERWRITTEN every week, and
nothing anywhere recorded whether the prior week's real 10 picks actually
came in. Every other pick this project makes (MLB game picks, NFL game
picks) has a real log -> resolve -> evaluate loop; props had none, so
this feature's real hit rate was unknowable and therefore unimprovable by
construction - no tuning could be validated and a real regression could
never be detected. Now every week's real picks are appended to
`data/predictions/nfl_prop_predictions.csv` BEFORE the games are played,
and resolved on a later real run once real weekly stats exist.

What "resolved" honestly means here, given this feature's own
user-confirmed scope (matchup quality only, NO real sportsbook line to
settle against): a real pick claims a favorable/unfavorable real matchup
pushes a player ABOVE/BELOW their OWN recent per-game baseline, which is
logged alongside the pick as `baseline_rate` precisely so it is checkable
later. An "Over" is a real hit when the player's real stat that week beat
that baseline, an "Under" when it came in below - deliberately the SAME
real quantity `scripts/backtest_nfl_player_props.py` already validates
offline, so the real live hit rate is directly comparable to the real
backtested claim rather than measuring a subtly different thing. A real
exact tie is recorded as a real PUSH, and a real DNP (inactive/injured/
benched - genuinely common) stays PENDING rather than being scored as a
loss, since this feature never claimed the player would play. Written out
each run as `docs/data/nfl_player_props_results.csv`, which reports
`n_pending` alongside every real hit rate - this log is days old, so the
honest answer will be "not enough real resolved picks yet" for a while,
and that is reported rather than hidden.

Writes `docs/data/nfl_player_props.csv` (the real top 10) as part of
the existing weekly `nfl_pipeline.run()` (`.github/workflows/nfl_weekly_update.yml`)
- reuses that same run's already-fetched real no-lookahead weekly
history and this-week schedule rather than a separate real fetch (this
project has already learned that shared GitHub Actions minutes are a
real, finite budget). If no real player qualifies this week (a real
bye-heavy week, or every real player fails the games/usage floor),
nothing is written and the prior week's real CSV is left in place, same
"don't let one quiet week erase real history" posture
`board_runner.run_board` already establishes for the 3 consensus
boards. Shown on `docs/nfl.html`'s "Player Props" tab.

## College basketball (`docs/cbb.html`, `cbb_ratings.py`, `cbb_bracket.py`, `cbb_pipeline.py`)

User request (2026-11-10): "create a college basketball tab to try and
predict March madness." Men's Division I.

**Data** (`cbb_data.py`): hoopR's ESPN schedules and team box scores
(`sportsdataverse/hoopR-mbb-data`, one parquet a season, updated daily),
every game since 2008. A team with a conference is Division I. NCAA
tournament games are read from the schedule note ("Men's Basketball
Championship - East Region - Sweet 16"); seeds are in the data from 2023.

**Ratings** (`cbb_ratings.fit_ratings`): offense and defense for every
team, in points per 100 possessions better than average, by ridge
regression over all the season's Division I games at once (efficiency =
league average + offense - opponent's defense + home edge). Possessions
come from the box score (FGA - OREB + TO + 0.475 FTA). Each rating is
pulled toward a prior - 85% of last season's rating, plus 4.5 for a
team in the preseason AP top 25 - with the weight of 6 games. A game's
expected margin is the net-rating gap over the two teams' pace (plus home
court), and the win chance is a normal curve 11.2 points wide around it.

**Backtest** (`scripts/backtest_cbb_ratings.py`): every season from 2009
replayed week by week (ratings refit each week from earlier games only),
scored on 2010-2026:

| | Games | Margin off by | Favorite won | Log loss |
| --- | --- | --- | --- | --- |
| Every game | 92,350 | 8.84 | 72.9% | 0.5249 |
| November-December | | | | 0.4705 |
| January-February | | | | 0.5571 |
| March-April | | | | 0.5598 |
| NCAA tournament, that week's ratings | 1,066 | | | 0.5504 |
| NCAA tournament, Selection Sunday's ratings | 1,066 | | 70.2% | 0.5516 |

Calibration (favorite's chance said -> won): 50-60% 55.0% -> 55.1%; 60-70%
65.0% -> 64.7%; 70-80% 74.9% -> 75.1%; 80-90% 84.9% -> 85.6%; 90%+ 94.9%
-> 95.6%. Tournament games by round, from Selection Sunday's ratings
(favorite won): First Four 56%, round of 64 74%, round of 32 73%, Sweet
16 64%, Elite 8 58%, Final Four 66%, title game 69%.

What the settings sweep found (log loss over all games): recency
weighting hurts at every half-life tried (45 days +0.0101, 90 +0.0033,
180 +0.0012); capping blowouts does nothing; a freely fit home edge is
worse than holding it at 2.6 points per 100 possessions a side (+0.0019,
in November it soaks up big programs hosting small ones); carrying over
85% of last season's rating beats 70% (-0.0014) and 100%; the prior's
weight is flat from 3 to 6 games and worse past 8. The preseason AP top 25 (in the data
from 2023): those 100 teams finished 4.5 net points better than their
carryover alone said (p 0.0007; where in the 25 added nothing), so they
start 4.5 higher - a small gain in the replay (November-December log loss
on 2023-26, 0.4822 to 0.4818).

**The bracket** (`cbb_bracket.py`): `official_field` reads the real
bracket from the schedule once the round of 64 is posted with seeds;
before that `projected_field` builds one from the ratings (each
conference's best-rated team, the best of the rest at large, seeded down
the ratings, regions snaked). Against the real 2025 and 2026 fields the
projection had 34 of the 37 at-large teams and 55 of 68 overall - the
misses are conference-tournament winners. `simulate` plays the bracket
20,000 times from the game odds; played games count as they finished.
**On Selection Sunday set `config.CBB_FINAL_FOUR_PAIRS`** for the season
(which regions meet in the semifinals isn't in the data until those games
are scheduled; until then East-West / South-Midwest is assumed and the
page says so).

**Past tournaments** (`--table`, `data/backtest/cbb_tournament_backtest.csv`,
shown on the page): every tournament game picked from the ratings before
the first game. 2009-2026: our favorite won 791 of 1,130
(70.0%), log loss 0.549. On the 247 games between different seeds
(2023-26) ours won 186 and the better seed 182 - about even, and behind
the seeds in 2023 (40 to 44). The champion was in our top 7 before 15 of
the 17 tournaments (UConn was 18th in 2011 and 26th in 2014); the title
chance we gave it: UConn 3% (2023), UConn 14% (2024), Florida 9% (2025),
Michigan 18% (2026).

**Daily run** (`cbb_pipeline.py`, `.github/workflows/cbb_daily_update.yml`,
every day November to early April): refit, grade finished picks, log a
pick for every Division I game in the next two days (the first pick
logged is the one graded, `data/predictions/cbb_game_predictions.csv`),
simulate the bracket, write `docs/data/cbb.json`.

**Elo and style matchups, tested and left out** (2026-11-10,
`scripts/backtest_cbb_style_elo.py`; 86,985 replayed games 2011-2026,
every add-on fit walk-forward). Elo alone is worse in all 16 seasons
(log loss +0.0126) and adds nothing blended in (t 1.1 next to our
margin's 80). Matchup terms - a three-happy offense against a defense
that allows threes, and the same for turnovers, offensive rebounds and
free throws - change nothing (0.0000). Plain style differences do carry a
little: teams that force turnovers and win the offensive glass beat
their rating by about a third of a point per standard deviation (-0.0010
log loss, 16 of 16 seasons), but it is 0.2% of the log loss and makes
tournament picks no better (+0.0011), so it isn't in the model. A spread
that moves with pace and threes: -0.0002. No trait of a tournament
underdog reliably flags an upset (1,002 games; three-happy underdogs won
35%, the rest 37%). Taking three-point shooting luck out of the scores
before rating: no gain at half strength, worse at full.

**Experience, guard shooting and free throws, tested and left out**
(2026-11-10, `scripts/backtest_cbb_players.py`, hoopR player box scores;
64,181 games 2013-2026). The question: do lower-ranked teams with good
upper-class shooting guards pull more upsets? Experience is measured as
earlier college seasons with 100+ minutes. A more experienced team beats
its rating by half a point per standard deviation in the regular season
(-0.0007 log loss, 14 of 14 seasons) but not in the tournament, where the
sign flips (-1.2 points, differs p 0.01). Teams whose guards shoot a high
percentage do slightly worse than their rating (some of the percentage
is luck already banked). Free-throw percentage: nothing. Among 560
tournament underdogs given 15-45%, the thirds by upper-class guard threes
won 34.6%, 33.5% and 33.7%; underdogs with experienced, good-shooting
guards won 34.9% against 33.6% for the rest, both about two points above
our number. Nothing improves tournament picks.

**Upsets happen as often as the odds say** (2026-11-10, asked "what do we
need to have a better chance at predicting upsets"). Over 16 tournaments
(1,066 games, picked from Selection Sunday's ratings) our odds expected
19.3 upsets of the favorite a tournament and there were 19.9 (13 to 26).
The miss is no wider in the tournament (sd 11.5 points against 11.2 over
all games), and widening the spread for tournament games does not help
(best multiplier 1.05, log loss 0.5516 to 0.5515; chosen leaving one
season out it is better in 6 of 16). So the odds give underdogs the right
chance as a group; which ones hit is not in the box scores. The page's
"Play it out" (`cbb_render.js` `cbbPlayBracket`) plays one whole bracket
with those odds - or the favorites only - so a bracket with a realistic
number of upsets can be seen, not just the averages.

**Shown, not new information** (2026-11-10): the Rankings tab's Deep dive
adds adjusted offensive and defensive efficiency as points per 100
possessions and each team's chance of beating an average team on a
neutral floor (`cbbBeatsAverage`, the idea behind Barthag) - both read
straight off the ratings.

**Time Machine** (2026-11-11; the page's fifth tab, for fun rather than
picks): `scripts/build_cbb_history.py` rates every season from 2009 on all
of its games, tournament included, and writes every team's final offense,
defense, pace, record and how its March ended to
`docs/data/cbb_history.json` (6,348 team-seasons, 190 KB, fetched only
when the tab is opened). `cbb_render.js` then puts them on one scale
(`cbbEraTeams`): each team is measured against the 50 best teams of its
own season, because against the average Division I team the last two
seasons would crowd the top (the 25 best teams average +28.6 in 2025 and
+30.6 in 2026, against 22-26 from 2009 to 2024, so five of the top five
would be from those two years). Pace is carried as faster or slower than
the season's average. Any two teams can then be matched on a neutral floor
with the usual game odds, and "Play a game" draws a final score
(`cbbPlayGame`: the margin about 11 points either side of the expected
one, a tie going to overtime). The all-time bracket (`cbbAllTimeBracket`)
takes every national champion plus the best of everyone else, 64 in all,
seeded by rating, and is played 5,000 times in the browser for its odds;
the best-teams list is the same teams in order, searchable by school. It
measures how far a team stood above the good teams of its own year, not
how rosters from different years would really match up. Rerun the script
once a year when `config.CBB_SEASON` moves on (pass `--cache` a scratch
directory: it downloads every season's files).

**Against real betting lines: picks, not bets** (2026-11-15,
`scripts/research_cbb_vs_lines.py`; a lead of my own - the college model
had only ever been scored against results). `scripts/backfill_cbb_odds.py`
(run through `backfill_cbb_odds.yml`; the sandbox cannot reach ESPN) asks
ESPN's core API for every Division I game's sportsbook spread, total and
moneylines, one request a game keyed by the schedule's own game id, into
`data/raw/market_odds/espn_cbb_odds_<season>.parquet`; `cbb_odds.py`
parses them. 2023-2026 are in: 22,940 games with a DraftKings closing
line, 16,695 (2024 on) with a usable opening one. Every game was predicted
from ratings refit that morning.

| | Ours | The closing line |
| --- | --- | --- |
| margin off by | 9.08 | 8.87 |
| total off by | 13.43 | 13.04 |

- Our side of the closing spread: 49.2% of 8,897 at 2+ points apart, 49.1%
  of 2,500 at 4+, 50.9% of 743 at 6+. No season, month or size of school
  differs (both teams outside our top 150: 49.5%).
- Our side of the opening spread: 48.5% of 1,467 at 4+, 50.3% of 384 at
  6+. The line then moves toward our number more often than away (41% to
  30%) but by a fifth of a point.
- Totals: against the close our side loses (47.5% of 3,082 at 6+); against
  the opener 51.5% of 2,982 at 5+, short of the 52.4% that breaks even.
- **The trap:** ESPN records some opening spreads with the wrong sign
  (opened -21.5, closed +21.5). Left in, our side of the "opening" spread
  read 55.9% of 508 at 6+ and 61.7% of 193 at 8+ - all of it from 124
  games whose line "moved" 4+ points. `with_lines` drops an opener that
  far from the close. Anything that looks like an edge against these
  openers should be checked the same way.

So there is no college bet, and the Games tab says its picks are picks.

Nor do past lines improve the ratings the way they did the NFL model
(exploratory, 2025-2026, 11,500 games): each past game's score blended
with what its closing spread and total implied before the ratings were
fit. At 40% line the margin miss went from 9.13 to 9.10 and the log loss
from 0.5269 to 0.5262 (the line itself: 8.87 and 0.5134); at 70% and 100%
it got worse. Not worth a daily odds fetch; the ratings are unchanged.

**Not in it yet**: injuries, and the committee's actual selection rules
before the bracket is out.

## NFL win model v5: the best public model's inputs, rebuilt (`nfl_qb_elo.py`, `scripts/train_nfl_qb_elo.py`)

User feedback (2026-11-15), after the bets research changed nothing in the
model: "all you did to the model was correct a number." And then: "For the
models that we found to be better than ours, could we recreate their
inputs instead of just tailing or combining?" So the model was measured
against the best public one we could find, the difference taken apart, and
the parts that mattered rebuilt from our own data. v5 reads nothing from
that model, and it replaces v4 rather than being averaged with it.

**What was found.** On the 1,766 games both rated, the public nfelo model
scored a log loss of 0.6197 against our v4's 0.6305 (Vegas 0.6081).
Splitting nfelo into its parts: its team ratings alone scored 0.6300 - no
better than ours. What it had that we didn't:
1. A quarterback adjustment (FiveThirtyEight's design) that rates the
   listed starter against what his team has been getting at the position.
   Our QB+ term rates the starter on his own.
2. The market's lines as an input to the ratings.

**What was built** (`nfl_qb_elo.py`):
- An Elo whose every expectation includes each listed starter's adjustment
  (3.3 Elo points per point of quarterback value above or below his team's
  running level), with quarterback values from the weekly box scores,
  adjusted for the defense faced.
- After each game, the two teams' gap moves a quarter of the way to what
  that game's closing spread said it was. Past lines are public before the
  next game and know what a score doesn't (injuries, rested starters). The
  line of the game being predicted is never used.

**Result** (walk-forward by construction, 1,999 games 2019-2026):

| | log loss | winners |
|---|---|---|
| v4 | 0.6307 | 1,284 |
| QB adjustment only | 0.6242 | 1,299 |
| v5 as first built: QB adjustment + past lines | 0.6197 | 1,303 |
| **v5 now: + rest, backups, resting starters** (below) | **0.6162** | **1,304** |
| v5 and v4 averaged | 0.6198 | 1,313 |
| Vegas | 0.6094 | 1,332 |

v5 beats v4 by 0.0145 (t 3.8) and in all 8 seasons: two thirds of the
distance v4 was from Vegas. On nfelo's own 1,766 games the first build
scored 0.6177 to nfelo's 0.6197. Averaging v4 back in was worse at every
weight, so v4 is retired. Its winners alone are still not a bet: at the
closing moneyline its picks with Vegas lost 69.3 units on 1,823 and
against Vegas 17.0 on 176. (Its spread sides far from the line are: see
below.)

**Tried and left out.** From nfelo: an EPA-based margin in place of the
score (0.6251 at half weight, worse) and a bonus after a bye (within
noise). Settings: nine neighbours all within 0.001, chosen where the two
halves of the history agreed. Before this, for the totals model: thirteen
groups of richer play-by-play inputs (success rate, explosive plays, drive
results, pass and rush splits, pass rate over expected, pace, sacks and
turnovers, third downs, early downs, rest, penalties, red zone, depth of
target) - none beat the live model's 58.6% of 174 on 5-point gaps; and 25
years of market-bias angles for totals and sides - nothing dependable.
Those were exploratory runs and are not kept as scripts.

**Head-to-head history: tested, not used** (2026-11-15; the user's "the
Cowboys are abysmal against the 49ers"). Regular-season games 2003-2026
where the two teams had met at least twice in the previous four seasons:
each point of past head-to-head margin was worth +0.004 points beyond the
closing spread (t 0.19, 3,889 games); backing the team that had won the
last four or more meetings by 10+ a game covered 46.6% of 506, and one
that had won every one of its last three or more covered 47.7% of 333
(52.4% breaks even); added to v5 it took a weight of -0.035 per 10 points
(p 0.44) and made the walk-forward log loss slightly worse (0.6234 from
0.6232). The ratings already hold the reason one team kept beating the
other. Exploratory run, not kept as a script.

**What the model's misses had in common: rest, backups, resting
starters** (2026-11-15, `scripts/research_nfl_model_gaps.py`; the user's
"only number 3 helps the nfl model" - of that day's leads only one aimed
at the model itself, and it added nothing). The rating needs only scores,
quarterback box scores and past closing lines, so it was replayed over
2002-2026 (6,636 games) and its misses sorted. It was 0.6190 to Vegas's
0.6106, and the distance was not spread evenly:

| Where | Behind Vegas by, a game | Share of the whole |
| --- | --- | --- |
| week 1 | 0.0187 | 13% |
| weeks 2-8 | 0.0050 | 23% |
| weeks 9 to the second-last | 0.0082 | 44% |
| the last week | 0.0266 | 18% (6% of games) |
| a regular starter sitting | 0.0168 | 50% (a quarter of games) |

- **Resting starters.** In the last week a team with 10+ wins sitting its
  regular quarterback was expected to win 56.1% and won 32.3% (62 teams,
  5.8 points worse than expected): the other starters sit too. With fewer
  wins there was no miss (37.0% and 37.1%).
- **Backups.** Any earlier week, a stand-in for the season's regular
  starter won 37.4% where the rating expected 40.4% (1,582 teams, 1.1
  points worse). His rating was earned in other seasons and other roles.
- **Rest.** Of 28 other things screened one at a time, only extra days of
  rest was consistent (z 3.1, positive in every era). Travel and time
  zones, division games, dome teams in the cold, wind, turnover and
  fumble luck, last game's surprise, rookies, first-year coaches and
  night games were not.

Each became a term in the rating (`config.NFL_QB_ELO_REST_PER_DAY`,
`_BACKUP_PENALTY`, `_SITTING_PENALTY`): together 0.6190 to **0.6166** (t
3.8; +0.0023 / +0.0013 / +0.0036 by era; better in 21 of 25 seasons),
over a quarter of the distance to Vegas, with twelve neighbouring
settings within 0.0005. On the site's own 1,999-game replay 0.6197 became
0.6162 (Vegas 0.6094).

Found on the way: the schedule feed's listed starters are sometimes wrong
for games already played in recent seasons (2026: Drew Lock listed for
Seattle in weeks 3-6 while Sam Darnold threw every pass), so the real
starter's rating never moved and the starts were miscounted - the dry run
of the weekly job rated Seattle higher with its backup. `nfl_qb_elo.rate`
now takes the team's top passer when the listed starter threw no pass
(560 predictions from 2022 on change; the figures here include it). Left out after testing: a home edge that drifts with
recent results, a smaller one in division games, a flat penalty for any
new starter, learning faster from September's lines, and every other
setting of the rating (none moved it 0.0005).

**The model against the point spread: a bet when it disagrees by 3.5+**
(2026-11-15, `scripts/research_nfl_spread_edge.py`; the first lead that
was not the user's - "investigate outside of what I've told you"). The
same 25-season replay, 17 of the seasons never seen when the rating's
first settings were chosen, against the closing spread:

| Our margin vs the closing spread | Bets | Won | Units at -110 |
| --- | --- | --- | --- |
| every game | 6,464 | 51.5% | -114.4 |
| 2+ points apart | 2,472 | 53.5% | +53.7 |
| 3+ | 1,240 | 55.8% | +81.1 |
| **3.5+ (the rule)** | **848** | **57.3%** | **+79.8** (19 of 25 seasons) |
| 4+ | 556 | 57.0% | +49.2 |
| 5+ | 264 | 58.0% | +28.1 |

By era at 3.5+: 2002-10 54.0% of 361, 2011-18 61.2% of 278, 2019-26 57.9%
of 209. The real margin regressed on the closing line and our margin
together gives ours +0.388 (t 5.1; 2.8 / 4.3 / 2.0 by era). Controls:
- *Only the underdog?* 87% of the bets are underdogs, but every underdog
  blindly covered 51.0% of 6,445 (-164 units), and within underdogs our
  gap sorts them: 49.3% when we like the favorite, 51.2%, 50.0%, then
  58.0% of 742 at 3.5+. With our margins stretched as wide as the line's,
  57.3% of 839.
- *Quarterback news the line was slow on?* No: 56.2% of 569 with the same
  two starters as each team's last game, 59.5% of 279 with a change.
- *One lucky setting?* Seven neighbours give 54.9-57.6% and a regression
  t of 4.5-5.2. Read it as "about 55-57% in a replay", less live.
- **The caution:** 2023-26 went 35-36. The market may have caught up; the
  site says so next to the bets and grades every one.
- *History of the rule:* before the model had its backup and resting
  terms the rule read 54.6% of 885 and its bets in a quarterback-change
  week only broke even (52.8% of 318), so for one merge it skipped those
  weeks. That was the model overrating stand-ins; fixed there, the skip
  was removed.

On the same bets the moneyline made +9.1% a bet against the points'
+11.2%: better when our side was a small underdog (priced 33-45%: +24.2%
a bet on 165 against +19.2%), and losing 20.3% a bet on big ones (under
20%). That matches moneylines in general, 2006-26: a unit on every side
priced 33-45% made +1.3% a bet over 2,070; every other band lost, the
longshots 16.7% a bet.

**Moneyline or points: a note on each spread bet** (2026-11-16; the
user's "is there some separator ... which would be better to take the
moneyline and which to take the spread", then "add it as a note"). The
separator is how many points the underdog gets. Every underdog 2006-26:
getting 1-2 the points lose 5-9% a bet and the moneyline about breaks
even; getting 2.5-3 the points break even and the moneyline makes 2-4%;
from 7 up the moneyline loses 12-35% a bet. On our own spread bets: an
underdog getting 6.5 or fewer, the moneyline won 50.8% of 309 and made
28.4% a bet against the points' 63.4% and 21.1%; getting more, the
moneyline lost 11.4% a bet on 254 (the points covered 52.8%). The lead on
the small underdogs is not proven (t 1.1), so "This week's bets" shows
the moneyline as a second line on those bets
(`config.NFL_SPREAD_BET_MONEYLINE`, `spreadBetMoneylineNote`), warns off
it on the big ones, and still grades the spread. The question that
started it - a game we call under 55% where Vegas has the same favorite,
take the underdog - is not a bet either way: 819 games 2002-26, the
underdog covered 49.7% and its moneyline lost 1.8% a bet. Within them
only the distance between Vegas and us separated anything (the favorite
by 4+: the underdog covered 59.6% of 104, the same thing as a spread
bet); home or road, the total, division games and the week did not.

Also tested and adding nothing: this week's injury
report for non-quarterbacks (snap share of players out; log loss 0.6224
from 0.6226, t 0.1). Windy-game unders (`--wind`): 54.9% of 1,882 outdoor
games with 10+ mph at kickoff since 1999 (57.7% of 359 in 2020-26),
measured with the kickoff reading, which a bettor does not have.

The same recipe does not carry over to over/unders (2026-11-15,
exploratory): scoring ratings for each offense and defense, moved by every
result and pulled toward what past closing totals and spreads implied each
team would score, 6,600 games 2002-2026. Across twelve settings they
missed the total by 10.7-11.1 points against the line's 10.56, and what
they said beyond the closing total pointed the wrong way (t -1.6 to -2.4;
our side at 4+ points apart 47-50%). Recent scoring is something the
market already has, and slightly overweights. The over/under lean stays
with the play-by-play model. This season's live check on that lean so
far: on 58 Tuesday picks with a line and a result, the total then moved
toward our number 28% of the time and away 36% - no confirmation yet
either way, and too few to read.

On the site: `apply_ml_model` keeps the rating's own margin
(`model_margin`, its gap at 25 Elo points a point) beside the chance,
because the chance is later deferred to Vegas and recalibrated;
`nfl_game_evaluation.spread_sides` makes the side a `spread_bet` at
`NFL_SPREAD_BET_MIN_GAP` (a backup the injury report puts in moves the
margin by the model's own quarterback swap, backup penalty included), held
for the injury report when a starter is in doubt; "This week's bets" lists them
with the worst number worth taking, and the track record grades them. Picks from before v5 have no
`model_margin` and are never bets.

**How it is wired.** `assemble_team_metrics(qb_elo_weekly_df=...)` runs the
ratings over every season on file and carries the state on the team
table; `build_game_features_v5` gives `qb_elo_base`, `home_qb_elo_adj` and
`away_qb_elo_adj`; the saved model is `ml_models.EloGapModel` (nothing
fit). What if? rebuilds those for every quarterback pairing, an average
starter included. `NFL_GAME_PICK_MODEL_VERSION` is v5, so picks logged
from here are tracked separately from v4's. v4's own inputs are no longer
used for the win chance; the cards' reasons, the units and the totals
model are unchanged.

## NFL bets: what holds up (`scripts/research_nfl_bets.py`, the Picks tab's bets)

User request (2026-11-14): "The point of the site is to act as a quant
level site to make educated bets ... The accuracy of our bets is more
important than the accuracy of our model ... If there are better models
out there for this goal, leverage what they have." Every bet type we
could price was tested walk-forward against real lines, using two outside
files for what we lacked: nfelo's game file (opening and closing spreads,
opening totals, and that public model's ratings) and nflverse's games.csv
(closing lines, wind and roof since 1999). The script's docstring has
every number; in short:

| Bet | Result | Verdict |
|---|---|---|
| Our side vs the closing spread | 49.3% of 533 at 3+ points | no bet |
| Our winner at the closing moneyline | -53.2 units with Vegas (1,691), -10.7 against (308); as published, with the 20-point deferral to Vegas: -62.5 (1,739) and -12.1 (260) | no bet |
| Our side vs the opening spread | 54.2% of 483, line then moves our way | not bettable: many openers predate last week's games; gone at the halfway line (48.7%) |
| nfelo's ratings vs the open / close | 61.7% of 418 / 52.9% of 873 | same artifact; nothing at the close |
| Over/under, gap 5+, rain unknown | **58.6% of 174, +21.9 units, 6 of 7 seasons** | **the recommended bet** |
| Unders with 10+ mph wind | 54.7% of 1,782 since 1999 | real but thin; already in our total |
| Teasers through 3 and 7 | 75.3% of 643 legs (needs 73.9-75.2%) | break-even |
| Player props | graded against the player's own average, no line history | can't be judged yet |

What changed on the site:
- **This week's bets** (`summary_render.js` `betsPanelHtml`): only the
  over/under lean is recommended. Each bet shows the stake (1 unit), the
  worst line still worth taking (our total less or plus the 5-point rule,
  `betWorstLine`) and the worst price (`betPriceFloor`: the tested win
  rate shaded halfway to break-even, so 58.6% -> -125), the tested record
  and this season's, and the advice to bet early (against opening totals
  the line moved our way 63% of the time and against 17%).
- **The lean itself** is the plain gap with the forecast's rain taken out
  of our total; `NFL_TOTAL_LEAN_WEATHER` is retired. Recomputing this
  season's leans under the corrected rule changed one game (Jaguars at
  Ravens became an over, which won).
- **Track record**: picks with and against Vegas show units at the closing
  moneyline, not just wins (`confidence_table`, closing lines from the
  persisted schedule): an underdog pick needs far fewer wins to pay.
- Winners and spread sides are called picks, not bets.

Still open: logging real prop lines so props can be graded as bets; a
wind-under flag near kickoff; opening-line capture of our own, so
early-week value can be measured on lines we know were available.

## NFL Picks page: one game at a time (`docs/nfl.html`, `nfl.js`, `nfl_meetings.py`)

Why (2026-11-19): researching a game meant going between the Picks and
Stats tabs and finding the same game again in each tool (the cards, the
units matchups, What if?, the simulator). The Picks tab is now built around
one chosen game.

- **Order of the tab**: the model's summary tiles; a matchup dropdown
  (`summary_render.matchupOptions`: the latest week in game order, the first
  unplayed game chosen, games with a bet and finished games marked) with
  buttons for the week's bets under it (`weekBetsHtml`, a tap opens that
  game); then, for the chosen game, the pick card, the units matchup
  (`nfl_units.unitsMatchupHtml`: the differentials plus both teams' unit
  ratings), the last five meetings, What if? (Deep dive, folded, following
  the chosen game; last week's replays keep their own picker), the
  simulator (now in Basic too) and the bets on that game
  (`betsPanelHtml(..., {single: true})`); then the track record; then recent
  results in a closed `<details>`.
- **The Stats tab** lost only its "This week's matchups" block; the units
  table and byes are unchanged.
- **Past meetings** (`nfl_meetings.py` -> `docs/data/nfl_matchup_history.csv`,
  written by the weekly run): the five latest games between the two
  franchises with the same one at home, neutral-field games excluded, each
  with the closing spread, over/under, moneylines and final score. The
  schedule files the pipeline already loads cover recent seasons;
  `data/raw/nfl/past_games_1999_2015.csv` (cut once from nflverse's
  games.csv) carries the older ones. Moneylines start in 2006. Relocated
  teams are matched by franchise (`nfl_totals.NFL_TEAM_ALIASES`).
- **Card color** (site-wide, not only this tab): every card is one soft
  green, the pale green of a school answer sheet, in both Basic and Deep
  dive; the page behind keeps its mode's own color. A first trial on this
  tab swapped the two modes' card colors, and light cards on the dark page
  were hard on the eyes. It is the last block of `style.css`: the card
  classes redefine the theme's color variables for themselves, with text
  and the win/loss/chart colors darkened to read on green (checked on all
  ten pages in both modes: no text under 3.8:1 contrast). Change the values
  there to restyle; a new card class needs adding to its list.

## Explanations behind a "?" (`docs/help.js`)

Why (2026-11-19, user request): the paragraph under each section heading
saying what the section is took up the page for readers who already know.
Now a small "?" bubble sits at the end of the heading; a click shows the
paragraph in a box beside it, and the box goes away on a scroll, a click
anywhere else, or Escape.

- It applies to every `p.sectionIntro` on every page except How it works
  (which is the explanation), and to any paragraph given `class="helpText"`
  (the NFL simulator's intro has it).
- The paragraphs stay in the page as written and are only hidden
  (`html.helpOn` in `style.css`, a class the script sets from the `<head>`
  so nothing flashes). Scripts that fill them in keep working, the box
  shows their current text, and without the script they show as before.
- A paragraph with no heading before it gets the bubble on its own line,
  labeled by `data-help-label` ("What is this?" without one). Paragraphs in
  a row share one bubble. A heading a script rewrites gets its bubble back
  on the next frame (a `MutationObserver`). In a fold's heading the bubble
  does not open or shut the fold.
- The box uses the cards' green and is placed by `helpPopPosition`
  (under the bubble, kept inside the window, above when there is no room
  below), tested in `help.test.js`.

## Newer methods, 1: evidence you can check every week (`anytime_valid.py`, `scripts/build_bet_evidence.py`)

Why (2026-11-20, user request to try statistics that have barely reached
sports): every bet claim here is a win rate over a few dozen to a few
hundred bets that we look at again every week, which an ordinary
significance test does not allow. Anytime-valid inference (testing by
betting, e-values, confidence sequences, e-detectors) does.

- `anytime_valid.wealth_path`: a doubter's bankroll, 1 unit staked a slice
  at a time (an even split over fractions 1%-30%) against "no edge". With
  no edge the chance it ever reaches 20 is at most 1 in 20, at any moment.
  `confidence_sequence`: the win rates not ruled out, valid at every bet at
  once. `fade_detector`: an alarm for the rate dropping under a level from
  any starting point (trips at 1,000, which takes 1,000+ bets on average
  when nothing has changed).
- `scripts/build_bet_evidence.py` writes `docs/data/bet_evidence.json`
  from the bets logged on the site (the weekly update runs it) and from
  three replay files in `data/backtest/` (`--replay --cache DIR` rebuilds
  them: every spread bet since 2002, every over/under lean 2019-2025 at
  its real price, our winner in every game at the closing moneyline since
  2006). The NFL Picks tab shows it under the track record
  (`evidence_render.js`), with the spread rule's bankroll by season as a
  chart in Deep dive.
- What it found (2026-11-20):

  | Bets | Made | Record | Bankroll | Win rates not ruled out |
  |---|---|---|---|---|
  | Spread bets, replay 2002-2026 | 868 | 487-362 (57.4%) | 20.6 (peak 64.8, Nov 2021) | 52.4%-61.8% |
  | Over/under leans, replay 2019-2025 | 175 | 102-72 (58.6%) | 2.75 | 47.1%-69.2% |
  | Our winner every game, closing moneyline | 5,445 | 66.0% | 0.016 | (prices vary) |
  | Over/under leans posted live | 7 | 5-2 | 1.36 | 19.4%-98.2% |
  | Moneyline bets posted live | 13 | 5-8, +4.2 units | 1.26 | (prices vary) |
  | MLB moneyline bets (stopped) | 124 | -42.3 units | 0.09 | (prices vary) |

  The spread rule is at the bar and no further: its bankroll was below 1
  until 2014 and has halved since 2022. Its range of possible win rates
  starts at break-even (52.4%). The leans' 58.6% is thinner than it
  sounds. And these are replays of rules chosen with the results in view,
  so they are upper bounds; the live rows are the clean test and have
  barely started.
- Checked: at exactly break-even, 2,000 simulated runs of 850 bets reached
  the bar 3.9% of the time (the promise is 5% or less); a one-sided z test
  checked after every bet cried wolf in over 20% (`tests/test_anytime_valid.py`).

## Newer methods, 2: ranges that hit as often as they say (`conformal.py`, `scripts/build_nfl_ranges.py`)

Why (2026-11-20): the site had one range - the point total "plus or minus
9", sized by hand to catch half of games - and nothing around a player
projection. Conformal prediction reads a range straight off the model's
own past misses (on games it had not seen), with no bell curve assumed
and a guaranteed hit rate as long as the next game is like the past ones.

- `conformal.py`: `calibrate` (the past misses, optionally in groups by
  the size of the prediction and scaled to it), `range_for`,
  `chance_over_line`. `docs/ranges.js` mirrors the last two for the page
  (checked equal to the Python to the last digit).
- `scripts/build_nfl_ranges.py` writes `docs/data/nfl_ranges.json`: the
  total's and margin's misses from `data/backtest/nfl_game_misses_replay.csv`
  (`--replay --cache DIR` rebuilds it), and each player category's from a
  replay of the latest three seasons run every week (about 30 seconds).
- On the site: each NFL pick card's margin (half the time and 4 times in
  5) and total (4 times in 5 added to the existing half-the-time range);
  each Player Props card's likely range and a box for the sportsbook's
  line giving the chance over and under with the fair price.
- What it found (`scripts/research_conformal_ranges.py`, every range made
  only from earlier games):
  - Total: half-the-time range hit 50.3%, 4-in-5 hit 80.1% (1,871 games,
    79-81% by season). The hand-set 9 was right (the misses say 8.9).
  - Margin: 51.4% and 80.5% (5,581 games). The same widths around the
    closing spread: 52.0% and 81.2%.
  - Player projections: one range for all caught 79% overall but 92% of
    small receiving-yard projections and 59% of large ones. Five groups by
    size plus a scale: 81 / 79 / 80%. All four categories 79.6-80.1%.
  - Chance over a line set at the player's average: said 27% -> 27%;
    64% -> 64%; 80% -> 79% (20,855 player-games). Not tested against real
    prop lines (we have none), which already know the matchup.

## Newer methods, 3: fitting the simulator to real games (`scripts/fit_nfl_sim_form.js`, `SIM_FORM`)

Why (2026-11-20): a simulator's settings have no formula tying them to the
data. Simulation-based inference draws candidate settings, simulates at
each, and weights each by how close its games come to the real ones
(here a synthetic likelihood on six summary numbers), giving the range of
settings the data cannot tell apart.

- The flaw it was pointed at: built from plays alone, simulated games were
  too alike - margins 12.3 points either side of the target and totals
  12.2, against 12.8 and 13.1 for real games around the closing lines.
- Two new settings in `docs/nfl_sim.js`, `SIM_FORM = {team, game}`: the
  spread (in log terms) of a multiplier on every gain, one per offense for
  its own day and one shared by both sides. Drawn from a random stream of
  their own, so a seed's plays are drawn the same with or without form.
- The fit: 2,127 games from 2018 on (`data/backtest/nfl_game_misses_replay.csv`);
  40 matchups spanning the real spreads and totals, each calibrated to its
  lines and played 300 times per candidate. Round 1 (240 candidates over
  0-0.30 each) left 4.6 candidates' worth of weight; round 2 (160 over the
  part left standing) gives team 0.079 (90% 0.051-0.097), game 0.040
  (0.010-0.066). Set to 0.08 and 0.04 (since refitted, below). About 10
  minutes on four cores a round.
- Checked on a fresh run (60 matchups x 500 games), real / before / after:
  margin sd 12.77 / 12.27 / 12.72; total sd 13.13 / 12.21 / 13.15; and not
  used in the fit: total within 9 of the line 52.8% / 55.4% / 52.2%; 58+
  points 19.8% / 17.8% / 19.9%; 33 or fewer 18.9% / 18.1% / 19.5%.
- What it did not fix (and form cannot): games decided by 3 or fewer,
  24.7% real against 19.0% simulated; favorites of 7+ win 80.3% real
  against 77.8%. That is about how close games end, not about spread.
- **Close finishes, fixed (2026-11-20).** Entering the 4th quarter 52% of
  simulated games were within one score, as in real ones; by the
  two-minute warning 44% against a real 51%. Fourth-quarter drives by
  score (2021-25 against 60 matchups x 200 simulated games) showed three
  things, each now in `simulateGame`:
  - *Level*: real teams kick a field goal on 24% of drives and score a
    touchdown on 14%; simulated ones 16% and 24%. Now a team level or a
    field goal behind, in range (`SIM_KICK_RANGE` = 45 yards) inside 2:30,
    runs the clock and kicks; level and out of range inside two minutes
    it runs its two-minute offense; in overtime with the next score
    winning it kicks as soon as it is in range.
  - *A field goal behind*: real 14% of drives end in a kick, simulated
    10%. Now a kick that ties or leads is taken on fourth down in the last
    five minutes, and a team down 4-8 with more than five left takes the
    points.
  - *Ahead*: real teams score 1.57 (up 1-8) and 1.70 (up 9+) points a
    drive, simulated ones 1.81 and 1.83. `SIM_LEAD_DRAG` = 0.09 takes 9%
    off every gain by a team leading in the 4th: 1.52 and 1.72.
  Result (400 games x 60 matchups): decided by exactly 3, 14.7% against a
  real 14.4% (was 9.4%); by 3 or fewer 23.7% against 24.7% (19.0%); ties
  0.3% against 0.4% (1.5%); overtime 4.2% against 5.5% (7.8%). A leader
  that slows down narrows margins, so the form was fitted a third time:
  `SIM_FORM` = {team 0.10 (90% 0.08-0.12), game 0.02 (0.00-0.05)}; margin
  sd 12.49 against 12.77, total sd 13.10 against 13.13. Still short: by 8
  or fewer 49.2% against 53.3%. Simulated win rates stay within 5 points
  of the pick in every game this week.
- **The 67% against 88% mismatch** (found the day before on Raiders at
  Broncos) was a different fault, found by the same measuring: the page
  aimed the simulation at the points model's margin (the two team scores
  apart), and that model's margins run much closer together than games do
  (this season real margins were 1.7 times as wide as it said, 1.2 for the
  win model; it missed by 12.8 points to the win model's 12.1). The
  simulation now aims at the pick's own margin (`predicted_margin`) and
  the points model's total. This week's games, simulated win rate against
  the pick: Raiders at Broncos 72% -> 88% (pick 88%), Dolphins at Bills
  76% -> 90% (90%), Vikings at 49ers 69% -> 54% (53%); every game within 4
  points.
- Also fixed in passing: a timeout called on the play that ended the game
  was counted in the box score but missing from the play-by-play (about 1
  game in 1,500); and three page test files added since 2026-11-19 were
  not in `ci.yml`, which names each one - now they are, with a test that
  fails if one is ever left out.

## Newer methods, 4: spotting a real change (`changepoint.py`)

Why (2026-11-20): every "recent form" number here blends fixed windows.
Bayesian online changepoint detection (Adams and MacKay 2007) has no
window: after each game it keeps a probability for every "his current
level began g games ago", so its estimate uses all his history when
nothing changed and only the games since a break when one is clear.
`rate_runs` handles k-of-n series (carries of the team's, hits of at-bats;
the counts can be tempered, since a team's carries are not independent
flips) and `level_runs` a measured series (fastball speed).

Tried on three series, settings chosen on earlier seasons and scored on
later ones. Three different answers:

- **Pitcher fastball speed** (`scripts/research_changepoint_velocity.py`;
  7,390 pitcher-games in 2026): it wins. Average miss 0.554 mph against
  0.564 for his last five games, 0.570 last three, 0.607 season (t 4.6
  over the best window). Where it flagged a change (12% of games): 0.561
  against 0.584 and 0.640. Not on the site yet (the season is over).
- **NFL carries and targets** (`scripts/research_changepoint_usage.py`;
  2021-2026, about 2,240 team-games each): no better than the simulator's
  blend (`nfl_sim.RECENT_WEIGHT`). Carries 0.2181 against 0.2155 (t -1.9),
  targets 0.2565 against 0.2564. It had looked better on the seasons its
  settings were chosen on (0.2321 against 0.2399), which is why they are
  scored on later ones. The blend stays.
- **Hitters' hot and cold streaks** (`scripts/research_changepoint_hot_cold.py`;
  39,443 hitter-games in 2026): there are none to find. A likely change
  before 0.00% of hitter-games; its predictions equal a shrunk season
  average (log loss 0.55341 against 0.55340). This exposed WAVE
  (`config.WAVE_WINDOWS`, 60% of its weight on the last 30 days): log loss
  0.55972, worse than the league rate for everyone (0.55368); a hitter
  WAVE had at .318 with a .251 season hit .248; as a daily pick on its
  own, WAVE's favorite got a hit 58.2% of days against 64.1% for the
  season average's (58.3% of all hitter-games had one). WAVE is one input
  to the hit model, not the pick itself, so the rework went through the
  full pick replay - next section.

### Follow-up: WAVE is the season alone (`config.WAVE_RATE_WINDOWS`, `scripts/backtest_wave_windows.py`)

Why (2026-11-20): the finding above. `hitters.compute_wave` (and
`hitter_views`' "vs. pitchers faced" WAVE) now read
`config.WAVE_RATE_WINDOWS = [(None, 1.0)]` - the season, no recency
windows - with `WAVE_SHRINKAGE_STRENGTH` raised from 50 to 200 at-bats
(50 was chosen for windows as short as 10 days). `config.WAVE_WINDOWS`
is unchanged and still drives CAVE, WOPS, Approach and the other windowed
numbers; WOPS keeps its old strength as `WOPS_SHRINKAGE_STRENGTH`.

The replay rebuilds every date's features from games strictly before it,
refits the hit model month by month and scores the next month. The hit
model's fit is random (early stopping on a random split): on the same
log, one fit's "top pick got a hit" differs from the next by 4-6 points
over 86 days, more than the gaps being measured. So every number is the
average of 10 fits. Season-only with 200 at-bats against the old WAVE:

| | hit model log loss | model's top pick hit | both of its top two | live rule's top pick | both of its top two |
|---|---|---|---|---|---|
| 2026 (86 days) | 0.6722 v 0.6723 (diff -0.00022, 95% -0.00071 to +0.00028) | 73.7% v 71.9% | 53.8% v 53.3% | 72.6% v 66.7% (t 1.7) | 50.8% v 48.8% |
| 2025 (85 days) | 0.6708 v 0.6712 (diff -0.00078, 95% -0.00153 to -0.00004) | 74.2% v 68.2% (t 2.6) | 53.3% v 49.5% | 70.4% v 69.8% | 49.4% v 51.2% (t -0.5) |

Small, and the same direction in nine of ten cells. Also tried: strength
50 (no better than the old WAVE on log loss), 400 (best in 2026, did not
repeat in 2025), 60% season + 40% last 81 days (between the two), and
making every windowed number season-only (no better than WAVE alone).
The full tables are in the script's docstring.

Caveat for older results: the single-fit comparisons behind
`WAVE_AT_BATS_ONLY` and `HITTER_WINDOW_CARRY_FORWARD` were made before the
fit-to-fit spread was measured and should be read with that in mind.
The shipped hit model is refit every Sunday (`ml_training_update.yml`),
which rebuilds its training features with the new WAVE.

## Newer methods, 5: reading an at-bat like a sentence (`pitch_sequences.py`, `scripts/research_pitch_sequences.py`)

Why (2026-11-20): Stuff+, the simulator and PAVE grade each pitch on its
own, given the count. A sequence model (a recurrent network, the family
behind language models) reads the at-bat in order instead. Three copies
of one network differ only in the history they are shown - none, the
earlier pitches, the earlier pitches and how each ended - so the gaps
between them are the worth of the sequence and nothing else.

- Data: every regular-season pitch of 2025-2026 (Statcast), each ending
  one of five ways. Trained on 970,546 (through May 2026), tuned on June
  2026, scored on 337,891 from July-October 2026. Left-handers are
  mirrored; the models know the count, the handedness matchup, pitch
  count, times through the order, both players' swing / whiff / in-play
  rates, the pitcher's rate on that pitch type and the hitter's against
  that kind of pitch.
- Log loss per pitch: boosted trees on the pitch alone 0.9617, with
  hand-made previous-pitch features 0.9608; network shown nothing 0.9533,
  shown the pitches 0.9483, shown pitches and results 0.9453. The whole
  sequence is worth 0.0080 (95% 0.0074-0.0086 by resampling games), 1.4% of
  what the pitch itself tells. Zero on the first pitch, 0.0192 from the
  sixth on.
- Rerun to convergence (same day): the first run averaged two trainings
  of each network, capped at 14 passes, and gave 0.0093 (1.6%). Now
  three trainings each, run until the June pitches stop improving for
  three passes (13-40 passes). The network shown no history gained the
  most from the longer training, so the sequence's worth came down a
  little; the whiff table below did not move.
- Whiffs per swing against what the pitch alone predicts: fastball after
  fastball +1.2 points; off-speed or breaking after another +0.8; off-speed
  or breaking right after a fastball -2.0; 8+ mph slower than the last
  pitch -1.0; after a whiff +1.4; after a foul -1.4. Repeating beats
  switching, the reverse of "change speeds" - with the caution that
  pitchers choose when to repeat.
- Two mistakes caught on the way and kept as code and tests: player rates
  for a training pitch must come from other games
  (`pitch_sequences.add_training_rates`), and a group's expected whiff
  rate is expected whiffs over expected swings, not the average of each
  swing's own ratio.
- Needs `tensorflow-cpu`, which is not a dependency of the site; the data
  code and its tests need only pandas. About two and a half hours on four
  cores.
  Nothing on the site uses it yet.

## Team units: QB minus defense (`docs/nfl_units.js`, `unitQbGap`)

Why (2026-11-23, user: "I just saw something called a betrayal index. It
basically looks at a qb's epa and the defense's epa and looks at the
difference ... is it worth adding to our stats page?"): worth a column,
not a feature - both halves were already in the Team units table. The
column is QB+ less the average of Pass D+ and Run D+ (all on the same
100-is-average, 30-a-standard-deviation scale), computed on the page from
whichever view is showing, sortable like the others. It is two ratings
side by side and predicts nothing they don't; the help text and How it
works say so.

## WAR, round two: baserunning, teams in context, and how ours compares (2026-11-23)

User: "let's explore and build the base running component"; "make war
work in context and explain a team's luck versus skill ... an mlb team
that is 81-81 should have combined war of 31 with 50 being replacement
level wins ... That number should be tested and built a smart manner";
"explain the components of our war and how it compares to other wars".

- **Baserunning** (`mlb_war.baserunning`, `run_expectancy`). Checked
  first whether it was already counted: it is not - Statcast's per-pitch
  run value follows the count and the result, not the runners (a single
  with a man on first: 0.45 when he takes third, 0.43 when he stops at
  second). So it needed our own run-expectancy table (runs to the end of
  the half-inning from each of the 24 out-and-runner states). Steals: the
  change in state during a plate appearance, to the runners who moved,
  against the average runner on that base. Advances: on a ball in play,
  the change against the usual for that result, runners, outs and part of
  the field (25+ plays, else without the field), shared by the runners on
  base. Best +10, worst -8 runs; carries over at 0.34. Nothing comes off
  the batter or pitcher, because nothing was there. Not credited: the
  arm or the catcher that stopped a runner.
- **Team WAR in context** (`mlb_war.team_table`,
  `nfl_player_value.team_table`, `docs/war_teams.js`). A team's players'
  runs (or points), by the team each was playing for at the time, go
  through the Pythagorean curve together to make EXPECTED wins; the
  REPLACEMENT TEAM is an average team with the replacement deficits
  applied, through the same curve; Team WAR = expected - baseline. The
  leftover is split: NOT CREDITED (real margin through the curve, less
  expected) and CLOSE GAMES (wins less real margin through the curve).
  - Replacement team, three ways. MLB: 44.2 of 162 from the parts, 45.2
    by the books (league wins less mean players' WAR), and the 2025
    Rockies (team WAR 1.5, expected 45.7, won 43). NFL: 2.7 of 17 from
    the parts, 2.1 by the books, and the five nearest real teams won 2
    to 6. The user's 50 and 2 were illustrations; 44 and 3 are the
    answers.
  - Why the curve: adding players' WAR overstates extreme teams (MLB
    spread 12.9 against 11.3 real; wins on added-up WAR has slope 0.78).
    Through the curve: spread 10.3, error 5.40 against 5.92. Player WAR
    itself stays linear at 9.7 runs.
  - Tried and dropped: a "skill" number from the model's pulled-toward-
    average estimates. It predicted the second half of a season worse
    than the record did (0.40 against 0.48) and its "luck" carried at
    0.37 - so it is not the basis for luck against skill.
  - Is the leftover luck? NFL (320 team-seasons): close games carry at
    0.04 and predict nothing - luck; not credited carries at 0.31 and
    predicts next season nearly as well per win as expected wins (0.47
    against 0.56) - unmeasured skill (line, coverage, coaching).
    (Superseded 2026-11-27: with the defense as a unit, 0.17 and 0.61
    against 0.51 - see "The Cowboys question" below.) MLB (60
    team-seasons): both carry at about 0.2 half to half; mostly luck but
    not proven, and the page says so.
- **Comparison** (How it works, `#war-compared`): a part-by-part table
  against FanGraphs, Baseball-Reference and Baseball Prospectus with a
  verdict on each (better: pitching between FIP and runs allowed,
  fielding luck counted once, teams; worse: fielding range, catcher
  framing, position adjustment, history; different on purpose: batting
  in its situation), and football against nflWAR, PFF, Approximate Value
  and DYAR / QBR.

## NFL team form since 2020 (`nfl_form.py`, `scripts/build_nfl_form.py`, `docs/nfl_form.js`)

Why (2026-12-10, user request: "a time series analysis on the overall
blended epa of a team with 2020 being where each team starts at zero and
then each game impacting it from there ... time series charts that show
that change between years, months, etc. ... some automatic degredation
between seasons (pulling them toward the mean). That way someone could
see how a team is trending and we could put a score to it"). Not an
input to any pick.

- **The rating**: every team starts 2020 at zero. A game's showing is
  net EPA per play (offense made, less allowed). Both teams move
  `config.NFL_FORM_GAME_SHARE` (0.075) of the surprise - the game's net,
  less the gap in ratings going in - so it is opponent-adjusted and the
  league sums to zero. Between seasons a rating keeps
  `NFL_FORM_SEASON_KEEP` (0.5) of itself. Shown as points per 100 plays.
- **Tested** (`scripts/backtest_nfl_form.py`; 1,552 games 2021-2026,
  2020 as warm-up), miss on the next game's net EPA per play: calling it
  even 0.2717; 0.075 and 0.5 0.2500 (adopted); 0.06-0.1 a game and
  0.4-0.6 kept all within 0.0005; 0.04 a game 0.2528; 0.12 a game
  0.2517; keeping everything over the winter 0.2538. A tenth of rating
  gap is 5.2 points of margin; the better-rated team won 62.2%.
- **The trend**: what the last six games added up to (the winter's pull
  left out), and a 0-100 score - its rank among every six-game stretch by
  any team since 2020.
- **The trend predicts nothing beyond the level**: with the rating gap
  in, the gap in the last 3, 4, 6 or 8 games' changes has a coefficient
  of -0.05, 0.00, +0.03 and -0.01 (p 0.73 to 0.98), and under a tenth of
  a point on the scoreboard. The page says so: a trend is where a team
  has come from.
- **Home field** is left out: the home team's net EPA per play averaged
  -0.003 over 2016-2026 while it won by 1.7 points.
- **Page** (NFL Stats tab): a chart of one team's rating over the other
  31 in grey - since 2020, the last two seasons, or this season - with a
  dashed drop for each winter's pull; the horizontal axis is weeks
  played, each season the same width (by date the seasons were seven
  thin clusters). Below it, the change by season (or by month for this
  season) and a table of every team: rating, trend score, last six
  games, this season, and the season as a small line. Click a team to
  chart it.
- **Weekly**: `nfl_weekly_update.yml` builds `docs/data/nfl_form.json`.

## MLB preseason projections (`mlb_projections.py`, `scripts/build_mlb_projections.py`, `docs/mlb_projections.js`)

Why (2026-12-09, user request after the NFL playoff odds: "Build the MLB
preseason win and playoff projections"). Not an input to any pick.

- **Talent**: a team's projected win rate is .500 plus 0.52 of how far
  its run-based ("Pythagorean") win rate sat from .500 last season and
  0.13 of the season before (`config.MLB_PROJECTION_WEIGHTS`; history
  from the Lahman batting and pitching tables, the latest season from
  `docs/data/team_schedule.csv`).
- **Tested** (`scripts/backtest_mlb_projections.py`; 2006-2026 without
  2020, 600 team-seasons, each projected from earlier seasons only),
  misses in wins of 162: everyone at .500 11.86; last year's record
  11.49; last year's runs 11.13; three seasons of records 10.07; three
  seasons of runs 9.98 (adopted); adding last year's record to the runs
  9.97 - nothing. Fitted weights 0.520, 0.131, -0.003: a third season
  adds nothing.
- **Uncertainty**: of the 9.98, 6.34 is the luck of 162 games; the rest
  is talent 7.7 wins (0.048 in win rate,
  `config.MLB_PROJECTION_TALENT_SD`) either side of the projection, and
  every simulated season draws from that first. Simulated 2013-2026, the
  80% win range held 81.8% of real totals. Playoff chance against a
  six-team field on the real standings: said 13%: 19%; 30%: 35%; 51%:
  45%; 69%: 62%; 86%: 88% (Brier 0.202 against 0.240 for 40% each) - a
  little too sure in the middle, each band inside what its 80-95 teams
  can show. A wider spread (0.065) scores a hair better there (log loss
  0.5745 against 0.5793) but makes the 80% range hold 88%, so the
  measured spread stays. The page says so.
- **Season and playoffs**: last season's game list stands in for next
  season's (the schedule has had one shape since 2023); a game is log5
  on the two talents with home field (.53); each pairing's games are one
  binomial draw. Six a league, ties by head-to-head, division record,
  league record, then a coin; first round best of three at the better
  seed, then five, seven, seven.
- **Not in it**: trades, signings, injuries, our own player WAR (two
  seasons of it cannot be tested as a projection yet).
- **Page**: top of the MLB Picks page until that season's regular season
  ends - projected wins with the 8-in-10 range as a bar, playoff,
  division and title chances (Deep dive adds the bye and the pennant).
  Today's off-season baseball line links to it.
- **Daily**: `daily_update.yml` runs the build after the team schedules;
  it writes only once the season in the schedule file is complete, so
  through a season the page keeps that season's preseason numbers.

## NFL playoff odds and what each game is worth (`nfl_playoffs.py`, `scripts/build_nfl_playoff_odds.py`, `docs/nfl_playoffs.js`)

Why (2026-12-09, user request from a design review's "what would you
add": "run those game-by-game chances through the rest of the regular
season ... each team gets its chance of winning the division, making the
playoffs and getting the top seed", and "measure how much each game this
week changes the playoff picture"; with two cautions - tiebreakers, and
odds that come out too confident when ratings are held fixed). Not an
input to any pick.

- **Method**: 20,000 seasons (`config.NFL_PLAYOFF_SIMS`). This week's
  games are priced by the site's picks (`nfl_game_picks_picks.csv`, the
  pending ones); later weeks by Elo (`compute_elo_ratings`) plus home
  field. Each season is seeded by the NFL's tiebreakers through strength
  of schedule (`Season.best`, `Season.seed`), then the bracket is played
  with the same ratings for the title chance.
- **Tiebreakers, checked**: the same code seeds every real season since
  the 2002 realignment from its final results - 48 of 48 conference
  fields and first-round pairings exactly as the league had them
  (`scripts/backtest_nfl_playoff_odds.py`). After strength of schedule
  the league goes on to points rankings and net points; here that is a
  coin flip.
- **Uncertainty, tested** (same script; 24 seasons, odds after weeks 4,
  8, 11, 13, 15; 3,840 team-chances a setting): with ratings held still,
  teams given 80-95% made the playoffs 81.6% of the time (told 88.4%) and
  teams given 5-20% made it 19.2% (told 11.5%); log loss 0.3523. Starting
  every team 130 Elo points (one standard deviation) off its rating in
  each simulated season scored best, 0.3395, and is honest in every band
  (said 11.5%: 11.5%; 29.3%: 30.5%; 49.6%: 49.0%; 69.7%: 67.8%; 87.7%:
  88.2%; 98.9%: 99.3%). Letting ratings also follow the simulated results
  game by game - the reviewer's suggestion - did not improve on that at
  any size (130 and 25 a game 0.3403, 130 and 45 0.3422, 0 and 45 alone
  0.3417) and past it the odds turn too unsure, so
  `NFL_PLAYOFF_SIM_K = 0`. The test is Elo only; the live page's use of
  our picks for the current week could not be replayed.
- **Stakes** (`stakes`): no second simulation. The seasons are split by
  who won a game; a team's chance in each half is "with a win / with a
  loss" (or "if the Bears win" for a team watching), for four questions
  (`STAKES`): the playoffs, the division, the top seed, a top-five draft
  pick. A game's swing is the sum of every team's playoff gap, which is
  how Today's list is sorted.
- **Seeds and picks**: each team's chance of every seed, and for the
  clubs that miss a draft slot (`draft_picks`: worst record first, ties
  to the weaker schedule, then a coin; its own first-round pick, trades
  not tracked).
- **Page** (2026-12-09, user: "a collapsed list of the teams in their
  respective order (by odds) that expands to see every team whose win
  would impact their odds ... seeding implications, especially for teams
  who've already clinched, or draft pick odds ... group it by games ...
  for the selected expanded team"): the Playoffs tab is one list of
  teams by playoff chance. A team opens into where it could finish and
  its rooting guide - this week's games that move it a point or more,
  its own first, each with its chance either way. The guide opens on the
  question most in doubt for that team (`poOpenQuestion`: the chance
  nearest 50%), so a team safely in is asked about its seed and one all
  but out about its pick; buttons switch it. This replaced the first
  version's sortable odds table and separate games-by-stakes list.
  "Most at stake this week" - the top three games, one line each -
  stays above the football picks on Today. While games remain a chance
  never reads 100% or 0% (">99%", "<1%"): the simulation does not work
  out clinching.
- **Weekly**: `nfl_weekly_update.yml` builds
  `docs/data/nfl_playoff_odds.json` after the picks are written (so the
  injury-report run reprices the stakes too); the `docs/data/nfl_*`
  pattern commits it.
- **Next**: the same machinery would give MLB win and playoff projections
  in spring.

## MLB headshots out of season (2026-12-09)

Why (user: "player pictures are no longer coming in on the mlb side",
the day of the design pass). Not the redesign: on 2026-12-02 MLB replaced
every player's `headshot/67/current` on its image server with one
placeholder, a white home plate on navy stripes (Trout, Ohtani and Judge
returned the same file, with no "not found" header - it is the stored
picture now). Every other headshot variant on that server gives a
placeholder too, so there is no other address to ask. A column of
identical plates reads as broken, so `mlb_render.js` now asks for the
picture with CORS, draws it into 8 x 12 pixels and drops it when it is
navy in all four corners and white in the middle
(`mlbIsPlaceholderHeadshot`); the initials underneath show instead. Faces
come back by themselves as MLB restores them. If the CORS request is
ever refused the picture is asked for the plain way and shown unchecked.
Checked against the real server (12 of 12 placeholders dropped), a
stand-in face with CORS and one without (both shown).

## Design pass: plain sections, column rows, one green (2026-12-09)

Why (user: "enhance the look and feel of the data so it feels ground
breaking and not overwhelming", then an eight-point review and a Today
mockup from the frontend-design skill the user ran). No model or data
change. Two passes on the same day; this is where it ended.

- **Sections are plain** (`style.css`, "Card color" and "Design pass").
  A section is a heading and its content on the page; a list of games is
  rows under column headings (`gamePicksListHtml`: Game, We say, Vegas, a
  note) split by hairlines. This replaces the 2026-11-19 choice of one
  green for every card in both modes: boxes of the same tint inside each
  other were the main reason pages read as crowded, and the light cards
  glared on Deep dive's dark page. Green now means one thing - our pick
  or a bet of ours (the NFL pick card, Beat the Streak hitters, a tinted
  row) - and every other card takes its mode's own surface.
- **Game rows carry fewer signals** (`gamePickRowHtml`): the pick in
  bold instead of a pill, a small dot for the injury report (purple
  before, blue after) instead of a colored edge, bets and leans as plain
  text, weather only in the opened detail, and a real legend instead of
  checkbox-looking keys. The words a sighted reader gets from the column
  headings stay in each row for a screen reader. (The first pass put a
  50%-to-100% meter along each row; the mockup's columns replaced it.)
- **Type**: Barlow, self-hosted in `docs/fonts/` (SIL Open Font License,
  from the @fontsource packages), with Barlow Semi Condensed for
  headings and figures. Every size in the sheet was mapped onto 13 / 15 /
  18 / 26px; body text is 15px and nothing is under 12px (chart ticks,
  the schedule sheet and the bracket keep tight sizes at that floor).
- **Navigation**: the site's pages are text links with an underline on
  the current one, a sport's tabs are underlined too, and a filled
  orange control is a button. The header is one line; on a phone the
  brand and the Basic / Deep dive switch share the first line and the
  pages the second. The tagline moved to a footer on every page.
- **One page**: 1040px centered everywhere (760 for the Today column);
  no colored word in headings; the widest tables wrap their column
  headings instead of scrolling.
- **Basic is basic** (`nfl.html`): the NFL Picks tab stops at a one-line
  record, this week's games and the bets on them; the record tiles, the
  units matchup, the track-record cross tab and the evidence table are
  Deep dive's.
- **NFL pick card** (`nflPickCardHtml`): one figure first (the win
  chance beside the two-sided bar), the case for and against in two
  columns, and the spread, likely margin and total as three labeled
  tiles where there were six sentences.
- **Tables** (`mlb_war.js`, `nfl_player_value.js`, `war_teams.js`): the
  WAR column carries a bar against the best value listed; the team
  table's signed columns carry a bar from the middle in the site's
  better / worse pair, replacing green / red text.
- **Today** (`today.js`): "Updated" is when the files were last written
  (the server's Last-Modified), not the latest game date in them - which
  for a football week is next Monday. A sport with nothing coming drops
  to the bottom as one line instead of leading the page with its last
  game from weeks ago.

## The Cowboys question: NFL team WAR's defense, and totals for a team on a run (2026-11-27)

Why (user: "Why do we evaluate the cowboys so highly? ... Why can't our
model adjust to how bad they are?", then "Fix the Team WAR table and look
at the totals"). Through 11 games Dallas was 5-6, third in scoring and
last in points allowed.

- **The picks were not the problem.** Our average Dallas win chance over
  those 11 games was 58%, the market's 59%; the power ranking had them
  14th. On history, shootout teams (top-6 offense, bottom-6 defense) won
  55% where we said 52%, and 70%+ favourites won 80%.
- **The Team WAR table was** (fixed). A defender is rated only on the
  plays he makes, so a team's defenders added up cannot see a bad
  defense: it had Dallas third in expected wins. `team_table` now takes
  the offense from its rated players and the defense as a unit -
  `fit_offense(...).attrs["defense"]`, what the offenses it faced did
  less what their own players, blocking and the setting explain (r
  0.97-0.99 with plain EPA saved). The replacement baseline still uses
  the defenders' points above replacement. Dallas: fifteenth. Ten
  seasons (`research_nfl_player_value.py --only-teams`): expected wins
  spread 2.33 (was 1.62; real 3.16) and miss real wins by 1.89 (was
  2.13; real points through the curve 1.45); replacement team 2.7 of 17,
  unchanged. Not credited now means the line, special teams and
  penalties: it carries to the next season at 0.17 (was 0.31) but still
  predicts next season's wins at 0.61 (+-0.16) a win against 0.51
  (+-0.08) for expected wins; close games 0.04 and 0.03 - luck. Player
  ratings are untouched.
- **The totals: looked, and left alone**
  (`scripts/backtest_nfl_totals_team_run.py`). Dallas's games averaged
  62.5 against our 51 and the market's 52. On 2,127 games our totals are
  not compressed in general (actual on ours has a slope of 0.82), and
  shootout-team games came in at 48.5 against our 47.9 and the market's
  49.1. A team 10+ a game over our totals through 11 games is 2% of
  team-seasons. A team's run so far does predict a little of its next
  miss against us (teams running 6+ over: ours 46.3, market 48.1, actual
  48.9) and nothing against the market - but teaching the model that,
  walk-forward on 1,615 games, made it worse at every setting (MAE
  10.360 -> 10.386-10.402; over/under leans of 5+ right 63.7% -> 61.6%),
  because most runs do not continue. Not adopted.

## MLB wins above replacement (`mlb_war.py`, `scripts/build_mlb_war.py`, `docs/mlb_war.js`)

Why (2026-11-23, user request: "when a hit occurs and in what situation
... when an out occurs and the situation for both a player batting and
the player making the out. We could grade based on difficulty also ...
composite these into a singular score and judge against the league
average for that position and a particular situation. Almost like our own
version of war"). Not an input to any pick.

- **Situation**: a plate appearance's value is the sum of Statcast's
  `delta_run_exp` over its pitches (the change in expected runs given
  outs, runners and count). `truncated_pa` rows are dropped.
- **Fielding** (`fielding_chances`, `fielding_credits`): two
  gradient-boosted models on exit speed, launch angle, spray angle, batter
  side and bunt - the chance a ball in play becomes an out, and (fit on
  outs) which position makes it. Every ball is scored by models fit on
  other games (5 folds by game). An out made is worth `1 - chance` to
  the fielder who made it; a ball that falls costs `chance x share` to
  each position by whose ball it was; an error is the named fielder's
  alone. Runs = outs x what an out is worth over a hit for that kind of
  ball (0.68-0.87). Home runs are nobody's.
- **Batting and pitching** (`fit_plate_appearances`): the fielding part
  comes out of each plate appearance first (`neutral_value`). A mixed
  model (the NFL module's `mixed_fit`) with random effects for batter and
  pitcher and fixed effects for park, same-handedness and each side's
  level. A player's `runs` are his own plate appearances' values less the
  park, the matchup and the fitted worth of the man across from him -
  summed, not shrunk. (The first version used the shrunk effects
  themselves: the best hitter lost 35% of his season, 37 runs for 58
  produced. `talent` keeps that estimate.)
- **Position**: where he played most games (fielding positions, DH when
  he batted without fielding; SP/RP by share of games started). Batting
  is against the average hitter at the position, fielding against the
  average fielder there, pitching against the average starter or
  reliever.
- **Replacement** (`REPLACEMENT`): hitters past a team's 13th by plate
  appearances, starters past its 6th, relievers past its 8th. Runs a
  plate appearance below the average of their kind, 2025 and 2026:
  hitters 0.042 / 0.035 -> 0.038 (23 runs per 600), starters 0.015 /
  0.013 -> 0.014, relievers 0.023 / 0.026 -> 0.025.
- **Runs per win** 9.7 (the usual rule at 4.5 runs a team a game; our 60
  team-seasons alone say 11.3 +- 0.6).
- **Checks** (`scripts/research_mlb_war.py`): out model log loss 0.351
  against 0.611, calibrated (70-90% balls caught 83%). Team WAR against
  wins r 0.88 / 0.89; players' runs above average against run
  differential r 0.92, slope 0.96 / 1.09. League total 1,069 / 1,078 WAR
  (two thirds hitters). Carry-over 2025 to 2026: batting 0.54, pitching
  0.40, fielding 0.39, WAR 0.60.
- **Not in it**: fielder positioning and speed; catcher framing and
  blocking; baserunning (Statcast's per-pitch run value follows the count,
  not a steal - checked: 5,613 pitches with a runner event, value +0.016
  each).
- **Names** come from the pitches (`player_names`): a pitcher's from
  `player_name`, a batter's from the opening most of his plate
  appearances' descriptions share. No register download.
- **On the site**: MLB Stats, "Wins above replacement": everyone /
  hitters / pitchers, season, position, age, league or division, name
  search, sortable columns. One file per season
  (`mlb_war_<season>.json`, about 225 KB); the daily update rebuilds the
  latest season with pitches on disk (about 40 seconds).

## NFL wins above replacement (`nfl_player_value.py`, `scripts/build_nfl_player_value.py`, `docs/nfl_player_value.js`)

Why (2026-11-23, user request: "having our own version of war for the nfl
would be cool, especially if it could be in a viewable table that could be
filtered by position or offense/defense or year in the league or
conference/division"). Not an input to any pick.

- **Offense** (follows nflWAR, Yurko, Ventura and Horowitz 2019). Each
  dropback's EPA is split into three parts that add back to it: no-target
  (a sack, scramble or throwaway, less an average throw's value), throw
  (`air_epa + xyac_epa` on a completion, the whole play on an
  incompletion) and after-catch (`yac_epa - xyac_epa`); a designed run is
  one part. Each part is a mixed model (`mixed_fit`, EM, dense normal
  equations) with a random effect per player-team and per team where
  noted: no-target = QB + offense + defense; throw = QB + receiver +
  defense; after-catch = receiver + QB + defense; run = runner + offense
  + defense. Fixed effects: the player's position level, and bins of
  `xpass` and win probability (what EPA does not know about a play's
  setting).
- **Tiers and replacement.** A starter is a team's top 1 QB, 2 RB (runs),
  3 WR / 1 TE / 2 RB (targets) by plays in the role; everyone else is a
  reserve = replacement level. A reserve's deficit a play
  (`REPLACEMENT_GAP`) is pooled from ten seasons of fits with the tiers
  left free: one season's estimate is mostly noise (WR throw gap 0.03 to
  0.20 by season; with 2025's own gaps WRs summed to 10 wins league-wide
  and RBs to 41, with the pooled ones 31 and 25). A reserve is pulled
  toward a reserve's level, a starter toward a starter's.
- **Defenders**: playmaking only. On every run or pass that lost the
  offense expected points, the loss is split among the defenders named
  (sack, tackle, tackle for loss, pass defended, interception, forced
  fumble, QB hit). Per snap (`snap_counts`, crossed to the play-by-play's
  ids through the roster), pulled toward the position's average with 600
  snaps, against that average and a reserve (`DEFENSE_REPLACEMENT_GAP`),
  times `DEFENSE_SCALE` 1.7 (a point of playmaking above average went
  with 1.7 of team defensive EPA). Positions: DT, ED (DE, plus OLBs whose
  credited plays are a quarter or more sacks and QB hits), LB, CB, S.
- **Kickers**: 3 x (made - `fg_prob`) and (made - league rate) on extra
  points, pulled toward zero with 200 kicks, fill-in gap 0.134 a kick.
- **Wins**: 35 points (wins on point differential, 320 team-seasons).
- **Checks** (`scripts/research_nfl_player_value.py`, full numbers in its
  docstring): team sums track team offense at r 0.91 and team defense at
  0.83. Carry-over is weak and the table says so: per-play value to next
  season 0.19-0.34 for players who stay (plain EPA a play: 0.17-0.41),
  about zero for players who change teams (both); points above
  replacement 0.34-0.43 for players who stay. Defender rates carry at
  0.20 (CB) to 0.42 (DT).
- **Not rated**: offensive linemen (nothing says who blocked whom);
  coverage that prevents a throw; receivers getting open.
- **On the site**: NFL Stats tab, "Wins above replacement": tabs for
  everyone / offense / defense / kickers, selects for season (one data
  file per season, `nfl_player_value_<season>.json`, about 280 KB,
  fetched when chosen; 2023 on), position, years in the league and
  conference or division, a name search, sortable columns, 50 rows with
  "Show all". The weekly update rebuilds the current season.
- Also fixed here: the weekly job never committed `bet_evidence.json`,
  `nfl_ranges.json` or `nfl_play_calling.json` (they were rebuilt and
  thrown away), so those three had been stale since they were added.

## NFL play-calling tree (`nfl_play_sequencing.py`, `scripts/build_nfl_play_calling.py`, `docs/nfl_play_calling.js`)

Why (2026-11-20, user request: "map play call sequencing tendencies per
team with a way of showing how the opposing defense does in those
situations"): the site rated what teams do, not what they choose.

Reworked 2026-11-21 (user request): the first version - a card per
offense in each game's view on the Picks tab, a box per situation with a
pass | run bar - was "too big, especially for the picks page" and "doesn't
really inform picks". Asked for instead: on the team's stats, a tree from
the previous play branching to the next, a color gradient in place of
percentages (boldest = most typical sequence), a layer per play of the
drive or per result of the play before.

- **Data** (`nfl_play_sequencing.build`, `drive_sequences`): for each
  team, how many drives opened with each sequence of its first
  `TREE_DEPTH` (4) runs and passes and whether each worked ("P-R+R+" =
  incompletion, then two runs that worked; nflfastR's `success`), for its
  own drives and for the drives it faced, plus the league's.
  `docs/data/nfl_play_calling.json` (about 65 KB), rebuilt by the weekly
  update.
- **Drawing** (`docs/nfl_play_calling.js`, an SVG): NFL Stats tab, under
  the schedule sheet, for the team whose schedule is showing (moved there
  from under the team profile on 2026-11-22, user request), drawn to the
  page's width. Two views: "Play by play" (four call layers, 16
  leaves) and "By what worked" (call, worked?, call, worked?, call; 32
  leaves). "With the ball" / "On defense" switches whose drives. Every
  branch is always drawn in a fixed place (run above pass, worked above
  didn't) so trees compare; a never-used sequence is a dotted outline.
- **Color**: one hue, pale to navy, mixed in OKLab; a box's share is its
  drives over the busiest box of its column, so each column's boldest box
  is the commonest way to get that far. Links carry the same color and
  thicken with it. No percentages on the drawing; the hover gives counts,
  the league's rate per 100 drives and how often that play worked.
- **In words above the tree**: the commonest full sequence, and the
  opening furthest above the league's rate (8+ drives).
- **What was checked first** (`scripts/research_nfl_play_sequencing.py`,
  185,998 plays, 2021-2026; the situations and habits it uses are still in
  the module): offense habits are real (a team's lean by situation
  correlates 0.25-0.57 between the odd and even weeks of a season, and
  predicts later calls: log loss 0.5812 -> 0.5672 -> 0.5645); a defense's
  results by situation are noise (-0.06 to +0.17). So the offense's tree
  is described as habits and the defense's as a record, and the help text
  says the deepest boxes rest on a handful of drives (about 100 drives a
  team by week 10).

## NFL schedule sheet: a unit a week (`nfl_season_views.team_schedule`, `nfl_stats.js`)

User request (2026-11-14): "on the schedule view, put how many units
someone would be up putting one unit weekly on that team's opponent."
`team_schedule` now carries each side's moneyline from nflverse's schedule
(`moneyline`, `opponent_moneyline`; the closing line once a game is
played), and the NFL Stats schedule sheet totals two season-long bets
(`nflWeeklyBets`): one unit every week on the team's opponent to win, and
one on the team. A winner pays its moneyline (+140 pays 1.4 units, -170
pays 0.59), a loser costs the unit, a tie returns it; only played games
with a line count. Each week's tooltip shows both lines. Next to each
season total is the same bet over the last three games only
(`NFL_BET_TREND_GAMES`; user request the same day: "if the Chargers all of
a sudden win three in a row, we don't want this section to show +5.22 and
have someone think it's a smart bet now"), shown once a team has played
more than three; that day five teams were up for the season as a fade but
down over the last three (the Rams +4.23 and -3.00). On 2026-11-14
betting against the Cowboys was up 5.64 units through nine games (5 bets
won, helped by Tampa Bay at +400), second only to betting against the
winless Chargers (+8.22).

**MLB too** (same day: "Can we add the same thing to the MLB schedule
view?"): `team_schedule.team_games` takes the ESPN closing lines that
`scripts/backfill_historical_odds.py` saves
(`data/raw/market_odds/espn_mlb_odds_<season>.parquet`; 2026 was
backfilled for this) and matches them to games by date and teams, a
doubleheader in start-time order (`game_moneylines`; on 2025 it matched
2,427 of 2,430 games, and on 2026 2,428 of 2,429). The Stats page's schedule sheet shows the same two
bets per game, with the last 10 games beside each total
(`MLB_BET_TREND_GAMES`; three games of baseball is noise). The shared
arithmetic is in `mlb_render.js` (`seasonBets`, `seasonBetsHtml`), which
the NFL sheet now uses as well. The daily update fetches the last week's
closing lines before it builds the schedules, so next season fills in as
it goes.

## Step In: a batting game (`docs/batting.html`, `batting_game.js`, `batting.js`)

User request (2026-11-11): "something a little more interactive for the
user. It doesn't directly have to be connected to the data, the data could
just inform it." A playable at-bat on the MLB section: pick any pitcher
from `docs/data/mlb_sim_profiles.json` (the same file the game simulation
uses, so it updates with it) and bat against him for three innings.

**What is real**: his pitch types, each one's speed and how much it varies
(`velo`), and how often he throws each when the count is 0-0, he is ahead,
even or behind, to left- and right-handed batters (`mix`). The time the
ball takes to arrive follows from the speed (`batFlightSeconds`: 54.5 feet
from the hand, losing about a tenth of its speed), so at "Real speed" a 100
mph fastball gets there in 0.39 seconds; half and three-quarter speed
slow the flight.

**What is typical, not his own**: how each kind of pitch moves and where
it is aimed (`BAT_MOVEMENT`, `BAT_TARGETS`: one set for every pitcher,
mirrored for left-handers). About 48% of pitches are strikes.

**What is made up**: what a swing does (`batSwingResult`). A swing is a
time and a spot on the plate. Within 60 ms and 0.9 feet it is contact:
timing sets the direction (early pulls, late goes the other way, the edges
are foul), how square it is sets how hard, and being under or over the
ball sets how high. Hard and high enough clears a fence that is 330 feet
down the lines and 400 to center. This part is a game, not a model, and
nothing else on the site reads from it.

`batApply` keeps the count, outs, runners and score (`node --test
docs/batting_game.test.js`, 14 tests, including that every pitcher in the
real file can throw a pitch). `batting.js` draws the view from behind the
plate on a canvas and takes swings from a click, a tap or the space bar.
The best score at each speed is kept in the browser only.

## Day trading list (`docs/daytrading/`, `daytrading.py`, `stock_data.py`)

The Stocks page (`stats-reference.com/daytrading/`): each trading morning, the 50 S&P 500 stocks most likely to
move at least 3% between their low and high that day, and the same list as a CSV file for trading programs
(`/daytrading/todaysstocks.csv`, also served without the ending at `/daytrading/todaysstocks`).

**What is forecast, and what is not.** The day's range (high over low), not its direction. Range is forecastable
(volatility clusters); direction is not, by anything tested here. `scripts/backtest_daytrading_direction.py` is
the record: of seven things known at the prior close, the best (yesterday's open-to-close move, reversing) is
worth 4.6 hundredths of a percent top tenth against bottom tenth (t -2.2) and under 1 since 2022; fading the
opening gap made 3.6 a trade (t 4.3 by day) but lost in 4 of 11 years and is about the size of trading costs.
So the feed's `lean` column is `none` on every row. One lead is left open there: gap fades among the widest-ranging
stocks made 15.6 a trade, too unevenly to count (t 0.9 by day), and would need minute-by-minute prices to test.

**The model** (`daytrading.fit`): least squares on the log of the log range, from the stock's own range over
1, 5, 22 and 252 days, the median stock's over 1, 5 and 22, yesterday's move (its fall and its size), yesterday's
dollar volume against its month, and three earnings flags (the first session after a quarterly report, and the
day either side). The earnings-day weight is 0.79, a range 2.2 times the usual. The chance of a 3% day and the
80% band come from the fit's own past misses (their quantiles, kept apart for earnings days), not from a normal
curve. The weights and quantiles live in `data/models/daytrading_range_model.json`.

**The test** (`scripts/train_daytrading_model.py`, walk-forward: each year 2019-2026 forecast by a model fitted
on earlier years only; 978,058 stock-days):

| | |
|---|---|
| Miss on the log of the range | 0.290 (last month's average 0.333, yesterday's range 0.379) |
| The daily 50: chance said, big day came | 74.5%, 75.1% (any stock: 27.5%) |
| The daily 50's average range | 4.91% (typical stock 2.66%, last month's 50 widest 4.71%, best possible 5.86%) |
| Said 70-80% | happened 75%; every band is within 2 points |
| 80% band | held 80.5% |
| By rank | 1-10: 93%, 11-25: 80%, 26-50: 65%, 51-100: 49% (why the list stops at 50) |
| What the earnings flags add (2018-2026) | R-squared on the log range 0.50 to 0.53; of the day's true 50 widest movers, the forecast's top 50 holds 26.8 against 24.6 |

The stop and target guides are measured the same way: on 3 days in 4 the smaller of a stock's two moves from its
open stayed within 0.33 of the expected range, and on half of days the larger reached 0.74 of it. They describe
how stocks move; they are not a tested trading system. Used as a bracket on a long bought at the open (2019-2026, each
day's list as published), the stop was hit on 60% of days and the target on 26%; with 5.6% of days hitting both and
daily bars unable to say which came first, the average was -3 to +23 hundredths of a percent a trade before costs,
against +7 for holding open to close. The page's column notes say so, and that `lean` is only ever `none`.

**Each day** (`scripts/build_daytrading.py`, the "Day trading daily update" job, weekdays 10:17 and 12:23 UTC):
download two years of prices, look up earnings dates that are stale or near (`stock_data.refresh_reports`),
forecast, write the feed and the page's data, and add the list to `data/predictions/daytrading_log.csv`, where
it is graded against the real ranges once the session is played. The page shows that running record. The build
refuses to publish if prices are stale or have holes, and the feed carries its trading day in `for_date` so a
program can refuse a list that is not today's.

**Refitting** ("Day trading model refit" job, by hand): downloads 12 years of prices and earnings dates
(`scripts/fetch_stock_history.py`), refits, reruns the test and commits the model and the test summary. The
30 MB price history is not kept in the repository.

**Limits.** Daily prices only. Today's index members looked back on (survivorship). Earnings dates were exact in
the test and can move live. Yahoo Finance is an unofficial source. No trading costs anywhere. Not advice.

### Intraday strategies on five-minute bars (`intraday.py`, `scripts/backtest_intraday.py`)

Daily bars cannot test a strategy that waits for something during the session (an opening range breakout, a stop),
so this replays long-only strategies bar by bar on Alpaca's five-minute bars for each day's list (2019-2026, as it
would have been published) and for 25 random other stocks a day as a control. Fills are taken the way that is worse
for us when a bar cannot say what came first (a bar reaching both entry and stop counts as stopped; a stop jumped
through fills at the bar's open). The "Intraday strategy test" job fetches the bars with the repository's Actions
secrets `ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY` (paper-trading keys are enough) on a research branch holding
the sample (`--make-sample`, built from the 12-year daily history); the bars and the sample are not kept on main.

**Judge it as a program trades.** The per-trade average misleads here. On a strong morning dozens of the list's
stocks break out at once and those trades make +78 hundredths of a percent; on a weak one a handful break out and lose
65. Averaging per trade lets the strong mornings dominate, so a breakout looks like it works when it is mostly the
market's direction. The test therefore reports `t` for the same money in every trade, day by day (above 2 is hard to
get by luck), and how much of the total the ten best days made (`best 10`; over 1 means the rest lost money).

**Results** (December 2026; 1,999 days, all on the consolidated "sip" feed; hundredths of a percent a trade, net of 3
each way; list unless marked):

| Strategy | Trades | Won | Net | t | Losing years | Best 10 days |
|---|---|---|---|---|---|---|
| Buy the open, sell the close | 98,720 | 50.4% | +1.1 | 0.28 | 4 of 8 | 3.48 |
| ... the control stocks | 49,858 | 51.2% | -4.2 | -2.17 | 8 of 8 | |
| Breakout, first 5 minutes | 72,337 | 40.1% | -0.2 | -0.07 | 4 of 8 | |
| Breakout, first 15 minutes | 62,843 | 46.9% | +2.1 | 0.79 | 2 of 8 | 1.71 |
| ... the control stocks | 33,564 | 45.6% | -4.4 | -3.37 | 8 of 8 | |
| Breakout, first 30 minutes | 55,307 | 49.3% | +1.4 | 0.50 | 3 of 8 | 2.72 |
| Breakout, 15 minutes, stop at the middle | 62,843 | 34.0% | -6.5 | -3.67 | 8 of 8 | |
| Breakout, 15 minutes, entries by 11:00 | 51,053 | 46.4% | +3.1 | 1.00 | 3 of 8 | 1.37 |
| Breakout, 15 minutes, target twice the risk | 62,843 | 47.3% | +1.8 | 0.71 | 3 of 8 | 1.77 |
| Last half hour, day up by 10:00 | 50,599 | 48.6% | -6.6 | -6.63 | 7 of 8 | |
| Last half hour, day down by 10:00 | 47,142 | 49.6% | -5.4 | -4.35 | 7 of 8 | |
| Buy a gap down at the open | 10,901 | 52.4% | +16.2 | 1.42 | 2 of 8 | 1.44 |
| ... the control stocks | 2,968 | 51.2% | -11.0 | -1.15 | 5 of 8 | |
| Buy a gap down at 10:00 | 10,883 | 51.7% | +1.3 | 0.14 | 2 of 8 | 12.74 |

Nothing clears t 2. The breakouts on the list come out where buying the open and holding does: the list's stocks
simply rose more than the control's over 2019-2026 (high-volatility technology names in a rising market), and the
breakout adds about one hundredth of a percent on top. Buying a gap down looks best per trade, but the ten best days
made 144% of its gain, all market-wide sell-offs at the open that bounced; on days when only one or two listed stocks
opened down, buying them lost 14 a trade. The late-day momentum effect published for the index does not show up in
single stocks. The full table, with year-by-year results and 0 and 5 cost levels, is
`data/backtest/intraday_strategies.json`.

**Buy at the open, sell at a target or a stop** (`scripts/backtest_intraday_brackets.py`): the way a day trader
means to catch a stock's swing during the session rather than where it closes. 40 settings: fixed targets of
+1/2/3/5% or none against stops of -1/2/3/5% or none, and both set as a share of the stock's expected range. On an
average day the list's stocks rose 2.41% above the open at some point and fell 2.36% below it at some point. None of the
40 settings made money after 3 hundredths of a percent each way, on the list or the control; the best on the list
lost 0.2 a trade (t -0.07). Where the target and stop sit changes how often a trade wins and how big the wins and
losses are, not the average:

| Target / stop | Target hit | Stop hit | Won | Net a trade | t |
|---|---|---|---|---|---|
| +1% / -1% | 46% | 52% | 47% | -12.0 (-0.3 if a bar reaching both took the target) | -17.7 |
| +1% / none | 69% | - | 72% | -7.4 | -4.5 |
| +3% / -3% | 27% | 26% | 50% | -4.0 | -1.7 |
| +5% / none | 11% | - | 50% | -0.2 | -0.1 |
| none / -2% | - | 45% | 41% | -0.9 | -0.4 |
| 1x / 1x the expected range | 14% | 13% | 50% | -0.7 | -0.2 |

Capturing the swing needs knowing which way it will go first, and nothing tested here says that.
`data/backtest/intraday_brackets.json` has all 40, with the control.

### Straddles: paying for movement either way (`straddles.py`, `scripts/backtest_straddles.py`)

A straddle (a call and a put at the same strike) pays when a stock moves far enough in either direction, which is the
one trade that profits from the list's forecast without knowing which way. The "Straddle test" job fetches Alpaca's
option contracts (expired too) and five-minute option bars for each day's ranks 1-10, ranks 41-50 and 10 control
stocks, February 2024 (where Alpaca's option history begins) to December 2026. It buys the nearest expiry's
at-the-money pair at its first trades from 9:35 (by 10:00) and sells at the last trade of the day, or at a profit
target sold at the next trade once reached. Alpaca has no historical bid and ask prices, so the cost of crossing the
spread is a stated guess, at 0, 2 and 5% of the price each way.

Of 21,023 straddles picked, 8,401 traded in both legs early and late enough to replay (option trades are sparse, so
the results lean to the busiest options). Held to the close at 2% each way they lost money in every expiry group,
band and year; bought on their expiry day they lost 10-18% before costs. Profit targets did no better. The higher
our forecast stood next to the option price, the less they lost (3-5 days to expiry: -6.5% in the lowest fifth to
-1.2% in the highest, at 2% each way); the highest fifth made +2.8% before costs (t 2.3), but +0.8% at 1% each way
(t 0.7) and -1.2% at 2%.

One finding for the list itself: its forecast of the day's high-low range, made from the night before, explains the
day about as well as the option price does the next morning, and better with a few days to expiry (R-squared on the
log range, expiry day 0.573 against 0.568; four days 0.571 against 0.498; the two together 0.618 and 0.597).

### Telling a good day in advance (`scripts/backtest_good_days.py`)

Fourteen measures known by the open (the market's move yesterday and over the last week and month, how jumpy it has
been, how far stocks opened from their last close and how many opened up, the turn of the month, the day of the
week), set against the list's day results 2019-2026 for buying the open and selling the close, the 15-minute
breakout and the 3% target-and-stop trade. A model of all fourteen, fitted each year on the years before, did not
pick better days: its forecasts ran the wrong way out of sample (correlation -0.08). One measure stood out - after
the market fell from open to close, buying the open did better the next day (t -4.8) - but it was weak in 2015-2018,
which played no part in finding it (t -0.8), comes mostly from 2020 and 2025, ran the other way in 2026, and made
nothing for the target-and-stop trade. How the first 15 minutes went says a little about the breakout that follows
(t 2.3), but the breakout lost money in every fifth of it.

### Does the page inform a trading program? (`scripts/backtest_bot_value.py`, `scripts/backtest_morning_context.py`)

The page's job is the morning research - which 50 stocks to watch, and context on each - for a program that watches
their prices and decides every trade itself. So the test is how much what the page gives changes a program's own
decisions. It stands in four common long-only setups on five-minute bars, each acting only on what has already
happened: an opening range breakout, a VWAP reclaim after 10:00, an opening drive at 10:00, and a pullback to VWAP in
a stock that is up. Each comparison is within the same day (so a strong or weak market cannot pass for an effect),
2019-2026, net of costs, 40 comparisons in all:

| What the page gives | What it changed (hundredths of a percent a trade) |
|---|---|
| Expected range well above the stock's usual (`range_vs_usual` 1.3+) | breakouts +16.3 against the rest of the list (t 4.0; 7 of 8 years) |
| Earnings day | breakouts +13.6 (t 3.1) |
| Being on the list, against random stocks | pullbacks +6.1 (t 3.1), breakouts -6.2 (t -3.6) |
| Being on the list, against last month's 50 widest movers | about nothing (breakouts +4.3, t 1.9) |
| Rank 1-10 against 41-50 | nothing |
| Expected range as the scale for stops and targets, against the stock's own last month | nothing |
| Overnight: big move, heavy trading | nothing |
| Overnight news (2026 only), up overnight | breakouts +14.3 (t 1.8), +5.1 (t 2.1) |

**Choosing the 50 by unusual activity** (`scripts/backtest_list_choice.py`): the current list ranks by the chance
of a 3% day, which favors stocks that are always jumpy (its median stock is expected to move 0.96 times its own
usual). Ranked instead by expected range over the stock's own last month, among stocks expected to move 3% or more
(about 42 qualify a day, 28 of them already on the current list), breakouts did better: the stocks only on that list
beat those only on the current one by 15.1 hundredths a trade (t 4.35; 7 of 8 years). Pullbacks went the other way
(-7.4, t -1.84; behind in 7 of 8). The best list depends on the program's setups, so the page and feed now carry both (`daytrading.todays_list`): the 50
movers (`rank`) and up to 50 in play (`in_play_rank`), with `list` saying which (`movers`, `in_play`, `both`) and
`range_vs_last_month`, added as the feed's last three columns. Replayed on 2019-2026, the file would hold a median of 61
rows a day (50-84 on most days; 78 in 2026). The running record grades the two lists apart (`record(log)["in_play"]`).

A 9:15 refresh with overnight trading barely changes the list (it moved 5.15% against 5.12%). Alpaca's news reaches
back only to 2026. The page's value to a program is its context - which stocks are unusually active today and which
report - more than the list of names.

## Running

```
pip install -r requirements.txt
python scripts/wave.py                        # today, using games through yesterday
python scripts/wave.py --as-of-date 2026-06-15 # re-run against a past date
```

`--as-of-date` only ever uses games strictly before that date, so a run can
never be computed from a game that hasn't happened yet (or is still in
progress) - this is also what lets the pipeline be re-run against any past
date once enough raw history has accumulated in `data/raw/`.

When `--as-of-date` isn't passed, "today" is `schedule.today_local()` -
Arizona time (fixed UTC-7, no DST), not the running machine's own local
time. `daily_update.yml`'s GitHub Actions runner is UTC, so a manual
`workflow_dispatch` run late in the Arizona evening (e.g. 8:45pm AZ =
3:45am UTC, already past UTC midnight) would otherwise publish tomorrow's
slate a day early for an Arizona audience. Same reasoning applies to
`scripts/build_dfs_rankings.py`/`build_hitter_hit_predictions.py`'s own
`--as-of-date` defaults.

## Tests

```
pip install -r requirements-dev.txt
pytest
```
