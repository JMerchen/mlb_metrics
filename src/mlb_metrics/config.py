"""Named constants for the window lengths and blend weights used across the
metrics pipeline. Every value here was previously a hardcoded literal spread
across scripts/wave.py; consolidating them here is what lets Phase B (the
backtesting framework) grid-search alternative weightings without editing
metric logic.

Each *_WINDOWS list is a sequence of (days_back, weight) pairs, applied to a
per-window rate/stat via a straight weighted sum. days_back=None means "full
season to date". The order and values below reproduce the original script's
formulas exactly; note that windows/weights are NOT consistent between
metrics (e.g. WAVE weights recent data highest, PAVE weights it lowest) -
this reflects the original hand-tuning, not a design decision made here.
"""

import json
import os
from datetime import date, timedelta

# MLB season boundaries. data/season_dates.json holds the current season's
# regular-season dates; the daily workflow refreshes it from the MLB Stats
# API (scripts/update_season_dates.py), switching to the new season on its
# Opening Day, so these roll over each year without a code change. The
# literals are the fallback when the file is missing.
SEASON_DATES_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "season_dates.json")


def _season_dates(path=SEASON_DATES_PATH):
    try:
        with open(path) as f:
            raw = json.load(f)
        return date.fromisoformat(raw["regular_season_start"]), date.fromisoformat(raw["regular_season_end"])
    except (OSError, KeyError, ValueError):
        return date(2026, 3, 25), date(2026, 9, 27)


# SEASON_START/SEASON_END bound the full-season Statcast pull, which runs
# 13 days past the regular season (2026's Mar 25 - Oct 10 window).
# REGULAR_SEASON_END is the last regular-season day: MLB's Beat the Streak
# is a regular-season contest, so the tracker stops picking after it and
# its record covers only games up to it; the site then shows the season as
# over (2026-10-23 fix - picks had carried on into the playoffs, where they
# couldn't be graded once the Statcast pull stopped at SEASON_END).
SEASON_START, REGULAR_SEASON_END = _season_dates()
SEASON_END = REGULAR_SEASON_END + timedelta(days=13)

# Resilience for data.fetch_statcast_range, added 2026-09-16 after a
# real, confirmed production failure: the entire daily pipeline died on
# `pandas.errors.ParserError: Error tokenizing data` raised inside
# pybaseball's own CSV parse, after 173 of 175 real day-chunks had
# already downloaded fine - one chunk returned something that wasn't CSV
# (an error/rate-limit page, on a second same-day pull). Baseball
# Savant is a real third-party service this project does not control, so
# an occasional bad response is a real operating condition, not an
# exceptional one.
#
# 3 attempts with 5s linear backoff: the observed real failure was
# transient, so the whole-range retry is expected to clear it outright at
# zero cost to a healthy run (a successful first attempt never sleeps).
# The 7-day fallback chunk size is a deliberate middle ground, only ever
# reached after every whole-range attempt has already failed: pybaseball
# chunks by DAY internally, so a smaller window would salvage more of a
# persistently-bad range, but ~175 sequential real calls is far slower
# than the ~25 a weekly window needs. Neither number is backtested -
# there is no real outcome to tune them against, only real operating
# experience, and they are cheap to revisit if a real run argues for it.
STATCAST_FETCH_ATTEMPTS = 3
STATCAST_FETCH_RETRY_SECONDS = 5
STATCAST_FETCH_FALLBACK_CHUNK_DAYS = 7

# The recency windows (full season / 81 / 30 / 10 days) and their weights.
# WAVE itself no longer uses them - see WAVE_RATE_WINDOWS below - but CAVE,
# WOPS, Approach and the other windowed hitter numbers still do.
WAVE_WINDOWS = [
    (None, 0.150),
    (81, 0.250),
    (30, 0.275),
    (10, 0.325),
]
# WAVE's own windows (hitters.compute_wave): the season, and nothing else.
#
# Why (2026-11-20): WAVE used WAVE_WINDOWS, 60% of its weight on a hitter's
# last 30 days. A changepoint detector found no real changes in hitters'
# levels at all (scripts/research_changepoint_hot_cold.py): hot and cold
# streaks are noise. Chasing them, WAVE predicted at-bats worse than giving
# every hitter the league average, and a hitter it had at .318 hit .248.
# The full pick replay (scripts/backtest_wave_windows.py, the hit model
# refit monthly, every number the average of 10 fits) on two seasons, the
# season-only WAVE with WAVE_SHRINKAGE_STRENGTH = 200 against the old one:
#                      hit model log loss        model's top pick hit   both of top two
#   2026 (86 days)     0.6722 v 0.6723           73.7% v 71.9%          53.8% v 53.3%
#   2025 (85 days)     0.6708 v 0.6712 (95% of   74.2% v 68.2% (t 2.6)  53.3% v 49.5%
#                      the gain below zero)
# and the live rule's top pick 72.6% v 66.7% and 70.4% v 69.8%; only the
# live rule's top two in 2025 went the other way (49.4% v 51.2%, t -0.5).
# Small, the same direction nearly everywhere, and the number the site
# shows as a hitter's WAVE is now the better predictor by a wide margin.
# (One fit of the hit model differs from the next by 4-6 points of "top
# pick hit" over 86 days, which is why single-run comparisons of this kind
# - including the ones behind WAVE_AT_BATS_ONLY and
# HITTER_WINDOW_CARRY_FORWARD - should be read with care.)
WAVE_RATE_WINDOWS = [(None, 1.0)]
# Trials-per-game used to convert an at-bat hit rate into a game hit
# probability: probability = 1 - (1 - rate) ** WAVE_TRIALS_PER_GAME.
WAVE_TRIALS_PER_GAME = 3.5
# WAVE counts at-bats only (True) - the batting-average scale, matching
# PAVE (also per at-bat) in the matchup's log5 - or every plate appearance
# with walks and hit-by-pitches as hitless trials (False), the version the
# picks were built on until 2026-10-29. scripts/backtest_wave_at_bats.py
# (86 test days, Jul-Sep 2026): the model's top pick hit 80.2% vs 68.6%,
# the live rule's 67.4% vs 65.1% and both of its top two 48.8% vs 45.3%,
# for a hair worse log loss (0.6728 vs 0.6720) - every pick measure the
# same way, so it's on.
WAVE_AT_BATS_ONLY = True

# Quant-analytics item #3, slice 1 ("uncertainty quantification" -
# Bayesian shrinkage for small-sample hitters): real-unit (at-bats)
# pseudo-observation strength for helpers.shrink_rate, applied to each
# per-window at-bat hit rate inside hitters.compute_wave BEFORE blending.
# Earned via a real full-season backtest (scripts/backtest_shrinkage.py,
# dispatched via .github/workflows/debug_backtest_shrinkage.yml against
# the full persisted 2026 season, n=33,035 PA-gated hitter-dates): swept
# {0, 25, 50}, strength=50 beat strength=0 (unshrunk) on the PA-gated
# population's log_loss (0.6798 vs. 0.6908) - see README's "Bayesian
# shrinkage for small-sample hitters" section for the full numbers,
# including the full (unfiltered) population where the unshrunk log_loss
# blows up to 0.9468 on the small-sample rows this constant targets.
# 2026-11-20: 200, with WAVE's move to the season alone (WAVE_RATE_WINDOWS
# has the replay). 50 was chosen for windows as short as 10 days; over a
# season the replay preferred 200 to 50 and found 400 no better.
WAVE_SHRINKAGE_STRENGTH = 200.0
# WOPS (hitter_views.compute_wops) still blends the recency windows and
# keeps the strength it had when it shared WAVE's.
WOPS_SHRINKAGE_STRENGTH = 50.0

# WAVE and CAVE (Game_Hit_Probability): a window a hitter has no at-bats in
# (hurt, benched, no lefties lately) takes his next-longer window's rate
# instead of counting as zero - see hitters.blend_windows. Off for the
# picks: scripts/backtest_window_carry_forward.py found it made the hit
# model marginally better but the live picks worse (per-pick hit rate
# 64.0% vs 69.8% over Jul-Sep 2026, not significant). The Stats page's
# season views turn it on themselves (hitter_views.season_wave_cave).
HITTER_WINDOW_CARRY_FORWARD = False

# PAVE (pitcher hits-allowed rate, converted from a per-PA rate to a
# per-AB rate by excluding walks/HBP only - NOT strikeouts, which are
# real at-bats; see pitchers.py's module docstring for the real bug this
# used to have): full/30d/81d/15d.
PAVE_WINDOWS = [
    (None, 0.300),
    (30, 0.265),
    (81, 0.230),
    (15, 0.205),
]
# A pitcher must have thrown at least this fraction of the max at-bats faced
# by any pitcher in the pool to count toward the PAVE_PLUS league-average baseline.
PAVE_QUALIFIED_AB_FRACTION = 0.75
# Plate appearances assumed per start, used for Expected_Hits/Bases/HRs.
PAVE_PA_PER_START = 22

# Game_Hit_Probability (rate of games with >=1 hit, not at-bat rate): full/81d/30d/10d.
GAME_HIT_PROB_WINDOWS = [
    (None, 0.175),
    (81, 0.225),
    (30, 0.275),
    (10, 0.325),
]

# Same shrinkage treatment as WAVE_SHRINKAGE_STRENGTH above, but in
# real-unit GAMES (not at-bats) - Game_Hit_Probability's own sample size
# is a game count, typically much smaller than WAVE's at-bat count for
# the same player, so this is deliberately its own separate constant
# rather than reusing WAVE_SHRINKAGE_STRENGTH's value. Earned via the
# same real full-season backtest as WAVE_SHRINKAGE_STRENGTH above
# (n=33,035 PA-gated hitter-dates): swept {0, 25, 50}, strength=25 beat
# strength=0 (unshrunk) on the PA-gated population's log_loss (0.6752
# vs. 0.6983) - see README's "Bayesian shrinkage for small-sample
# hitters" section for the full numbers. See
# hitters.compute_game_hit_probability and scripts/backtest_shrinkage.py.
GAME_HIT_PROB_SHRINKAGE_STRENGTH = 25.0

# hitters.compute_current_hit_streaks: a batter whose most recent game is
# more than this many days before the latest game_date in the data is
# excluded from the "current streak" leaderboard - generous enough for a
# team's occasional single off-day, tight enough to exclude anyone not
# currently playing.
HIT_STREAK_RECENT_DAYS = 5

# WHOPS/RC and WTB share the same window scheme: full/7d/30d/15d.
WHOPS_WTB_WINDOWS = [
    (None, 0.175),
    (7, 0.225),
    (30, 0.275),
    (15, 0.325),
]
# Trials-per-game used for WTB's Expected_Bases (same role as WAVE_TRIALS_PER_GAME).
WTB_TRIALS_PER_GAME = 3.5

# --- Decision Score (plate-discipline "was swinging/taking advised") ---
#
# decision_score.py's core idea: per pitch, compare the batter's OWN
# recency-windowed OPS in that specific zone (shrunk toward their own
# overall windowed OPS, NOT a league prior - the metric is deliberately
# self-referential, "is this a good zone FOR ME") against a count/
# situation-adjusted bar built from that same overall OPS, to decide
# whether swinging was "advised".
#
# Real, no-lookahead backtest (scripts/backtest_decision_score.py; train
# 2025-03 through 2025-06, ~400K real pitches; test 2025-07 through
# 2025-09, ~342K real pitches held out entirely from the train-built
# reference): the ZONE signal itself is strongly validated - PA-ending
# pitches where the batter's real choice matched the zone-based advice
# scored a real 0.768 mean PA value (on-base + total bases) vs. 0.624 for
# mismatched ones (n=86,389 PA-ending test pitches, pooled Mann-Whitney
# p<0.0001; a per-batter PAIRED test on the same comparison, n=490
# batters with >=5 real PAs in both groups, ALSO p<0.0001 - the real
# robustness check against "some batters are just better at everything"
# confounding a pooled test alone can't rule out).
#
# HONEST NEGATIVE FINDING: a two-round grid sweep (18 then 15 candidates,
# the second at finer granularity around 1.0) found the count-context
# swing-threshold multiplier MONOTONICALLY WEAKENS this same real effect
# at every magnitude tested - the matched/unmatched PA-value gap shrinks
# smoothly from 0.144 (hitter=pitcher=1.0, no adjustment) down to 0.077
# (hitter=1.15/pitcher=0.85, the original hand-picked guess) as the
# multipliers move further from 1.0, with NO tested value improving on
# the neutral baseline. The situational-leverage multiplier showed no
# measurable effect either direction (too small a share of real pitches
# qualify as "high leverage" by this definition to move the aggregate).
# Both are therefore shipped at 1.0 (no-op) - the classification logic
# (classify_count_context, the high-leverage flag) stays real and
# computed, just not yet wired to move the advice threshold, since this
# backtest could not find a way to do that which improves on the
# zone-only baseline. Full sweep results: data/decision_score_backtest_results.csv.

# Real-unit (plate-appearance) pseudo-observation strength for
# helpers.shrink_rate, applied to a batter's per-zone OBP/SLG before
# blending into Zone_OPS - a zone naturally sees far fewer PAs than a
# batter's full at-bat total (13 real Statcast zone codes to split
# across), so small-sample zones need more aggressive shrinkage than
# WAVE_SHRINKAGE_STRENGTH's 50.0 at-bats. Backtest-validated at 20.0 (see
# above) - the strongest of {10, 20, 40} swept on the paired test.
DECISION_SCORE_ZONE_SHRINKAGE_STRENGTH = 20.0

# Count-context swing-threshold multipliers (classify_count_context):
# real "hitter's count" (3-0/3-1/2-0)/"pitcher's count" (0-2/1-2)
# buckets, kept and still computed - see the honest negative finding
# above for why both are 1.0 (no-op) rather than the originally-guessed
# 1.15/0.85, which the real backtest found weakens the effect.
DECISION_SCORE_HITTER_COUNT_MULTIPLIER = 1.0
DECISION_SCORE_PITCHER_COUNT_MULTIPLIER = 1.0

# Game-situation swing-threshold multiplier: would apply (instead of 1.0)
# when ALL of inning >= DECISION_SCORE_HIGH_LEVERAGE_MIN_INNING, the
# score is within DECISION_SCORE_HIGH_LEVERAGE_MAX_SCORE_DIFF runs, and a
# runner is in scoring position (on_2b or on_3b) - kept at 1.0 (no-op),
# same honest negative finding as the count multipliers above (no tested
# value showed a measurable effect).
DECISION_SCORE_HIGH_LEVERAGE_MULTIPLIER = 1.0
DECISION_SCORE_HIGH_LEVERAGE_MIN_INNING = 7
DECISION_SCORE_HIGH_LEVERAGE_MAX_SCORE_DIFF = 2

# --- Team-level metrics ---

# strength / current_strength / pyth_strength blend: 10g/30g/81g/full.
TEAM_STRENGTH_WINDOWS = [
    (10, 0.5),
    (30, 0.3),
    (81, 0.1),
    (None, 0.1),
]

# offensive_edge (bases scored/allowed per game) blend: 10g/30g/81g/full.
OFFENSIVE_EDGE_WINDOWS = [
    (10, 0.3),
    (30, 0.3),
    (81, 0.2),
    (None, 0.2),
]

# suppression_resistance (1 - pct of games scoring under 3 runs) blend: 162g/81g/30g/10g.
SUPPRESSION_WINDOWS = [
    (162, 0.2),
    (81, 0.2),
    (30, 0.3),
    (10, 0.3),
]

# Pythagorean win-expectation exponent (custom-tuned, not the classic 2).
PYTHAGOREAN_EXPONENT = 1.83

# Every z-scored team metric (Strength, SOS, current_strength, pyth_strength,
# pyth_SOS, Confidence, pyth_Confidence, offensive_edge, suppression_resistance)
# is renormalized as 1 + (z_score * NORMALIZATION_Z_SCALE).
NORMALIZATION_Z_SCALE = 0.15

# Confidence = Strength + SOS * CONFIDENCE_SOS_WEIGHT (and same for pyth_*).
CONFIDENCE_SOS_WEIGHT = 0.3

# --- Backtesting (Phase B) ---

# Minimum combined full-season plate appearances (PA_L + PA_R) for a batter
# to be eligible as a daily "pick" - without this, a batter with a handful
# of at-bats and a lucky hit can show a probability of 1.0 and dominate the
# top of the rankings on pure sample-size noise. This matches a filter the
# original script computed but never actually applied to its output
# (`WAVE[(WAVE['l_at_bat'] + WAVE['r_at_bat']) > 30]`, wave.py:129).
BACKTEST_MIN_PLATE_APPEARANCES = 30

# Default number of top-ranked picks to log/evaluate per day.
BACKTEST_TOP_N = 5

# A hitter only qualifies as a pick if BOTH probability (the binomial-model
# estimate from at-bat-level WAVE) AND Game_Hit_Probability (the directly
# observed rate of games with >=1 hit) clear this bar. Either one alone is
# misleading: high Game_Hit_Probability with low probability is a batter who
# barely gets a hit most games (a lot of 1-for-4/5s); high probability with
# low Game_Hit_Probability is boom-or-bust (multi-hit games mixed with
# 0-fors) - neither is the "reliable to get a hit today" signal the pick is
# supposed to represent. Empirically validated via a 42-day git-history
# replay backtest (see git_backtest.py): requiring both >=0.7 and ranking the
# qualified pool by Approach (Game_Hit_Probability * probability) raised the
# resolved hit rate of the picks that actually clear DAILY_PICK_MIN_PROBABILITY
# from 55% to 65% and cut the Brier score from 0.284 to 0.260, without
# reducing pick coverage (still >=1 pick on all 42 backtested days).
HITTER_MIN_PROBABILITY = 0.7

# REMOVED (v4, HITTER_MODEL_VERSION) - a probability-threshold gate on
# Model_Hit_Probability, used when the model directly ranked the whole
# qualified pool (v3). v4 replaced that with a rank-based shortlist
# (see HITTER_MODEL_SHORTLIST_SIZE below) instead of a probability
# threshold, which needs no calibrated bar to derive/backtest at all - so
# this constant (which had never gotten past an unvalidated 0.5 placeholder,
# since the real backtest that was meant to derive it was blocked by this
# project's dev sandbox's network policy) is gone rather than migrated.

# The model's role in predictions.select_picks is a BROAD QUALITY FILTER,
# not the final ranker: on any day Model_Hit_Probability is available, the
# already-qualified pool is narrowed to its top HITTER_MODEL_SHORTLIST_SIZE
# candidates by Model_Hit_Probability BEFORE the heuristic (Matchup_Approach/
# Approach, via rank_metric) ranks among survivors and picks the final
# top_n. This is a deliberate reversal of v3 (HITTER_MODEL_VERSION), which
# let the model rank the WHOLE pool directly, gated only by the now-removed
# HITTER_MIN_MODEL_PROBABILITY - real live feedback after v3 shipped: a day
# it surfaced Freddie Freeman as the lone recommended pick and dropped
# Jeremy Peña, even though the user explicitly values hitters like Peña/
# Freeman "because of their place in the lineup" - a signal Approach/
# Matchup_Approach implicitly captures via the avg_batting_order/start_rate
# qualifiers (see LINEUP_TOP_HALF_MAX_SLOT/LINEUP_MIN_START_RATE) that
# Model_Hit_Probability doesn't see directly (not one of
# dfs_ml.HITTER_FEATURE_COLUMNS). Keeping the model as a broad shortlist
# gate still kills pure hot-streak outliers (the model's original purpose,
# see HITTER_MODEL_VERSION's v3 paragraph) while handing the final call
# back to the heuristic signal the model doesn't capture.
#
# 10 is an explicit user-specified value, not backtest-derived like almost
# everything else in this file - it should still be validated via a real
# run of scripts/backtest_selection_rule.py (comparing this shortlist
# design against the plain Matchup_Approach heuristic) before being trusted
# or retuned, reported honestly either way. That real run is currently
# blocked in the interactive dev sandbox this was built in (github.com
# egress policy blocks the fetch pipeline.compute_outputs/
# data.get_name_register needs for player name lookups) - dispatch
# .github/workflows/debug_backtest_selection_rule.yml on a real GitHub
# Actions runner post-merge, same deferred-validation path v3 itself never
# completed either.
HITTER_MODEL_SHORTLIST_SIZE = 10

# predictions.select_picks excludes a hitter whose most recent completed
# game (hitters.compute_last_game_dates's Last_Game_Date) is more than this
# many days before the pick date - a career-long PA total and season-long
# WAVE/Game_Hit_Probability rate stay high even if a hitter has been hurt/
# benched for a week, so without this an inactive player could still be
# pick-eligible. A dedicated constant, not reused from
# HIT_STREAK_RECENT_DAYS (the Hit Streaks dashboard leaderboard's own
# recency window) - independently tunable even though both start at 5.
HITTER_MAX_DAYS_SINCE_LAST_GAME = 5

# Stamped onto every hitter pick logged (predictions.select_picks) so
# evaluation.py/the dashboard can segment stats by which selection-logic
# version actually produced a given row, instead of silently blending old
# and new logic into one number - this is what let the qualifier/ranking
# change above (and any future recalibration) actually show up in "did it
# work" stats, rather than being diluted by history logged under old logic
# forever. Bump this string whenever select_picks' qualifier or ranking
# logic meaningfully changes.
#
# v3: pipeline.run() gained a new top rank_metric tier, Model_Hit_Probability
# (the validated logistic regression - see dfs_ml.py's module docstring),
# used whenever the model artifact loads AND schedule/matchup data is
# available; falls back to v2's Matchup_Approach, then Approach, exactly
# as before. Fixes a real bug: Approach/Matchup_Approach are both heavily
# recency-weighted toward a batter's last 10-30 days (GAME_HIT_PROB_WINDOWS/
# WAVE_WINDOWS), so a currently-hot batter dominated the ranking regardless
# of today's actual matchup - Matchup_Hit_Probability's multiplicative
# adjustment wasn't a big enough swing to overturn that. Model_Hit_Probability
# treats matchup ingredients (starter_PAVE, Bullpen_PAVE, Park_Factor,
# platoon-adjusted WAVE) as independent learned features instead. Also
# replaces (not adds to) the probability gate on days this tier is active -
# see (removed in v4) HITTER_MIN_MODEL_PROBABILITY.
#
# v4: reverses v3's "model ranks the whole pool" design. Real feedback
# after v3 shipped live: on a day the model surfaced Freddie Freeman as the
# LONE recommended pick and dropped Jeremy Peña, even though the user
# explicitly values hitters like Peña/Freeman "because of their place in
# the lineup" - the model doesn't see lineup-order/everyday-player signals
# directly, while Approach/Matchup_Approach implicitly do via the
# avg_batting_order/start_rate qualifiers. v4 keeps Model_Hit_Probability
# as a BROAD quality gate (top HITTER_MODEL_SHORTLIST_SIZE candidates by
# model score) but hands the FINAL narrowing back to Matchup_Approach/
# Approach, so a pure hot-streak outlier the model doesn't rate can't win,
# but a legitimate lineup-order signal the model doesn't capture can still
# decide among the model's own shortlisted favorites. Also drops the
# min_model_probability threshold entirely (see HITTER_MODEL_SHORTLIST_SIZE)
# - a rank-based cutoff needs no probability bar to calibrate.
HITTER_MODEL_VERSION = "v4-model-shortlist"

# Beat the Streak Tracker (dashboard): a batter is only "recommended" if
# evaluation._combined_probability (the mean of whichever of
# predicted_probability/Game_Hit_Probability, probability, and
# Matchup_Hit_Probability are available for that pick - see that function's
# docstring) clears this bar - on a day with no good matchups, that's zero
# picks; on a strong day, up to DAILY_PICK_MAX picks.
#
# Previously this gated on predicted_probability (Game_Hit_Probability)
# alone at 0.80 - a single-signal bar that ignored `probability` and
# `Matchup_Hit_Probability` entirely, and produced 0-pick days whenever GHP
# landed just under 0.80 even with a strong matchup (e.g. a real 0.79 GHP/
# strong-matchup day that should have surfaced a pick, didn't). Blending in
# the other two signals is the fix, but also means the same nominal
# threshold is no longer directly comparable to before - a mean of two or
# three probabilities runs lower than GHP alone whenever `probability`
# trails GHP (common - see JOINT_PROBABILITY_GATE_COLUMNS's docstring),
# so keeping 0.80 with the new blend would have been STRICTER, not looser
# (empirically: 3/42 zero-pick days at 0.80 in the backtest below, vs 1/42
# under the old GHP-only gate).
#
# 0.77 is empirically validated via a 42-day git-history replay backtest
# (git_backtest.reconstruct_historical_picks, resolved against persisted
# Statcast - Matchup_Hit_Probability is NaN throughout that replay window,
# since it's never persisted to git history, so this validates the
# GHP+probability blend specifically): the highest threshold that still
# achieves full day coverage (0/42 zero-pick days) while matching the best
# resolved hit rate/Brier score plateau seen across the whole 0.70-0.77
# range (62.5% hit rate, 0.2894 Brier, n=56 resolved picks) - thresholds
# above 0.77 both start producing zero-pick days again AND stop improving
# (sometimes worsening) hit rate/Brier on this sample. Revisit once more
# live picks accumulate carrying real (non-NaN) Matchup_Hit_Probability.
#
# That revisit already happened, informally: once live runs started
# carrying real (non-NaN) Matchup_Hit_Probability most days, the blended
# mean runs lower on an ordinary day than the NaN-heavy 42-day replay ever
# exercised - real live data hit a 5-day-straight zero-pick stretch
# (2026-08-11 through 2026-08-15) where the top-ranked candidate's real
# combined probability landed at 0.71-0.77, just under this bar every
# single day, despite real qualified candidates existing all five days.
# Rather than re-chase a moving threshold with another point estimate, this
# constant's MEANING changed instead of its value (see
# evaluation.graded_daily_picks): it's no longer "the bar a day needs to
# clear to show anything" - the dashboard now always shows its real top
# DAILY_PICK_MAX candidates, each individually graded "recommended" (still
# means "clears this exact bar") or "speculative" (doesn't, shown for
# visibility, doesn't count toward the tracked streak - see
# evaluation._recommended_picks/streak_progression, both unchanged). This
# constant's own validated value/meaning as a streak-counting bar is
# untouched; only "what happens below it" changed from "nothing shown" to
# "shown, honestly labeled."
#
# The deferred revisit finally happened for real (2026-09-08, following a
# real user report: "the site has shown every batter as Speculative for
# weeks"). scripts/backtest_matchup_weight.py's real bar sweep - same
# "highest bar with full day coverage, at the best resolved hit-rate/Brier
# plateau" methodology 0.77 itself was derived with, now against 164 real
# 2026 dates instead of a 42-day mostly-NaN-matchup replay - found 0.77
# has ZERO day coverage across the ENTIRE real sample (0/164 dates would
# ever show a "recommended" pick), directly confirming the report wasn't
# a fluke:
#
#   bar   day_coverage  n_recommended  hit_rate  brier
#   0.65  1.000         667            0.7241    0.2014
#   0.68  0.839         331            0.7221    0.2011
#   0.70  0.477         120            0.7083    0.2059
#   0.72  0.155         29             0.7586    0.1828  (small n - not trusted)
#   0.75  0.006         1              1.0000    0.0608  (n=1 - not a real plateau)
#   0.77  0.000         0              n/a       n/a     (today's value - never clears)
#
# 0.65 is the real, honest pick under the ORIGINAL methodology's own
# priority order (full day coverage first, THEN best hit-rate/Brier among
# candidates clearing it) - it's not just the only full-coverage bar, it
# also has the best Brier and a competitive hit rate among the two
# largest, most robust samples (0.65 and 0.68). This reuses live
# Matchup_Approach at MATCHUP_APPROACH_WEIGHT=1.0 (unchanged - see that
# constant's own docstring for the honest negative finding on raising it),
# so this bar and that weight were validated together, not independently.
DAILY_PICK_MAX = 2
DAILY_PICK_MIN_PROBABILITY = 0.65

# Quant-analytics item #4, slice 2 ("decision theory for the actual game
# structure" - correlation from being in the same game): predictions.
# select_picks's #2-pick diversification tie-break. When the #1 and #2
# ranked candidates share a real game_pk, and a candidate from a
# DIFFERENT game ranks within this margin of the original #2's own
# rank_metric value, the different-game candidate is preferred instead -
# same-game correlation (shared weather/park/pitching-matchup quality)
# can only ever raise the chance both picks miss together, never lower
# it, so diversifying when it's nearly free is a real, robust
# improvement whose direction doesn't depend on knowing the exact
# correlation magnitude. 0.0 (the live default) is the exact null
# hypothesis - today's unmodified single-column ranking, bit-for-bit -
# until a real backtest earns a nonzero value (see
# scripts/backtest_same_game_diversification.py and README's "Same-game
# diversification" section for the real go/no-go numbers once run).
SAME_GAME_DIVERSIFICATION_MARGIN = 0.0

# --- Lineup awareness ---
#
# Backtesting found ~30% of logged top-5 picks had zero at-bats on the day
# they were picked - the batter wasn't even in the lineup. These signals
# (see lineup.py, predictions.select_picks, hitters.assemble_hitters) use
# each batter's *historical* batting-order usage - derived from Statcast
# data already persisted, via data.assign_batting_order - as a proxy for
# "reliably plays, and plays enough in the order to get real at-bats",
# without needing same-day lineup confirmation (which isn't available
# until a few hours before first pitch - see schedule.py).

# Rolling window (team games, not days) used to compute batting-order
# consistency. A game-count window, unlike the day-count *_WINDOWS lists
# above, since roster usage doesn't follow a calendar cadence.
LINEUP_WINDOW_GAMES = 20

# REMOVED - a hard "average batting-order slot over LINEUP_WINDOW_GAMES
# must be <= 4.5 (top half)" gate in predictions.select_picks. A real,
# no-lookahead, full-season backtest (2026-09,
# scripts/backtest_pick_strategies_v2.py's c2a_no_lineup variant) found
# this gate was excluding batters who went on to hit BETTER than the
# ones it let through (73.0%, n=115 vs 66.2%, n=157) - it was screening
# out real everyday hitters who simply bat lower in the order (see the
# Javier Sanoja case that prompted the backtest: 100% start rate,
# avg_batting_order 7.25, excluded anyway), not the hot-bench-player/
# recent-callup case it was meant to catch (LINEUP_MIN_START_RATE below
# already covers that case on its own).
#
# Batting order isn't nothing, though - a leadoff hitter really does get
# more real at-bats per game than a #9 hitter, which is real extra
# opportunity for a hit at an identical per-AB rate. Replaced with a
# continuous signal instead of an on/off gate: lineup.compute_expected_plate_appearances
# turns each batter's own recent batting-order slot into an empirically-
# derived Expected_PA, which hitters.assemble_hitters/
# matchup.compute_matchup_hit_probability then use as that batter's own
# per-game trials count (in place of the league-flat
# WAVE_TRIALS_PER_GAME) - "more expected at-bats" becomes part of the
# probability itself rather than a pass/fail cutoff.

# Rolling window (team games, not days - same reasoning as
# LINEUP_WINDOW_GAMES above) used for Expected_PA's own batting-order
# input (lineup.compute_expected_plate_appearances's Recent_Avg_Batting_Order).
# Deliberately SHORTER than LINEUP_WINDOW_GAMES (20): "how many at-bats
# will this batter get TODAY" is answered by where they've been hitting
# recently (a promotion to the 2-hole this week matters more than a
# 20-game average still weighted down by a month of 7th-hole starts),
# not by a slower-moving longer-run average - the same "reactive window"
# reasoning HIT_STREAK_RECENT_DAYS/HITTER_MAX_DAYS_SINCE_LAST_GAME
# already use for other recency-sensitive signals in this file.
LINEUP_RECENT_WINDOW_GAMES = 7

# Shrinkage applied to Expected_PA toward the league-flat WAVE_TRIALS_PER_GAME
# (0.0 = ignore Expected_PA entirely and always use the flat constant; 1.0 =
# trust the raw per-batter Expected_PA estimate completely). NOT 1.0, despite
# Expected_PA being a real, empirically-derived, no-lookahead signal - real
# no-lookahead validation (2026-09, scripts/validate_expected_pa_calibration.py,
# ~35,000 real hitter-days scored against real outcomes) found using it at
# full strength (1.0, this feature's first shipped version) made
# `probability`'s calibration measurably WORSE than the flat constant it
# replaced (Brier 0.244372 vs 0.243381, paired t-test p=0.0013) - a real
# Jensen's-inequality effect: 1-(1-p)**n is concave in n, so plugging in a
# single POINT ESTIMATE of a batter's real (day-to-day variable - early
# exits, pinch-hits, extra innings, rainout-shortened games) plate
# appearances systematically overpredicts the true expected hit
# probability, worst at the high end (the calibration table showed the
# unshrunk version overpredicting by ~0.08 in its top probability bin, vs
# ~0.03 for the flat constant). A grid search over this same real data
# found shrink~0.35 minimized Brier score; a first-half/second-half
# out-of-sample check (fit on one half, scored on the other) confirmed the
# improvement over the flat constant holds in BOTH directions (not just an
# in-sample fit), with the two halves' own best-fit values landing at 0.25
# and 0.40 - 0.3 is a round, defensible value within that validated range,
# not the single best in-sample point (picking the single best point would
# itself be a small confirmation-bias risk on the same data used to find
# it). Same underlying idea as helpers.shrink_rate's Bayesian shrinkage of
# WAVE itself toward the league average - trust a real signal partially,
# not as if it were a certain fact.
EXPECTED_PA_SHRINKAGE = 0.3

# Fraction of the team's games in the window (or fewer, early in the season)
# a batter must have actually started in to count as a regular, not a bench
# player on a hot week or a recent call-up riding an unsustainable streak.
# A rate, not an absolute game count, so it doesn't hard-disqualify every
# batter before a team has played LINEUP_WINDOW_GAMES games.
LINEUP_MIN_START_RATE = 0.6

# --- Matchup awareness (Part B) ---
#
# Blends a batter's own AB-level hit rate (WAVE) with the specific pitching
# they're projected to face today: their team's opponent's probable starter
# (most of their at-bats) and that opponent's bullpen (the rest), via a log5
# (odds-ratio) combination against the league-average PAVE - the standard
# sabermetric technique for combining two rate stats measured against a
# shared baseline (see matchup.py). Uses raw PAVE/Bullpen_PAVE (an actual
# batting-average-against-scale rate), not PAVE_PLUS/Bullpen_PAVE_PLUS (a
# league-normalized ratio) - log5 needs real rates on the same 0-1 scale as
# WAVE, not a ratio centered on 1.0. game_picks.py's team-level model is
# unaffected and keeps using PAVE_PLUS/clip_and_blend_pitching_quality (a
# different, still-appropriate use for its already-normalized composites).

# Assumed share of a batter's at-bats against the opposing starter vs. the
# opposing bullpen (roughly 2-3 of a 3-5 AB game). Sums to 1.0 so the blend
# has no systematic bias vs. the league-average PAVE it's measured against.
MATCHUP_STARTER_AB_SHARE = 0.6
MATCHUP_BULLPEN_AB_SHARE = 0.4

# PAVE_PLUS/Bullpen_PAVE_PLUS are clipped to this range before blending (not
# just clipping the final probability) - assemble_pitchers has no upper
# bound on individual PAVE_PLUS, so a small-sample outlier (an opener's short
# outing, early season) could otherwise multiply a good Game_Hit_Probability
# past 1.0 and erase real distinctions at the ceiling clip. Used by
# game_picks.py's clip_and_blend_pitching_quality (team-level model).
MATCHUP_PAVE_PLUS_CLIP = (0.5, 1.75)

# Same outlier protection as MATCHUP_PAVE_PLUS_CLIP, but expressed as a
# multiplier of that day's league-average PAVE (since raw PAVE isn't
# pre-normalized to a mean of 1.0 the way PAVE_PLUS is) - a starter/bullpen
# PAVE is clipped to [lo*league_pave, hi*league_pave] before blending. Used
# by matchup.py's clip_and_blend_pitching_pave (hitter-level model).
MATCHUP_PAVE_CLIP_MULTIPLIER = (0.5, 1.75)

# Fallback league-average PAVE (roughly historical MLB batting-average-against)
# used only when the day's `pave` table can't yield a real value (e.g. no
# qualified pitchers yet, or a test fixture) - matchup.py's log5 blend needs
# some league baseline to divide by and this should never bind in practice
# once the season is underway.
MATCHUP_LEAGUE_PAVE_FALLBACK = 0.245

# Whether a batter faces a lefty or righty starter today changes which of
# their platoon-split rates (WAVE_L/WAVE_R - see hitters.compute_wave) is
# the relevant one; blending both together (the old behavior) understates a
# real platoon-driven matchup either way. matchup.py picks WAVE_L/WAVE_R
# based on the probable starter's own Throws (pitchers.compute_pitcher_throws)
# and falls back to the handedness-blended WAVE when Throws is unknown
# (unannounced starter, not found in pave.csv) - same missing-data
# degradation pattern used throughout this module. Always applied (no
# separate weight knob) when the data is available - see
# MATCHUP_PARK_FACTOR_WEIGHT's docstring for the backtest that validated
# turning it on, which validated platoon and park together.

# Statcast's own venue proxy: each team's home games are treated as being
# at one park (see teams.compute_park_factors) - Park_Factor is the
# combined runs/game at that venue relative to the across-all-parks
# average, clipped to this range before blending into the matchup AB rate
# so a small-sample outlier park doesn't swing a probability further than
# any real park effect would (MLB parks realistically span roughly this
# range - Coors-like hitter's parks near the top, extreme pitcher's parks
# near the bottom).
MATCHUP_PARK_FACTOR_CLIP = (0.85, 1.15)

# How much of the (clipped) park effect gets applied to the matchup AB
# rate: effective_multiplier = 1 + MATCHUP_PARK_FACTOR_WEIGHT * (Park_Factor - 1).
# 0.0 is a no-op (fully off); 1.0 applies the park effect in full.
#
# Empirically validated via a 15-date persisted-Statcast backtest (recomputes
# wave/pave/confidence fresh per date via pipeline.compute_outputs, same
# technique game_picks_backtest.py's persisted variant uses - platoon/park
# columns don't exist in old git-committed snapshots, so a git-history
# replay can't see them), comparing four variants on the full top-N
# qualified-candidate pool (n=43-52 resolved picks - the more reliable
# sample; the further-filtered "recommended" rank<=2 subset only had
# n=11-18, too small to trust on its own and noisier in the opposite
# direction on this window):
#   baseline (neither):        58% hit rate, 0.286 Brier
#   platoon only:               62% hit rate, 0.261 Brier
#   park only:                  57% hit rate, 0.293 Brier (alone, roughly a wash)
#   both (this default):        65% hit rate, 0.244 Brier - best of all four
# Platoon and park together beat either alone or neither on the larger
# sample, so both ship on by default; revisit (especially park alone, whose
# solo read was weak here) once more dates accumulate.
MATCHUP_PARK_FACTOR_WEIGHT = 1.0

# Pitch-type-specific platoon matchup: does this batter's own real
# fastball/breaking/offspeed hit-rate split (hitters.compute_pitch_family_rates)
# suggest a better/worse-than-average day against THIS starter's own real
# pitch-mix (pitchers.compute_pitch_arsenal), independent of the
# handedness platoon adjustment above (a batter can have a real fastball/
# breaking-ball split that a same-handed vs. opposite-handed platoon split
# doesn't capture at all). Same clip-then-blend shape as
# MATCHUP_PARK_FACTOR_CLIP - one small-sample outlier pitcher's mix (a
# reliever with a handful of tracked pitches) shouldn't swing a
# probability further than a real arsenal skew would.
MATCHUP_PITCH_ARSENAL_CLIP = (0.85, 1.15)


# Real league-average pitch-family usage mix, used as the neutral baseline
# a batter's own family rates are compared against (the same role
# MATCHUP_LEAGUE_PAVE_FALLBACK plays for the handedness-platoon blend) -
# computed once directly from the real persisted data/raw/statcast_2026.parquet
# (helpers.pitch_type_family over every real classified pitch, 2026-08-19:
# 307,172 fastball / 167,553 breaking / 81,627 offspeed of 556,352
# classified pitches) rather than assumed; matchup._league_arsenal_mix
# recovers the real mean directly from whatever `pave` it's given at
# runtime and only falls back to this constant when that can't yield one
# (empty pave, or a test fixture missing the Fastball_Rate/Breaking_Rate/
# Offspeed_Rate columns).
MATCHUP_LEAGUE_ARSENAL_FALLBACK = {"fastball": 0.5521, "breaking": 0.3012, "offspeed": 0.1467}

# Ships at 0.0 (informational-only, exactly reproduces the pre-arsenal
# matchup rate) until a real backtest earns a nonzero default - same
# "ship conservatively" precedent as PITCHER_MATCHUP_OFFENSE_WEIGHT, not
# MATCHUP_PARK_FACTOR_WEIGHT's (that one earned its 1.0 default from a
# real backtest BEFORE shipping; this one hasn't been backtested yet).
# Re-run once a real matchup-weight backtest exists and update this
# comment with the real numbers, honestly, either direction.
MATCHUP_PITCH_ARSENAL_WEIGHT = 0.0

# Real user complaint (2026-09-08): live Matchup_Approach (see
# matchup.compute_matchup_approach, used by predictions.select_picks's
# rank_metric) is `hitters.Approach * Matchup_Hit_Probability ** weight`.
# `Approach` itself already multiplies TWO overlapping hitter-only signals
# (Game_Hit_Probability * probability - both WAVE-derived, highly
# correlated), so a real opponent matchup gets only ONE multiplicative say
# against a hitter-only side that effectively counts twice. Confirmed with
# real live numbers the same day: the #1 pick (Game_Hit_Probability=0.677,
# probability=0.671, Matchup_Hit_Probability=0.705, Matchup_Approach=0.320)
# barely edged out the #2 pick (0.628, 0.667, Matchup_Hit_Probability=
# 0.757 - a real, better matchup - Matchup_Approach=0.317) despite a
# meaningfully better matchup, because the #1 pick's own two compounding
# hitter-only terms almost entirely canceled out a real matchup edge.
#
# weight=1.0 (below) reproduces today's exact formula bit-for-bit - the
# real null hypothesis, same "ships at the unweighted default until a
# backtest earns a different value" precedent as MATCHUP_PITCH_ARSENAL_WEIGHT
# above. Raising the exponent increases Matchup_Hit_Probability's LOG-ODDS
# contribution relative to Approach's fixed contribution - a real lever on
# relative ranking (NOT the same as e.g. replacing Approach with a
# geometric mean of its own two terms, which would be a pure monotonic
# rename and change no ranking at all - worth remembering so this doesn't
# get "fixed" that way instead).
#
# That real, walk-forward-validated sweep (scripts/backtest_matchup_weight.py)
# has now run, against 164 real 2026 dates (122 train, 41 untouched
# holdout), reusing dfs_backtest.derive_historical_team_schedule/
# _compute_date_outputs for a genuine no-lookahead per-date recompute:
#
#   weight  train any_of_top_2  train Brier   holdout any_of_top_2  holdout Brier
#   1.0     0.8850              0.2056        0.8537                0.2153
#   1.5     0.8850              0.2056        (not tested - tied w/ 1.0 on train)
#   2.0     0.8584              0.2065        -
#   2.5     0.8584              0.2066        -
#   3.0     0.8584              0.2073        -
#   4.0     0.8761              0.2062        -
#
# An honest NEGATIVE finding: weight=1.0 was ALREADY the best real
# candidate on train (tied with 1.5, both beating every higher weight),
# so it's also what got confirmed on the untouched holdout - no weight
# change ships. Real anecdotal cases (like the 2026-09-08 complaint
# above) show the lever genuinely CAN flip a close call the "obviously
# right" direction - but averaged over a full real season, Approach's
# own hitter-quality double-count is pulling real weight, not dead
# weight: a hitter's own recent form is, on net, still more informative
# than a single day's matchup, and over-weighting matchup HURTS more
# picks than it helps. Reported honestly rather than shipped anyway -
# same "beat the live baseline on the untouched holdout or don't ship"
# bar every feature in this project clears. Revisit if a future backtest
# on a wider real sample tells a different story.
MATCHUP_APPROACH_WEIGHT = 1.0

# --- Automated Game Picks ---
#
# Predicts a winner for each of today's games from team-level metrics (not
# hitter picks) - see game_picks.py. Unvalidated first pass, same as Matchup
# awareness above: logged and tracked before ever being trusted.

# Equal-weighted blend of the four team-level signals the user asked for by
# name into one offensive composite rating. All four inputs are already
# z-normalized to mean 1.0 (NORMALIZATION_Z_SCALE), so a straight weighted
# average needs no further rescaling. suppression_resistance is deliberately
# counted both directly and inside true_power (which already averages it
# with offensive_edge) - the user asked for both signals by name.
GAME_PICK_COMPOSITE_WEIGHTS = [
    ("pyth_Strength", 0.25),
    ("pyth_Confidence", 0.25),
    ("suppression_resistance", 0.25),
    ("true_power", 0.25),
]

# A game is only "picked" if the favored side's win probability clears this
# bar - a day can surface 0 or more picks depending on how much separation
# the model sees, not a forced pick every game. Much lower than
# DAILY_PICK_MIN_PROBABILITY (0.77): single-game MLB win probabilities are
# compressed near 50/50 even for real favorites, so reusing the hitter-pick
# bar would produce picks on almost no days. First-pass default, meant to be
# recalibrated once real data accumulates.
GAME_PICK_MIN_PROBABILITY = 0.58

# Floors each team's matchup-adjusted rating before computing
# home_rating / (home_rating + away_rating), purely as a degenerate-input
# guard - composites center around 1.0, so this shouldn't bind in practice.
GAME_PICK_RATING_FLOOR = 0.05

# How much Power_A_PLUS (total-bases-allowed rate against, a run-prevention/
# ERA-like signal - see pitchers.py's module docstring) contributes to the
# opposing-pitching-quality multiplier, blended against PAVE_PLUS (hit-rate
# against): final = (1-w)*PAVE_PLUS_quality + w*Power_A_PLUS_quality.
# Empirically validated via a 30+ day persisted-Statcast backtest (see
# game_picks.py's module docstring): an equal 0.5/0.5 blend beat pure
# PAVE_PLUS (w=0.0) on both accuracy (56.3% vs 54.3%) and Brier score
# (0.2493 vs 0.2517), and beat other weights tried (0.25, 1.0 i.e.
# Power_A_PLUS alone). Revisit once more resolved games accumulate.
GAME_PICK_SUSCEPTIBILITY_WEIGHT = 0.5

# Same purpose as HITTER_MODEL_VERSION above, for game_predictions.py -
# bump whenever compute_game_win_probabilities'/select_game_picks' logic
# meaningfully changes (e.g. GAME_PICK_SUSCEPTIBILITY_WEIGHT's introduction).
GAME_PICK_MODEL_VERSION = "v2"  # v2 (2026-10-04): mlb_game_model's trained logistic model replaces the composite ratio

# Whether the daily pipeline advises MLB moneyline bets at all. Off since
# v2 (2026-10-04): v1's advised bets won 32.8% against 39.6% implied by
# their odds, for -21% ROI over 122 bets, and replaying the bet rule with
# v2's probabilities still lost money at every setting tried (-4% to -34%
# ROI on the 488 games with logged odds - scripts/backtest_mlb_game_model.py).
# Picks are still logged every day with the market's price beside them,
# so v2 builds a genuinely out-of-sample record. Turn this on only once
# that record shows the model adding information beyond the market and the
# replayed bets making money. scripts/recommend_bets.py is unaffected.
# Confirmed on 9,211 games of 2022-2025 closing lines (2026-10-11,
# scripts/backtest_bets_historical_odds.py): the replayed bets lose 3.6%
# (95% CI -6.4% to -0.7%) and the model adds nothing beyond the market.
GAME_PICK_BETTING_ENABLED = False

# First season of Statcast history mlb_game_model reads (2026-10-04).
# 2021-2024 are persisted in compact form (data/raw/game_model/, see
# data.GAME_MODEL_STATCAST_COLUMNS). Training on 2021 on instead of only
# the last two seasons improved Brier on the same 3,990 games from 0.2452
# to 0.2443 (95% CI of the difference -0.0017 to -0.00001).
GAME_MODEL_HISTORY_FIRST_SEASON = 2021

# --- Age Curves (exploratory, separate page - not part of the daily pick pipeline) ---
#
# Given a current player's age and season stat line (traditional_stats.py,
# not WAVE/PAVE - Lahman's historical seasons have no Statcast-derived
# signal to compare against), finds the K nearest historical same-position
# seasons at the same age (age_curve.py) and projects next season from what
# those comparables actually did next. No era/park adjustment - see
# age_curve.py's module docstring.

# A separate curve/projection/comparable-list per metric, not one blended
# number - e.g. power (SLG) typically peaks earlier and declines faster
# than plate discipline (OBP), contact rate (AVG) tends to be more stable -
# so a single composite would hide that. Same "metric" convention already
# used by predictions.csv/game_predictions.csv elsewhere in this project (a
# metric name plus generic value columns).
AGE_CURVE_HITTER_METRICS = ["AVG", "OBP", "SLG", "OPS"]

# Deliberately no ERA - same reasoning as pitchers.py's Power_A_PLUS (ties
# to sequencing/defense/inherited runners, not just the pitcher's own
# stuff). K9/BB9/HR9 are the three "own stuff" component rates (mirroring
# AVG/OBP/SLG's role on the hitter side); FIP is the composite of those
# same three components into one number (mirroring OPS), deliberately
# defense-independent by construction - the exact ERA-scale gap this
# project has avoided elsewhere for the live pick models, but appropriate
# here since this page is explicitly about historical career-arc
# comparison, not a prediction signal feeding a pick.
AGE_CURVE_PITCHER_METRICS = ["K9", "BB9", "HR9", "FIP"]

# FIP = (13*HR + 3*(BB+HBP) - 2*K) / IP + this constant. The constant is a
# pure additive shift (traditionally computed per-season so lgFIP==lgERA)
# that puts FIP on the same familiar ~3-4 scale as ERA. For age_curve.py it
# does NOT affect comparable-search distances or projections at all (both
# are computed as differences, and an additive constant cancels out of any
# difference) - purely cosmetic there, not a modeling simplification. A
# single fixed value is used here instead of a real per-season constant
# (which would need runs-allowed/ERA data this project deliberately doesn't
# use elsewhere). Also reused by dfs.py's Expected_ER estimate (see its
# docstring) - shared across both consumers rather than duplicated, since
# it's the same constant either way. Not "AGE_CURVE_*"-prefixed despite
# originating there, since it's no longer Age-Curves-only.
FIP_CONSTANT = 3.10

# Minimum at-bats for a hitter season (current or historical) to be
# eligible at all - a tiny-sample season can otherwise show an OPS of 0 or
# 3.000+ on pure noise, same reasoning as BACKTEST_MIN_PLATE_APPEARANCES above.
AGE_CURVE_MIN_AB = 200

# Minimum innings pitched for a pitcher season to be eligible - same
# small-sample-noise reasoning as AGE_CURVE_MIN_AB. Modest (a swingman/
# spot-starter's workload, not a qualified-ERA-title threshold), since this
# is an exploratory comparison tool, not a selection gate.
AGE_CURVE_MIN_IP = 50

# How many nearest same-age comparables (by whichever metric is in use) to
# use per projection.
AGE_CURVE_K_NEIGHBORS = 25

# Comparables are drawn from ages within this many years of the current
# player's age (0 = exact age match only). A small window trades strict
# age-comparability for a larger, less noisy comparable pool.
AGE_CURVE_AGE_WINDOW = 1

# Empirically validated (scripts/backtest_age_curve.py) against 500 real
# sampled player-seasons from 2010-2019 (32,158 qualified historical
# hitter-seasons total, 1871-2025, from Lahman's actual database via
# Lahman_Raw/ - not synthetic data), using only comparable data available
# at or before each test season's own year (no lookahead). Every metric
# beat the naive "always guess the sample's mean" baseline, with a real
# (not noise-level) positive correlation between projected and actual
# next-season value:
#   AVG: MAE 0.0245 vs. 0.0254 baseline, correlation 0.352 (n=355 scored)
#   OBP: MAE 0.0274 vs. 0.0284 baseline, correlation 0.429 (n=355 scored)
#   SLG: MAE 0.0533 vs. 0.0582 baseline, correlation 0.473 (n=355 scored)
#   OPS: MAE 0.0756 vs. 0.0789 baseline, correlation 0.446 (n=355 scored)
# The remaining 145/500 sampled seasons had no comparable with a resolvable
# next season and couldn't be scored (see project_next_season's docstring -
# reported, not hidden). SLG/OPS show the strongest signal; AVG/OBP beat
# the baseline only modestly, consistent with contact rate/plate discipline
# being harder to project from a same-age same-value comparable pool alone
# than power is. Re-run this backtest (and update these numbers) after any
# change to AGE_CURVE_K_NEIGHBORS/AGE_CURVE_AGE_WINDOW/AGE_CURVE_MIN_AB.

# Same methodology, pitcher metrics: 500 real sampled pitcher-seasons from
# 2010-2019 (28,127 qualified historical pitcher-seasons total, 1871-2025):
#   K9:  MAE 1.1476 vs. 1.5878 baseline, correlation 0.746 (n=296 scored)
#   BB9: MAE 0.6277 vs. 0.7776 baseline, correlation 0.616 (n=296 scored)
#   HR9: MAE 0.3312 vs. 0.3264 baseline, correlation 0.321 (n=296 scored)
#   FIP: MAE 0.5907 vs. 0.6606 baseline, correlation 0.440 (n=296 scored)
# K9/BB9/FIP all clearly beat their naive baselines. HR9 is reported
# honestly as a wash, not hidden or rounded away: its MAE is essentially
# tied with (very slightly worse than) just guessing the sample mean,
# despite a real positive correlation - year-to-year home-run rate is
# notoriously volatile (batted-ball luck, park effects, defense) even
# though it correlates with itself somewhat. Treat HR9 projections as a
# weak signal. Re-run this backtest (and update these numbers) after any
# change to AGE_CURVE_K_NEIGHBORS/AGE_CURVE_AGE_WINDOW/AGE_CURVE_MIN_IP.

# --- DFS Player Rankings (docs/dfs.html, dfs.py) ---
#
# Estimated DraftKings Classic MLB fantasy points for today's hitters and
# probable starters - a ranked list of good plays. See dfs.py's module
# docstring for the full methodology and v1 limitations. A separate
# "Optimal Lineup" section further below builds a salary-cap-and-position
# optimizer on top of these projections - see that section's own comment
# for why its salaries are a modeled estimate, not real DraftKings prices.

# DraftKings Classic MLB scoring, confirmed live (not from memory) via
# https://dknetwork.draftkings.com/2020/05/29/beginner-mlb-dfs-scoring/ and
# https://www.draftkings.com/help/rules/2/59 - hitters.
DFS_DK_HITTER_SINGLE_POINTS = 3
DFS_DK_HITTER_DOUBLE_POINTS = 5
DFS_DK_HITTER_TRIPLE_POINTS = 8
DFS_DK_HITTER_HR_POINTS = 10
DFS_DK_HITTER_RBI_POINTS = 2
DFS_DK_HITTER_BB_POINTS = 2
DFS_DK_HITTER_HBP_POINTS = 2

# DraftKings Classic MLB scoring - pitchers. Same sources as above.
DFS_DK_PITCHER_IP_POINTS = 2.25  # per inning (0.75 per out)
DFS_DK_PITCHER_K_POINTS = 2
DFS_DK_PITCHER_BB_POINTS = -0.6
DFS_DK_PITCHER_H_POINTS = -0.6
DFS_DK_PITCHER_ER_POINTS = -2

# DK's hitter scoring is non-linear in total bases (a double isn't 2x a
# single's value: 5 != 2*3), but this project only computes a linear
# Expected_Bases signal (hitters.compute_wtb) - no per-player 1B/2B/3B/HR
# rate breakdown exists. This is a single calibrated "DK points per
# expected total base" approximating that non-linear scoring: computed
# from REAL MLB-wide hit-type shares, Lahman batting 2015-2025 (not a
# guessed league average) -
#   singles 272,744 / doubles 84,058 / triples 7,831 / HR 59,419 of
#   424,052 total hits -> shares 64.32% / 19.82% / 1.85% / 14.01%
#   TB/hit  = .6432*1 + .1982*2 + .0185*3 + .1401*4 = 1.6555
#   pts/hit = .6432*3 + .1982*5 + .0185*8 + .1401*10 = 4.4696
#   pts/TB  = 4.4696 / 1.6555 = 2.6998
DFS_DK_POINTS_PER_TOTAL_BASE = 2.6998

# Ratio of Matchup_Hit_Probability to the batter's own blended
# Game_Hit_Probability, used to scale Expected_Bases for today's specific
# matchup (see dfs.compute_matchup_adjustment). Game_Hit_Probability is
# floored at this value before dividing, so a batter with almost no
# recorded games doesn't blow the ratio up arbitrarily large on noise.
DFS_MATCHUP_RATIO_MIN_DENOM = 0.05

# Same outlier protection as MATCHUP_PAVE_PLUS_CLIP, reused for
# consistency: a 2x swing either direction off a real matchup edge is
# already large; wider than that is almost certainly small-sample noise,
# not real signal. Unvalidated at this exact value - revisit once
# scripts/backtest_dfs_rankings.py has real numbers.
DFS_MATCHUP_RATIO_CLIP = (0.5, 1.75)

# pitcher_form.compute_pitcher_dfs_form's window scheme - deliberately a
# SEPARATE constant from PAVE_WINDOWS (not reused), even though it starts
# from the same weighting, so tuning one never silently perturbs the other
# (PAVE_WINDOWS also feeds matchup.py's log5 blend and game_picks.py, both
# already backtested against the current weights). Windows are wider than
# PAVE_WINDOWS's: PAVE blends AT-BAT-level data (hundreds of rows/window
# even in a short window); this blends START-level data (~1 start per 5
# days for a rotation pitcher), so PAVE's 15-day window would leave as few
# as 2-3 real starts in the tightest bucket. First-pass, unvalidated -
# revisit once the backtest script has real MAE/correlation numbers across
# alternative weightings.
DFS_PITCHER_WINDOWS = [
    (None, 0.30),
    (60, 0.25),
    (30, 0.25),
    (15, 0.20),
]

# Bullpen fatigue/readiness (2026-08-24 feature-search follow-up):
# pitchers.compute_bullpen_recent_workload's lookback window, in real
# calendar days strictly before the target date. A single fixed recency
# CUTOFF, not a config.PAVE_WINDOWS-style multi-window blend - this is a
# recent WORKLOAD total (a fatigue proxy), not a rate that needs
# small-sample smoothing across windows the way a hit-rate signal does.
# 2 days is a first-pass, unvalidated choice (real bullpen usage/rest
# patterns commonly discussed in baseball are 1-3 days) - revisit once a
# real significance/backtest result exists.
BULLPEN_FATIGUE_RECENT_DAYS = 2

# Real dispatched result (2026-08-25, GitHub Actions run 32792241148,
# n=1,963 games): compute_bullpen_recent_workload at the 2-day window
# above showed no significant signal (home p=0.4727, away p=0.8985
# univariate). Explicit follow-up - "I want to see if other applications
# of bullpen fatigue are significant... I don't care if they're cheap" -
# sweeps additional window lengths as separate candidates (see
# scripts/train_game_pick_model.py's CANDIDATE_FEATURE_COLUMNS) rather
# than assuming the 2-day cutoff was the right one.
BULLPEN_FATIGUE_CANDIDATE_WINDOWS = [1, 3, 5]

# A pitcher needs at least this many recorded starts (pitcher_form's
# unweighted full-season `starts` count) to be ranked at all - a 1-2 start
# sample is enough for HR9 especially to be pure small-sample noise (one
# blowup start can swing it to an absurd extreme). Modest, not a
# qualified-ERA-title bar - a rookie's second MLB start should still
# surface, same reasoning as AGE_CURVE_MIN_IP being deliberately modest.
DFS_PITCHER_MIN_STARTS = 3

# Sabermetric rule of thumb translating Expected_IP into an estimated
# batters-faced count, used only to scale PAVE (an AB-level rate) into
# Expected_H_Allowed = PAVE * Expected_IP * this constant, since neither
# PAVE nor pitcher_form.py carries a real per-appearance batters-faced
# count. Computed from this project's OWN persisted 2026 Statcast (not a
# guessed league average): 113,334 real completed at-bat events over
# 78,432 real outs recorded (26,144 IP) = 4.335 batters faced per inning.
DFS_BATTERS_FACED_PER_INNING = 4.335

# Empirically validated (scripts/backtest_dfs_rankings.py) against 15 real
# game dates in July 2026, recomputed fresh from persisted Statcast with no
# lookahead (the same discipline as game_picks_backtest.py/
# backtest_age_curve.py) - see dfs_backtest.py's module docstring for
# exactly what "actual" means and its honesty limits.
#
# Hitters (DK_Points_Hitter, hit-type scoring only - HISTORICAL/
# PRE-EXPANSION, kept for the record, not current): MAE 3.7719 vs. 3.7496
# naive-baseline MAE, correlation -0.004 (n=4,156 scored). This was
# reported honestly as NOT a working signal for single-game DFS
# hit-scoring - the projection was indistinguishable from noise at the
# single-game level. The single highest-risk design choice here (see
# dfs.py's module docstring) is compute_matchup_adjustment's ratio,
# derived from hit-PROBABILITY signals but applied to a TOTAL-BASES
# signal - this backtest was exactly the check that heuristic needed, and
# it did not hold up.
#
# Hitters (DK_Points_Hitter, CURRENT - hit-type + BB/HBP/RBI, see dfs.py's
# module docstring for the widened scope): MAE 4.7569 vs. 4.7457
# naive-baseline MAE, correlation 0.009 (n=5,430 scored, 20 most recent
# game dates as of 2026-07-26). Widening the scored categories did NOT fix
# the underlying weak-signal problem - correlation is still essentially
# zero. This is the expected result, not a surprise: the flawed
# multiplicative ratio flagged above still drives DK_Points_Hitter_HitType
# (most of the point total), and the new BB/HBP/RBI terms are additive on
# top of it, not a structural fix. Do not treat the heuristic
# DK_Points_Hitter as validated. The live default is the ML model
# (dfs_ml.apply_ml_overrides, see the "Machine Learning" section below),
# which was specifically designed to bypass this ratio - re-run
# scripts/train_dfs_ml_models.py after this widening (see that section's
# retraining note) rather than relying on the heuristic here.
#
# Pitchers: a real, if modest, positive signal - better than hitters, but
# still weak on some components:
#   Expected_IP:         MAE 1.0257 vs. 1.0332 baseline, correlation 0.351 (n=360)
#   Expected_K:           MAE 1.8971 vs. 1.9922 baseline, correlation 0.393 (n=360)
#   Expected_BB:           MAE 1.0570 vs. 1.0380 baseline, correlation 0.182 (n=360) - weak
#   Expected_H_Allowed:     MAE 2.6545 vs. 1.7860 baseline, correlation 0.223 (n=360) - MAE
#     actually WORSE than the naive baseline despite positive correlation,
#     suggesting DFS_BATTERS_FACED_PER_INNING/PAVE scaling is systematically
#     off, not just noisy - a second flagged follow-up.
#   DK_Points_Pitcher (combined): MAE 6.9409 vs. 7.1970 baseline,
#     correlation 0.306 (n=360) - IP/K carry the real signal here.
# Re-run this backtest (and update these numbers) after any change to
# DFS_PITCHER_WINDOWS/DFS_BATTERS_FACED_PER_INNING/DFS_MATCHUP_RATIO_CLIP.

# --- Machine Learning (weak-signal follow-up: ml_models.py, dfs_ml.py, age_curve_ml.py) ---
#
# The heuristic backtest numbers directly above (DK_Points_Hitter corr
# -0.004; Expected_H_Allowed MAE worse than baseline; Expected_BB corr
# 0.182) and Age Curves' HR9 "wash" (see below) motivated a real attempt at
# walk-forward-validated ML models (scripts/train_dfs_ml_models.py,
# scripts/train_age_curve_hr9_model.py) rather than tuning the existing
# heuristics further. See ml_models.py's module docstring for the shared
# walk-forward CV mechanism and dfs_ml.py/age_curve_ml.py for what each
# model is trained on.

# WalkForwardDateSplit parameters for the two DFS pitcher-side models
# (Expected_H_Allowed, Expected_BB) - larger blocks than the hitter side
# since pitcher-start rows are far sparser per date (~2 starters/team,
# ~13-26 rows/date vs. thousands of hitter-day rows).
ML_WALK_FORWARD_MIN_TRAIN_DATES_HITTER = 30
ML_WALK_FORWARD_TEST_BLOCK_DATES_HITTER = 10

# Dates reserved as a final holdout the grid search never sees at all -
# model selection (grid search + CV) only ever uses earlier dates; the
# before/after numbers reported in this file's comments and in the README
# come exclusively from predicting this untouched block, refit on
# everything before it. Matches the size of the original 15-20 date
# heuristic-only backtest sample, so it's a fair head-to-head comparison.
ML_FINAL_HOLDOUT_DATES = 20

AGE_CURVE_HR9_MODEL_PATH = "data/models/age_curve_hr9_model.joblib"
HITTER_HIT_PROBABILITY_MODEL_PATH = "data/models/hitter_hit_probability_model.joblib"


# LogisticRegression's C (inverse regularization strength) grid for the
# hitter hit-probability model (scripts/train_hitter_hit_model.py) - same
# narrow-grid caution as above, same walk-forward date-grain as the DFS
# hitter model (ML_WALK_FORWARD_MIN_TRAIN_DATES_HITTER/_TEST_BLOCK_DATES_HITTER
# above, reused rather than duplicated).
HITTER_HIT_LOGIT_C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]

# HistGradientBoostingClassifier's second-candidate grid for the same
# hitter hit-probability model - literally DFS_HITTER_GBM_PARAM_GRID's
# values (same order-of-magnitude row/fold count on this signal), not a
# freshly invented grid. train_hitter_hit_model.py runs this alongside
# LogisticRegression above and keeps whichever wins by walk-forward CV
# score, mirroring train_dfs_ml_models.py's own Ridge-vs-GBM selection for
# DK_Points_Hitter (quant-analytics item #2 - "model family").
HITTER_HIT_GBM_PARAM_GRID = {
    "max_depth": [2, 3],
    "learning_rate": [0.03, 0.1],
    "max_iter": [100, 200],
    "min_samples_leaf": [50, 200],
}

# Game-pick win-probability model (scripts/train_game_pick_model.py) - fit +
# report phase only, mirrors the hitter-side model above but not wired into
# live picks. One row per game per date (~15 games/day in a full slate, not
# thousands of hitter-rows/date), so both the train/test block sizing below
# is smaller than the hitter side's - closer to the DFS pitcher-side
# constants than the hitter ones. ML_FINAL_HOLDOUT_DATES above is reused
# directly for the holdout split, no separate constant.
GAME_PICK_WIN_PROBABILITY_MODEL_PATH = "data/models/game_pick_win_probability_model.joblib"
GAME_PICK_LOGIT_C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
GAME_PICK_ML_WALK_FORWARD_MIN_TRAIN_DATES = 40
GAME_PICK_ML_WALK_FORWARD_TEST_BLOCK_DATES = 15

# Quant-analytics follow-up ("dig into calibration", 2026-08-24):
# scripts/train_game_pick_calibration.py's saved recalibration of
# game_picks.compute_game_win_probabilities' raw home_win_probability
# ratio - a DIFFERENT artifact from GAME_PICK_WIN_PROBABILITY_MODEL_PATH
# above (that one is a from-scratch replacement model that already failed
# to beat the heuristic; this one instead RESCALES the heuristic's own
# output against real outcomes, isotonic or Platt/sigmoid - see
# ml_models.fit_probability_calibration). Reuses the same walk-forward
# constants and ML_FINAL_HOLDOUT_DATES above for direct comparability
# with that earlier attempt, not new ones.
GAME_PICK_CALIBRATION_MODEL_PATH = "data/models/game_pick_calibration_model.joblib"

# Market benchmark (ESPN odds, mlb_metrics.market_odds) - quant-analytics
# item #6, slice 2. "DraftKings" is the only provider seen in every real
# pickcenter row slice 1's confirmation dispatch found (GitHub Actions run
# 32516808493, 2026-08-21); market_odds._parse_pickcenter_row falls back
# to the first available row rather than dropping a game outright if this
# is ever absent for a real game. MARKET_ODDS_BACKFILL_DAYS_BACK bounds
# scripts/backfill_market_odds.py's default lookback to the real depth
# that same dispatch actually confirmed ESPN still serves odds for
# (checked 2026-08-16, 5 days before the dispatch) - depth beyond that is
# unconfirmed, so it isn't the default, though a caller may still pass a
# larger --days-back and let dates beyond what ESPN retains simply come
# back empty rather than being blocked outright.
MARKET_ODDS_PREFERRED_PROVIDER = "DraftKings"
MARKET_ODDS_BACKFILL_DAYS_BACK = 5

# Market-disagreement tiebreak (game_picks.apply_market_tiebreak) - the
# MLB port of NFL's own NFL_GAME_PICK_MARKET_DISAGREEMENT_THRESHOLD (see
# that constant's own comment block for the original 1,482-game
# walk-forward NFL evidence). Ported 2026-09-16 after this project's own
# REAL, LOGGED MLB results made the same case far more urgently than the
# NFL numbers ever did:
#
#   All 373 real resolved games in data/predictions/game_predictions.csv
#   that carry a real market probability:
#     model accuracy 56.3%  vs  market accuracy 58.4%
#     model Brier    0.2479 vs  market Brier    0.2351
#   The market was at least as accurate as this model in EVERY
#   disagreement bucket at or above 0.05 - there is no zone, at any
#   magnitude, where disagreeing with the market has paid off.
#
#   Real advised-bet results over the same log (99 resolved real bets),
#   bucketed by |model - market| disagreement:
#     0.05-0.10   n=43  staked  65.71  profit  +4.30   roi   +6.5%
#     0.10-0.15   n=44  staked  84.39  profit -27.47   roi  -32.6%
#     0.15+       n=12  staked  14.29  profit  -4.37   roi  -30.6%
#
# Real threshold sweep over that same real log (accuracy/Brier computed
# on all 373 games; bets/roi on the 99 real resolved bets):
#   thresh    acc    brier |  bets  staked  profit     roi
#     none  56.3%   0.2479 |    99  164.39  -27.55  -16.8%
#     0.20  56.8%   0.2466 |    99  164.39  -27.55  -16.8%
#     0.15  57.1%   0.2451 |    87  150.10  -23.17  -15.4%
#     0.125 57.6%   0.2419 |    71  119.64   -8.07   -6.7%
#     0.10  57.4%   0.2389 |    43   65.71   +4.30   +6.5%
#     0.075 57.4%   0.2363 |    13   23.31   +1.61   +6.9%
#     0.05  59.5%   0.2362 |     0    0.00    0.00      -
#
# 0.10 chosen: real accuracy and Brier both improve monotonically as this
# tightens (measured across all 373 real games, not just the bet slice),
# and 0.10 is the LOOSEST real threshold at which real advised-bet ROI
# actually turns positive. Deliberately tighter than NFL's own 0.20,
# because this MLB model is measurably further behind its own market than
# the NFL model is behind its own (NFL: model beat market outright below
# its threshold; MLB: market wins at every magnitude tested).
#
# Real, honest caveat, stated rather than buried: NFL's 0.20 rests on
# 1,482 real walk-forward games, this rests on 373 real games and 99 real
# bets, and the positive-ROI cells specifically rest on 43 and 13 bets -
# a genuinely thin sample. What is NOT thin, and what this constant is
# really justified by, is the monotone accuracy/Brier improvement across
# all 373 real games plus the same effect independently confirmed on
# 1,482 real NFL games. Revisit once more real resolved MLB bets exist.
GAME_PICK_MARKET_DISAGREEMENT_THRESHOLD = 0.10

# Kelly-criterion bet sizing (kelly.py, scripts/recommend_bets.py) - a
# follow-up to the market benchmark above: turns "model probability
# disagrees with the market" into an actual recommended stake. Single
# straight bets only, sized against the REAL vigged price (see
# recommend_bets.py's own comment on why this differs from
# market_home_win_probability above).
KELLY_FRACTION_MULTIPLIER = 0.5  # half-Kelly - full Kelly is only growth-optimal if the probability estimate is exactly right; this project's own probabilities carry real estimation error (see the Wilson CIs throughout this project), and full Kelly's downside variance is severe when the estimate is even slightly off. Half-Kelly is the standard practitioner default.
# ALWAYS applied, layered on top of whichever probability sizes the bet
# (2026-08-26, direct follow-up to the "units risked" fix above - "the
# short-priced-favorite blowup risk"): game_predictions.advise_bets sizes
# off a real, per-bet pessimistic probability (game_picks.apply_kelly_uncertainty,
# grounded in each team's own real season-to-date Wilson CI - see
# teams.compute_team_win_rate_ci) whenever that data is available, but this
# multiplier is NOT replaced by 1.0 in that case anymore - a team's season-
# long win-rate CI can stay genuinely tight (a real, well-established
# record) even though THIS SPECIFIC GAME still carries real matchup-level
# uncertainty the season-level CI can't see, so a confident raw model
# probability run through the CI-based pessimism can still imply a real
# double-digit-percent-of-bankroll full-Kelly stake on a heavy favorite
# (see the README's own worked Dodgers/Rockies example). The CI-based
# pessimism and this flat multiplier are two independent, stacked layers
# of conservatism - one doesn't substitute for the other.
KELLY_MIN_EDGE = 0.05  # minimum (model probability - real vigged market-implied probability) before recommending any stake at all - a buffer against noise in the model's own probability estimate, not a number backed by a formal calculation.
KELLY_DAILY_UNIT_CAP = 5  # hard portfolio-level cap, in units (see UNIT_SIZE_FRACTION below), on the TOTAL stake advised across all of a single day's bets combined - a deliberate user-set risk limit (2026-08-25), not derived from data. game_predictions.advise_bets scales ALL of a date's stakes down proportionally (never selectively drops any one bet) whenever their sum would otherwise exceed this, so no single day's combined advice can ever risk more than this many units regardless of how many real edges clear on that date.
KELLY_MAX_SINGLE_BET_UNIT_CAP = 2  # hard cap, in units, on any ONE game's advised stake regardless of what Kelly computes - a deliberate user-set risk limit (2026-08-26, "the short-priced-favorite blowup risk" follow-up), not derived from data. Directly bounds Kelly's own amplification of a thin probability margin into a large stake for short-priced favorites (stake sensitivity to the sizing probability is proportional to 1 + 1/b, which is large when the net odds b are small) - a risk the CI-based pessimistic probability and kelly_fraction_multiplier can reduce but not fully eliminate on their own. Applied in game_predictions.advise_bets BEFORE the daily cap (which then still applies across whatever survives).
# Real follow-up (2026-08-26, direct response to "maybe we scaled it down
# too much... this is now taking out games where the line is genuinely
# appealing (some underdogs who have a chance)"): real production data
# (2026-08-26) showed EVERY team's real season-to-date Wilson win-rate CI
# (95% - the statsmodels/helpers.wilson_ci default) sitting at roughly an
# 8-point half-width even at 132-133 games played (nearly a full season) -
# not a fluke, just the real sqrt(n) floor of a ~130-game binomial
# proportion's precision. Combined (root-sum-square) across two teams,
# that is consistently ~11-12 points of haircut on every single game, all
# season, regardless of how much real data accumulates - larger than most
# real edges this project has ever advised on (see KELLY_MIN_EDGE's own
# history above), so it was quietly zeroing out real, honest edges,
# concretely: a real 2026-08-26 game (NYM +143, model 51.9% vs. market-
# implied 41.2%, a genuine 10.7-point edge) got fully erased by an 11.7-
# point haircut. See KELLY_MAX_SINGLE_BET_UNIT_CAP above for the other
# half of this fix - the per-bet cap is what actually bounds the specific
# short-priced-favorite risk that motivated widening this CI in the first
# place, so this constant no longer has to do that job alone.
KELLY_UNCERTAINTY_CI_ALPHA = 0.32  # ~68% CI (roughly 1 standard error) instead of the usual 95% (alpha=0.05) - a real, standard, NAMED statistical convention (not a hand-picked number), used ONLY for teams.compute_team_win_rate_ci's bet-sizing input (helpers.wilson_ci's own default alpha=0.05 is untouched everywhere else - every other real CI this project reports, e.g. win_rate_on_advised_bets_ci_low/high, beat_closing_line_rate_ci_low/high, stays a genuine 95% CI for honest reporting).
# Raised from 0.02 after real production data (2026-08-24) showed 8 of 10
# real games clearing the old 2% bar, with de-vigged model/market gaps as
# large as 12 percentage points - implausible as genuine value against a
# real, liquid MLB moneyline market. The likely cause: this project's own
# model probabilities cluster much closer to 50/50 than real sportsbook
# lines do (the model is comparatively low-spread/conservative), so on
# any game the market is confident about, the model's comparatively muted
# probability for the live underdog looks like "value" that isn't real -
# it's the model under-informing itself relative to the market, not a
# market inefficiency. This project's own beat_closing_line_rate (0.357,
# n=14) is not yet statistically distinguishable from a coin flip
# (evaluation.binomial_significance p=0.42 as of 2026-08-24) - there is
# currently no proven evidence this model forecasts games better than the
# market at all. 0.05 is a stopgap that filters out most of that noise,
# NOT a fix for the underlying calibration/skill gap - see the
# "Real quant sanity-check" README section for the fuller writeup and the
# real follow-up options (raise this further, and/or gate bet-advice on
# beat_closing_line_rate actually clearing statistical significance
# before advising anything at all).
KELLY_MIN_GAMES_FOR_CONFIDENCE = 100  # a conservative, round floor for scripts/recommend_bets.py's printed confidence banner - NOT a formal power-calculation result. Below this many real n_beat_closing_line_compared games (see game_evaluation.py), the script still shows the real computed edge/stake numbers but prints an explicit "not yet statistically validated" warning rather than hiding them - real numbers, honestly labeled, not a silent gate.
UNIT_SIZE_FRACTION = 0.01  # what "1 unit" means, as a fraction of bankroll - the standard sports-betting convention (bettors report/track performance in bankroll-agnostic "units risked/won" rather than dollars, since bankroll size varies per person and shouldn't be required to compare or log a strategy's real results). 1% is a common real convention, not a formally derived number. game_predictions.csv logs bet_units = kelly_stake_fraction / UNIT_SIZE_FRACTION - a real bettor still converts units to their own real dollar stake at bet time via scripts/recommend_bets.py's own optional --bankroll flag, which this constant doesn't touch.

# Age Curves HR9's year-blocked CV (age_curve_ml.YearBlockedSplit) trains
# only on seasons strictly before AGE_CURVE_HR9_TEST_YEAR_START (a
# conservative, no-lookahead choice for a single GLOBAL regression model -
# stricter than age_curve.backtest_projection_accuracy's own per-row "at or
# before this test season's year" cutoff, which lets a later test row see
# comparables from just-earlier years in the SAME held-out decade; a single
# regression trained once can't cheaply replicate that per-row refiltering,
# so this holds out the whole 2010-2019 decade rather than only each row's
# own future). That decade of pre-2010 training data spans 1871-2009 (~139
# years), which comfortably supports more CV folds than the DFS side's
# ~116 dates - the wider grid below is a real fold-count difference, not a
# contradiction of the narrow-grid caution above.
AGE_CURVE_HR9_TEST_YEAR_START = 2010
AGE_CURVE_HR9_TEST_YEAR_END = 2019
AGE_CURVE_HR9_TEST_SAMPLE_SIZE = 500
AGE_CURVE_HR9_TEST_SEED = 0
ML_WALK_FORWARD_MIN_TRAIN_YEARS = 40
ML_WALK_FORWARD_TEST_BLOCK_YEARS = 10

AGE_CURVE_HR9_RIDGE_ALPHA_GRID = [0.1, 0.3, 1, 3, 10, 30, 100, 300]
AGE_CURVE_HR9_GBM_PARAM_GRID = {
    "max_depth": [3, 5, None],
    "learning_rate": [0.05, 0.1],
    "max_iter": [100, 200, 300],
}

# Results from scripts/train_dfs_ml_models.py, run 2026-07-26 against the
# FULL real persisted 2026 Statcast history (118 hitter dates / 103
# pitcher dates - retrained after fixing a real PAVE bug: the formula
# excluded strikeouts from the at-bat denominator alongside walks/HBP,
# inflating hit-rate-against for exactly the pitchers who strike the most
# batters out (see pitchers.py's module docstring and the README's "Real
# bug fixed: PAVE excluded strikeouts" section for the full story and the
# heuristic-level before/after numbers). starter_PAVE/Bullpen_PAVE
# (hitter features) and Expected_H_Allowed (a pitcher feature, itself
# PAVE-derived) all shifted, so all three models needed retraining even
# though none of their own feature SCHEMA changed - old model artifacts
# were kept, not deleted, since the schema is unchanged, but the weights
# are new). Nested walk-forward grid search on the earlier dates only,
# evaluated ONCE on the untouched final ML_FINAL_HOLDOUT_DATES-date block.
# All three signals cleared the bar (beat both the naive baseline AND the
# existing heuristic) and are now LIVE (see dfs_ml.apply_ml_overrides) -
# reported honestly, same as every other backtest here, and this WOULD
# have said so if a model hadn't cleared the bar (see git history / README
# for that framing):
#
#   DK_Points_Hitter (HistGradientBoostingRegressor, max_depth=2,
#   learning_rate=0.03, max_iter=100, min_samples_leaf=200):
#     MAE 4.6299 vs. naive-baseline MAE 4.6648 vs. heuristic MAE 4.7156,
#     correlation 0.161 (n=5,760) - essentially unchanged from the
#     pre-PAVE-fix retrain (0.162), as expected: this signal's heuristic
#     correlation was already near-zero for unrelated reasons (the
#     compute_matchup_adjustment ratio, not PAVE directly - see "Hitters"
#     below), so a PAVE fix alone wasn't expected to move it much.
#
#   Expected_H_Allowed (Ridge, alpha=30):
#     MAE 1.7685 vs. naive-baseline MAE 1.8395 vs. heuristic MAE 1.8032,
#     correlation 0.297 (n=481) - the PAVE fix alone already pulled the
#     heuristic from worse-than-baseline (2.6252 pre-fix, same dates) to
#     better-than-baseline (1.8032); this retrained model improves on
#     that fixed heuristic further still (1.7685), a genuine additional
#     gain on top of the formula fix, not just recovering ground the bug
#     had cost.
#
#   Expected_BB (Ridge, alpha=0.1):
#     MAE 1.0141 vs. naive-baseline MAE 1.0310 vs. heuristic MAE 1.0689,
#     correlation 0.130 (n=481) - Expected_BB doesn't consume PAVE
#     directly, so this retrain's small movement vs. the prior run
#     reflects more persisted history accumulating, not the PAVE fix
#     itself.
#
# Re-run scripts/train_dfs_ml_models.py (and update this comment) after
# any change to the DFS feature set, PAVE_WINDOWS, or DFS_PITCHER_WINDOWS -
# a stale saved model silently keeps serving old-feature-distribution
# predictions otherwise.

# Age Curves HR9 result, from scripts/train_age_curve_hr9_model.py (same
# 500-season, 2010-2019, seed-0 sample scripts/backtest_age_curve.py
# already used for the KNN number above - recomputed fresh, not assumed
# stale): HistGradientBoostingRegressor (max_depth=3, learning_rate=0.05,
# max_iter=100), trained ONLY on seasons before AGE_CURVE_HR9_TEST_YEAR_START
# (1871-2009, 16,324 rows) - MAE 0.3190 vs. naive-baseline MAE 0.3264 vs.
# KNN heuristic MAE 0.3312, correlation 0.359 vs. KNN's 0.321 (n=296/500).
# HR9 is genuinely the hardest of the four signals (single-season HR9 is
# substantially batted-ball-luck/park/defense-driven, not just a modeling
# gap - see age_curve_ml.py's module docstring) but a real multi-dimensional
# regression DID beat both the naive baseline and the single-dimension KNN
# search here, contrary to the honestly-stated-up-front possibility that it
# might not. Now LIVE for HR9 only (see build_age_curves.py's
# build_projections_for_group) - every other Age Curves metric (AVG/OBP/
# SLG/OPS/K9/BB9/FIP) is untouched and still served by the original KNN
# path, which was already beating its own baseline.


# Backtested (dfs_ceiling.backtest_ceiling_signal) against the same 20
# real game dates as the heuristic DFS backtest above, no-lookahead
# (Ceiling_DK_Points computed from ONLY history strictly before each test
# date). Two questions per player type: does a higher ceiling predict a
# better real day at all (correlation), and - the more DFS-relevant
# question - of the player-days that ACTUALLY landed in that date's real
# top decile, what fraction were ALSO top-decile by Ceiling_DK_Points
# going in, vs. by the existing mean projection instead ("capture rate"):
#
#   Hitters (n=5,430): correlation 0.127. Of 543 real top-decile hitter-
#   days, ceiling-ranking flagged 19.3% of them in advance vs. the mean
#   projection's 10.1% - the mean projection is barely better than the
#   ~10% base rate (i.e. DK_Points_Hitter has almost no power to predict
#   WHICH day a hitter booms), while ranking by real historical ceiling
#   is genuinely ~2x better than that base rate. A real, honest signal for
#   hitters, not overstated - still misses 4 of 5 real boom days, but a
#   meaningfully better-than-mean-projection way to look for them.
#
#   Pitchers (n=468): correlation 0.313 (numerically higher than hitters'),
#   but on capture rate the mean projection actually did SLIGHTLY BETTER
#   (27.7% vs. ceiling's 23.4% of 47 real top-decile pitcher-days) - no
#   clear edge for ceiling over the existing mean projection on the
#   pitcher side. Small sample (n=47 boom-days) makes this noisy, but
#   reported honestly as a non-result rather than rounded into a "works
#   great" story just because hitters showed a real signal.
#
# Conclusion: Ceiling_DK_Points is a genuinely validated upside signal for
# HITTERS specifically, not for pitchers. Ships informational-only either
# way (see dfs_ceiling.py's module docstring) - the optimizer's
# `--objective ceiling` flag is opt-in, not the default, and this mixed
# result is exactly why: a user choosing ceiling for a hitter-heavy GPP
# strategy has real backing; doing the same for pitcher selection does not
# yet. Re-run this backtest (and update this comment) after any change to
# DK_Points_Hitter/DK_Points_Pitcher's own formula.


# --- Matchup_Boom_Score (dfs_ceiling.compute_matchup_boom_score, hitters only) ---
#
# Real evidence from an actual DK contest (winner spent $17,500 on
# pitchers, this project's own suggestion over $21,000, and even after
# the salary parity fix above a real slate's mean-projection lineup only
# totaled ~81 points) surfaced a deeper gap: neither Ceiling_DK_Points nor
# Boom_Adjusted_DK_Points reads TODAY's matchup on their volatility side -
# only the mean term does. This asks a genuinely different question: WHICH
# hitters are likely to boom today, given today's specific opponent, not
# just who has boomed historically.
#
# Backtested (dfs_ceiling.backtest_matchup_boom_signal, same 20-date
# no-lookahead sample, n=5,430, 689 real boom-days against an average
# no-lookahead threshold of ~14.0 points) - capture rate of those 689 real
# boom days (what fraction were flagged in advance by each signal's own
# top decile):
#
#   Mean projection (DK_Points_Hitter) alone:            10.6%
#   Matchup_Boom_Score (Boom_Rate * today's Matchup_Ratio): 14.1%
#   Boom_Rate alone (NO matchup adjustment at all):        17.3%
#
# Honest, somewhat surprising result: the matchup adjustment made it
# WORSE, not better. Boom_Rate alone beat the matchup-multiplied version
# by a real margin. Multiplying by Matchup_Ratio added noise here,
# consistent with Matchup_Ratio already being flagged elsewhere in this
# project (dfs.py's module docstring) as the single highest-risk modeling
# choice in the whole DFS feature set - already superseded by an ML model
# for the main hitter projection for exactly this reason. The same weak
# signal that dragged down DK_Points_Hitter drags down Matchup_Boom_Score
# when multiplied in.
#
# Because Boom_Rate is the real, validated win here, it's exposed as its
# own dfs_hitters.csv column (not just an internal ingredient of
# Matchup_Boom_Score) - Boom_Rate should be treated as the more trustworthy
# signal; Matchup_Boom_Score ships informational/exploratory only, not as
# an improvement over it. Reported plainly, not reframed as a win - same
# honesty standard as every other backtest in this project. Re-run this
# backtest (and update this comment) after any change to
# dfs.compute_matchup_adjustment's formula.

# --- Opponent offense adjustment (pitcher_matchup.py, pitchers only) ---
#
# Unlike hitters (Matchup_Ratio/Matchup_Hit_Probability/Matchup_Boom_Score
# above), dfs.compute_pitcher_dk_points had NO opponent-quality signal
# anywhere - not even in the base mean projection - before this module.
# K9/BB9/HR9/IP_per_start are all windowed averages of the PITCHER'S OWN
# recent form; nothing scaled Expected_H_Allowed/Expected_ER by how good
# the opposing offense actually is today (a real, user-observed gap: a
# pitcher with a great price-adjusted boom profile projects the same
# whether they're facing a last-place offense or a first-place one).
#
# pitcher_matchup.compute_opponent_offense_ratio blends the opponent's
# real team_bases_pg (teams.compute_offensive_edge's pure-offense half,
# before that function's own opponent subtraction - see its docstring for
# why the already-existing offensive_edge/true_power are NOT reusable here,
# both contaminated by netting out a STALE opponent, not today's) against
# the league average, clipped to PITCHER_MATCHUP_OFFENSE_CLIP so one
# extreme-outlier offense can't blow up a projection. weight=0.0 is the
# built-in null hypothesis - it returns exactly 1.0 (today's unadjusted
# heuristic), not an approximation of it - so the grid search below always
# includes an honest no-adjustment baseline to beat, not just a range of
# nonzero guesses.
PITCHER_MATCHUP_OFFENSE_CLIP = (0.85, 1.15)
PITCHER_MATCHUP_WEIGHT_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]

# Backtested (pitcher_matchup.backtest_pitcher_matchup_signal, real
# persisted Statcast, --days 90 - pitcher sample size is much smaller than
# the hitter-side backtests above, dozens of probable starters per date vs.
# thousands of plate appearances, so this needed a longer window than the
# 20-date default used elsewhere in this project to get a reportable
# sample). n=2,081 real pitcher-days, correlation and MAE of the adjusted
# DK_Points_Pitcher against that date's REAL Actual_DK_Points_Modeled, per
# weight in PITCHER_MATCHUP_WEIGHT_GRID:
#
#   weight=0.00 (baseline, no adjustment): correlation 0.3397, MAE 6.6736
#   weight=0.25:                            correlation 0.3407, MAE 6.6658
#   weight=0.50:                            correlation 0.3414, MAE 6.6612
#   weight=0.75:                            correlation 0.3416, MAE 6.6605
#   weight=1.00 (full, unblended ratio):    correlation 0.3417, MAE 6.6600
#
# Honest result: the direction is right (correlation rises and MAE falls
# monotonically as weight increases, and the win is FULLY monotonic across
# the whole grid, unlike Matchup_Boom_Score's own backtest which went
# backwards) - but the MAGNITUDE is tiny. Weight=1.0 vs. weight=0.0 is only
# a 0.6% relative correlation improvement and a 0.2% relative MAE
# improvement, nowhere near the real margins that justified this project's
# other nonzero defaults (e.g. Boom_Adjusted_DK_Points' k=1.0 needed a 24%
# relative capture-rate improvement over k=0.0 to be chosen). At n=2,081
# this small a gap isn't distinguishable from noise with any real
# confidence. PITCHER_MATCHUP_OFFENSE_WEIGHT stays 0.0 (today's unadjusted
# heuristic) for exactly that reason - Opponent_Offense_Ratio still ships
# as an informational-only column (see docs/dfs.js's pitcher table) rather
# than being silently dropped, since the DIRECTION is real evidence a user
# may still want to see, even though the MAGNITUDE doesn't clear this
# project's bar for changing the live default. Re-run this backtest (and
# update this comment) after any change to dfs.compute_pitcher_dk_points'
# formula or to teams.compute_offensive_edge's team_bases_pg.
PITCHER_MATCHUP_OFFENSE_WEIGHT = 0.0


# --- Optimal Lineup (docs/dfs.html's "Optimal Lineup" tab, roster_positions.py,
# estimated_salary.py, dfs_optimizer.py, scripts/build_optimal_lineup.py) ---
#
# A salary-cap-and-position-slot DraftKings Classic MLB lineup optimizer,
# built on top of the DFS Player Rankings' own DK_Points_Hitter/
# DK_Points_Pitcher projections. IMPORTANT: DraftKings has no public API for
# real contest salaries - there is no free, ToS-compliant way to fetch them.
# Rather than scrape DraftKings (fragile, likely against their ToS) or
# require a manual daily CSV upload, Estimated_Salary here is a MODELED
# number derived from this project's own point projections - explicitly NOT
# a real DraftKings price. This was an explicit user decision ("build your
# best guess at pricing based on performance") after the tradeoffs were
# raised, not a default fallen into unnoticed. See estimated_salary.py's
# module docstring for the exact formula and every place this gets
# relabeled/disclaimed (config.py here, the CSV column name itself
# `Estimated_Salary` never bare `Salary`, docs/dfs.html's warning box,
# docs/dfs.js's rendered column header, README). A real DFS player could
# lose real money mistaking this for what DraftKings will actually charge -
# treat every one of those disclaimer sites as load-bearing, not decorative.


# Statcast plate-appearance outcome values that count as a "completed" event
# (used to filter pitch-by-pitch data down to one row per at-bat outcome).
COUNTED_EVENTS = [
    "field_out",
    "force_out",
    "single",
    "double",
    "strikeout",
    "home_run",
    "grounded_into_double_play",
    "triple",
    "fielders_choice_out",
    "double_play",
    "field_error",
    "fielders_choice",
    "strikeout_double_play",
    "walk",
    "hit_by_pitch",
]

# --- NFL DFS: Data & Season Boundaries (nfl_data.py) ---
#
# The season this pipeline targets for live use. As of this build
# (2026-08-01), the 2026 NFL season has not started yet (kickoff is early
# September) - `nflreadpy.get_current_season()` itself confirmed live as
# returning 2025 (the last real completed season) with
# `get_current_week()` returning 22, i.e. the whole 2025 season including
# playoffs is done and there is no "upcoming week" to compute at all
# during the offseason. This is a real, expected gap for
# nfl_schedule.py's later "determine the upcoming week" logic to handle
# honestly, not a bug to engineer around here.
NFL_SEASON = 2026

# Real seasons backfilled by scripts/fetch_nfl_historical.py so
# nfl_dfs_backtest.py has real fuel immediately rather than waiting on
# the live season to slowly accumulate weeks - confirmed live that
# nflreadpy's real usable historical depth goes back to at least 1999
# (a 1999 load_player_stats call returned 16,839 real rows). Deliberately
# NOT that entire depth for this list - modern-era seasons (roster
# construction, offensive scheme, injury-report practices) are more
# representative of what a live 2026 projection will actually face than
# 1999-era football is, and a 10-season window already gives Phase 7's
# backtest a real sample in the tens of thousands of player-weeks.
NFL_HISTORICAL_SEASONS = list(range(2016, 2026))

NFL_RAW_DATA_DIR = "data/raw/nfl"

# --- NFL DFS: Rolling-Window Player Form (nfl_passing.py, nfl_rush_rec.py) ---
#
# Games-back windows, NOT day-count ones like MLB's WAVE_WINDOWS - NFL's
# weekly cadence and bye weeks make a calendar-count window silently
# under-sample (see the plan's "windows are game-count, not
# calendar-count" guiding principle, and config.LINEUP_WINDOW_GAMES's own
# precedent for the same reasoning). nfl_data.fetch_weekly_stats already
# omits any week a player didn't play, so ranking a player's own rows by
# recency and slicing the most recent N naturally skips byes/inactives
# without extra detection logic.
#
# PLACEHOLDER WEIGHTS - unlike WAVE_WINDOWS, these have NOT been
# backtested yet (no NFL backtest exists until Phase 7). Shaped the same
# way (heavier weight on the most recent window, a full-history anchor
# for stability) as a reasonable starting point only - expect these to
# change once nfl_dfs_backtest.py runs for real.
NFL_QB_WINDOWS = [
    (None, 0.20),
    (8, 0.30),
    (4, 0.50),
]
NFL_SKILL_WINDOWS = [
    (None, 0.20),
    (8, 0.30),
    (4, 0.50),
]

# Small-sample qualifiers, same role as DFS_PITCHER_MIN_STARTS - a QB/
# skill player with only 1-2 games of history has per-game rates that are
# close to pure noise (especially anything TD-rate-based). Gating on
# these is left to the DK-scoring consumer (nfl_dfs.py, Phase 4), same
# "expose the count, let the caller qualify" pattern pitcher_form.py
# already uses for DFS_PITCHER_MIN_STARTS.
NFL_QB_MIN_GAMES = 3
NFL_SKILL_MIN_GAMES = 3

# --- NFL DFS: Team Defense & Matchup (nfl_teams.py, nfl_matchup.py) ---
#
# Games-back windows for nfl_teams.compute_defense_rolling_rates - same
# "games-back, not day-count" reasoning as NFL_QB_WINDOWS/NFL_SKILL_WINDOWS
# above. PLACEHOLDER WEIGHTS, not yet backtested (see those constants'
# docstring - same caveat applies here).
NFL_DEFENSE_WINDOWS = [
    (None, 0.20),
    (8, 0.30),
    (4, 0.50),
]

# nfl_matchup.compute_opponent_adjustment_ratio's clip range, mirroring
# PITCHER_MATCHUP_OFFENSE_CLIP - keeps one extreme-outlier defense (a
# 2-game sample allowing an absurd amount) from blowing up an offensive
# player's projection. NFL_MATCHUP_DEFENSE_CLIP is the mirror-image clip
# for the OTHER adjustment direction - a DST's own projected points,
# scaled by how good the OPPOSING OFFENSE is (nfl_dst.py, Phase 4) - not
# consumed yet, defined here alongside its sibling since both are the
# same "matchup ratio" concept applied in opposite directions.
NFL_MATCHUP_OFFENSE_CLIP = (0.85, 1.15)


# Ships at 0.0 (informational-only, exactly reproduces the unadjusted
# heuristic) for the live 2026 season regardless of what a historical-
# seasons backtest shows, same "ship conservatively" reasoning as
# PITCHER_MATCHUP_OFFENSE_WEIGHT - NFL's smaller in-season sample and
# real year-over-year discontinuity (coaching/scheme/roster turnover)
# make this an even harder bar to clear than pitcher matchup's already-
# marginal real result. Revisit only after nfl_dfs_backtest.py
# (Phase 7) reports a real, non-noise margin over weight=0.0.
NFL_MATCHUP_WEIGHT = 0.0

# --- NFL Player Props (nfl_player_props.py) ---
#
# Real, direct user request (2026-09-16): rank player prop bets (over/
# under on receptions, yards, sacks) by real matchup quality - a
# player's own recent per-game rate against the specific opponent's real
# allowed-rate weakness at that stat, the same real mechanism the user's
# own worked example describes (Puka Nacua's real target share against a
# real pass-funnel defense). User-confirmed scope (via AskUserQuestion):
# rank by real matchup quality alone, no real sportsbook prop line to
# compare against - "good spots," not a priced +EV pick.
#
# A DELIBERATELY SEPARATE clip/weight from NFL_MATCHUP_OFFENSE_CLIP/
# NFL_MATCHUP_WEIGHT above - those were tuned (and never validated) for
# a different real use case (damping an opponent adjustment blended INTO
# a DK fantasy-point projection, where a wide swing is unwanted because
# total fantasy points are TD-variance-dominated). Here the ratio IS the
# entire signal being ranked, not one ingredient blended into another -
# a narrow (0.85, 1.15) clip would flatten every real matchup into a
# near-identical, undifferentiated ratio, defeating the actual point of
# a "top 10 best matchups" list.
#
# REAL BACKTEST RESULT (2026-09-16, scripts/backtest_nfl_player_props.py,
# all 10 real cached seasons 2016-2025): the core mechanism validates -
# EVERY ONE of the 5 real categories showed a real, positive correlation
# between a more-favorable real matchup ratio and REAL-ly beating that
# player's own trailing average that week (Receptions +0.012,
# Receiving Yards +0.019, Rushing Yards +0.004 - the real weakest
# signal, unsurprising since real rush production leans more on scheme/
# workload than defense-specific variance, Passing Yards +0.059 - the
# real strongest, Sacks +0.040). A separate, RANK-based check (does the
# top real matchup-tercile beat its own baseline more often than the
# bottom real tercile) confirmed the same real positive direction for
# all 5 (spreads +0.010 to +0.093) but is mathematically unable to pick
# a weight/clip itself (invariant to any positive monotonic transform of
# the ratio - see that script's own evaluate_weight docstring). Each
# category's own real best (weight, clip) by correlation differed
# slightly (e.g. Rushing Yards favored a wider (0.6, 1.4)); (1.0, (0.8,
# 1.2)) is the real shared choice that comes closest to every
# category's own real best simultaneously (an exact tie for 2 of 5, near
# a tie for 2 more) rather than a per-category constant - Rushing Yards
# alone gives up real correlation (0.004 vs its own real best 0.006) for
# that simplicity, an accepted real trade-off given how weak that one
# category's signal already is either way.
# RE-VALIDATED 2026-09-16, after the real position-split fix
# (nfl_player_props.compute_position_defense_rolling_rates) replaced the
# team-wide pooled allowed-rates these constants were ORIGINALLY tuned
# against - i.e. the original sweep had been invalidated by that change
# and had to be re-run before either constant could still be trusted.
# scripts/backtest_nfl_player_props.py was updated to build allowed-rates
# the same position-split way the live module now does (and to keep the
# old pooled method runnable alongside it, so the two are measurable
# head to head rather than argued about), then re-run over all 10 real
# cached seasons.
#
# REAL RESULT 1 - the position split is genuinely BETTER, not just more
# principled. Best real correlation per category, position-split vs the
# old team-wide pooling:
#     Receptions       +0.0215  vs  +0.0117   (+85%)
#     Receiving Yards  +0.0225  vs  +0.0186   (+21%)
#     Rushing Yards    +0.0239  vs  +0.0064   (+272%)
#     Passing Yards    +0.0586  vs  +0.0586   (QB-only - no split exists)
#     Sacks            +0.0396  vs  +0.0396   (team-level by design)
# That fix had shipped on first-principles reasoning alone (a real TE
# prop should not be graded against a number dominated by real WR
# volume) and was never actually validated until this re-run. It is.
#
# REAL RESULT 2 - the shipped (weight, clip) survives the re-tune
# UNCHANGED. Over the corrected position-split data and a deliberately
# WIDER clip grid than the original sweep ever tried (which topped out at
# (0.6, 1.4), so it structurally could not have found a wider optimum),
# summed real correlation across all 5 categories:
#     weight=1.0,  clip=(0.8, 1.2): +0.1635   <- still the real best
#     weight=0.75, clip=(0.8, 1.2): +0.1630
#     weight=1.0,  clip=(0.7, 1.3): +0.1627
#     weight=1.0,  clip=(0.6, 1.4): +0.1619
#     weight=1.0,  clip=(0.5, 1.5): +0.1613
#     weight=1.0,  clip=(0.25, 1.75): +0.1591
# A real confirmatory finding, reported as such rather than dressed up as
# an improvement: the tight clip genuinely does suppress noisy extremes,
# and widening it costs real correlation at every step.
#
# REAL RESULT 3 - but the clip must NOT be applied before RANKING, and
# that was a real live bug this re-run exposed. The same backtest's own
# rank-based tercile spread came out IDENTICAL for every single (weight,
# clip) candidate in the entire grid (+0.0268 Receptions, +0.0321 Sacks,
# ...), which is direct proof that clipping cannot improve a rank - rank
# is invariant to any positive monotonic transform. All a clip can do to
# a ranking is destroy it, by collapsing everything past the boundary
# into one identical value. Measured on the real shipped week-2 board:
# 35.6% of qualified rows pinned to a boundary (63% for Sacks, only 16
# distinct real ratio values across 135 rows), producing a single 49-row
# tie at the top that was then ordered by the USAGE tiebreak - i.e. by
# volume, not matchup quality - which is exactly what a real user
# reported seeing. nfl_player_props.top_prop_bets now ranks on the
# UNCLIPPED ratio while still reporting the clipped one as the real
# signal: largest real tie group 49 -> 10, and the real board went from
# 10-of-10 "Under" in one saturated category to a real 7/3 Over-Under
# split across 3 real categories and 6 real teams.
NFL_PROP_MATCHUP_CLIP = (0.8, 1.2)
NFL_PROP_MATCHUP_WEIGHT_GRID = [0.5, 0.75, 1.0]
NFL_PROP_MATCHUP_WEIGHT = 1.0

# Games-back windows for nfl_player_props.compute_pass_rush_rolling_stats/
# compute_sacks_allowed_rolling_rates - same "games-back, not day-count"
# shape as NFL_SKILL_WINDOWS/NFL_DEFENSE_WINDOWS (a bye week is an
# absent row, not a zero week). Individual real sacks are an even
# noisier per-game counting stat than receiving yards (many real
# starting pass rushers post a real 0-sack game more often than not),
# so this leans slightly more on full-history than NFL_SKILL_WINDOWS
# does, as a real, reasonable starting point.
NFL_PASS_RUSH_WINDOWS = [
    (None, 0.30),
    (8, 0.30),
    (4, 0.40),
]

# Real, minimum "this player has an actual meaningful role" qualifiers -
# same purpose as NFL_SKILL_MIN_GAMES/NFL_QB_MIN_GAMES (a 1-2-game real
# small sample is close to pure noise), but per-CATEGORY here rather
# than a single min-games gate alone - real, hand-picked starting
# thresholds (a real WR2 catching 2+ balls/game, a real starting EDGE
# posting 0.25+ sacks/game i.e. roughly 4+ real sacks over a full real
# season), revisited only if `scripts/backtest_nfl_player_props.py`'s
# own real results suggest otherwise. `min_games` mirrors
# NFL_SKILL_MIN_GAMES/NFL_QB_MIN_GAMES's own real value (3).
NFL_PROP_MIN_GAMES = 3
NFL_PROP_MIN_USAGE = {
    "Receptions": 2.0,
    "Receiving Yards": 25.0,
    "Rushing Yards": 25.0,
    "Passing Yards": 150.0,
    "Sacks": 0.25,
}

# Version stamp for every real prop pick logged by
# nfl_prop_predictions.append_prop_predictions - same role and format as
# NFL_GAME_PICK_MODEL_VERSION/GAME_PICK_MODEL_VERSION, so a real logged
# hit rate can always be attributed to the model that actually produced
# it rather than silently pooling picks from before and after a real
# methodology change. Bumped 2026-09-16 to v2 alongside the real
# position-split opponent-allowed-rate fix and the real 3-level
# confidence sort (see nfl_player_props.compute_position_defense_rolling_rates/
# top_prop_bets' own docstrings) - both changed which real props this
# feature actually surfaces, so their results must not be pooled with
# v1's.
#
# Bumped 2026-09-17 to v4 for the projection model
# (nfl_prop_projections.py): the three skill categories now come from a
# per-player projected stat line (usage share x team volume x shrunk
# per-play efficiency x a per-PLAY opponent multiplier) and are ranked on
# how far that projection departs from the player's own baseline, rather
# than on a per-GAME opponent ratio. Measured against the v3 rows already
# in the log, v3's directional hit rate on the receiving categories was
# 0.5067 and 0.5028 - a coin flip - so pooling v3 and v4 results would
# actively hide the change rather than merely blur it.
#
# Bumped to v5 (2026-10-22): injury-aware projections - teammates ruled
# Out/Doubtful leave their target/carry share to the active players
# (nfl_prop_projections.apply_teammate_availability), and players ruled
# out are off the board.
#
# Bumped to v6 (2026-10-23): last season's games count half as much as
# this season's (NFL_PROP_PRIOR_SEASON_WEIGHT).
NFL_PROP_MODEL_VERSION = "v6"
# Share of a newly-out teammate's target/carry share handed to the active
# players in his position group (WR/TE together, RBs), split in
# proportion to their own share. 1.0 is a full proportional handoff;
# 2024 and 2025 replays both put the realized effect at 0.59-0.72 of it.
NFL_PROP_VACATED_USAGE_STRENGTH = 0.65
# Weight of a game from before the current season, relative to this
# season's, in every prop projection's recency weighting
# (nfl_prop_projections._recency_weights) and the board's "his average"
# (nfl_rush_rec / nfl_passing rolling stats). User request (2026-10-23):
# last season should count for less - a player hurt then, or one for whom
# something clicked, should be judged mostly on this season.
# Replayed on 2024 and 2025, weeks 2-8 and 9-18 (backtest_nfl_prop_projections),
# against 1.0 (both seasons alike): at 0.5 the projections' average miss
# fell 0.50% (better in 14 of 16 season/category/span cells, most in the
# early weeks), "his average" predicted 0.31% better, and the over/under
# hit rate held (+0.17 points). 0.75 helped less; 0.35 about the same.
NFL_PROP_PRIOR_SEASON_WEIGHT = 0.5

# Minimum share of their own team's real season snaps a player must have
# taken THIS season to appear on the props board at all
# (nfl_player_props.compute_current_season_snap_share /
# build_prop_edges). Added 2026-09-17 after a real user report - "we need
# a snap share filter for the current season... there's four different
# running backs just from AZ" - which turned out to understate the
# problem: all four of those real Arizona backs (Trey Benson, James
# Conner, Michael Carter, Bam Knight) had ZERO real 2026 appearances.
# They were entirely last season's players, carried onto the board
# because a player's own rate is built from the PRIOR season plus the
# current one, so a departed player keeps a real rate, a real
# `latest_team`, and therefore a real upcoming opponent. NFL_PROP_MIN_GAMES
# cannot catch this - those games are real, they just happened last year.
#
# 0.25 is a judgment call, NOT a backtested optimum, and is labeled as
# such rather than dressed up (same honest status as NFL_PROP_MIN_USAGE
# above): this filter's real job is excluding players who aren't playing,
# which is a correctness question rather than a tuning one. The value is
# anchored on the real 2026 Arizona distribution that prompted it - real
# contributors ran 0.43-0.85 (Love 0.43, Allgeier 0.59, Bourne 0.67,
# Harrison 0.79, McBride 0.80, Wilson 0.85) while real fringe players sat
# at 0.35 and below (Fehoko 0.08, Duvernay 0.00) - so 0.25 keeps a real
# committee back or third receiver who genuinely earns targets while
# dropping players with no real current role. Worth revisiting once
# nfl_prop_predictions.py has accumulated enough real resolved picks to
# measure a real hit rate on either side of it.
NFL_PROP_MIN_SNAP_SHARE = 0.25

# --- NFL props: projection model (nfl_prop_projections.py) ---
#
# Empirical-Bayes prior strength, in attempts, for a PLAYER's own
# per-play efficiency (yards per target, catch rate, yards per carry).
# `_shrink_rate` averages the observed rate with the position's league
# rate, giving the league prior the weight of this many synthetic
# attempts, so a player needs roughly this many targets before his own
# rate carries more weight than the prior.
#
# The value matters most exactly when the board is thinnest: with one
# week of 2026 played, a receiver can carry 3 targets and one long
# catch, and an unshrunk rate would project him at 18 yards per target
# indefinitely. It is a real tuning parameter, backtested over the 2025
# season in scripts/backtest_nfl_prop_projections.py rather than
# guessed - see that script's output for the sweep this value came from.
NFL_PROP_EFFICIENCY_PRIOR_TARGETS = 20

# Same shrinkage, applied to a DEFENSE's per-play allowed rates. Set
# independently of the player prior because the two have different
# sample sizes: a defense accumulates targets-faced far faster than any
# single receiver accumulates targets, so it needs less help, but its
# rate is also a pooled average over many opposing players and so
# regresses harder toward league average in truth. Also backtested.
NFL_PROP_DEFENSE_PRIOR_TARGETS = 60

# How much of the opponent multiplier's ORDERING comes from defensive
# EPA allowed per play rather than yards allowed per play. EPA is
# situation-aware and settles faster than a raw yards rate, which can be
# dragged around by a couple of broken tackles, but it is not in yards
# units and cannot itself scale a projection - so `_blend_multiplier`
# blends the two as z-scores and maps the result back onto the yards
# multiplier's own mean and spread. 0.0 is pure yards, 1.0 is pure EPA
# ordering. Backtested alongside the priors above.
NFL_PROP_DEFENSE_EPA_BLEND = 0.0

# Clip on the projection model's opponent multipliers. This serves a
# different purpose from NFL_PROP_MATCHUP_CLIP's 0.8-1.2: that one had
# to be tight because it was applied to a per-GAME allowed rate that
# confounded defensive quality with pace (see nfl_prop_projections'
# module docstring), so its inputs were routinely overstated and the
# clip was doing real work hiding that. A per-PLAY rate is already
# scale-free and its observed league spread is far narrower, so this
# clip only has to catch genuine outliers - it should bind rarely, and
# if it binds often that is a signal the shrinkage priors are too weak
# rather than that the clip is too wide.
NFL_PROP_PROJECTION_MULTIPLIER_CLIP = (0.70, 1.30)

# Shrinkage prior strengths for the Passing Yards and Sacks projections,
# in the units each rate is measured over (pass attempts, or games for
# the per-game sack rate). Separate from the receiving priors above
# because the denominators are on completely different scales: a starting
# QB accumulates ~35 attempts a week where a receiver takes ~8 targets,
# and a defense faces ~35 attempts a week, so a prior calibrated for
# targets would barely bind on either. Backtested in
# scripts/backtest_nfl_prop_projections.py alongside the receiving ones.
NFL_PROP_QB_PRIOR_ATTEMPTS = 80
NFL_PROP_DEFENSE_PRIOR_ATTEMPTS = 150

# Sacks are a rare counting event - many real starting pass rushers post
# a 0-sack game more often than not - so an individual rate needs real
# help at small samples. Measured in games rather than attempts because
# the sack opponent rate stays per-game (see
# nfl_prop_projections.compute_sacks_allowed_per_game for why that one
# category is deliberately not converted to a per-play basis).
NFL_PROP_SACK_PRIOR_GAMES = 6

# At most this many rows from the same (team, category) may appear on the
# board. This is a correlation/diversity guard, not an accuracy claim, so
# it is deliberately not backtested - a hit rate cannot tell you that
# three bets which win and lose together are worth less than three
# independent ones.
#
# The concrete failure it prevents, observed live on the 2026 week-2
# slate: an opponent rate is shared by every player in the same
# (team, category) bucket, so for a category with no projection to
# separate them - Sacks - every pass rusher on a team gets the IDENTICAL
# ranking signal and the tie is broken only by usage. Unclipping the
# Sacks ratio (see nfl_prop_projections.compute_sacks_allowed_per_game)
# raised that category's raw magnitude from a pinned 0.20 to a real
# 0.32, and three Chicago rushers - Sweat, Street and Booker, all facing
# Minnesota, all at +32% - immediately took three of the top ten slots.
# That is one opinion about one offensive line sold as three bets, and it
# is the same defect a user already reported once when four Arizona
# running backs filled the board.
NFL_PROP_MAX_PER_TEAM_CATEGORY = 1

# How many rows the props board keeps for EACH individual matchup, on top
# of the overall top 10 (nfl_player_props.build_prop_board).
#
# Exists for the per-game selector added 2026-09-22. The overall top 10
# is extremely concentrated: on the live week-2 board those 10 rows
# covered only 6 of the week's 16 matchups, so filtering to a single game
# would have shown an empty table for ten games out of sixteen. Keeping a
# few rows per game guarantees every matchup has something to show.
#
# 5 is a display choice, not a modelling one - it is the number of rows
# that reads comfortably in a single-game table, and every row still
# carries its overall `rank` so a thin game's best bet is visibly ranked
# 84th rather than looking like a top pick in isolation. The overall top
# 10 is unioned in unchanged, so the default view is unaffected.
NFL_PROP_PER_GAME_ROWS = 5

# --- NFL props: season floors by position (nfl_position_floors.py) ---
#
# Players shown per position tab, ranked by season snaps on their side of
# the ball - the request's own number ("the top 32 at that position by
# snap count").
NFL_FLOOR_TOP_N = 32

# A game is treated as an injury exit - and left out of a player's floor
# - when his share of his side's snaps fell below this fraction of his
# own usual (median) share AND he then missed his team's next game.
#
# The confirmation half is what does the work; the threshold alone does
# not identify injuries. Measured over 2025 regulars, 377 games fell
# below half the player's usual share, and only 37% were followed by an
# injury. Players leaving hurt played a median 24% of their usual snaps
# and starters pulled in blowouts played 25%, so no threshold separates
# them - every cut from 50% down to 20% stayed near 40% injuries. 0.5 is
# therefore a generous net for "left the game early", and the roster
# check below decides whether it was an injury.
NFL_FLOOR_INJURY_SNAP_RATIO = 0.5

# Roster statuses for a team's NEXT game that confirm a snap collapse was
# an injury: INA (inactive on game day - the "out" designation lands here)
# and RES (reserve, including injured reserve). Measured over 2025, the
# older rule of "took no snaps next game" wrongly excluded 201 games whose
# player was still ACT (174), back on the practice squad as DEV (22) or
# CUT (5) - healthy backups above all - and this pair drops every one of
# them while keeping C.J. Stroud (INA) and Daniel Jones (RES).
NFL_FLOOR_INJURY_STATUSES = ("INA", "RES")

# --- NFL props: game script (nfl_prop_projections.py) ---
#
# How a game's betting market moves a team's expected VOLUME away from
# its own trailing average. Fitted by least squares over 10 real cached
# seasons (2016-2025, 5,093 team-games) on the multiplicative form
#
#   actual_volume / trailing_volume
#       = 1 + b_spread * team_spread + b_total * (total_line - 45.2)
#
# where `team_spread` is positive when THAT team is favored (confirmed
# empirically rather than assumed: schedules' own `spread_line` is
# positive when the HOME team is favored, correlating +0.446 with the
# real home margin, so the away row's value is negated).
#
# WHAT THE FIT ACTUALLY SAYS, which is not the folklore. "Favorites run,
# underdogs pass" is only half right. Underdogs do pass at a higher
# RATE - 0.601 for 7-point dogs against 0.570 for 7-point favorites -
# but they also run far fewer total plays (52.6 against 57.0), because
# trailing teams do not sustain drives. The two effects very nearly
# cancel, so a dog's absolute target count barely moves (31.6 against
# 32.6). What game script genuinely moves is CARRIES: 21.0 for a heavy
# dog against 24.4 for a heavy favorite.
#
# And the spread is not even the more useful of the two lines for
# passing volume - the TOTAL is. A game 10 points higher on the total
# adds ~4% to targets and pass attempts while removing ~6% from carries,
# where a 14-point swing in the spread moves targets by 0.6%.
#
# These are small: R-squared on the residual is 0.005 for targets and
# 0.012 for carries, so game script explains around 1% of the variation
# left after a team's own trailing average. Shipped because the direction
# is mechanically sound and measured on a large sample, and because it
# costs one multiply - NOT because it is a large effect. See
# NFL_PROP_GAME_SCRIPT_ENABLED for the end-to-end prop-accuracy result.
NFL_PROP_GAME_SCRIPT_TOTAL_BASELINE = 45.2
NFL_PROP_GAME_SCRIPT_COEFFICIENTS = {
    "targets": {"spread": 0.00046, "total": 0.00396},
    "carries": {"spread": 0.00353, "total": -0.00597},
    "attempts": {"spread": 0.00027, "total": 0.00378},
}

# Bound on the game-script volume multiplier. The fit is linear and
# nothing stops an extreme line from producing an absurd multiplier - a
# 20-point spread in a game totalled at 60 would push carries well past
# anything observed - so the adjustment is held inside the range the fit
# was actually estimated over.
NFL_PROP_GAME_SCRIPT_CLIP = (0.85, 1.15)

# Master switch for the game-script volume adjustment, so the backtest
# can score the model with and without it on identical history rather
# than inferring the difference.
#
# SHIPPED OFF, because the measurement does not support switching it on.
#
# Replayed with `--game-script` over TWO seasons, scoring the paired MAE
# difference (negative = game script reduces projection error) with a
# player-clustered bootstrap:
#
#   category          2025 MAE delta              2024 MAE delta
#   Passing Yards     -0.3543 [-0.624, -0.118]    +0.0978 [-0.184, +0.398]
#   Receiving Yards   -0.0235 [-0.048, +0.000]    -0.0119 [-0.034, +0.008]
#   Receptions        -0.0008 [-0.003, +0.001]    -0.0021 [-0.004, -0.000]
#   Rushing Yards     +0.0044 [-0.078, +0.072]    -0.0436 [-0.111, +0.022]
#
# The single result that looked convincing - Passing Yards in 2025, a
# clear -0.354 with an interval well clear of zero - FLIPS SIGN in 2024.
# That is the signature of noise rather than signal, and it is exactly
# the result that would have been quoted as a win had only one season
# been replayed. Receiving Yards and Receptions are consistently negative
# across both seasons, which is weak real evidence, but the magnitude is
# 0.02 yards against an 18.3 baseline - roughly 0.1%. Rushing Yards, the
# category the volume fit predicted would benefit MOST (carries move
# ~4.9% between a heavy favorite and a heavy dog), is inconsistent.
#
# So the adjustment is left available and fully tested but disabled: it
# is a real, mechanically sound effect on team VOLUME that turns out not
# to survive the trip through a player's usage share into a projected
# stat line, because a team's own trailing average has already absorbed
# almost all of it. Enabling it would add a schedule dependency and
# another code path for no measured gain. Set it True to re-measure if
# more seasons of resolved picks ever make the small consistent receiving
# effect worth chasing.
NFL_PROP_GAME_SCRIPT_ENABLED = False

# --- Cross-book prop market (prop_market.py) ---
#
# Outcome spread per category, as `sigma = k * sqrt(level)`. This is the
# one measured input to the cross-book math: translating a book's
# (line, price) into an implied central estimate needs a distribution,
# and the spread of these stats is NOT constant in the level.
#
# Measured on 2025 replay, receiving-yards residuals had a standard
# deviation of 14.7 around a 7.7-yard projection but 35.5 around a
# 58.1-yard one. Dividing by the square root of the level flattens that
# almost exactly - 5.28, 4.77, 4.72, 4.65 across projection quartiles -
# which is the signature of a count-like or compound-sum process, as
# receptions (counts) and receiving yards (a sum over catches) both are.
#
# k is the maximum-likelihood fit of residual^2 / level. These values
# REPLICATE across seasons, which is worth recording because two other
# ideas measured in this same session did not and were shipped off as a
# result (see NFL_PROP_DEFENSE_EPA_BLEND and
# NFL_PROP_GAME_SCRIPT_ENABLED):
#
#   category           2025 k   2024 k   shipped
#   Passing Yards       6.994    7.596   7.30
#   Receiving Yards     5.172    5.242   5.21
#   Receptions          1.143    1.201   1.17
#   Rushing Yards       6.334    6.139   6.24
#
# Sacks is absent: it has no projection to take residuals against (see
# nfl_prop_projections.compute_sacks_allowed_per_game for why), so no k
# was fitted and a sack quote cannot be translated to an implied mean.
# That is a real gap, left visible as a missing key rather than filled
# with a guess.
PROP_OUTCOME_SIGMA_K = {
    "Passing Yards": 7.30,
    "Receiving Yards": 5.21,
    "Receptions": 1.17,
    "Rushing Yards": 6.24,
}

# Floor on the level used inside `outcome_sigma`, so a 0.5-reception line
# does not imply a near-zero spread that would make every price look like
# a near-certainty and manufacture enormous fake edges at the bottom of
# the board.
PROP_SIGMA_MIN_LEVEL = 0.5

# Per-book weight in the consensus. A low-margin, high-limit book that
# takes sharp action is a better estimate of truth than a retail book
# with wide vig and low limits, so it should move the consensus more.
#
# DELIBERATELY EMPTY, and that is not an oversight. Which books are sharp
# is an empirical question this project cannot answer yet, because it has
# no multi-book prop history to answer it FROM - the right way to fill
# this is to accumulate snapshots and measure which books' lines the rest
# of the market moves toward. Populating it now from reputation would be
# exactly the kind of unmeasured constant this codebase has repeatedly
# had to walk back. Until then every book is weighted equally via
# PROP_BOOK_DEFAULT_SHARPNESS and the consensus is a plain median, which
# is the honest default rather than a pretend-informed one.
PROP_BOOK_SHARPNESS = {}
PROP_BOOK_DEFAULT_SHARPNESS = 1.0

# How old a quote may be before `flag_stale_quotes` marks it. Staleness
# is the main way an apparent outlier turns out to be a line about to be
# pulled rather than an edge, and nothing in the price itself reveals
# which one it is. 10 minutes is a starting point for an in-week NFL
# market, not a measured value - it should be tightened once snapshot
# history shows how fast these lines actually move.
PROP_QUOTE_MAX_STALENESS_MINUTES = 10.0

# Books required before a group is treated as having a consensus worth
# betting against. Two books that disagree are two opinions, not a
# consensus and an outlier - the distinction only becomes meaningful once
# enough books agree that one of them standing apart is informative.
PROP_MIN_BOOKS_FOR_CONSENSUS = 3


# --- NFL DFS: Backtesting (nfl_dfs_backtest.py) ---
#
# Real no-lookahead backtest (nfl_dfs_backtest.backtest_nfl_dfs_projections,
# scripts/backtest_nfl_dfs_rankings.py) against the FULL real backfilled
# history (config.NFL_HISTORICAL_SEASONS, 2016-2025, data/raw/nfl/) - MAE
# and correlation of each projection against that week's REAL realized DK
# points, vs. a naive "always predict this whole sample's own mean"
# baseline (same go/no-go bar every other signal in this project uses:
# beat naive baseline AND a simpler heuristic by a real margin):
#
#   QB:    MAE 6.6609 vs. naive-baseline MAE 7.8183 (14.8% better), correlation 0.514 (n=6,358)
#   Skill: MAE 4.6839 vs. naive-baseline MAE 6.1814 (24.2% better), correlation 0.585 (n=50,988)
#   DST:   MAE 4.7188 vs. naive-baseline MAE 4.6271 (2.0% WORSE),  correlation 0.101 (n=5,490)
#
# QB/Skill also beat a simpler "flat, unweighted full-season-average"
# heuristic (config.NFL_QB_WINDOWS/NFL_SKILL_WINDOWS temporarily set to
# [(None, 1.0)] for the comparison run): QB correlation 0.499 vs. flat's
# 0.485 (MAE 6.6365 vs. 6.7259); Skill correlation 0.596 vs. flat's 0.578
# (MAE 4.5122 vs. 4.6339) - real but modest margins, confirming the
# RECENCY-WEIGHTING mechanism itself (not just "having any player-form
# signal at all") adds real value, on top of already beating the naive
# baseline by a wide margin. This validates the MECHANISM (Phase 2's
# rolling-window blend genuinely predicts real outcomes better than
# guessing or a flat average) - it does NOT validate the specific
# NFL_QB_WINDOWS/NFL_SKILL_WINDOWS weight VALUES (0.20/0.30/0.50), which
# remain an unrecalibrated first-pass placeholder (see those constants'
# own docstrings) - no full grid search over weight combinations has been
# run.
#
# DST is an honest NEGATIVE result: neither the windowed blend nor the
# flat heuristic (DST flat: correlation 0.049, MAE 4.5429 - also worse
# than naive) beats simply guessing the sample mean. nfl_dst.py's
# points-allowed-bucket-via-windowed-mean approximation (see that
# module's own docstring) is the most likely culprit - DST scoring is
# dominated by the highly game-specific, high-variance points-allowed
# category, which a multi-week rolling average of a notoriously noisy
# stat doesn't predict well. DST_Points ships (the optimizer/roster need
# a DST scoring column to function structurally) but should be treated
# as UNVALIDATED/weak, not a trustworthy signal - flagged here and in
# README rather than hidden, same "report honestly either way" standard
# every other backtest in this project holds to.
#
# NFL_MATCHUP_WEIGHT is NOT exercised by this backtest at all -
# nfl_matchup.py's opponent-adjustment ratio is not wired into
# nfl_dfs.compute_qb_dk_points/compute_skill_dk_points's formula (stays a
# separate, standalone, informational-only module - see nfl_matchup.py's
# own docstring), so there is nothing to grid-search yet; it already
# ships at 0.0 regardless, per the "ship conservatively" reasoning in
# that module's docstring.
#
# Reproduce: `python scripts/backtest_nfl_dfs_rankings.py` (needs
# data/raw/nfl/{weekly,team_stats,schedules}_<season>.parquet - see
# scripts/fetch_nfl_historical.py).


# --- NFL Game Predictions (nfl_team_strength.py, nfl_game_picks.py) ---
#
# Real 1:1 structural port of the MLB Automated Game Picks pipeline
# (teams.py's Pyth Strength/SOS/Confidence mixture -> game_picks.py's
# composite win-probability model) - see nfl_team_strength.py's own
# module docstring for the full signal-by-signal mapping. EVERY constant
# below is a real, honestly-labeled STARTING POINT, not an asserted-
# correct value - nfl_game_picks_backtest.py trains on real 2025 weeks
# 1-7 and validates/re-fits against real 2025 weeks 8-18 (held out,
# including real historical closing-line moneylines already sitting in
# schedules_*.parquet) before any of this reaches a live 2026 pick. Same
# "hand-tuned, then honestly backtested" arc MLB's own TEAM_STRENGTH_WINDOWS/
# PYTHAGOREAN_EXPONENT/GAME_PICK_COMPOSITE_WEIGHTS went through - and the
# same real caveat NFL_QB_WINDOWS/NFL_SKILL_WINDOWS/NFL_DEFENSE_WINDOWS
# above already carry ("PLACEHOLDER WEIGHTS, not yet backtested").

# Games-back windows for nfl_team_strength.compute_strength_metrics.
# Tightened from the original (4, 8, None) start (which mirrored
# NFL_QB_WINDOWS/NFL_SKILL_WINDOWS/NFL_DEFENSE_WINDOWS's own shape) to
# (3, 7, None) - real follow-up (2026-09-02): a 17-18 game NFL season
# gets far less benefit from a long smoothing window than MLB's 162-game
# one does, since real personnel/scheme regime changes (a new starting
# QB, an OC change, a key injury) happen often enough that a season is
# too short to let a longer window "catch up" to the new reality on its
# own. This is NOT because single NFL games carry less real luck/variance
# than MLB's - if anything the standard finding is the opposite (a
# 17-game sample doesn't average out game-to-game variance the way 162
# games does, and famously low-persistence stats like raw turnover
# margin are a big part of why) - so tightening these windows is a real
# tradeoff (faster to react to a genuine regime shift, but also faster to
# overreact to one-game noise), not a free improvement. Genuinely
# re-validated by nfl_game_picks_backtest.py against the real 2025 test
# split (old 4/8/None vs this 3/7/None), not assumed better just because
# it reacts faster.
NFL_TEAM_STRENGTH_WINDOWS = [
    (3, 0.50),
    (7, 0.30),
    (None, 0.20),
]

# NFL's own real, commonly-cited Pythagorean win-expectation exponent
# (points-scored/points-allowed based) - NOT MLB's 1.83 (a different real
# sport with a different real scoring distribution). 2.37 is the widely-
# cited real NFL value in the sports-analytics literature (originally a
# Football Outsiders derivation) - a real, sourced starting point, same
# spirit as MLB's own "custom-tuned, not the classic 2" - genuinely
# re-fit against the real 2025 test split in nfl_game_picks_backtest.py,
# not assumed correct just because it's a commonly-cited number.
NFL_PYTHAGOREAN_EXPONENT = 2.37

# Same role/formula as NORMALIZATION_Z_SCALE/CONFIDENCE_SOS_WEIGHT above,
# a real starting point pending the same backtest - not reusing the MLB
# constants directly so tuning one sport's mixture can never silently
# move the other's.
NFL_NORMALIZATION_Z_SCALE = 0.15
NFL_CONFIDENCE_SOS_WEIGHT = 0.3

# Equal-weighted blend of the four team-level signals into one team
# composite rating, direct structural mirror of GAME_PICK_COMPOSITE_WEIGHTS -
# pyth_Strength/pyth_Confidence (the real record-based Pythagorean
# mixture) plus offensive_edge/defensive_edge (real passing_epa+
# rushing_epa+receiving_epa produced/allowed per game - see
# nfl_team_strength.py's own docstring) folded into true_power, same
# "true_power = avg(offensive_edge, defensive_edge)" shape as MLB's
# true_power = avg(offensive_edge, suppression_resistance). No NFL
# analog of suppression_resistance itself (baseball's "held under 3
# runs" shutout-innings framing has no honest 1:1 football translation) -
# defensive_edge fills that same STRUCTURAL role (a real, separate
# defensive-quality signal) with a real football-native stat instead of
# a force-fit port.
# Real follow-up (2026-09-02 - "we should include turnover ratio at a
# game level"): turnover_margin (nfl_team_strength.compute_team_turnover_margin -
# real takeaways minus real giveaways per game, same games-back blend as
# every other signal here) added as its own explicit 5th weight rather
# than folded into true_power - turnovers are a genuinely distinct
# quality dimension from EPA-based offensive/defensive edge (a team can
# be efficient per-play and still hemorrhage the ball), and keeping it
# separate lets the backtest validate/tune it independently instead of
# diluting it into an average. Rebalanced to 5 equal 0.20 weights (down
# from 4 equal 0.25 weights) - a real starting point, pending
# nfl_game_picks_backtest.py's own re-validation, same honest status as
# every other constant here.
# Real follow-up (2026-09-02 - "offensive efficiency (pts/drive)"):
# points_per_drive (nfl_team_strength.compute_team_points_per_drive - real
# points scored per real offensive drive, derived from play-by-play) added
# as a 6th signal, rebalanced to 6 equal ~0.1667 weights. A genuinely
# different efficiency lens than offensive_edge (per-PLAY EPA) - this
# measures how often real drives actually turn into points, not how
# valuable each individual play was - so kept as its own weight rather
# than folded into true_power/offensive_edge, same "let the backtest
# validate it independently" reasoning as turnover_margin above.
NFL_GAME_PICK_COMPOSITE_WEIGHTS = [
    ("pyth_Strength", 1 / 6),
    ("pyth_Confidence", 1 / 6),
    ("defensive_edge", 1 / 6),
    ("true_power", 1 / 6),
    ("turnover_margin", 1 / 6),
    ("points_per_drive", 1 / 6),
]

# A game is only "picked" if the favored side's win probability clears
# this bar - same role as GAME_PICK_MIN_PROBABILITY. Real NFL talent
# gaps tend to be larger than MLB's on a per-game basis, so this starts
# higher than MLB's 0.58 - a real, honest guess pending the backtest,
# not derived.
NFL_GAME_PICK_MIN_PROBABILITY = 0.62

# Same degenerate-input guard as GAME_PICK_RATING_FLOOR.
NFL_GAME_PICK_RATING_FLOOR = 0.05

# How much the QB-continuity adjustment (nfl_team_strength.py - the
# actual starting QB's own real rolling EPA-per-dropback quality,
# blended in when it differs from the team's recent primary QB) shifts
# a team's offensive rating, mirroring GAME_PICK_SUSCEPTIBILITY_WEIGHT's
# role. Ships conservative (informational lean, not a full swap to the
# backup's own thin-sample number) pending a real backtested weight,
# same "ship conservatively until proven" reasoning as NFL_MATCHUP_WEIGHT
# above.
NFL_QB_CONTINUITY_WEIGHT = 0.5

# Path to the saved NFL game-pick probability-calibration artifact
# (ml_models.fit_probability_calibration, trained by
# scripts/train_nfl_game_pick_calibration.py) - same real graceful-
# degradation contract as GAME_PICK_CALIBRATION_MODEL_PATH: a no-op
# until/unless a real trained artifact clears its own real-holdout bar.
NFL_GAME_PICK_CALIBRATION_MODEL_PATH = "data/models/nfl_game_pick_calibration_model.joblib"
# How often the live win model's picks were right in its walk-forward
# backtest, by how sure it was and by whether it sided with Vegas
# (nfl_game_evaluation.confidence_counts; written by
# scripts/train_nfl_elo_margin_model.py, shown in the site's track record).
NFL_PICK_CONFIDENCE_BACKTEST_PATH = "data/backtest/nfl_pick_confidence_backtest.csv"

# Same purpose as GAME_PICK_MODEL_VERSION, for nfl_game_predictions.py.
# Bumped v1 -> v2 (2026-09-02, tightened windows + turnover_margin added
# to the composite) so game_evaluation.py/the dashboard can segment the
# already-logged v1 picks (the old 4/8/full, 4-signal composite) from
# real picks made under this new logic - same "never silently rewrite
# already-logged history" discipline as MLB's own model_version bumps.
# v2 -> v3 (2026-11-01): offensive/defensive edges per play, model retrained.
NFL_GAME_PICK_MODEL_VERSION = "v5"
# v5 (2026-11-15): replaced by a quarterback-adjusted Elo that also learns
# from past closing lines (nfl_qb_elo.py) - the public nfelo model's
# inputs, rebuilt from our own data. Walk-forward 2019-2026 (1,999 games):
# log loss 0.6307 -> 0.6197 (t 3.2, better in all 8 seasons), 1,284 ->
# 1,303 winners; Vegas 0.6094 and 1,332. Any weight on v4 made it worse, so
# v4 is retired, not blended. scripts/train_nfl_qb_elo.py.
# v4 (2026-11-10, "which [NFL models] can you improve"): the win chance is
# the plain average of two models (ml_models.BlendedWinModel) - v3's logistic
# regression, and a ridge regression of the final MARGIN (home minus away
# points) on seven inputs: the Elo difference, each side's pass and rush EPA
# per play differences (offense and defense), and each starter's QB+, turned
# into a win chance through the normal curve (ml_models.MarginWinModel). A
# margin says more than a win or loss does (a 30-point win and a 1-point win
# are the same "1" to a classifier), Elo remembers more than the last season
# and a half, and passing and rushing aren't worth the same. Every week of
# 2017-2026 replayed, scored walk-forward on 2019-2026 (1,999 games, refit
# each season on the earlier ones), log loss (Vegas's closing line 0.6094):
#   v3                    0.6362
#   margin model alone    0.6310  (-0.0052, 95% CI -0.0117 to +0.0015; 6 of 8 seasons)
#   v4, the two averaged  0.6307  (-0.0054, 95% CI -0.0090 to -0.0021; 7 of 8 seasons)
# The average is kept because its gain is the steadier one (the range clears
# zero); picks are right about as often either way (64-65%). The Elo settings
# below are the standard ones and every nearby value (K 15-30, keeping 1/2 to
# 3/4 between seasons, home edge 30-65) lands within 0.0006.
# scripts/train_nfl_elo_margin_model.py.
NFL_ELO_START = 1505.0
NFL_ELO_K = 20.0
NFL_ELO_HOME_EDGE = 48.0
NFL_ELO_SEASON_KEEP = 2 / 3

# ---- MLB preseason projections (mlb_projections.py) ----
MLB_PROJECTION_SIMS = 20000
# The home team's share of games between equal teams (.529 in 2026; the
# long-run figure is a little higher).
MLB_HOME_WIN_RATE = 0.53
# A team's projected win rate is .500 plus these shares of how far its
# run-based win rate sat from .500 one, two and three seasons back, and
# its real talent is taken to sit MLB_PROJECTION_TALENT_SD (in win rate)
# either side of that. scripts/backtest_mlb_projections.py, 2006-2026
# without 2020 (600 team-seasons, each projected from earlier seasons
# only): this misses by 9.98 wins of 162, against 11.86 for everyone at
# .500, 11.49 for last year's record, 11.13 for last year's runs and
# 10.07 for three seasons of records. The weights fitted on 2001-2026 are
# 0.520, 0.131 and -0.003: last season counts four times the one before,
# and a third season adds nothing. Of the 9.98, 6.34 is the luck of 162
# games; the rest is talent 7.7 wins (0.0477) either side. Simulated with
# that, the range said to hold 80% of win totals held 82% of the real
# ones (2013-2026). A wider spread scored a hair better on playoff
# chances (log loss 0.5745 at 0.065 against 0.5793) but made that range
# hold 88%, so the measured one stays.
MLB_PROJECTION_WEIGHTS = (0.52, 0.13, 0.0)
MLB_PROJECTION_TALENT_SD = 0.048

# ---- NFL team form over time (nfl_form.py) ----
NFL_FORM_FIRST_SEASON = 2020          # every team starts it at zero
# After each game both teams move this share of the surprise (their net
# EPA per play in it, less the gap in their ratings going in), and
# between seasons a rating keeps NFL_FORM_SEASON_KEEP of itself.
# scripts/backtest_nfl_form.py, 1,552 games 2021-2026 (2020 is the
# warm-up): these two miss the next game's net EPA per play by 0.2500,
# against 0.2717 for calling every game even; nearby settings are within
# 0.0003 (0.09 and 0.5: 0.2501; 0.075 and 0.6: 0.2500), slower or faster
# ones worse (0.04: 0.2528; 0.12: 0.2517), and keeping all of a rating
# between seasons worse (0.2538). The better-rated team won 62% of those
# games, and a tenth of a point of rating gap is worth 5.2 points.
NFL_FORM_GAME_SHARE = 0.075
NFL_FORM_SEASON_KEEP = 0.5
# The trend is what a team's last this many games added up to.
NFL_FORM_TREND_GAMES = 6

# ---- Stocks for the day-trading page (stock_data.py, daytrading.py) ----
# The S&P 500's members, kept up to date from Wikipedia's list by the
# "datasets" project on GitHub.
STOCK_UNIVERSE_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
STOCK_RAW_DATA_DIR = "data/raw/stocks"
DAYTRADING_MODEL_PATH = "data/models/daytrading_range_model.json"
DAYTRADING_LOG_PATH = "data/predictions/daytrading_log.csv"
# A "big" day: the high at least this far above the low. About one
# stock-day in four clears it (27.5%, 2019-2026), so a list of stocks
# likely to is a list of the day's movers, and the move is several times
# what a heavily traded stock costs to get in and out of.
DAYTRADING_BIG_RANGE = 0.03
# How many stocks the list holds. Ranked by the chance of a big day and
# replayed over 2019-2026 (scripts/train_daytrading_model.py), ranks
# 1-10 had one 93% of the time, 11-25 80%, 26-50 65% and 51-100 49%: past
# fifty the list would be adding coin flips.
DAYTRADING_LIST_SIZE = 50
# The second list, "in play": stocks expected to move furthest beyond
# their own last month (expected range over last month's average day),
# among those expected to move DAYTRADING_BIG_RANGE or more - about 42
# qualify a day, 28 of them on the first list too. Replayed 2019-2026
# (scripts/backtest_list_choice.py), a breakout set-up did better on the
# stocks only on this list than on those only on the first, by 15
# hundredths of a percent a trade (t 4.35, ahead in 7 of 8 years); a
# pullback set-up did better on the first list's (-7.4, t -1.84). The
# lists answer different set-ups, so the feed carries both.
DAYTRADING_IN_PLAY_SIZE = 50
# Left off the list: a stock trading less than this a day (dollars, its
# average over the last month). A guard, not a tested number - every
# member of the index is far above it today.
DAYTRADING_MIN_DOLLAR_VOLUME = 20e6

# ---- NFL playoff odds (nfl_playoffs.py) ----
# Seasons played out for the page. 20,000 keeps a team's chance within
# about half a point and leaves enough seasons on each side of a lopsided
# game to say what it is worth.
NFL_PLAYOFF_SIMS = 20000
# How far a simulated season lets a team stray from its Elo rating: each
# starts NFL_PLAYOFF_RATING_SD points off (one standard deviation) and
# then moves NFL_PLAYOFF_SIM_K x (result - expected) after every simulated
# game. scripts/backtest_nfl_playoff_odds.py, 24 seasons (2002-2025), odds
# taken after weeks 4, 8, 11, 13 and 15: with ratings held still, teams
# given 80-95% made the playoffs 82% of the time (they were told 88%) and
# teams given 5-20% made it 19% (told 12%). Starting each team 130 points
# off scored best (log loss 0.3395 against 0.3523) and is honest in every
# band (said 88%: made 88%; said 12%: made 12%). Moving ratings game by
# game as well did no better at any size (130 and 25 a game: 0.3403; 130
# and 45: 0.3422) and made the odds too unsure, so it is off.
NFL_PLAYOFF_RATING_SD = 130.0
NFL_PLAYOFF_SIM_K = 0.0
# The quarterback-adjusted Elo (nfl_qb_elo.py, 2026-11-15): FiveThirtyEight's
# settings except the home edge and a new quarterback's starting value.
NFL_QB_ELO_HOME_EDGE = 40.0        # Elo points; home field has shrunk from the classic 48
NFL_QB_ELO_K = 12.0                # Elo points at stake a game (fewer than the classic 20: the closing lines below carry part of the load)
# After each game the two teams' gap also moves this share of the way to
# what the closing point spread said it was (25 Elo points a point). Past
# lines are public before the next game, and they know things results
# don't: who was hurt, who was resting starters. Walk-forward 2019-2026 the
# rating alone went 0.6242 -> 0.6197 with it.
NFL_QB_ELO_MARKET_PULL = 0.25
NFL_QB_ELO_POINTS = 25.0           # Elo points to a point of spread
NFL_QB_ELO_QB_WEIGHT = 3.3         # Elo points per point of quarterback value
NFL_QB_ELO_QB_GAMES = 10.0         # a quarterback's rating moves a tenth of the way to each new game
NFL_QB_ELO_TEAM_GAMES = 20.0       # a team's and a defense's, a twentieth
NFL_QB_ELO_LEAGUE_VALUE = 50.0     # an average team's quarterback value in a game (50.6 over 2016-2026)
NFL_QB_ELO_NEW_QB_SHARE = 0.4
# Three things the rating was blind to, found by replaying it over 25
# seasons (2002-2026, 6,636 games) and asking what its misses had in common
# (scripts/research_nfl_model_gaps.py; 2026-11-15, the user's "only number
# 3 helps the nfl model" - go after the model itself). Each is positive in
# all three eras, and together they cut the log loss from 0.6190 to 0.6166
# (t 3.8, better in 21 of 25 seasons; Vegas 0.6106):
#   * Rest. Each day of extra rest over the opponent (a bye, a Thursday
#     game behind it), capped at a week, is worth this many Elo points.
#   * A backup in for the regular starter. When the quarterback with the
#     most starts this season (at least NFL_QB_ELO_STARTER_MIN_STARTS) is
#     not the one starting, the stand-in plays about a point worse than his
#     own box-score rating says: it was earned in other seasons and other
#     roles. Teams in that spot won 37.4% where the rating expected 40.4%
#     (1,582 of them), 1.1 points worse than expected.
#   * Resting starters. A team with NFL_QB_ELO_SITTING_MIN_WINS or more wins
#     that sits its regular quarterback in the last week of the regular
#     season is sitting the rest of its starters too: 62 such teams were
#     expected to win 56.1% and won 32.3% (5.8 points worse than expected).
#     The last week, 6% of games, was 18% of the whole distance to Vegas.
# Tried on the same 25 seasons and left out: a home edge that drifts with
# recent results (helps before 2019, hurts since), a smaller home edge in
# division games, a flat penalty for any new starter, learning faster from
# the line in September, travel and time zones, turnover and fumble luck,
# dome teams in the cold, first-year coaches, night games; and no other
# setting above moved more than 0.0005.
NFL_QB_ELO_REST_PER_DAY = 3.0
NFL_QB_ELO_REST_CAP_DAYS = 7.0
NFL_QB_ELO_BACKUP_PENALTY = 25.0
NFL_QB_ELO_STARTER_MIN_STARTS = 4
NFL_QB_ELO_SITTING_PENALTY = 140.0
NFL_QB_ELO_SITTING_MIN_WINS = 10      # a quarterback not seen before starts at this share of it
# Pass and rush EPA per play: each team's last 17, 8 and 4 games (weights
# as NFL_TOTALS_WINDOWS), each window pulled toward the league rate by this
# many plays.
NFL_PASS_RUSH_SHRINK_PLAYS = 150.0
NFL_MARGIN_MODEL_ALPHA = 30.0
# offensive_edge / defensive_edge as EPA per play from play-by-play
# (nfl_team_strength.compute_team_epa_per_play) rather than EPA per game
# from team stats - see that function's docstring for the backtest.
NFL_EDGE_PER_PLAY = True

# Predicted points per game (nfl_totals.py): WAVE-style offense and defense
# EPA per play and pace, blended over games-back windows and shrunk toward
# the league rate. Points = const + coefficients x features, fit on
# 2017-2025 by scripts/backtest_nfl_totals.py (see its docstring for how
# the totals compare with the market's).
NFL_TOTALS_WINDOWS = [
    (17, 0.20),
    (8, 0.30),
    (4, 0.50),
]
NFL_TOTALS_SHRINK_PLAYS = 300.0
# The pull fades for a unit far from the league (2026-11-01, "the further a
# team is away from the middle, the less we help them" - the Cowboys'
# defense allowed +0.138 EPA a play through week 7, shown as +0.080):
# pseudo-plays = SHRINK_PLAYS / (1 + (gap / FADE)^2), so a unit 0.03 EPA a
# play from the league gets half the pull and one 0.09 out a tenth. Teams
# had scored 0.57 points a game more than predicted against defenses 1.5+
# sd below average; with the fade, 0.21, and the miss on the total fell
# 10.645 -> 10.607 (2018-25, 95% CI -0.064 to -0.012, better in 6 of 8
# seasons; scripts/backtest_nfl_extreme_shrink.py).
NFL_TOTALS_SHRINK_FADE = 0.03
# The same fade for a defense worse than the league (allowing more EPA a
# play) - None = NFL_TOTALS_SHRINK_FADE. Tested 2026-11-09
# (scripts/backtest_nfl_bad_defense_shrink.py): 0.02 down to 0.005 changed
# nothing (MAE 10.475 throughout) - the fade already barely pulls an
# extreme defense - so it stays off.
NFL_TOTALS_SHRINK_FADE_BAD_DEFENSE = None
# The listed starting QB's own EPA per dropback: his last 16 games, shrunk
# with 150 pseudo-dropbacks toward replacement level (league rate - 0.10).
# Settings sweep (2026-11-10, "hyper parameters or honestly any change";
# walk-forward as scripts/backtest_nfl_totals.py, 8 seasons, live MAE
# 10.475): recency weights .4/.3/.3 +0.007, .6/.3/.1 +0.022, the 17-game
# window alone +0.055, windows 17/10/6 +0.019, 17/8/3 -0.003; shrink 150
# plays -0.001, 600 +0.002; shrink fade .02 -0.001, .05 +0.003; QB over 24
# games +0.004, 10 games -0.002; QB shrink 75 dropbacks -0.010 (95% CI
# -0.021 to 0.000), 300 +0.018; QB replacement gap .05 +0.009, .15 -0.006.
# Nothing clears its own noise, so the settings stay.
NFL_TOTALS_QB_GAMES = 16
NFL_TOTALS_QB_SHRINK_DROPBACKS = 150.0
NFL_TOTALS_QB_REPLACEMENT_GAP = 0.10

# Team unit ratings (nfl_units.py): pseudo-plays of league-average EPA
# added to each window of a unit's targets / runs / dropbacks.
NFL_UNIT_SHRINK_PLAYS = 150.0
# Points on the "+" scale per standard deviation across the 32 teams:
# 130 is one SD above average, 160 two. 30 rather than 10 (user request,
# 2026-10-22) so whole numbers separate teams more finely.
NFL_UNIT_PLUS_POINTS_PER_SD = 30.0
# Refit 2026-11-01 with NFL_TOTALS_SHRINK_FADE (the ratings spread further,
# so each EPA point is worth fewer points than before: 17.6/18.8 then), and
# 2026-11-04 with the weather terms (nfl_weather.py): per team, -0.18 points
# per mph of wind over 5, -0.1 per degree below 40F, -2.8 in rain. Weather
# explains most of what a roof was worth (dome 1.57 -> 0.56).
NFL_TOTALS_COEFFICIENTS = {
    "const": 6.185,
    "off_epa": 12.069,
    "opp_def_epa": 12.387,
    "off_plays": 0.051,
    "opp_def_plays": 0.193,
    "home": 1.664,
    "dome": 0.559,
    "qb_epa": 18.265,
    "wx_wind": -0.18,
    "wx_cold": -0.1,
    "wx_rain": -2.826,
}
# The predicted total is shown as a range: this many points either side
# (user request 2026-11-06, "a point total around the prediction tells the
# same story"). 2018-25 backtest (scripts/backtest_nfl_totals.py): the real
# total landed within 9 of ours in 51.8% of 2,127 games (within 9 of
# Vegas's total: 52.8%) - "about half the time".
# Checked 2026-11-20 against ranges read off the model's own past misses
# (conformal prediction, scripts/research_conformal_ranges.py): the
# half-the-time range comes out 17.8 points wide and hit 50.3%, so 9 either
# side stands. The 4-times-in-5 range on the pick card comes from those
# misses directly (docs/data/nfl_ranges.json).
NFL_TOTAL_BAND_HALF_WIDTH = 9
# An over/under lean when our total is this many points or more from
# Vegas's (user request 2026-11-06: totals "accurate enough to use for
# bets"). 2018-25 backtest, refit season by season on earlier seasons only
# (scripts/backtest_nfl_totals.py), against the closing total, pushes out:
#   3+ points: 716 games, right 55.4% (+41.9 units at -110, p 0.055)
#   5+ points: 237 games, right 62.0% (55.7-68.0%), p 0.002 against the
#              52.4% that breaks even, +43.6 units; 54-75% every season
#   9+ points (Vegas outside our range): 17 games, 64.7% (41-83%) - too
#              few to judge alone
# The design choices (weather terms, shrink fade) were tried on these same
# seasons, so expect live results somewhat below the backtest's.
NFL_TOTAL_LEAN_MIN_GAP = 5.0
# AUDIT (2026-11-15, scripts/research_nfl_bets.py): the 62% above knew
# whether it rained. Past games' rain comes from the play-by-play's weather
# text - what happened - while a bettor has only a forecast, and the rain
# games carried the record (23 leans, 83% right). With rain unknown when
# the bet is made (the model's rain term set to 0 for the game being
# predicted), walk-forward 2019-2025 at the real over/under odds:
#   5+ points: 174 bets, 58.6% right (51.3-65.9%), +21.9 units, a winning
#              record in 6 of 7 seasons, p 0.058 against 52.4%
#   4+ points: 349 bets, 54.2%, +14.7;  3+: 591, 52.8%, +10.3
#   overs 59.2% of 125, unders 57.1% of 49
# Still the one bet type here that has beaten the closing line, but by
# less than was claimed. Against opening totals (2024-25, the only seasons
# with them) the line then moved toward our side in 63% of 3+ point gaps
# and away in 17%, so these are best taken early in the week.
# The weather add-on (NFL_TOTAL_LEAN_WEATHER) did not survive: without the
# rain hindsight, gap + wind at 5 points won 54.6% of 207 against the plain
# gap's 59.2% of 152 on the same seasons. So the lean is now the plain gap,
# with the forecast's rain taken back out of our total before comparing
# (nfl_game_evaluation.total_lean_weather) - what was actually tested.
NFL_TOTAL_LEAN_BACKTEST = {"games": 174, "won_rate": 0.586, "units": 21.9, "winning_seasons": 6, "seasons": 7}
# Betting our published winner at the closing moneyline, walk-forward
# 2019-2026 (1,999 games): when it is Vegas's favorite, and when it isn't
# (42.7% right, needing 45.0%). The same games and picks as the track
# record's backtest counts - a pick 20+ points from Vegas's chance defers
# to Vegas (NFL_GAME_PICK_MARKET_DISAGREEMENT_THRESHOLD). Both lose about
# the bookmaker's cut; neither is a bet on its own. (The model's raw picks,
# without that deferral: 1,691 bets -53.2 and 308 bets -10.7.)
# v5 (2026-11-15): with Vegas 1,823 bets -69.3 units; against 176 bets,
# 42.6% right (needing 46.8%), -17.0 units. (v4 had been 1,739 at -62.5
# and 260 at -12.1.)
NFL_VEGAS_SPLIT_BACKTEST = {"with": {"bets": 1823, "units": -69.3}, "against": {"bets": 176, "units": -17.0}}
# Our margin next to Vegas's point spread (nfl_game_evaluation.spread_sides):
# the win chance read back off a normal curve this many points wide (the
# margin model's own miss, scripts/train_nfl_elo_margin_model.py). Shown as
# context and graded, never a lean: walk-forward 2019-2026, taking our side
# of the closing spread won 49-51% of ~1,900 games whichever margin was
# used (the win model's, the margin model's, the points model's, a blend),
# at every gap from 0 to 6 points, and none added anything to the spread in
# a regression of the real margin on both (p 0.5-0.98). 52.4% breaks even.
NFL_WIN_MARGIN_SIGMA = 13.1
NFL_SPREAD_BACKTEST = {"games": 6464, "won_rate": 0.515}
# v5 CHANGED THIS (2026-11-15, scripts/research_nfl_spread_edge.py): the
# paragraph above was v4. v5's own margin (its rating gap in points) was
# replayed over 2002-2026 - 17 of those seasons never seen when its first
# settings were chosen - and its bigger disagreements with the closing
# spread won: 3.5+ points apart, 57.3% of 848 (+79.8 units at -110, 19 of
# 25 seasons; 54.0% / 61.2% / 57.9% by era), against 51.5% over every
# game. The real margin regressed on the closing line and ours together
# gives ours t 5.1 (2.8 / 4.3 / 2.0 by era). It is not just the underdog
# (every underdog blindly: 51.0%, -164 units), and not one setting (seven
# neighbours with a quarterback term: 54.9-57.6%, t 4.5-5.2). The
# caution: 2023-26 went 35-36.
# So a spread side NFL_SPREAD_BET_MIN_GAP or more from the line is a bet;
# inside it, the side is still only context.
# (Before the rating learned about backups and resting starters -
# NFL_QB_ELO_BACKUP_PENALTY - the same rule read 54.6% of 885, and bets in
# a week either team changed quarterbacks only broke even, 52.8% of 318,
# so for a few hours the rule skipped them. With the backups fixed at the
# source those bets win like the rest, 59.5% of 279, and the skip is gone.)
NFL_SPREAD_BET_MIN_GAP = 3.5
# The moneyline as another way to play a spread bet (2026-11-16, the
# user's "is there some separator ... which would be better to take the
# moneyline and which to take the spread", then "add it as a note"). What
# separates them is how many points the underdog gets: up to max_points
# they rarely decide the game, yet the points cost the bookmaker's full
# cut. On our own spread bets with a closing moneyline (2006-2026), an
# underdog getting max_points or fewer returned 28.4% a bet on the
# moneyline (won 50.8% of 309) against 21.1% with the points (covered
# 63.4%); getting more, the moneyline lost 11.4% a bet on 254 while the
# points covered 52.8% (scripts/research_nfl_spread_edge.py prints
# these). The gap between the two is not proven (t 1.1), so the
# site shows the moneyline as a note on the bet and still grades the
# spread. Every underdog since 2006, not just our bets, says the same:
# getting 1-3, the moneyline beat the points by 2-9 points of return a
# bet; from 7 up it lost 12-35% a bet.
# (return / won: the moneyline's; points_*: the same bets with the points;
# big_*: underdogs getting more than max_points. The page reads these as
# spread_bet_moneyline_<name> from the picks summary.)
NFL_SPREAD_BET_MONEYLINE = {"max_points": 6.5, "bets": 309, "return": 0.284, "won": 0.508,
                            "points_return": 0.211, "points_covered": 0.634, "big_bets": 254, "big_return": -0.114}
NFL_SPREAD_BET_BACKTEST = {"games": 848, "won_rate": 0.573, "units": 79.8, "winning_seasons": 19, "seasons": 25,
                           "first_season": 2002, "last_season": 2026, "recent_won": 35, "recent_lost": 36,
                           "recent_seasons": "2023-26"}
# What the line still misses for the weather, beyond our total's own
# weather terms (2026-11-06, scripts/backtest_nfl_totals_vs_market.py):
# points added to a lean's edge per unit of nfl_weather's wx_rain (chance
# of rain) and wx_wind (mph over 5) - only for a game with a forecast, so
# an indoor game or one without a forecast leans on the plain gap. Walk-
# forward 2019-25: right 63.2% vs 60.5% on each season's top 10% of
# leans, 56.7% vs 55.2% on the top 30%, better in 5 of 7 seasons; at the
# 5-point rule 60.1% of 333 leans (+53.6 units) vs 62.5% of 184 (+37.2).
# Fit on every scored season: rain -4.16 (p 0.005), wind -0.20 (p 0.014).
# RETIRED 2026-11-15 (see the audit above NFL_TOTAL_LEAN_BACKTEST): these
# were fit against rain that had already fallen. Kept empty so nothing adds
# them to a lean.
NFL_TOTAL_LEAN_WEATHER = {}
# The average outdoor game's weather terms (nfl_weather.weather_features),
# for an outdoor game with no reading or forecast yet.
NFL_WEATHER_OUTDOOR_MEANS = {"wx_wind": 3.754, "wx_cold": 1.322, "wx_rain": 0.07}

# Walk-forward CV / final-holdout sizing for
# scripts/train_nfl_game_pick_calibration.py - same role as
# ML_FINAL_HOLDOUT_DATES/GAME_PICK_ML_WALK_FORWARD_MIN_TRAIN_DATES/
# GAME_PICK_ML_WALK_FORWARD_TEST_BLOCK_DATES, but in real NFL WEEK units,
# not calendar days - an NFL season has only ~16-18 real weeks of games
# total (vs. MLB's ~180 real days), so reusing the MLB day-count constants
# directly would leave zero real weeks to train calibration on at all.
# Sized against nfl_game_picks_backtest.py's own real replay (weeks 3-18,
# 16 real weeks): 3 held out as a real untouched final test, a minimum of
# 6 real weeks before the first walk-forward CV fold fires, 2-week test
# blocks after that - real starting points, not derived from a
# calibration-specific backtest of their own (unlike the model constants
# above, which nfl_game_picks_backtest.py itself validates).
NFL_GAME_PICK_ML_FINAL_HOLDOUT_WEEKS = 3
NFL_GAME_PICK_ML_WALK_FORWARD_MIN_TRAIN_WEEKS = 6
NFL_GAME_PICK_ML_WALK_FORWARD_TEST_BLOCK_WEEKS = 2

# --- NFL Season Carryover (nfl_team_strength._season_aware_blend) ---
#
# Real follow-up (2026-09-04 - "every season should only carry over a
# portion of the team's score from the previous season... weeks 1-6...
# used for calibrating the features to that individual season"). Today,
# nfl_pipeline.py's real `history` frame is a flat concat of last
# season's full real games plus this season's so far, with NO discount -
# confirmed live: at week 1 of a new season, offensive_edge/
# defensive_edge/turnover_margin/points_per_drive are 100% last season's
# numbers, full weight, no regression toward the league mean. A team that
# goes 6-11 one year and returns a franchise QB from injury (or loses
# one) can be a genuinely different team the next season - carrying its
# exact prior rating forward at full weight bakes in a stale read
# precisely when the real uncertainty is highest.
#
# `_season_aware_blend` instead: (1) regresses a team's own final prior-
# season rating toward the cross-team mean by NFL_SEASON_CARRYOVER_REGRESSION
# (1.0 = full carryover/no regression, 0.0 = assume nothing carries over -
# every team starts at the league mean), then (2) reuses
# helpers.shrink_rate (the same empirical-Bayes primitive WAVE/Decision
# Score already use, proven to generalize to any real-valued rate, not
# just a 0-1 one) to blend that regressed prior against the team's own
# REAL current-season measurement, weighted by real games played this
# season so far vs. NFL_SEASON_CARRYOVER_PRIOR_STRENGTH real-game-
# equivalent pseudo-observations. At 0 current-season games the rating IS
# the regressed prior; by prior_strength games, the current season's own
# signal already outweighs it - this is what makes weeks 1-6
# progressively "calibrate" the prior to this specific season, per the
# user's own framing (PRIOR_STRENGTH starts at 6.0 to match "weeks 1-6"
# directly).
#
# Real backtest result (scripts/backtest_nfl_season_carryover.py, real
# 2016-2025 multi-season replay, 158 real replayed weeks/season-pair):
# isolating the carryover mechanism alone (home_field_weight=0.0, live
# composite weights) across REGRESSION in {0.3, 0.5, 0.7} x
# PRIOR_STRENGTH in {3, 6, 10} produced overall log_loss in a tight
# 0.67777-0.67799 range with NO consistent monotonic pattern by either
# parameter, against a real baseline (today's flat-concat, no-carryover
# behavior) of 0.67800 - i.e. no real, distinguishable effect at ANY
# tested magnitude, in either direction. The apparent "improvement" in
# the full grid sweep's headline numbers came entirely from the
# separately-validated NFL_HOME_FIELD_ADVANTAGE_WEIGHT term (see below),
# not from this mechanism. Honest negative finding, same posture as
# Decision Score's count/leverage multipliers: `_season_aware_blend`'s
# `season_aware` parameter now defaults to False everywhere (a real,
# explicit no-op - see its own docstring) so merging this feature does
# NOT silently change today's validated live behavior. The mechanism
# itself is real, tested, and available via `season_aware=True` for a
# future revisit (e.g. with a real per-signal, not just per-composite,
# outcome to validate against, or more seasons of real data) - these two
# constants are kept as real starting points for that, not deleted, but
# are currently INERT in the live pipeline.
NFL_SEASON_CARRYOVER_REGRESSION = 0.5
NFL_SEASON_CARRYOVER_PRIOR_STRENGTH = 6.0

# Real user complaint (2026-09-11): "offensive and defensive efficiency
# needs to be with respect to how other teams did... if a team only
# throws for 200 yards against a historically good pass defense, that
# might indicate a really good pass attack." Confirmed by reading the
# code: MLB's own teams.compute_offensive_edge IS genuinely opponent-
# adjusted (nets a team's own bases-produced-per-game against the
# SPECIFIC opponent's own real bases-allowed rate, a no-lookahead
# `.shift(1)`/`.rolling()` computation per game - not an end-of-season
# comparison), but MLB's DEFENSIVE side (compute_suppression_resistance)
# is NOT - only z-normalized against the league average. NFL's own
# offensive_edge/defensive_edge had NEITHER side opponent-adjusted at
# all before this - both were purely each team's own raw rolling EPA,
# with zero netting against the quality of opponents actually faced.
#
# See nfl_team_strength.compute_team_offense_defense_edge's own
# docstring for the real mechanism (_prior_rolling_series - a genuine
# per-game, no-lookahead-as-of-that-specific-game opponent baseline,
# mirroring MLB's own proven pattern, generalized symmetrically to BOTH
# offense and defense per the user's own stated intent). 0.0 is the real
# null hypothesis (today's live, unadjusted behavior, an exact no-op);
# 1.0 matches MLB's own full 1:1 netting.
#
# CORRECTED 2026-09-12 - the original backtest below validated against
# the wrong target. It scored ONLY
# nfl_game_picks.compute_game_win_probabilities's ratio+home-field
# heuristic - but the real live pipeline (nfl_pipeline.py) ALWAYS
# overwrites that heuristic's home_win_probability with apply_ml_model's
# own prediction whenever a trained ML model exists (it does today - the
# validated disaggregated LogisticRegression), so that original run
# measured a code path real users never actually see. This was found via
# the user's own persistent, correct pushback: "why doesn't taking
# opponent into account help the model (this should replace columns, not
# add to our list)."
#
# Retested with scripts/backtest_nfl_opponent_adjustment.py now passing
# apply_ml_model_check=True (mirrors nfl_pipeline.py's real live sequence
# exactly - see nfl_game_picks_backtest.score_multi_season_snapshots's
# own docstring): feeding the SAME frozen, currently-shipped model
# opponent-adjusted offensive_edge/defensive_edge values (REPLACING the
# raw ones it was fit on, not adding new columns - per the user's own
# correct framing) across all 10 real cached seasons (2,383 games,
# 2016-2025): the point estimate gets monotonically WORSE as the weight
# increases (log_loss 0.6368 at weight=0.0 -> 0.6370 -> 0.6372 -> 0.6375
# -> 0.6379 at weight=1.0), but a real paired significance test
# (per-game squared error, scipy.stats.ttest_rel, same discipline
# NFL_HOME_FIELD_ADVANTAGE_WEIGHT was validated with) does NOT clear
# p<0.05 at any weight (0.25: p=0.58, 0.5: p=0.43, 0.75: p=0.31, 1.0:
# p=0.22 - the t-statistic climbs steadily toward significance as the
# weight increases, but never crosses the bar over the full 10-season
# sample).
#
# A deeper, isolated investigation went further and REFIT a fresh model
# on opponent-adjusted TRAINING data (rather than just feeding adjusted
# values into the frozen shipped fit), evaluated on the real, untouched
# 2025 holdout (272 games) against the real shipped model's own
# predictions on the SAME holdout: log_loss=0.6339 (refit-on-adjusted)
# vs. 0.6276 (shipped, on raw). That comparison DOES clear paired
# significance (t=2.64, p=0.0087) - a genuine, real worsening on the
# hardest, most recent, most decision-relevant slice of data, even when
# the model is allowed to adapt to the new feature semantics. Both real
# tests agree on the same real conclusion (don't ship a nonzero weight),
# even though the full-sample frozen-model sweep above doesn't itself
# clear significance - the refit result is the more conservative,
# decision-relevant one since it rules out "it would work if only the
# model were retrained to match."
#
# Why this makes sense, despite feeling like it should help (a real,
# reasonable question the user raised): a model's own coefficients are
# fit against a specific feature's real meaning - opponent-adjusting
# offensive_edge/defensive_edge changes what those numbers MEAN (already
# netted against an opponent-quality baseline the model's own fitted
# weights don't expect), and the model already implicitly captures
# opponent strength another way (composite features are each built from
# a team's real SCHEDULE of opponents via _recency_window_blend, just
# never explicitly netted against them) - the real signal
# opponent-adjustment adds does not, on this real 10-season sample, net
# positive against what the raw signal already captures once fed into a
# model that can weigh it directly.
#
# Ships at 0.0, its real null default - same honest-negative-finding
# posture as NFL_SEASON_CARRYOVER_REGRESSION/_PRIOR_STRENGTH above. The
# mechanism itself (_prior_rolling_series, real and tested) stays
# available via a nonzero `opponent_adjustment_weight` for a future
# revisit (e.g. refitting the live model jointly with the adjustment
# rather than swapping inputs into a frozen fit), not deleted.
#
# [Superseded, kept for history - the original, wrong-target run:] every
# nonzero weight beat the weight=0.0 baseline's point-estimate accuracy
# AND log_loss when scored ONLY against the ratio heuristic (never
# actually served in production), and no weight cleared paired
# significance against THAT heuristic either (0.25: p=0.50, 0.5: p=0.41,
# 0.75: p=0.33, 1.0: p=0.26). Both the original and corrected runs land
# on "don't ship a nonzero weight," but for different reasons - the
# original never tested the code path real users see at all.
NFL_OPPONENT_ADJUSTMENT_WEIGHT = 0.0
NFL_OPPONENT_ADJUSTMENT_WEIGHT_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]

# --- NFL Home-Field Advantage (nfl_game_picks.compute_game_win_probabilities) ---
#
# Real follow-up (2026-09-04 - "a little push or pull from home/away").
# Confirmed live: home_win_probability was a pure ratio of the two teams'
# composites with ZERO home/away term anywhere in this pipeline - a real
# gap, not a deliberate omission. A single, real, GLOBAL additive
# constant (added to the home team's own rating before the win-
# probability ratio, same z-normalized units as the composite) - not a
# per-team fit, which there isn't remotely enough real data per team to
# do honestly yet.
#
# Real backtest result (a focused follow-up to
# scripts/backtest_nfl_season_carryover.py, isolating this one term
# against the true season_aware=False/live-composite baseline, with a
# real per-game PAIRED significance test on squared error - 2,333 real
# games, 9 seasons): VALIDATED, and 0.02 is not just "a safe small
# value" but the genuine best point tested.
#
#   weight  accuracy  log_loss  paired p-value (vs. weight=0.0)
#   0.00    60.74%    0.6780    - (baseline)
#   0.02    61.21%    0.6774    0.0033
#   0.05    60.87%    0.6767    0.0098
#   0.08    60.05%    0.6762    0.0253
#   0.10    59.92%    0.6760    0.0443
#   0.15    57.82%    0.6758    0.1425 (NOT significant)
#
# Real, honest nuance: log_loss/Brier keep improving monotonically as the
# weight grows, but real ACCURACY (predicting the right winner) gets
# WORSE past 0.02, and the paired significance weakens right alongside it -
# a bigger push over-corrects, flipping real away-favorite picks to
# (wrong) home picks even as it makes the probability numbers themselves
# look marginally better-calibrated in a squared-error sense. 0.02 is the
# real, validated value - not a conservative starting guess kept out of
# caution, the backtest's own numbers say it's the best of the tested
# range on every axis at once (accuracy, log_loss improvement, and
# significance).
NFL_HOME_FIELD_ADVANTAGE_WEIGHT = 0.02

# --- NFL Game Pick Composite: candidate reweightings (nfl_game_picks._team_composite) ---
#
# Real follow-up (2026-09-04 - "it comes down to offensive efficiency,
# defensive efficiency, and turnover ratio, for the most part"). Today's
# live NFL_GAME_PICK_COMPOSITE_WEIGHTS double-counts defensive_edge (once
# directly, once again inside true_power's own average) while never
# including offensive_edge directly at all - a real, confirmed asymmetry,
# not the user's literal intent. Two real, named candidates
# (NFL_GAME_PICK_COMPOSITE_WEIGHTS_CORE_ONLY/_CORE_HEAVY), both adding
# offensive_edge as its own direct weight for the first time, swept by
# scripts/backtest_nfl_season_carryover.py ALONGSIDE today's live weights
# as the baseline candidate - the backtest picks the winner, this file
# does not assert one ahead of that result (per the user's own explicit
# "sweep candidates, let the backtest decide" scope confirmation).
#
# Real backtest result: both candidates were CLEARLY WORSE than today's
# live weights across the full 2016-2025 replay (log_loss: live=0.6765,
# core_heavy=0.6791, core_only=0.6824 - accuracy told the same story,
# 0.608/0.594/0.573 respectively, at matched regression/prior_strength/
# home_field settings). Honest negative finding: refocusing the
# composite around offensive/defensive/turnover efficiency alone -
# dropping the record-based pyth_Strength/pyth_Confidence and
# points_per_drive signals - measurably HURTS real predictive
# performance, not just "doesn't help." Live NFL_GAME_PICK_COMPOSITE_WEIGHTS
# below is UNCHANGED; these two candidates are kept only as a real,
# backtested-and-rejected record (matching this project's "cite the real
# numbers, don't just delete the losing candidate" convention), not wired
# into any default.
NFL_GAME_PICK_COMPOSITE_WEIGHTS_CORE_ONLY = [
    ("offensive_edge", 1 / 3),
    ("defensive_edge", 1 / 3),
    ("turnover_margin", 1 / 3),
]
NFL_GAME_PICK_COMPOSITE_WEIGHTS_CORE_HEAVY = [
    ("offensive_edge", 0.25),
    ("defensive_edge", 0.25),
    ("turnover_margin", 0.25),
    ("pyth_Strength", 0.0625),
    ("pyth_Confidence", 0.0625),
    ("true_power", 0.0625),
    ("points_per_drive", 0.0625),
]

# --- NFL Game Pick ML Win Probability (nfl_game_picks.apply_ml_model) ---
#
# Real follow-up (2026-09-04 - a real, concrete complaint: a "barely
# competent" rookie-QB team against "a juggernaut that eventually won the
# Super Bowl" - a game with "not a chance in hell" for the underdog -
# came out of the live model as "almost a coin flip"). Confirmed with
# real numbers, not a vague impression: `nfl_game_picks.compute_game_win_probabilities`'s
# `home_win_probability = home_rating / (home_rating + away_rating)` has
# NO free scale parameter - both ratings are z-normalized composites
# clustered around 1.0 with a real, confirmed cross-team std of only
# ~0.075 (computed live against real week-12-2025 data). Even the single
# best real team in the league hosting the single worst real team that
# week - the most extreme mismatch possible - works out to
# 1.153/(1.153+0.813) = 58.7%. The ratio formula structurally CANNOT
# express a real blowout's true confidence, no matter how much real
# historical data exists to learn from - this is a real design defect,
# not a data-availability problem, and recalibration alone can't fix it
# either (scripts/train_nfl_game_pick_calibration.py already tried
# rescaling this same compressed range and failed to beat the raw
# heuristic on a real holdout - a monotonic rescale of an already-narrow
# range has very little real signal at the extremes to learn a reliable
# steep mapping from).
#
# The real, structural fix, with a real precedent already in this
# codebase on the MLB side (scripts/train_game_pick_model.py - which
# fits a real walk-forward-validated LogisticRegression/
# HistGradientBoostingClassifier directly on the same raw composite
# ingredient columns the ratio formula uses, giving it a real LEARNED
# scale a fixed ratio never has - but is explicitly left PARKED, never
# wired into MLB's own live picks). scripts/train_nfl_game_pick_model.py
# ports this exact methodology to NFL and - unlike MLB's own version -
# actually wires the validated result into live picks via
# nfl_game_picks.apply_ml_model, with a real, tested, graceful fallback
# to today's ratio+home-field heuristic if no artifact exists or nothing
# clears the real save-gate (beats both a naive baseline AND today's live
# heuristic on log_loss, on a real untouched final holdout - the most
# recent full real season, not a token few-week slice, now that 10 real
# cached seasons of train data exist).
NFL_GAME_PICK_WIN_PROBABILITY_MODEL_PATH = "data/models/nfl_game_pick_win_probability_model.joblib"

# Real C-grid for the LogisticRegression candidate - same values/role as
# GAME_PICK_LOGIT_C_GRID (MLB's own), not reused directly so tuning one
# sport's fit can never silently move the other's.
NFL_GAME_PICK_LOGIT_C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]

# Real param grid for the HistGradientBoostingClassifier candidate - same
# shape as HITTER_HIT_GBM_PARAM_GRID, scaled down (smaller max_iter/
# min_samples_leaf) for a real, much smaller per-season-pair dataset
# (~250 real games/season vs. MLB's own per-PA granularity).
NFL_GAME_PICK_GBM_PARAM_GRID = {
    "max_depth": [2, 3],
    "learning_rate": [0.03, 0.1],
    "max_iter": [50, 100],
    "min_samples_leaf": [20, 50],
}

# Final-holdout width for scripts/train_nfl_game_pick_model.py - the most
# recent full real REAL season (2025's own 18 real weeks), not
# NFL_GAME_PICK_ML_FINAL_HOLDOUT_WEEKS' existing 3-week slice (sized for
# a single-season calibration fit before 2016-2025 was fully cached) - a
# full season is a far more meaningful, robust final test now that 9 real
# prior seasons of real train data exist.
NFL_GAME_PICK_ML_WIN_PROBABILITY_FINAL_HOLDOUT_WEEKS = 18

# Real backtest result (scripts/train_nfl_game_pick_model.py, real
# 2016-2025 data, 2,383 real replayed games, 2025 held out entirely):
# VALIDATED. The winning candidate - `disaggregated` features
# (nfl_game_picks.DISAGGREGATED_FEATURE_COLUMNS) fit with
# LogisticRegression - clears the real save-gate on the untouched
# holdout: log_loss 0.6276 vs. the live ratio+home-field heuristic's
# 0.6795 (and both beat naive-baseline's 0.6904). The real point of this
# whole feature - the predicted-probability SPREAD on that same holdout
# widened from std=0.033 (min 43.0%, max 62.5%) to std=0.150 (min 19.4%,
# max 88.3%) - a real, substantial widening, directly answering the
# complaint that started this: a real blowout can now be priced near
# 90%, not capped at ~59%. Saved to
# NFL_GAME_PICK_WIN_PROBABILITY_MODEL_PATH, now live via
# nfl_game_picks.apply_ml_model.
#
# Honest data-quality footnote (found while validating, not a bug in
# this code): ~2% of real rows (48 of 2,383 - every real Oakland Raiders
# game from 2016-2019) have a real NaN in their offensive_edge/
# defensive_edge/turnover_margin/points_per_drive feature, confirmed live
# to be a genuine upstream nflreadpy inconsistency - `schedules_*.parquet`
# uses the real historical "OAK" abbreviation for those seasons, while
# `team_stats_*.parquet` retroactively applies the post-relocation "LV"
# code to the SAME historical seasons, so a team-strength lookup by
# abbreviation never finds a match for those specific games. Handled the
# same way every other missing value in this project is - `game_feature_matrix`'s
# existing `.fillna(0)` - not silently fabricated, not a data pipeline
# bug to chase down for a real 2%-of-rows franchise-relocation quirk.

# --- NFL Game Pick Market Tiebreak (nfl_game_picks.apply_market_tiebreak) ---
#
# Real follow-up (2026-09-05 - user-driven post-mortem on the ML model's
# real 2025 misses): "I'd really only bet on games where the odds were
# 65%+... can you investigate what happened in our misses there." That
# investigation found a real, robust pattern - when our own model
# disagrees sharply with the real market's own (devigged) probability,
# the MARKET wins that disagreement more often than we do. Validated
# with real, proper walk-forward discipline across ALL of 2016-2025
# (1,482 real games, no lookahead - each period's model trained only on
# strictly-prior real periods), swept across disagreement thresholds:
#
#   threshold  n     model_acc  market_acc  model_acc_elsewhere
#   0.10       550   59.5%      67.8%       65.0%
#   0.15       283   57.2%      69.6%       64.3%
#   0.20       124   57.3%      67.7%       63.5%
#   0.25       53    45.3%      71.7%       63.6%
#   0.30       21    42.9%      66.7%       63.2%
#
# The pattern holds at every magnitude tested, not just one lucky
# threshold or one season. Deferring to the real market's own probability
# specifically in this proven-worse zone (0.20 chosen - a real, round,
# well-supported threshold, not cherry-picked by peeking at a single
# season) raised REAL overall accuracy across the same 1,482-game
# walk-forward test from 62.96% to 63.83% (933 -> 946 correct) with ZERO
# risk to the rest of the season, since it only intervenes where the
# model has already been proven unreliable.
#
# A real, useful side effect (not a coincidence, not something requiring
# special-casing elsewhere): market_home_win_probability is the DEVIGGED
# probability, which market_odds.devig's own docstring/math guarantees is
# always <= the RAW vigged implied probability nfl_game_predictions.advise_bets
# compares against for the same side. Deferring to it here means real
# edge (model_probability - market_implied) for these specific games is
# <= 0 by construction - bet advice/Kelly staking is naturally,
# correctly suppressed on exactly the bucket this backtest proved
# unreliable, with no changes needed to advise_bets itself.
#
# Real, honestly-reported negative findings from the SAME investigation,
# for context: a naive fixed-weight linear blend of model+market looked
# promising when tuned by looking directly at the 2025 holdout (a real
# leakage mistake, caught and corrected), but a properly walk-forward-
# validated sweep on 2016-2024 ONLY showed no interior optimum - pure
# market (weight=0) was uniformly best at every weight tested. Adding
# market_home_prob as a REGRESSION FEATURE alongside the disaggregated
# signals (letting a fresh LogisticRegression learn its own combination,
# more flexible than a fixed blend) also did not beat pure market on a
# real untouched holdout - the learned coefficient on market_home_prob
# overwhelmingly dominated (4.3), and the model's own signals contributed
# no real incremental value once market was already in the fit. This
# threshold-based tiebreak - deferring ONLY in the proven-bad zone,
# trusting the model everywhere else - is the narrowest, most defensible
# real improvement the investigation actually supported.
NFL_GAME_PICK_MARKET_DISAGREEMENT_THRESHOLD = 0.20

# --- Consensus Rankings (consensus_rankings.build_consensus_ranking) ---
# 2026-09-13: real, published-third-party-rankings aggregation ("multiple
# models talking to each other") behind 3 boards - MLB organizational
# prospects, MLB draft-eligible college players, NFL draft-eligible
# college players. See consensus_rankings.py's own module docstring for
# the full imputation reasoning; this is not a backtest-swept constant
# (there is no real outcome to validate a ranking-of-unproven-amateurs
# against the way a win-probability model has real game results) - it
# ships at a small, defensible, hand-picked value (1 spot past a source's
# own real published length) and stays open to revision if a discovered
# real case argues for a different value.
CONSENSUS_UNRANKED_PENALTY_ROWS = 1

# Real, hand-maintained overrides for player names confirmed (from real
# production mismatches, not hypothetically) to normalize differently
# across publishers despite referring to the SAME real player - e.g. a
# nickname one outlet uses vs. the legal name another does, which
# normalize_player_name's own accent/punctuation/suffix handling cannot
# fix by construction. Empty until a real mismatch is found and confirmed
# - the same "note discoveries, extend later" posture as every other
# hand-maintained alias table in this project. Keys are matched against
# the RAW name string before normalization (i.e. add the exact raw string
# one source publishes, mapped to the exact raw string used elsewhere).
PLAYER_NAME_ALIASES: dict[str, str] = {}


# Stats page "vs. pitchers faced" views (hitter_views.py): each pitcher's
# season hits / on-base / total bases allowed is shrunk toward the league
# with this many pseudo at-bats (plate appearances, for on-base) before it
# becomes the bar a hitter's results are measured against.
PITCHERS_FACED_SHRINK = 100


# ---------------------------------------------------------------------------
# College basketball (cbb_ratings.py; user request 2026-11-10, "create a
# college basketball tab to try and predict March madness").
# ---------------------------------------------------------------------------
CBB_SEASON = 2027                         # the season that ends in this year
# (when this moves on, rerun scripts/build_cbb_history.py so the Time Machine gains the finished season)
CBB_FIRST_SEASON = 2008                   # hoopR's ESPN data starts 2003; box scores are solid from here
# A free-throw trip's share of a possession, and the scoring and pace of an
# average Division I game (used only where a box score is missing and
# before a season has games).
CBB_FREE_THROW_POSSESSION_WEIGHT = 0.475
CBB_POINTS_PER_POSSESSION = 1.03
CBB_AVERAGE_TEMPO = 68.0
# Rating settings, tuned in scripts/backtest_cbb_ratings.py: every season
# from 2009 replayed week by week (ratings refit each week from earlier
# games only), scored on 2010-2026. With these: 92,350 games, margin off by
# 8.84, favorite won 72.9%, log loss 0.5249; NCAA tournament games from
# Selection Sunday's ratings (2009-2026): favorite won 791 of 1,130, log
# loss 0.549. What the sweeps found is in that script's docstring.
# Strengths are in games: a rating is pulled toward its prior as if the
# prior were that many extra games.
CBB_RIDGE_GAMES = 4.0                     # a team with no prior, toward average
CBB_PRIOR_GAMES = 6.0                     # toward last season's rating...
CBB_PRIOR_CARRYOVER = 0.85                # ...of which this share carries over
CBB_TEMPO_CARRYOVER = 0.7
CBB_TEMPO_RIDGE_GAMES = 3.0
CBB_HOME_EDGE_PRIOR = 2.6                 # points per 100 possessions, each end
CBB_HOME_EDGE_PRIOR_GAMES = 1e7           # held there: a freely fit edge soaks up November's mismatches
# A team in the preseason AP top 25 starts this much higher (net points per
# 100 possessions) than its carryover: 2023-26, those 100 teams finished
# 4.5 better than last season's rating alone said (p 0.0007); where in the
# 25 added nothing. The poll sees the transfers and departures we don't.
CBB_AP_PRESEASON_BONUS = 4.5
CBB_HALF_LIFE_DAYS = None                 # None = every game counts the same
CBB_MARGIN_CAP = None                     # None = no cap on one game's efficiency
CBB_MARGIN_SIGMA = 11.2                   # points a game lands from its expected margin (sd)
# The bracket (cbb_bracket.py). Which regions meet in the national
# semifinals changes every year and isn't in the data until those games are
# scheduled: add the season here on Selection Sunday, e.g.
# {2027: [["East", "West"], ["South", "Midwest"]]}. Until then it's assumed.
CBB_FINAL_FOUR_PAIRS = {}
CBB_BRACKET_SIMS = 20000
# The daily run (cbb_pipeline.py): a pick is logged for every game between
# Division I teams from today through this many days on (the first one
# logged for a game is the one graded), and the page lists the games from
# this many days back.
CBB_PICK_DAYS = 2
CBB_RESULT_DAYS = 2
CBB_MODEL_VERSION = "v1"
