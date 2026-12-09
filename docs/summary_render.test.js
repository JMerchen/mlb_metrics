// node --test docs/summary_render.test.js
const test = require("node:test")
const assert = require("node:assert/strict")
global.teamName = require("./teams.js").teamName
const {
  srPct, streakTilesHtml, btsPicksHtml, gamePicksRecordHtml, gamePickRowHtml, totalPointsText, teamEpaHtml,
  srWeather, pickBarHtml,
} = require("./summary_render.js")

const text = html => html.replace(/<[^>]+>/g, "").replace(/&middot;/g, "·").replace(/&nbsp;/g, " ").replace(/\s+/g, " ").trim()
// The card's face (what shows before it's clicked) and what opens below.
const face = html => text(html.match(/<summary>([\s\S]*)<\/summary>/)[1])
const detail = html => text(html.split("</summary>")[1])

test("teamName: nicknames per sport, unknown codes fall back", () => {
  const { teamName } = require("./teams.js")
  assert.equal(teamName("NYY", "mlb"), "Yankees")
  assert.equal(teamName("AZ", "mlb"), "Diamondbacks")
  assert.equal(teamName("ATH", "mlb"), "Athletics")
  assert.equal(teamName("ATL", "nfl"), "Falcons")
  assert.equal(teamName("ATL", "mlb"), "Braves")
  assert.equal(teamName("XYZ", "nfl"), "XYZ")
})

test("srPct: whole-number percentages", () => {
  assert.equal(srPct(0.589), "59%")
  assert.equal(srPct("0.5"), "50%")
  assert.equal(srPct(""), "-")
})

test("game row: nicknames, our number next to Vegas's", () => {
  const html = gamePickRowHtml({
    home_team: "NYY", away_team: "TB", predicted_winner: "NYY",
    predicted_probability: 0.589, market_predicted_winner_probability: 0.605, bet_units: 0,
    market_home_win_probability: 0.605,
  }, "mlb")
  assert.equal(face(html), "Rays at Yankees We say Yankees 59% · Vegas 61%")
  // Opened: each team's chance as a bar, and no weather for baseball.
  assert.equal(detail(html), "Rays 41%59% Yankees The tick is Vegas: Yankees 61%")
})

test("game row: a bet reads as a sentence, not units shorthand", () => {
  const html = gamePickRowHtml({
    home_team: "SEA", away_team: "LAC", predicted_winner: "SEA",
    predicted_probability: 0.82, market_predicted_winner_probability: "", bet_units: 1.73, bet_team: "SEA",
  }, "nfl")
  assert.equal(face(html), "Chargers at Seahawks We say Seahawks 82% No line Bet Seahawks · 1.7 units")
  assert.match(detail(html), /Before the final injury report$/)
})

test("NFL game row: outlined and labelled by the injury report; MLB rows aren't", () => {
  const after = gamePickRowHtml({
    home_team: "KC", away_team: "DEN", predicted_winner: "DEN", predicted_probability: 0.55,
    injury_report: "after", injury_note: "Patrick Mahomes (QB; Gardner Minshew starts)",
  }, "nfl")
  assert.match(after, /class="game report-after"/)
  assert.match(text(after), /After the final injury report/)
  assert.match(text(after), /Out: Patrick Mahomes \(QB; Gardner Minshew starts\)/)
  assert.match(gamePickRowHtml({ home_team: "KC", away_team: "DEN", predicted_winner: "KC" }, "nfl"), /class="game report-before"/)
  const mlb = gamePickRowHtml({ home_team: "NYY", away_team: "BOS", predicted_winner: "NYY" }, "mlb")
  assert.match(mlb, /class="game"/)
  assert.doesNotMatch(text(mlb), /injury report/)
})

test("record line while bets are paused: right N of M next to Vegas", () => {
  const line = text(gamePicksRecordHtml(
    { betting_enabled: false },
    { model_vs_market_n: 11, model_pick_accuracy: 0.4545, market_pick_accuracy: 0.5455 },
  ))
  assert.equal(line, "Right on 5 of 11 games so far (Vegas: 6 of 11). Not suggesting moneyline bets right now.")
})

test("record line while bets are on: won N of M, up or down units", () => {
  assert.equal(
    text(gamePicksRecordHtml({ betting_enabled: "True", n_bets_advised: 9, bets_won: 4, total_profit_units: 1.29 }, null)),
    "Our bets: won 4 of 9, up 1.3 units.",
  )
  assert.equal(
    text(gamePicksRecordHtml({ n_bets_advised: 9, bets_won: 2, total_profit_units: -3.4 }, null)),
    "Our bets: won 2 of 9, down 3.4 units.",
  )
  assert.equal(text(gamePicksRecordHtml({ n_bets_advised: 0 }, null)), "No bets settled yet.")
})

test("no statistician vocabulary on these panels", () => {
  const html = streakTilesHtml(
    { current_streak: 1, longest_streak: 10, day_survival_rate: 0.514, day_survival_rate_ci_low: 0.42,
      day_survival_rate_ci_high: 0.61, n_days_resolved: 105 },
    { name: "Jeremy Peña", team: "HOU", Game_Hit_Probability: 0.658 },
  ) + btsPicksHtml([{ name: "Chandler Simpson", combined_probability: 0.657, grade: "recommended" }])
  for (const jargon of ["CI", "n=", "GHP", "Approach", "Brier", "Speculative", "Recommended"]) {
    assert.ok(!text(html).includes(jargon), `"${jargon}" should not appear`)
  }
  assert.ok(text(html).includes("Astros · 66% to get a hit"))
  assert.ok(text(html).includes("1 day"))
})

test("NFL game row: predicted total next to Vegas's; nothing for MLB", () => {
  const html = gamePickRowHtml({
    home_team: "LA", away_team: "BUF", predicted_winner: "LA", predicted_probability: 0.51,
    market_predicted_winner_probability: 0.57, bet_units: 0, predicted_total: 51.37, market_total: 54.5,
  }, "nfl")
  assert.equal(face(html), "Bills at Rams We say Rams 51% · Vegas 57%")
  assert.equal(detail(html), "Bills 49%51% Rams For the RamsPlaying at homeVegas agrees: Rams 57% 🗓️Forecast comes the day before the game Total points: we say 51 · Vegas 54.5 Before the final injury report")
  assert.equal(text(totalPointsText({ predicted_total: "47.6", market_total: "" })), "Total points: we say 48")
  // With the range from the export: the range, not one number.
  assert.equal(text(totalPointsText({ predicted_total: 47.6, predicted_total_low: 39, predicted_total_high: 57, market_total: 47.5 })),
    "Total points: we say 39–57 · Vegas 47.5")
  const card = gamePickRowHtml({ home_team: "LA", away_team: "BUF", predicted_winner: "LA", predicted_probability: 0.51,
    predicted_total: 47.6, predicted_total_low: 39, predicted_total_high: 57 }, "nfl")
  assert.match(detail(card), /Total points: we say 39–57 About half of games finish inside our range\./)
  assert.equal(totalPointsText({ predicted_total: "" }), "")
  assert.equal(totalPointsText({}), "")
})

test("NFL EPA table: both teams, offense and defense with league rank; empty without ratings", () => {
  const html = teamEpaHtml({
    away_team: "SEA", home_team: "DEN",
    away_off_epa: 0.081, away_off_rank: 6, away_def_epa: -0.034, away_def_rank: 10,
    home_off_epa: "-0.02", home_off_rank: "21", home_def_epa: "0.05", home_def_rank: "28",
  }, "nfl")
  assert.equal(text(html.replace(/<\/t[dh]>/g, " ")), "EPA per play Offense Defense Seahawks +0.08 6th −0.03 10th Broncos −0.02 21st +0.05 28th")
  assert.ok(text(teamEpaHtml({ away_team: "SEA", home_team: "DEN", away_off_epa: -0.004, home_off_epa: 0.003 }, "nfl")).includes("Seahawks0.00"))
  assert.equal(teamEpaHtml({ away_team: "SEA", home_team: "DEN" }, "nfl"), "")
  assert.equal(teamEpaHtml({ away_team: "SEA", home_team: "DEN", home_off_epa: "", away_def_epa: "" }, "nfl"), "")
})

test("Beat the Streak after the regular season: final record, season over, no 'today' picks", () => {
  const { btsSeasonOver, btsSeasonOverHtml } = require("./summary_render.js")
  const summary = { current_streak: 1, longest_streak: 10, day_survival_rate: 0.52, n_days_resolved: 100,
                    season_over: "True", season_end: "2026-09-27" }
  assert.equal(btsSeasonOver(summary), true)
  assert.equal(btsSeasonOver({ season_over: "False" }), false)
  assert.equal(btsSeasonOver({}), false)
  const tiles = text(streakTilesHtml(summary, { name: "Jeremy Peña", team: "HOU", Game_Hit_Probability: 0.6 }).replace(/<\/div>/g, " "))
  assert.ok(tiles.includes("Season Over regular season ended Sep 27"))
  assert.ok(!tiles.includes("Best hitter today"))
  assert.ok(tiles.includes("at the end of the season"))
  assert.equal(text(btsSeasonOverHtml(summary)), "The regular season ended Sep 27. Beat the Streak picks return on Opening Day.")
})

test("NFL weather: a symbol and plain words, indoors, or not yet", () => {
  assert.equal(srWeather({}), null)
  assert.deepEqual(srWeather({ weather_indoor: 1, weather_temp: 30 }), { indoor: true, icon: "🏟️", label: "Indoors" })
  const wet = srWeather({ weather_indoor: 0, weather_temp: 51.4, weather_wind: 9, weather_rain: 0.8, weather_code: 63 })
  assert.equal(wet.icon, "🌧️")
  assert.equal(wet.label, "51°F, wind 9 mph, 80% chance of rain")
  assert.equal(srWeather({ weather_temp: 28, weather_wind: 6, weather_rain: 0, weather_code: 73 }).label, "28°F, wind 6 mph, snow")
  assert.equal(srWeather({ weather_temp: 60, weather_wind: 22, weather_rain: 0.1, weather_code: 3 }).icon, "💨")
  assert.equal(srWeather({ weather_temp: 70, weather_wind: 4, weather_rain: 0, weather_code: 0 }).icon, "☀️")
  const html = gamePickRowHtml({
    home_team: "TB", away_team: "ATL", predicted_winner: "TB", predicted_probability: 0.6,
    weather_indoor: 0, weather_temp: 78, weather_wind: 9, weather_rain: 0.9, weather_code: 63,
  }, "nfl")
  assert.doesNotMatch(face(html), /🌧️/)                      // the weather is in the detail, not on the row
  assert.match(detail(html), /🌧️78°F, wind 9 mph, 90% chance of rain/)
})

test("pick bar: away left, home right, our side filled, Vegas ticked", () => {
  const html = pickBarHtml({ home_team: "TB", away_team: "ATL", predicted_winner: "ATL", predicted_probability: 0.7,
    market_home_win_probability: 0.4 }, "nfl")
  assert.match(html, /pickBarAway picked" style="width:70.0%"/)
  assert.match(html, /pickBarVegas" style="left:60.0%"/)
  assert.equal(text(html), "Falcons 70%30% Buccaneers The tick is Vegas: Falcons 60%")
  assert.equal(pickBarHtml({ home_team: "TB", away_team: "ATL" }, "nfl"), "")
})

test("NFL totals: a lean when we're far from Vegas, and games outside our range marked", () => {
  const { totalLean, totalLeanBadgeHtml, totalRangeNote } = require("./summary_render.js")
  const g = { home_team: "BAL", away_team: "JAX", predicted_winner: "JAX", predicted_probability: 0.8,
    predicted_total: 44.6, predicted_total_low: 36, predicted_total_high: 54, market_total: 37.5,
    total_lean: "over", total_lean_line: 37.5 }
  assert.deepEqual(totalLean(g), { side: "over", line: 37.5, gap: 44.6 - 37.5, result: "", close: null, clv: null, weather: 0 })
  assert.equal(text(totalLeanBadgeHtml(g)), "Lean OVER 37.5")
  const html = gamePickRowHtml(g, "nfl")
  assert.match(face(html), /Lean OVER 37\.5/)
  assert.match(detail(html), /We lean over Vegas's 37\.5: our total is 7 points higher\./)
  assert.equal(text(totalLeanBadgeHtml({ ...g, total_lean_result: "loss" })), "Lean OVER 37.5 · lost")
  assert.equal(totalLean({ ...g, total_lean: "" }), null)
  assert.equal(totalRangeNote({ ...g, actual_total: 61, total_range_result: "over", total_range_miss: 7 }), "Finished 61 - 7 over our range")
  assert.equal(totalRangeNote({ ...g, actual_total: 40, total_range_result: "in", total_range_miss: 0 }), "Finished 40 - inside our range")
  assert.equal(totalRangeNote(g), "")
  // MLB cards never lean.
  assert.doesNotMatch(gamePickRowHtml({ ...g, home_team: "NYY", away_team: "BOS", predicted_winner: "NYY" }, "mlb"), /leanBadge/)
  assert.match(gamePicksRecordHtml({ betting_enabled: false, total_leans_won: 5, total_leans_lost: 3 }, null), /Over\/under leans: won <b>5 of 8<\/b>\./)
  assert.doesNotMatch(gamePicksRecordHtml({ betting_enabled: false }, null), /leans/)
})

test("NFL totals: where the line closed against our lean", () => {
  const { totalLeanCloseNote } = require("./summary_render.js")
  const g = { home_team: "ATL", away_team: "CIN", predicted_winner: "CIN", predicted_probability: 0.6,
    predicted_total: 47, market_total: 52.5, total_lean: "under", total_lean_line: 52.5 }
  assert.equal(totalLeanCloseNote(g), "")
  assert.equal(totalLeanCloseNote({ ...g, total_lean_close: 50.5, total_lean_clv: 2 }), "The line closed at 50.5 - 2 points our way")
  assert.equal(totalLeanCloseNote({ ...g, total_lean_close: 53, total_lean_clv: -0.5 }), "The line closed at 53 - 0.5 points against us")
  assert.equal(totalLeanCloseNote({ ...g, total_lean_close: 52.5, total_lean_clv: 0 }), "The line closed at 52.5 - where we got it")
  assert.match(detail(gamePickRowHtml({ ...g, total_lean_close: 50.5, total_lean_clv: 2 }, "nfl")), /The line closed at 50\.5 - 2 points our way/)
})

test("NFL totals: a lean's reason leaves the forecast's rain out of it", () => {
  const { totalLeanReason } = require("./summary_render.js")
  const g = { predicted_total: 40.4, total_lean: "under", total_lean_line: 46.5 }
  assert.equal(totalLeanReason(g), "We lean under Vegas's 46.5: our total is 6 points lower.")
  // Rain in the forecast took 1.5 off our total; the lean is measured without it.
  assert.equal(totalLeanReason({ ...g, total_lean_weather: 1.5 }),
    "We lean under Vegas's 46.5: our total is 5 points lower, leaving the rain in the forecast out of it.")
  assert.equal(totalLeanReason({ predicted_total: 46.5, total_lean: "under", total_lean_line: 46.5 }), "We lean under Vegas's 46.5.")
  assert.equal(totalLeanReason({}), "")
})

test("this week's bets: only tested bets, with the worst line and price worth taking, and the record", () => {
  const { betsPanelHtml, betWorstLine, betPriceFloor, spreadBetWorstLine, spreadBetMoneylineNote } = require("./summary_render.js")
  global.teamName = require("./teams.js").teamName
  const flat = html => html.replace(/<[^>]+>/g, " ").replace(/&middot;/g, "·").replace(/\s+/g, " ").trim()
  const summary = { total_lean_min_gap: "5.0", total_lean_backtest_won_rate: "0.586", total_lean_backtest_games: "174", total_lean_backtest_units: "21.9",
    total_lean_backtest_winning_seasons: "6", total_lean_backtest_seasons: "7", total_leans_won: "3", total_leans_lost: "1", total_lean_units: "1.73",
    total_lean_clv_n: "4", total_lean_clv_mean: "0.25" }
  const over = { status: "pending", home_team: "ARI", away_team: "LA", predicted_total: "47.55", total_lean: "over", total_lean_line: "39.5", total_lean_weather: "0" }
  const under = { status: "pending", home_team: "CLE", away_team: "HOU", predicted_total: "38.2", total_lean: "under", total_lean_line: "45.5", total_lean_weather: "1.4" }
  const held = { status: "pending", home_team: "GB", away_team: "MIN", total_lean_held: "the Packers' quarterback is questionable" }
  const played = { status: "win", home_team: "DAL", away_team: "SF", predicted_total: "50", total_lean: "over", total_lean_line: "44.5" }
  // Over: our 47.55 less the 5-point gap, down to the half point. Under: our 38.2 plus the 1.4 of rain left out, plus 5, up to the half point.
  assert.equal(betWorstLine(over, 5), 42.5)
  assert.equal(betWorstLine(under, 5), 45)
  assert.equal(betWorstLine({}, 5), null)
  // 58.6% in testing, shaded halfway to break-even (55.5%): worth -125 or better.
  assert.equal(betPriceFloor(0.586), -125)
  assert.equal(betPriceFloor(0.5), null)
  const panel = flat(betsPanelHtml([over, under, held, played], summary))
  assert.match(panel, /Over 39\.5 Rams at Cardinals We lean over Vegas's 39\.5: our total is 8 points higher\. Stake 1 unit\. Worth taking at 42\.5 or lower, at -125 or better\./)
  assert.match(panel, /Under 45\.5 Texans at Browns .*leaving the rain in the forecast out of it\. Stake 1 unit\. Worth taking at 45 or higher, at -125 or better\./)
  assert.match(panel, /Waiting on the injury report: Vikings at Packers\./)
  assert.doesNotMatch(panel, /49ers at Cowboys/)                 // already played
  assert.match(panel, /Over\/unders\. Bets like these won 58\.6% of 174 in testing \(2019–2025, at the real odds: up 21\.9 units, a winning record in 6 of 7 seasons; 52\.4% breaks even\)\. This season: 3–1, up 1\.73 units\. The line has closed 0\.3 points our way on average after we took it \(4 bets\)\./)
  assert.match(panel, /they are picks, not bets/)
  // Nothing to bet: it says so and still shows the record.
  const empty = flat(betsPanelHtml([held, { status: "pending", home_team: "KC", away_team: "DEN" }], summary))
  assert.match(empty, /No bets yet this week: no game's spread or total is far enough from ours\./)
  assert.match(empty, /Bets like these won 58\.6% of 174/)
  assert.match(flat(betsPanelHtml([played], summary)), /No games left to bet this week\./)
  assert.match(flat(betsPanelHtml([], {})), /No games left to bet this week\./)
  // Spread bets: the side the pipeline marked, why, the worst number worth taking, and their own record.
  const sideSummary = { ...summary, spread_bet_min_gap: "3.5", spread_bet_backtest_won_rate: "0.573", spread_bet_backtest_games: "848",
    spread_bet_backtest_units: "79.8", spread_bet_backtest_winning_seasons: "19", spread_bet_backtest_seasons: "25",
    spread_bet_backtest_first_season: "2002", spread_bet_backtest_last_season: "2026", spread_bet_recent_won: "35", spread_bet_recent_lost: "36",
    spread_bet_recent_seasons: "2023-26", spread_bets_won: "2", spread_bets_lost: "1", spread_bet_units: "0.82", spread_bet_clv_n: "3", spread_bet_clv_mean: "-0.5" }
  // Vegas has the Chiefs (home) by 6.5, we have them by 1.2: the Broncos +6.5, worth taking down to +5 (1.2 + 3.5 = 4.7, up to the half point).
  const dog = { status: "pending", home_team: "KC", away_team: "DEN", spread_line: "6.5", predicted_margin: "1.2", spread_side: "DEN", spread_bet: "DEN" }
  // Vegas has the Bills (away) by 1, we have the Dolphins (home) by 4: the Dolphins +1, worth taking to -0.5 (4 - 3.5).
  const homeSide = { status: "pending", home_team: "MIA", away_team: "BUF", spread_line: "-1", predicted_margin: "4", spread_side: "MIA", spread_bet: "MIA" }
  const sideHeld = { status: "pending", home_team: "SF", away_team: "SEA", spread_line: "7", predicted_margin: "1", spread_side: "SEA", spread_bet_held: "the 49ers' quarterback is questionable" }
  const closeOne = { status: "pending", home_team: "DAL", away_team: "NYG", spread_line: "3", predicted_margin: "2", spread_side: "NYG" }
  assert.equal(spreadBetWorstLine(dog, 3.5), "+5")
  assert.equal(spreadBetWorstLine(homeSide, 3.5), "−0.5")
  assert.equal(spreadBetWorstLine(closeOne, 3.5), "")
  // The moneyline note: an alternative on an underdog getting a few points, a warning on one getting more, nothing on a favorite.
  const lineSummary = { ...sideSummary, spread_bet_moneyline_max_points: "6.5", spread_bet_moneyline_bets: "309", spread_bet_moneyline_return: "0.284",
    spread_bet_moneyline_won: "0.508", spread_bet_moneyline_points_return: "0.211", spread_bet_moneyline_points_covered: "0.634",
    spread_bet_moneyline_big_bets: "254", spread_bet_moneyline_big_return: "-0.114" }
  assert.equal(spreadBetMoneylineNote(dog, lineSummary),
    "Or the moneyline: on underdogs getting 6.5 points or fewer it has returned 28% a bet against 21% with the points (309 bets like this since 2006). It wins less often, 51% of the time against 63%, and the gap between the two isn't proven, so we grade the spread.")
  const bigDog = { status: "pending", home_team: "KC", away_team: "DEN", spread_line: "10.5", predicted_margin: "6", spread_side: "DEN", spread_bet: "DEN" }
  assert.equal(spreadBetMoneylineNote(bigDog, lineSummary),
    "Take the points, not the moneyline: on underdogs getting more than 6.5, the moneyline has lost 11% a bet on bets like this (254 since 2006).")
  const favorite = { status: "pending", home_team: "KC", away_team: "DEN", spread_line: "3", predicted_margin: "7", spread_side: "KC", spread_bet: "KC" }
  assert.equal(spreadBetMoneylineNote(favorite, lineSummary), "")
  assert.equal(spreadBetMoneylineNote(dog, sideSummary), "")           // a summary without the numbers: no note
  assert.equal(spreadBetMoneylineNote(closeOne, lineSummary), "")      // not a bet: no note
  const noted = flat(betsPanelHtml([dog, bigDog, favorite], lineSummary))
  assert.match(noted, /Broncos \+6\.5 .*at -120 or better\. Or the moneyline: on underdogs getting 6\.5 points or fewer/)
  assert.match(noted, /Broncos \+10\.5 .*Take the points, not the moneyline/)
  assert.doesNotMatch(noted, /Chiefs −3 [^.]*\.[^.]*\.[^.]*\. Stake 1 unit\.[^.]*\.[^.]*\. (Or the moneyline|Take the points)/)
  const sides = flat(betsPanelHtml([dog, homeSide, sideHeld, closeOne, over], sideSummary))
  assert.match(sides, /Broncos \+6\.5 Broncos at Chiefs Vegas has Chiefs by 6\.5; we have Chiefs by 1\. That is 5\.5 points apart\. Stake 1 unit\. Worth taking at \+5 or better, at -120 or better\./)
  assert.match(sides, /Dolphins \+1 Bills at Dolphins Vegas has Bills by 1; we have Dolphins by 4\. That is 5 points apart\. Stake 1 unit\. Worth taking at −0\.5 or better, at -120 or better\./)
  assert.match(sides, /Over 39\.5 Rams at Cardinals/)
  assert.match(sides, /Waiting on the injury report: Seahawks at 49ers\./)
  assert.doesNotMatch(sides, /Giants at Cowboys/)
  assert.match(sides, /Spreads\. Sides 3\.5 or more points from the line won 57\.3% of 848 against the closing spread in testing \(2002–2026: up 79\.8 units, a winning record in 19 of 25 seasons\)\. The caution: 2023-26 went only 35–36, so treat it as a thinner edge than the over\/unders\. This season: 2–1, up 0\.82 units\. The line has closed 0\.5 points against us on average after we took it \(3 bets\)\./)
})

test("NFL card: a spread side far from the line is badged as a bet, a close one is context", () => {
  const { gamePickRowHtml, spreadNote, spreadBet } = require("./summary_render.js")
  const g = { home_team: "KC", away_team: "DEN", predicted_winner: "KC", predicted_probability: 0.6, status: "pending",
    spread_line: 6.5, predicted_margin: 1.2, spread_side: "DEN", spread_bet: "DEN" }
  assert.match(gamePickRowHtml(g, "nfl"), /Bet Broncos \+6\.5/)
  assert.match(gamePickRowHtml({ ...g, spread_bet_result: "win" }, "nfl"), /Bet Broncos \+6\.5 · won/)
  assert.match(spreadNote(g, "nfl"), /this side to be a bet/)
  const close = { ...g, spread_bet: "" }
  assert.equal(spreadBet(close, "nfl"), null)
  assert.doesNotMatch(gamePickRowHtml(close, "nfl"), /Bet Broncos/)
  assert.match(spreadNote(close, "nfl"), /context, not a bet/)
  assert.match(spreadNote({ ...close, spread_bet_held: "the Chiefs' quarterback is questionable" }, "nfl"), /waits for the injury report: the Chiefs' quarterback is questionable\./)
})

test("matchup view: this week's games in playing order, the first still to play selected, bets marked", () => {
  const { matchupOptions, weekBetsHtml, betsPanelHtml } = require("./summary_render.js")
  global.teamName = require("./teams.js").teamName
  const flat = html => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim()
  const g = (id, date, away, home, extra = {}) => ({ season: "2026", week: "11", game_id: id, date, away_team: away, home_team: home, status: "pending", ...extra })
  const picks = [
    g("mon", "2026-11-23", "CIN", "WAS"),
    g("sun2", "2026-11-22", "LV", "DEN", { spread_line: "10", predicted_margin: "13.9", spread_side: "DEN", spread_bet: "DEN", predicted_total: "46", total_lean: "over", total_lean_line: "40.5" }),
    g("sun1", "2026-11-22", "ARI", "KC", { total_lean_held: "the Chiefs' quarterback is questionable" }),
    g("thu", "2026-11-19", "IND", "HOU", { status: "win", spread_line: "12.5", predicted_margin: "8", spread_side: "IND", spread_bet: "IND" }),
    { ...g("old", "2026-11-15", "BUF", "NYJ"), week: "10", spread_bet: "BUF", spread_line: "-7", predicted_margin: "-11", spread_side: "BUF" },
  ]
  const options = matchupOptions(picks)
  assert.deepEqual(options.games.map(o => o.id), ["thu", "sun1", "sun2", "mon"])                  // last week's game is not listed
  assert.equal(options.games[0].label, "Colts at Texans · Thu Nov 19 · final")                    // played: no bet marker
  assert.equal(options.games[2].label, "Raiders at Broncos · Sun Nov 22 · bet")
  assert.equal(options.games[3].label, "Bengals at Commanders · Mon Nov 23")
  assert.equal(options.selected, "sun1")                                                          // the first still to play
  assert.equal(matchupOptions(picks.map(p => ({ ...p, status: "win" }))).selected, "mon")         // all played: the last
  assert.deepEqual(matchupOptions([]), { games: [], selected: null })
  // The buttons under the dropdown: each bet opens its game; a held one is listed apart.
  const chips = weekBetsHtml(picks)
  assert.equal(flat(chips), "Bets this week Broncos −10 Over 40.5 Raiders at Broncos Waiting on the injury report Cardinals at Chiefs")
  assert.equal((chips.match(/data-matchup="sun2"/g) || []).length, 2)
  assert.match(chips, /class="betChip held" data-matchup="sun1"/)
  assert.doesNotMatch(chips, /Colts|Bills/)                                                       // played, or another week
  assert.equal(flat(weekBetsHtml([g("a", "2026-11-22", "ARI", "KC")])), "No bets this week yet.")
  assert.equal(weekBetsHtml([{ ...g("a", "2026-11-22", "ARI", "KC"), status: "loss" }]), "")
  // One game's bets: its rows, or a line about that game rather than the week.
  const one = flat(betsPanelHtml([picks[1]], {}, { single: true }))
  assert.match(one, /Broncos −10 Raiders at Broncos .* Over 40\.5 Raiders at Broncos/)
  assert.match(flat(betsPanelHtml([picks[0]], {}, { single: true })), /No bet on this game: neither its spread nor its total is far enough from ours\./)
  assert.match(flat(betsPanelHtml([picks[2]], {}, { single: true })), /A bet here is waiting on the injury report: the Chiefs' quarterback is questionable\./)
  assert.doesNotMatch(flat(betsPanelHtml([picks[2]], {}, { single: true })), /No bet on this game/)
  assert.match(flat(betsPanelHtml([{ ...picks[0], status: "win" }], {}, { single: true })), /This game has been played\./)
})

test("matchup view: the last meetings at the same home, with Vegas's numbers and how it came out", () => {
  const { meetingInfo, pastMeetingsHtml } = require("./summary_render.js")
  global.teamName = require("./teams.js").teamName
  const flat = html => html.replace(/<[^>]+>/g, " ").replace(/&middot;/g, "·").replace(/\s+/g, " ").trim()
  const m = { game_id: "g", date: "2026-01-04", home_team: "HOU", away_team: "IND", home_score: "38", away_score: "30",
    spread_line: "9.5", total_line: "37.5", home_moneyline: "-535.0", away_moneyline: "400.0" }
  assert.deepEqual(meetingInfo(m, "nfl"), { date: "Jan 4, 2026", score: "Texans 38, Colts 30",
    vegas: "Texans −9.5 (Texans −535, Colts +400), total 37.5", result: "Colts covered, over" })
  // The road team favored and winning; a push on both numbers; a tie; no moneylines before 2006; no line at all.
  assert.deepEqual(meetingInfo({ ...m, home_score: "20", away_score: "31", spread_line: "-1", total_line: "40" }, "nfl"),
    { date: "Jan 4, 2026", score: "Colts 31, Texans 20", vegas: "Colts −1 (Texans −535, Colts +400), total 40", result: "Colts covered, over" })
  assert.equal(meetingInfo({ ...m, home_score: "24", away_score: "21", spread_line: "3", total_line: "45" }, "nfl").result, "a push on the spread, a push on the total")
  assert.equal(meetingInfo({ ...m, home_score: "20", away_score: "20", spread_line: "-7", total_line: "46" }, "nfl").score, "Texans 20, Colts 20 (tie)")
  assert.equal(meetingInfo({ ...m, home_moneyline: "", away_moneyline: "", spread_line: "0" }, "nfl").vegas, "a pick'em, total 37.5")
  assert.deepEqual(meetingInfo({ ...m, spread_line: "", total_line: "", home_moneyline: "", away_moneyline: "" }, "nfl"),
    { date: "Jan 4, 2026", score: "Texans 38, Colts 30", vegas: "", result: "" })
  const game = { game_id: "g", home_team: "HOU", away_team: "IND" }
  const html = flat(pastMeetingsHtml([m, { ...m, date: "2024-10-27", home_score: "23", away_score: "20", spread_line: "5", total_line: "45" },
    { ...m, game_id: "other" }], game, "nfl"))
  assert.equal(html, "Jan 4, 2026 Texans 38, Colts 30 Vegas: Texans −9.5 (Texans −535, Colts +400), total 37.5 · Colts covered, over "
    + "Oct 27, 2024 Texans 23, Colts 20 Vegas: Texans −5 (Texans −535, Colts +400), total 45 · Colts covered, under")
  assert.equal(flat(pastMeetingsHtml([], game, "nfl")), "The Colts haven't played at the Texans since at least 1999.")
})

test("track record: with and against Vegas also show units at the closing odds", () => {
  const { trackRecordTableHtml } = require("./summary_render.js")
  const flat = html => html.replace(/<[^>]+>/g, " ").replace(/&middot;/g, "·").replace(/\s+/g, " ").trim()
  const table = [
    { group: "confidence", label: "75%+", season_games: "23", season_right: "20", backtest_games: "305", backtest_right: "241", season_units: "", backtest_units: "" },
    { group: "vegas", label: "with", season_games: "106", season_right: "75", backtest_games: "1739", backtest_right: "1180", season_units: "2.77", backtest_units: "-62.5" },
    { group: "vegas", label: "against", season_games: "31", season_right: "17", backtest_games: "260", backtest_right: "111", season_units: "9.01", backtest_units: "-12.1" },
  ]
  const html = flat(trackRecordTableHtml(table, {}))
  // This season only: the tested numbers stay off the page, and the confidence rows are the cross tab's job.
  assert.doesNotMatch(html, /We say 75%|In testing|1,739|of 260/)
  assert.match(html, /Kind of pick This season/)
  assert.match(html, /We pick Vegas's favorite 75 of 106 71% · \+2\.8 units(?! \d)/)
  assert.match(html, /We pick against Vegas's favorite 17 of 31 55% · \+9\.0 units$/)
})

test("track record cross tab: how sure we were against Vegas's chance for the same team, our record in each cell", () => {
  const { pickCrossTab, pickCrossTabHtml } = require("./summary_render.js")
  const pick = (ours, vegas, status, season = 2026) => ({ season, status, predicted_probability: ours, market_predicted_winner_probability: vegas })
  const picks = [
    pick(0.52, 0.53, "win"), pick(0.54, 0.51, "loss"),            // both 50-55%: the shaded cell
    pick(0.53, 0.45, "win"), pick(0.58, 0.40, "loss"),            // Vegas had the other team
    pick(0.58, 0.72, "win"),                                      // we were less sure than Vegas
    pick(0.80, 0.90, "win"), pick(0.76, 0.76, "win"), pick(0.78, 0.66, "loss"),
    pick(0.62, "", "win"),                                        // no Vegas number: its row's total only
    pick(0.70, 0.70, "pending"), pick(0.70, 0.70, "not_played"),  // not finished: left out
    pick(0.55, 0.55, "win", 2025),                                // an earlier season: left out
  ]
  const tab = pickCrossTab(picks)
  assert.equal(tab.season, 2026)
  assert.deepEqual(tab.rows, ["50–55%", "55–60%", "60–65%", "65–70%", "70–75%", "75%+"])
  assert.deepEqual(tab.columns, ["Under 50%", "50–55%", "55–60%", "60–65%", "65–70%", "70–75%", "75%+"])
  assert.deepEqual(tab.cells[0][1], { won: 1, lost: 1 })
  assert.deepEqual(tab.cells[0][0], { won: 1, lost: 0 })
  assert.deepEqual(tab.cells[1][0], { won: 0, lost: 1 })
  assert.deepEqual(tab.cells[1][5], { won: 1, lost: 0 })
  assert.deepEqual(tab.cells[5][6], { won: 2, lost: 0 })
  assert.deepEqual(tab.cells[5][4], { won: 0, lost: 1 })
  assert.deepEqual(tab.rowTotals[2], { won: 1, lost: 0 })          // the pick with no Vegas number
  assert.deepEqual(tab.columnTotals[0], { won: 1, lost: 1 })
  assert.deepEqual(tab.total, { won: 6, lost: 3 })
  // Every finished pick with a Vegas number sits in exactly one cell.
  const inCells = tab.cells.flat().reduce((n, c) => n + c.won + c.lost, 0)
  assert.equal(inCells, 8)
  const html = pickCrossTabHtml(picks)
  assert.match(html, /Vegas's chance for the team we picked/)
  assert.match(html, /<th class="corner">We say<\/th><th scope="col">Under 50%<\/th>/)
  assert.match(html, /<th scope="row">50–55%<\/th><td title="right 100% of 1">1–0<\/td><td class="same" title="right 50% of 2">1–1<\/td>/)
  assert.match(html, /<th scope="row">75%\+<\/th>(<td><\/td>){4}<td title="right 0% of 1">0–1<\/td><td><\/td><td class="same" title="right 100% of 2">2–0<\/td><td class="all" title="right 67% of 3">2–1<\/td>/)
  assert.match(html, /<tr class="all"><th scope="row">All<\/th><td title="right 50% of 2">1–1<\/td>/)
  assert.match(html, /<td title="right 67% of 9">6–3<\/td><\/tr>/)
  assert.equal(pickCrossTabHtml([pick(0.6, 0.6, "pending")]), "")
  assert.equal(pickCrossTabHtml([]), "")
  assert.equal(pickCrossTab(null), null)
})

test("NFL totals: a Tuesday lean on hold for the injury report", () => {
  const g = { home_team: "KC", away_team: "DEN", predicted_winner: "KC", predicted_probability: 0.6, predicted_total: 40,
    predicted_total_low: 31, predicted_total_high: 49, market_total: 47.5,
    total_lean_held: "KC QB Patrick Mahomes (questionable on the last report)" }
  const html = gamePickRowHtml(g, "nfl")
  assert.match(face(html), /Lean on hold/)
  assert.match(detail(html), /Lean on hold until this week's injury report: KC QB Patrick Mahomes \(questionable on the last report\)\./)
})

test("record line falls back to every pick on record right after a model change", () => {
  const line = text(gamePicksRecordHtml(
    { betting_enabled: false, model_vs_market_n: 120, model_pick_accuracy: 0.65, market_pick_accuracy: 0.7 },
    { model_vs_market_n: 0 },
  ))
  assert.equal(line, "Right on 78 of 120 games so far (Vegas: 84 of 120). Not suggesting moneyline bets right now.")
})

test("NFL spread: Vegas's number, ours, and the side that puts us on", () => {
  const { spreadText, spreadInfo } = require("./summary_render.js")
  const g = { home_team: "MIN", away_team: "BUF", predicted_winner: "BUF", predicted_probability: 0.58,
    spread_line: -3.5, predicted_margin: -2.6, spread_side: "MIN" }
  assert.equal(text(spreadText(g, "nfl")), "Spread: Vegas has Bills by 3.5 · we have Bills by 2.5 (our side: Vikings +3.5)")
  assert.equal(text(spreadText({ ...g, predicted_margin: -6.1, spread_side: "BUF", spread_result: "win" }, "nfl")),
    "Spread: Vegas has Bills by 3.5 · we have Bills by 6 (our side: Bills −3.5, covered)")
  assert.equal(text(spreadText({ ...g, spread_line: 0, predicted_margin: 0.1, spread_side: "MIN" }, "nfl")),
    "Spread: Vegas has a pick'em · we have it even (our side: Vikings pick'em)")
  assert.equal(spreadInfo({ ...g, spread_line: "" }, "nfl"), null)
  assert.equal(spreadText({ home_team: "MIN", away_team: "BUF" }, "nfl"), "")
  const card = detail(gamePickRowHtml(g, "nfl"))
  assert.match(card, /Spread: Vegas has Bills by 3\.5/)
  assert.match(card, /coin flip in testing/)
  assert.doesNotMatch(gamePickRowHtml({ home_team: "NYY", away_team: "BOS", predicted_winner: "NYY", spread_line: 1, predicted_margin: 2 }, "mlb"), /Spread/)
})

test("NFL card: the case for the pick and what cuts against it", () => {
  const { pickReasons, pickReasonsHtml } = require("./summary_render.js")
  const g = { home_team: "MIN", away_team: "BUF", predicted_winner: "BUF", predicted_probability: 0.58,
    market_predicted_winner_probability: 0.62,
    away_off_rank: 1, home_off_rank: 28, away_def_rank: 23, home_def_rank: 2,
    away_qb: "Josh Allen", home_qb: "Carson Wentz", away_qb_rank: 2, home_qb_rank: 25,
    injury_out_home: "Kyler Murray (QB), Jauan Jennings (WR), Byron Murphy (CB)", injury_out_away: "" }
  const r = pickReasons(g, "nfl")
  assert.equal(r.pick, "Bills")
  assert.deepEqual(r.for, [
    "Better offense: 1st to the Vikings' 28th",
    "The Vikings are without Kyler Murray at quarterback; Carson Wentz starts",
    "Better quarterback play lately: Josh Allen ranks 2nd among this week's starters, Carson Wentz 25th",
    "The Vikings are missing 2 regulars",
    "Vegas agrees: Bills 62%",
  ])
  assert.deepEqual(r.against, ["The Vikings have the better defense: 2nd to 23rd", "Playing on the road"])
  const html = pickReasonsHtml(g, "nfl")
  assert.match(html, /For the Bills/)
  assert.match(html, /class="whyAgainst"/)
  // Close ranks aren't an edge either way; a pick against Vegas says so.
  const even = pickReasons({ home_team: "KC", away_team: "DEN", predicted_winner: "KC", home_off_rank: 10, away_off_rank: 12,
    market_predicted_winner_probability: 0.44 }, "nfl")
  assert.deepEqual(even.for, ["Playing at home"])
  assert.deepEqual(even.against, ["Vegas favors the Broncos (56%)"])
})

test("NFL card: who's out, or in doubt before the final report", () => {
  const { injuryLineHtml } = require("./summary_render.js")
  const g = { home_team: "MIN", away_team: "BUF", injury_report: "after" }
  assert.equal(text(injuryLineHtml({ ...g, injury_out_home: "Kyler Murray (QB), Jauan Jennings (WR)", injury_out_away: "Josh Palmer (WR)" }, "nfl")),
    "Out: Bills - Josh Palmer (WR) · Vikings - Kyler Murray (QB), Jauan Jennings (WR)")
  // A repriced pick from before the by-team lists keeps its one note.
  assert.equal(text(injuryLineHtml({ ...g, injury_note: "Jauan Jennings, Josh Palmer" }, "nfl")), "Out: Jauan Jennings, Josh Palmer")
  assert.equal(text(injuryLineHtml(g, "nfl")), "The final injury report took no regulars out.")
  assert.equal(text(injuryLineHtml({ home_team: "MIN", away_team: "BUF", injury_report: "before",
    starters_in_doubt: "MIN QB Kyler Murray (questionable on the last report)" }, "nfl")),
    "In doubt: MIN QB Kyler Murray (questionable on the last report)")
  assert.equal(injuryLineHtml({ home_team: "MIN", away_team: "BUF", injury_report: "before" }, "nfl"), "")
})

test("NFL card and page: the track record behind a pick", () => {
  const { trackRecordNote, trackRecordTableHtml } = require("./summary_render.js")
  const table = [
    { group: "confidence", label: "55–60%", low: "0.55", high: "0.6", season_games: "23", season_right: "16", backtest_games: "421", backtest_right: "240" },
    { group: "confidence", label: "75%+", low: "0.75", high: "1.0", season_games: "0", season_right: "0", backtest_games: "", backtest_right: "" },
    { group: "vegas", label: "with", low: "", high: "", season_games: "104", season_right: "74", backtest_games: "1650", backtest_right: "1122" },
    { group: "vegas", label: "against", low: "", high: "", season_games: "31", season_right: "17", backtest_games: "310", backtest_right: "136" },
  ]
  const g = { home_team: "MIN", away_team: "BUF", predicted_winner: "BUF", predicted_probability: 0.58, market_predicted_winner_probability: 0.62 }
  assert.equal(trackRecordNote(g, table), "Picks this sure (55–60%) have been right 57% of the time in testing (421 games), 16 of 23 this season.")
  assert.equal(trackRecordNote({ ...g, market_predicted_winner_probability: 0.45 }, table),
    "Picks this sure (55–60%) have been right 57% of the time in testing (421 games), 16 of 23 this season."
    + " This one goes against Vegas's favorite; those picks have been right 44% of the time in testing (310 games), 17 of 31 this season.")
  assert.equal(trackRecordNote({ ...g, predicted_probability: 0.9 }, table), "")   // a band with no games yet
  assert.equal(trackRecordNote(g, []), "")
  assert.match(detail(gamePickRowHtml(g, "nfl", { confidence: table })), /Picks this sure \(55–60%\)/)
  const html = text(trackRecordTableHtml(table, { total_leans_won: 5, total_leans_lost: 3, total_lean_backtest_games: 237,
    total_lean_backtest_won_rate: 0.62, spread_sides_won: 0, spread_sides_lost: 0, spread_backtest_games: 1923, spread_backtest_won_rate: 0.5 }))
  assert.doesNotMatch(html, /We say 55–60%|of 421|of 310|of 237|1,923/)
  assert.match(html, /We pick against Vegas's favorite17 of 31 55%/)
  assert.match(html, /Over\/under leans5 of 8 63%/)
  assert.doesNotMatch(html, /Our side of the spread|Spread bets/)            // nothing graded yet: no row
  assert.match(text(trackRecordTableHtml(table, { spread_bets_won: 2, spread_bets_lost: 1, spread_bet_min_gap: 3.5, spread_sides_won: 70, spread_sides_lost: 66 })),
    /Spread bets \(3\.5\+ points from the line\)2 of 3 67%Our side of the spread, every game70 of 136 51%/)
  assert.equal(trackRecordTableHtml([], {}), "")
})

test("a game row is columns: a dot for the injury report, our figure, Vegas's or 'No line', and a tint for a bet", () => {
  const row = gamePickRowHtml({ home_team: "SF", away_team: "LA", predicted_winner: "SF", predicted_probability: 0.66,
    market_predicted_winner_probability: 0.69, injury_report: "after" }, "nfl")
  assert.match(row, /class="game report-after"/)
  assert.match(row, /reportDot" title="Repriced after the final injury report"/)
  assert.match(row, /<b class="probFig">66%<\/b>/)
  assert.equal(face(row), "Rams at 49ers We say 49ers 66% · Vegas 69%")       // a screen reader still gets the words
  assert.doesNotMatch(row, /hasBet|wxPeek/)
  const noLine = gamePickRowHtml({ home_team: "SEA", away_team: "NYG", predicted_winner: "SEA", predicted_probability: 0.72 }, "nfl")
  assert.equal(face(noLine), "Giants at Seahawks We say Seahawks 72% No line")
  const bet = gamePickRowHtml({ home_team: "SEA", away_team: "LAC", predicted_winner: "SEA", predicted_probability: 0.82,
    bet_units: 1.7, bet_team: "SEA" }, "nfl")
  assert.match(bet, /class="game report-before hasBet"/)
  // The list leads with the column headings.
  const { gamePicksListHtml } = require("./summary_render.js")
  assert.match(gamePicksListHtml([{ home_team: "SEA", away_team: "NYG", predicted_winner: "SEA", predicted_probability: 0.72 }], "nfl"),
    /^<div class="gameListHead" aria-hidden="true"><span>Game<\/span><span>We say<\/span><span>Vegas<\/span>/)
})
