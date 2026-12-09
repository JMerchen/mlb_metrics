// node --test docs/nfl_form.test.js
const test = require("node:test")
const assert = require("node:assert/strict")
const { nfPer100, nfTrendWord, nfFirstSeason, nfSteps, nfChanges, nfScale, nfChartSvg, nfChangesHtml, nfHeadlineHtml, nfSparkSvg, nfTableHtml } = require("./nfl_form.js")

const text = html => html.replace(/<\/?[a-zA-Z][^>]*>/g, " ").replace(/\s+/g, " ").trim()
const NAMES = code => ({ KC: "Chiefs", DEN: "Broncos", LV: "Raiders" }[code] || code)
// [season, week, day, opponent, at home, net that day, rating after]
const DATA = {
  first_season: 2024, season: 2026, through_week: 2, season_keep: 0.5, trend_games: 6,
  teams: [
    { team: "KC", rank: 1, rating: 0.13, trend: 0.08, trend_score: 96, season_change: 0.07, games: [
      [2024, 1, "2024-09-08", "DEN", 1, 0.2, 0.02], [2024, 2, "2024-09-15", "LV", 0, 0.3, 0.04],
      [2025, 1, "2025-09-07", "LV", 1, 0.5, 0.06], [2025, 2, "2025-10-05", "DEN", 0, 0.9, 0.12],
      [2026, 1, "2026-09-13", "DEN", 1, 0.6, 0.1], [2026, 2, "2026-10-04", "LV", 0, 0.5, 0.13] ] },
    { team: "DEN", rank: 2, rating: 0.01, trend: -0.01, trend_score: 42, season_change: -0.02, games: [
      [2024, 1, "2024-09-08", "KC", 0, -0.2, -0.02], [2025, 2, "2025-10-05", "KC", 1, -0.9, -0.05], [2026, 1, "2026-09-13", "KC", 0, -0.6, 0.01] ] },
    { team: "LV", rank: 3, rating: -0.14, trend: -0.09, trend_score: 4, season_change: -0.03, games: [
      [2024, 2, "2024-09-15", "KC", 1, -0.3, -0.02], [2025, 1, "2025-09-07", "KC", 0, -0.5, -0.11], [2026, 2, "2026-10-04", "KC", 1, -0.5, -0.14] ] },
  ],
}
const chiefs = DATA.teams[0]

test("a rating reads as points per 100 plays, and a trend score gets a word", () => {
  assert.equal(nfPer100(0.1263), "+12.6")
  assert.equal(nfPer100(-0.118), "−11.8")
  assert.equal(nfPer100(0.0001), "0.0")
  assert.equal(nfPer100(0.1, 0), "+10")
  assert.equal(nfPer100("x"), "-")
  assert.deepEqual([96, 70, 50, 30, 4].map(nfTrendWord), ["Rising fast", "Rising", "Steady", "Falling", "Falling fast"])
})

test("each game's change starts from the last rating, halved across an offseason", () => {
  const steps = nfSteps(DATA, chiefs)
  assert.deepEqual(steps.map(g => +g.start.toFixed(3)), [0, 0.02, 0.02, 0.06, 0.06, 0.1])     // 0.04 -> 0.02 and 0.12 -> 0.06 over the winters
  assert.deepEqual(steps.map(g => +g.change.toFixed(3)), [0.02, 0.02, 0.04, 0.06, 0.04, 0.03])
  assert.equal(nfFirstSeason(DATA, "all"), 2024)
  assert.equal(nfFirstSeason(DATA, "two"), 2025)
  assert.equal(nfFirstSeason(DATA, "season"), 2026)
})

test("change by season, or by month of this season, leaves the offseason pull out", () => {
  assert.deepEqual(nfChanges(DATA, chiefs, "all").map(r => [r.label, +r.change.toFixed(3)]), [["2024", 0.04], ["2025", 0.1], ["2026", 0.07]])
  assert.deepEqual(nfChanges(DATA, chiefs, "two").map(r => r.label), ["2025", "2026"])
  assert.deepEqual(nfChanges(DATA, chiefs, "season").map(r => [r.label, +r.change.toFixed(3)]), [["Sep", 0.04], ["Oct", 0.03]])
  assert.equal(text(nfChangesHtml(DATA, "KC", "all")), "2024 +4.0 2025 +10.0 2026 +7.0")
  assert.match(nfChangesHtml(DATA, "LV", "all"), /cellDiv neg/)
  assert.equal(nfChangesHtml(DATA, "XX", "all"), "")
})

test("the scale is round steps either side of zero", () => {
  assert.deepEqual(nfScale(-0.14, 0.13).ticks, [-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15])
  assert.deepEqual(nfScale(-0.03, 0.04).ticks, [-0.05, -0.025, 0, 0.025, 0.05])
  assert.equal(nfScale(-0.31, 0.2).top, 0.4)
})

test("the chart: the team's line, the others in grey, a dashed drop each offseason, a strip to hover each game", () => {
  const svg = nfChartSvg(DATA, "KC", "all", { width: 900, name: NAMES })
  assert.equal((svg.match(/class="nfLine"/g) || []).length, 3)                          // one piece a season
  assert.equal((svg.match(/class="nfDrop"/g) || []).length, 2)                          // two winters
  assert.equal((svg.match(/class="nfOther"/g) || []).length, 6)                         // two other teams, three seasons each
  assert.equal((svg.match(/class="nfHit"/g) || []).length, 6)
  assert.match(svg, /data-tip="Oct 5, 2025, at Broncos: \+90\.0 that day, rating \+6\.0 to \+12\.0"/)
  assert.match(svg, /aria-label="Chiefs: rating \+13\.0 points per 100 plays against an average team after Oct 4, 2026; 0\.0 at the start of the period shown"/)
  assert.ok(text(svg).includes("2024") && text(svg).includes("2026") && text(svg).endsWith("2026"))
  assert.match(svg, /class="nfEnd"[^>]*>\+13\.0</)
  // This season only: months along the bottom, a dot a game, no winter in it.
  const season = nfChartSvg(DATA, "KC", "season", { width: 360, name: NAMES })
  assert.equal((season.match(/class="nfDrop"/g) || []).length, 0)
  assert.equal((season.match(/class="nfDot"/g) || []).length, 3)                        // two games and the end label's
  assert.ok(text(season).includes("Sep") && text(season).includes("Oct"))
  assert.match(season, /viewBox="0 0 360 240"/)
  assert.equal(nfChartSvg(DATA, "XX", "all"), "")
})

test("the sentence above the chart and the table of every team", () => {
  assert.equal(text(nfHeadlineHtml(DATA, "KC", NAMES)), "Chiefs : +13.0 points per 100 plays against an average team, 1st of 3. Trend score 96 of 100 (rising fast): +8.0 over its last 6 games.")
  const html = nfTableHtml(DATA, { name: NAMES, selected: "DEN" })
  assert.deepEqual([...html.matchAll(/data-nf-team="([A-Z]+)"/g)].map(m => m[1]), ["KC", "DEN", "LV"])
  assert.match(html, /<tr class="nfRow nfPicked" data-nf-team="DEN"/)
  assert.ok(text(html).includes("1 Chiefs +13.0 96 Rising fast +8.0 +7.0"))
  assert.ok(text(html).includes("3 Raiders −14.0 4 Falling fast −9.0 −3.0"))
  const byTrend = nfTableHtml(DATA, { name: NAMES, sort: "trend_score", dir: 1 })
  assert.deepEqual([...byTrend.matchAll(/data-nf-team="([A-Z]+)"/g)].map(m => m[1]), ["LV", "DEN", "KC"])
  assert.match(nfSparkSvg(DATA, chiefs), /<polyline points="2\.0,18\.0 /)                   // starts low, at the season's opening rating
  assert.equal(nfSparkSvg(DATA, DATA.teams[1]), "")                                      // one game is not a line
  assert.equal(nfTableHtml({ teams: [] }), "")
})
