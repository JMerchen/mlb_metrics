// node --test docs/mlb_projections.test.js
const test = require("node:test")
const assert = require("node:assert/strict")
const { mpPct, mpAt, mpSort, mpWinsHtml, mpTableHtml, mpSummaryHtml } = require("./mlb_projections.js")

const text = html => html.replace(/<[^>]+>/g, " ").replace(/&middot;/g, "·").replace(/&ndash;/g, "–").replace(/\s+/g, " ").trim()
const NAMES = code => ({ MIL: "Brewers", LAD: "Dodgers", NYY: "Yankees", COL: "Rockies" }[code] || code)
const DATA = {
  season: 2027, sims: 20000,
  teams: [
    { team: "LAD", division: "NL West", league: "NL", projected_wins: 94.2, wins_low: 81, wins_high: 107, playoffs: 0.8328, division_title: 0.625, bye: 0.4731, pennant: 0.219, world_series: 0.1298, last_wins: 100, last_losses: 62 },
    { team: "MIL", division: "NL Central", league: "NL", projected_wins: 94.4, wins_low: 81, wins_high: 107, playoffs: 0.8283, division_title: 0.5389, bye: 0.447, pennant: 0.2158, world_series: 0.1325, last_wins: 103, last_losses: 59 },
    { team: "NYY", division: "AL East", league: "AL", projected_wins: 90.3, wins_low: 77, wins_high: 103, playoffs: 0.7587, division_title: 0.4027, bye: 0.3595, pennant: 0.1902, world_series: 0.0979, last_wins: 93, last_losses: 68 },
    { team: "COL", division: "NL West", league: "NL", projected_wins: 66.4, wins_low: 54, wins_high: 79, playoffs: 0.0373, division_title: 0.0077, bye: 0.003, pennant: 0.0018, world_series: 0.0008, last_wins: 58, last_losses: 104 },
  ],
}

test("a chance is a whole percent with honest ends, and wins sit on a 50-to-110 scale", () => {
  assert.equal(mpPct(0.8328), "83%")
  assert.equal(mpPct(0.0008), "<1%")
  assert.equal(mpPct(1), ">99%")
  assert.equal(mpPct(undefined), "-")
  assert.equal(mpAt(50), 0)
  assert.equal(mpAt(80), 50)
  assert.equal(mpAt(130), 100)
})

test("a team's wins: the figure, the range, and a bar from one end of it to the other", () => {
  const html = mpWinsHtml(DATA.teams[3])
  assert.equal(text(html), "66 54–79")
  assert.match(html, /aria-label="66 wins; 8 seasons in 10 between 54 and 79"/)
  assert.match(html, /mpRangeSpan" style="left:6.7%;width:41.7%"/)                     // 54 to 79 on the scale
  assert.match(html, /mpRangeDot" style="left:27.3%"/)
})

test("the table ranks by projected wins, can be cut to a league and sorted", () => {
  const html = mpTableHtml(DATA, { name: NAMES })
  assert.deepEqual([...html.matchAll(/<b> ([^<]+)<\/b><small>/g)].map(m => m[1]), ["Brewers", "Dodgers", "Yankees", "Rockies"])
  assert.match(html, /<small>103-59 last year &middot; NL Central<\/small>/)
  assert.ok(text(html).includes("Brewers 103-59 last year · NL Central 94 81–107 83% 54% 45% 22% 13%"))
  assert.match(html, /<th class="num deep-only"><button class="sortHead" data-mp-sort="bye"/)   // the bye and the pennant are Deep dive's
  const al = mpTableHtml(DATA, { name: NAMES, league: "AL" })
  assert.deepEqual([...al.matchAll(/<b> ([^<]+)<\/b><small>/g)].map(m => m[1]), ["Yankees"])
  assert.equal(mpSort(DATA.teams.map(t => ({ ...t, name: NAMES(t.team) })), "world_series", -1)[0].team, "MIL")
  assert.equal(mpSort(DATA.teams.map(t => ({ ...t, name: NAMES(t.team) })), "team", 1)[0].team, "MIL")
  assert.equal(mpTableHtml({ teams: [] }), "")
})

test("the line above the table names the season and the favorites", () => {
  assert.equal(text(mpSummaryHtml(DATA, NAMES)), "The 2027 season played out 20,000 times from the last three seasons' results. Likeliest champions: Brewers 13%, Dodgers 13%, Yankees 10%.")
  assert.equal(mpSummaryHtml({ teams: [] }), "")
})
