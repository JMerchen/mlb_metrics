// node --test docs/nfl_playoffs.test.js
const test = require("node:test")
const assert = require("node:assert/strict")
const { poPct, poRecord, poSort, poOddsHtml, poIfText, poStakesHtml, poTodayHtml } = require("./nfl_playoffs.js")

const text = html => html.replace(/<[^>]+>/g, " ").replace(/&middot;/g, "·").replace(/&amp;/g, "&").replace(/\s+/g, " ").trim()
const NAMES = code => ({ SEA: "Seahawks", NYG: "Giants", LA: "Rams", SF: "49ers", BUF: "Bills", NE: "Patriots" }[code] || code)
const DATA = {
  season: 2026, week: 14, sims: 20000,
  teams: [
    { team: "SF", division: "NFC West", conference: "NFC", wins: 11, losses: 1, ties: 0, projected_wins: 14.8, playoffs: 1, division_title: 0.9974, top_seed: 0.8253, conference_title: 0.389, super_bowl: 0.2169 },
    { team: "SEA", division: "NFC West", conference: "NFC", wins: 7, losses: 5, ties: 0, projected_wins: 10.1, playoffs: 0.4988, division_title: 0.0001, top_seed: 0, conference_title: 0.049, super_bowl: 0.026 },
    { team: "NYG", division: "NFC East", conference: "NFC", wins: 7, losses: 4, ties: 1, projected_wins: 9.8, playoffs: 0.8534, division_title: 0.8504, top_seed: 0, conference_title: 0.027, super_bowl: 0.0077 },
    { team: "BUF", division: "AFC East", conference: "AFC", wins: 10, losses: 2, ties: 0, projected_wins: 13.5, playoffs: 0.9999, division_title: 0.9827, top_seed: 0.62, conference_title: 0.394, super_bowl: 0.2125 },
  ],
  games: [
    { game_id: "g1", home: "SEA", away: "NYG", home_win_probability: 0.72, swing: 0.9, teams: [
      { team: "SEA", with_home_win: 0.577, with_away_win: 0.297 }, { team: "NYG", with_home_win: 0.8127, with_away_win: 0.9583 },
      { team: "LA", with_home_win: 0.3447, with_away_win: 0.4779 }, { team: "SF", with_home_win: 1, with_away_win: 1 } ] },
    { game_id: "g2", home: "BUF", away: "NE", home_win_probability: 0.8, swing: 0.1, teams: [
      { team: "NE", with_home_win: 0.7, with_away_win: 0.72 }, { team: "BUF", with_home_win: 1, with_away_win: 0.9995 } ] },
  ],
}

test("a chance is a whole percent, and the ends admit a simulation cannot be sure", () => {
  assert.equal(poPct(0.4988), "50%")
  assert.equal(poPct(0.0001), "<1%")
  assert.equal(poPct(0.9999), ">99%")
  assert.equal(poPct(1), ">99%")                      // in every simulated season is still not "clinched"
  assert.equal(poPct(0), "<1%")
  assert.equal(poPct(1, true), "100%")                // once the season is over it is
  assert.equal(poPct(0, true), "0%")
  assert.equal(poPct("x"), "-")
  assert.equal(poRecord({ wins: 7, losses: 4, ties: 1 }), "7-4-1")
  assert.equal(poRecord({ wins: 11, losses: 1, ties: 0 }), "11-1")
})

test("the table lists teams by playoff chance, can be cut to a conference and sorted", () => {
  const html = poOddsHtml(DATA, { name: NAMES })
  assert.ok(text(html).startsWith("Team Projected wins Wins Make the playoffs Playoffs ▼"))
  assert.deepEqual([...html.matchAll(/<b> ([^<]+)<\/b><small>/g)].map(m => m[1]), ["49ers", "Bills", "Giants", "Seahawks"])
  assert.match(html, /<small>7-4-1 &middot; NFC East<\/small>/)
  assert.match(html, /cellBar" style="--v:0.499"><\/span><b>50%<\/b>/)                // the bar is the chance itself
  assert.match(html, /<td class="num deep-only">14.8<\/td>/)                           // projected wins: Deep dive's
  const nfc = poOddsHtml(DATA, { name: NAMES, conference: "NFC", sort: "division_title" })
  assert.deepEqual([...nfc.matchAll(/<b> ([^<]+)<\/b><small>/g)].map(m => m[1]), ["49ers", "Giants", "Seahawks"])
  assert.equal(poSort(DATA.teams.map(t => ({ ...t, name: NAMES(t.team) })), "team", 1)[0].team, "SF")
  assert.equal(poOddsHtml({ teams: [] }), "")
})

test("a game's stakes: each team's chance either way, in words that fit who it is", () => {
  const game = DATA.games[0]
  assert.equal(poIfText("SEA", game, true, NAMES), "with a win")
  assert.equal(poIfText("NYG", game, true, NAMES), "with a loss")
  assert.equal(poIfText("LA", game, false, NAMES), "if the Giants win")
  const html = poStakesHtml(DATA, { name: NAMES })
  const shown = text(html)
  assert.ok(shown.includes("Giants at Seahawks We say Seahawks 72%"))
  assert.ok(shown.includes("Seahawks 58% with a win, 30% with a loss"))
  assert.ok(shown.includes("Giants 96% with a win, 81% with a loss"))
  assert.ok(shown.includes("Rams 48% if the Giants win, 34% if the Seahawks win"))
  assert.ok(!shown.includes("49ers"))                                             // nothing at stake for them
  assert.ok(!shown.includes("Patriots at Bills"))                                      // a game that moves nobody 3 points is left out
  // The bar runs from the lower chance to the higher.
  assert.match(html, /poSwingSpan" style="left:29.7%;width:28.0%"/)
  assert.equal(poStakesHtml({ games: [] }), "")
  assert.ok(text(poStakesHtml({ games: [DATA.games[1]] }, { name: NAMES })).startsWith("No game this week"))
})

test("Today's list: one line a game, the team with the most at stake", () => {
  const html = poTodayHtml(DATA, { name: NAMES, limit: 3 })
  assert.equal(text(html), "Giants at Seahawks Seahawks make the playoffs 58% with a win, 30% with a loss")
  assert.equal(poTodayHtml({ games: [] }), "")
})
