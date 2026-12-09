// node --test docs/nfl_playoffs.test.js
const test = require("node:test")
const assert = require("node:assert/strict")
const { poPct, poRecord, poOrdinal, poOrder, poOpenQuestion, poFinishHtml, poIfText, poGuideHtml, poTeamBodyHtml, poListHtml, poTodayHtml } = require("./nfl_playoffs.js")

// (Only real tags are stripped: "<1%" is text.)
const text = html => html.replace(/<\/?[a-zA-Z][^>]*>/g, " ").replace(/&middot;/g, "·").replace(/&amp;/g, "&").replace(/\s+/g, " ").trim()
const NAMES = code => ({ SEA: "Seahawks", NYG: "Giants", LA: "Rams", SF: "49ers", BUF: "Bills", NE: "Patriots", DAL: "Cowboys", WAS: "Commanders" }[code] || code)
const team = (code, conference, division, record, chances) => ({ team: code, conference, division, wins: record[0], losses: record[1], ties: record[2] || 0,
  projected_wins: 9, playoffs: 0, division_title: 0, top_seed: 0, super_bowl: 0, seeds: [0, 0, 0, 0, 0, 0, 0], first_pick: 0, top5_pick: 0, projected_pick: null, ...chances })
const DATA = {
  season: 2026, week: 14, sims: 20000, games_left: 79, playoff_teams: 7,
  teams: [
    team("SEA", "NFC", "NFC West", [7, 5], { playoffs: 0.4881, division_title: 0.0003, super_bowl: 0.033, seeds: [0, 0.0003, 0, 0, 0.0338, 0.1542, 0.2998], projected_pick: 17 }),
    team("SF", "NFC", "NFC West", [11, 1], { playoffs: 1, division_title: 0.9968, top_seed: 0.8012, super_bowl: 0.18, seeds: [0.8012, 0.195, 0.0006, 0, 0.0009, 0.0016, 0.0006] }),
    team("NYG", "NFC", "NFC East", [7, 4, 1], { playoffs: 0.8368, division_title: 0.8336, super_bowl: 0.014, seeds: [0, 0.01, 0.4, 0.42, 0, 0.003, 0.004] }),
    team("DAL", "NFC", "NFC East", [5, 8], { playoffs: 0.0296, division_title: 0.0294, seeds: [0, 0, 0.0088, 0.0206, 0, 0, 0.0003], top5_pick: 0.071, projected_pick: 9.8 }),
    team("BUF", "AFC", "AFC East", [10, 2], { playoffs: 0.9996, division_title: 0.98, top_seed: 0.6175, super_bowl: 0.175, seeds: [0.6175, 0.3, 0.06, 0.003, 0.01, 0.005, 0.001] }),
  ],
  games: [
    { game_id: "g1", home: "SEA", away: "NYG", home_win_probability: 0.72, swing: 0.74, teams: [
      { team: "SEA", playoffs: [0.5485, 0.3324] }, { team: "NYG", playoffs: [0.7961, 0.9419], division: [0.7934, 0.9374] },
      { team: "DAL", playoffs: [0.0351, 0.0155], division: [0.035, 0.0151], top5: [0.07, 0.074] }, { team: "SF", top_seed: [0.8, 0.805] } ] },
    { game_id: "g2", home: "SF", away: "LA", home_win_probability: 0.66, swing: 0.65, teams: [
      { team: "LA", playoffs: [0.2839, 0.582] }, { team: "SEA", playoffs: [0.5383, 0.3888] }, { team: "SF", playoffs: [1, 1], top_seed: [0.9, 0.61] } ] },
    { game_id: "g3", home: "WAS", away: "DAL", home_win_probability: 0.6, swing: 0.2, teams: [
      { team: "DAL", playoffs: [0.004, 0.068], division: [0.004, 0.067], top5: [0.11, 0.012] }, { team: "NYG", playoffs: [0.81, 0.87] } ] },
  ],
}
const bySide = code => DATA.teams.find(t => t.team === code)

test("a chance is a whole percent, and the ends admit a simulation cannot be sure", () => {
  assert.equal(poPct(0.4881), "49%")
  assert.equal(poPct(0.0001), "<1%")
  assert.equal(poPct(0.9999), ">99%")
  assert.equal(poPct(1), ">99%")                      // in every simulated season is still not "clinched"
  assert.equal(poPct(0), "<1%")
  assert.equal(poPct(1, true), "100%")                // once the season is over it is
  assert.equal(poPct(0, true), "0%")
  assert.equal(poPct("x"), "-")
  assert.equal(poRecord({ wins: 7, losses: 4, ties: 1 }), "7-4-1")
  assert.deepEqual([1, 2, 3, 4, 11, 12, 13, 21, 22].map(poOrdinal), ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd"])
})

test("teams are listed by playoff chance, then by how far they might go", () => {
  assert.deepEqual(poOrder(DATA.teams).map(t => t.team), ["SF", "BUF", "NYG", "SEA", "DAL"])
  const html = poListHtml(DATA, { name: NAMES })
  assert.deepEqual([...html.matchAll(/data-po-team="([A-Z]+)"/g)].map(m => m[1]), ["SF", "BUF", "NYG", "SEA", "DAL"])
  assert.ok(text(html).startsWith("Team Playoffs Division Top seed Title"))
  assert.ok(text(html).includes("3 Giants 7-4-1 · NFC East Playoffs 84% Division 83% Top seed <1% Title 1%"))
  assert.doesNotMatch(html, /<details[^>]* open/)                                      // everything starts closed
  const nfc = poListHtml(DATA, { name: NAMES, conference: "NFC", open: { SEA: "playoffs" } })
  assert.deepEqual([...nfc.matchAll(/data-po-team="([A-Z]+)"/g)].map(m => m[1]), ["SF", "NYG", "SEA", "DAL"])
  assert.match(nfc, /data-po-team="SEA" open/)                                         // and a team stays open across a redraw
  assert.equal(poListHtml({ teams: [] }), "")
})

test("a team's guide opens on the question still most in doubt for it", () => {
  assert.equal(poOpenQuestion(bySide("SEA")), "playoffs")                              // 49% to get in
  assert.equal(poOpenQuestion(bySide("SF")), "top_seed")                               // safely in: its seed
  assert.equal(poOpenQuestion(bySide("DAL")), "top5")                                  // all but out: its pick
  assert.equal(poOpenQuestion(bySide("NYG")), "division")
})

test("where a team could finish: each seed it has a real chance at, and its pick if it misses", () => {
  assert.equal(text(poFinishHtml(bySide("SF"))), "80% 1st seed 20% 2nd seed")
  assert.equal(text(poFinishHtml(bySide("SEA"))), "3% 5th seed 15% 6th seed 30% 7th seed 51% miss the playoffs")
  const dallas = text(poFinishHtml(bySide("DAL")))
  assert.ok(dallas.startsWith("1% 3rd seed 2% 4th seed 97% miss the playoffs"))
  assert.ok(dallas.includes("If it misses: <1% first pick, 7% a top-five pick, about the 10th pick on average."))
  assert.ok(!text(poFinishHtml(bySide("SF"))).includes("If it misses"))
})

test("the rooting guide: its own game first, then each game by how much it moves the team", () => {
  const game = DATA.games[0]
  assert.equal(poIfText("SEA", game, true, NAMES), "with a win")
  assert.equal(poIfText("NYG", game, true, NAMES), "with a loss")
  assert.equal(poIfText("DAL", game, false, NAMES), "if the Giants win")
  const seattle = text(poGuideHtml(DATA, "SEA", "playoffs", NAMES))
  assert.equal(seattle, "Giants at Seahawks Its own game 55% with a win, 33% with a loss Rams at 49ers Root for the 49ers 54% if the 49ers win, 39% if the Rams win The other game moves it by less than a point.")
  // Dallas's playoff chance: its own game, then the Seahawks beating the Giants.
  const dallas = text(poGuideHtml(DATA, "DAL", "playoffs", NAMES))
  assert.ok(dallas.startsWith("Cowboys at Commanders Its own game 7% with a win, <1% with a loss Giants at Seahawks Root for the Seahawks 4% if the Seahawks win, 2% if the Giants win"))
  // Its draft pick: said as what happens, not who to cheer; a game that moves it under a point is left out.
  const pick = text(poGuideHtml(DATA, "DAL", "top5", NAMES))
  assert.equal(pick, "Cowboys at Commanders Its own game 11% with a loss, 1% with a win The other 2 games move it by less than a point.")
  // A team safely in is asked about its seed.
  assert.ok(text(poGuideHtml(DATA, "SF", "top_seed", NAMES)).startsWith("Rams at 49ers Its own game 90% with a win, 61% with a loss"))
  assert.equal(text(poGuideHtml(DATA, "BUF", "playoffs", NAMES)), "No game this week moves its chance to make the playoffs by a point.")
  // The bar runs from the lower chance to the higher.
  assert.match(poGuideHtml(DATA, "SEA", "playoffs", NAMES), /poSwingSpan" style="left:33.2%;width:21.6%"/)
})

test("an opened team: where it could finish, the questions with its chance of each, and one guide", () => {
  const html = poTeamBodyHtml(DATA, bySide("DAL"), undefined, NAMES)
  assert.ok(text(html).includes("This week, for the Cowboys to pick in the top five"))
  assert.match(html, /class="tabButton active" data-po-question="top5">Top-five pick <span>7%<\/span>/)
  assert.match(html, /data-po-question="playoffs">Make the playoffs <span>3%<\/span>/)
  const asked = poTeamBodyHtml(DATA, bySide("DAL"), "playoffs", NAMES)
  assert.ok(text(asked).includes("This week, for the Cowboys to make the playoffs"))
  assert.match(asked, /class="tabButton active" data-po-question="playoffs"/)
  // With the season over there is no guide, only how it finished.
  assert.ok(!text(poTeamBodyHtml({ ...DATA, games: [], games_left: 0 }, bySide("SF"), undefined, NAMES)).includes("This week"))
})

test("Today's list: one line a game, the team with the most at stake", () => {
  const html = poTodayHtml(DATA, { name: NAMES, limit: 2 })
  assert.equal(text(html), "Giants at Seahawks Seahawks make the playoffs 55% with a win, 33% with a loss Rams at 49ers Rams make the playoffs 58% with a win, 28% with a loss")
  assert.equal(poTodayHtml({ games: [] }), "")
})
