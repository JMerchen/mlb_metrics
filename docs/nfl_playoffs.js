// NFL playoff odds (docs/data/nfl_playoff_odds.json, built by
// scripts/build_nfl_playoff_odds.py from src/mlb_metrics/nfl_playoffs.py).
// The Playoffs tab is one list of teams in order of their chances; a team
// opens into where it could finish (its seed, or its draft slot) and its
// rooting guide - this week's games, each with what a win by either side
// does to the team's chances (2026-12-09, user request: "a collapsed list
// of the teams in their respective order (by odds) that expands to see
// every team whose win would impact their odds"). Pure functions
// returning HTML strings, so node tests can check them; nfl.js and
// today.js put them on the page.

function poEsc(s){ return String(s === undefined || s === null ? "" : s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[c])) }

// A chance as a whole percent. While games remain the ends say "<1%" and
// ">99%" even for a team that made it in every simulated season or in
// none: a simulation cannot tell a sure thing from a nearly sure one, and
// this page does not work out who has clinched. `settled` (the season is
// over) lets them read 100% and 0%.
function poPct(p, settled = false){
const v = Number(p)
if(!Number.isFinite(v)){ return "-" }
if(v < 0.005){ return settled && v <= 0 ? "0%" : "<1%" }
if(v > 0.995){ return settled && v >= 1 ? "100%" : ">99%" }
return `${Math.round(v * 100)}%`
}

function poRecord(t){ return `${t.wins}-${t.losses}${t.ties ? `-${t.ties}` : ""}` }

// What a team can be asked about: [key in a game's stakes, the team's own
// field, the question, the words for a guide's heading].
const PO_QUESTIONS = [
["playoffs", "playoffs", "Make the playoffs", "to make the playoffs"],
["division", "division_title", "Win the division", "to win the division"],
["top_seed", "top_seed", "Top seed", "to be the top seed"],
["top5", "top5_pick", "Top-five pick", "to pick in the top five"],
]

function poOrdinal(n){
const v = Number(n), tens = v % 100
return v + (tens >= 11 && tens <= 13 ? "th" : ["th", "st", "nd", "rd"][v % 10] || "th")
}

// The teams in order: playoff chance, then division, then the title, then
// projected wins - so teams all but in sort by how far they might go and
// teams all but out by how close they came.
function poOrder(teams){
return teams.slice().sort((a, b) => Number(b.playoffs) - Number(a.playoffs) || Number(b.division_title) - Number(a.division_title)
|| Number(b.super_bowl || 0) - Number(a.super_bowl || 0) || Number(b.projected_wins) - Number(a.projected_wins) || String(a.team).localeCompare(String(b.team)))
}

// The question still most open for a team - the one whose chance sits
// nearest 50% - which is the one its guide opens on. A team safely in is
// asked about its seed, a team all but out about its draft slot.
function poOpenQuestion(t){
const open = p => { const v = Number(p); return Number.isFinite(v) ? v * (1 - v) : 0 }
return PO_QUESTIONS.slice().sort((a, b) => open(t[b[1]]) - open(t[a[1]]))[0][0]
}

// Where it could finish: its chance of each seed, or of a draft slot.
function poFinishHtml(t){
const seeds = (t.seeds || []).map((p, i) => [i + 1, Number(p)]).filter(([, p]) => p >= 0.005)
const out = 1 - Number(t.playoffs)
const parts = seeds.map(([seed, p]) => `<span class="poSeed"><b>${poPct(p)}</b> ${poOrdinal(seed)} seed</span>`)
if(out >= 0.005){ parts.push(`<span class="poSeed poSeedOut"><b>${poPct(out)}</b> miss the playoffs</span>`) }
// The draft line is for a team with a real shot at an early pick, or one all but out.
const draft = Number(t.top5_pick) >= 0.005 || (t.projected_pick !== null && t.projected_pick !== undefined && out >= 0.9)
? `<div class="poDraft">If it misses: <b>${poPct(t.first_pick)}</b> first pick, <b>${poPct(t.top5_pick)}</b> a top-five pick${t.projected_pick !== null && t.projected_pick !== undefined ? `, about the <b>${poOrdinal(Math.round(t.projected_pick))}</b> pick on average` : ""}. Its own first-round pick; trades aren't tracked.</div>`
: ""
return `<div class="poFinish"><div class="poSeeds">${parts.join("")}</div>${draft}</div>`
}

// "with a win" for a team in the game, "if the Bears win" for one watching.
function poIfText(team, game, homeWins, name){
const winner = homeWins ? game.home : game.away
if(team === game.home || team === game.away){ return team === winner ? "with a win" : "with a loss" }
return `if the ${name(winner)} win`
}

// One game in a team's guide: who to pull for and the team's chance either way.
function poGuideRowHtml(team, game, pair, question, name){
const home = Number(pair[0]), away = Number(pair[1])
const low = Math.min(home, away), high = Math.max(home, away)
const homeBetter = home >= away
const inGame = team === game.home || team === game.away
const helper = homeBetter ? game.home : game.away
// A higher draft pick is not everyone's idea of good news: say what happens, not who to cheer.
const lead = inGame ? "Its own game" : question === "top5" ? `A ${name(helper)} win helps the pick` : `Root for the ${name(helper)}`
const better = `<b>${poPct(homeBetter ? home : away)}</b> ${poEsc(poIfText(team, game, homeBetter, name))}`
const worse = `<b>${poPct(homeBetter ? away : home)}</b> ${poEsc(poIfText(team, game, !homeBetter, name))}`
return `<div class="poSwing${inGame ? " poOwnGame" : ""}">
<span class="poSwingTeam">${poEsc(name(game.away))} at ${poEsc(name(game.home))}<small>${poEsc(lead)}</small></span>
<span class="poSwingTrack" aria-hidden="true"><span class="poSwingSpan" style="left:${(low * 100).toFixed(1)}%;width:${((high - low) * 100).toFixed(1)}%"></span><span class="poSwingDot poSwingLow" style="left:${(low * 100).toFixed(1)}%"></span><span class="poSwingDot" style="left:${(high * 100).toFixed(1)}%"></span></span>
<span class="poSwingText">${better}, ${worse}</span>
</div>`
}

// A team's rooting guide for one question: this week's games that move
// its chance by a point or more, its own game first, then by how much.
function poGuideHtml(data, team, question, name = code => code){
const q = PO_QUESTIONS.find(x => x[0] === question) || PO_QUESTIONS[0]
const rows = []
let quiet = 0
;(data.games || []).forEach(game => {
const row = (game.teams || []).find(x => x.team === team)
const pair = row && row[q[0]]
if(!pair || Math.abs(Number(pair[0]) - Number(pair[1])) < 0.01){ quiet += 1; return }
rows.push({game, pair, own: team === game.home || team === game.away, move: Math.abs(Number(pair[0]) - Number(pair[1]))})
})
rows.sort((a, b) => (b.own - a.own) || b.move - a.move)
if(!rows.length){
return `<p class="poNone">No game this week moves its chance ${q[3]} by a point.</p>`
}
return rows.map(r => poGuideRowHtml(team, r.game, r.pair, q[0], name)).join("")
+ (quiet ? `<p class="poQuiet">The other ${quiet === 1 ? "game moves" : `${quiet} games move`} it by less than a point.</p>` : "")
}

// What a team opens into: where it could finish, the questions to choose
// from, and the guide for one of them.
function poTeamBodyHtml(data, t, question, name = code => code){
const settled = Number(data.games_left) === 0
const chosen = PO_QUESTIONS.some(q => q[0] === question) ? question : poOpenQuestion(t)
const q = PO_QUESTIONS.find(x => x[0] === chosen)
const chips = PO_QUESTIONS.map(([key, field, label]) =>
`<button type="button" class="tabButton${key === chosen ? " active" : ""}" data-po-question="${key}">${label} <span>${poPct(t[field], settled)}</span></button>`).join("")
const games = (data.games || []).length
return `${poFinishHtml(t)}
${games ? `<div class="poGuideHead">This week, for the ${poEsc(name(t.team))} ${q[3]}</div>
<div class="tabGroup poQuestions">${chips}</div>
<div class="poGuide">${poGuideHtml(data, t.team, chosen, name)}</div>` : ""}`
}

// opts: {conference: "all" | "AFC" | "NFC", name: code => name, logo: code => html, open: {team: question}}
function poListHtml(data, opts = {}){
const teams = data && data.teams
if(!teams || !teams.length){ return "" }
const name = opts.name || (code => code), logo = opts.logo || (() => "")
const conference = opts.conference === "AFC" || opts.conference === "NFC" ? opts.conference : "all"
const settled = Number(data.games_left) === 0
const open = opts.open || {}
const rows = poOrder(teams).filter(t => conference === "all" || t.conference === conference)
const head = `<div class="gameListHead poListHead" aria-hidden="true"><span>Team</span><span>Playoffs</span><span>Division</span><span class="deep-only">Top seed</span><span>Title</span><span></span></div>`
return head + rows.map((t, i) => `<details class="game poTeam" data-po-team="${poEsc(t.team)}"${t.team in open ? " open" : ""}>
<summary>
<div class="poTeamName"><span class="rankNo">${i + 1}</span>${logo(t.team)}<b>${poEsc(name(t.team))}</b><small>${poEsc(poRecord(t))} &middot; ${poEsc(t.division)}</small></div>
<span class="prob"><span class="srOnly">Playoffs </span><b class="probFig">${poPct(t.playoffs, settled)}</b></span>
<span class="mkt"><span class="srOnly">Division </span>${poPct(t.division_title, settled)}</span>
<span class="mkt deep-only"><span class="srOnly">Top seed </span>${poPct(t.top_seed, settled)}</span>
<span class="mkt"><span class="srOnly">Title </span>${poPct(t.super_bowl, settled)}</span>
<span class="gameMore" aria-hidden="true"></span>
</summary>
<div class="gameDetail poTeamBody">${poTeamBodyHtml(data, t, open[t.team], name)}</div>
</details>`).join("")
}

// The Today page's short list: the games with the most at stake, one line each.
function poTodayHtml(data, opts = {}){
const games = data && data.games
if(!games || !games.length){ return "" }
const name = opts.name || (code => code)
const move = t => t.playoffs ? Math.abs(Number(t.playoffs[0]) - Number(t.playoffs[1])) : 0
const lines = games.slice(0, opts.limit || 3).map(game => {
const t = (game.teams || []).slice().sort((a, b) => move(b) - move(a))[0]
if(!t || move(t) < 0.05){ return "" }
const [home, away] = t.playoffs.map(Number)
const better = home >= away
return `<div class="poLine"><b>${poEsc(name(game.away))} at ${poEsc(name(game.home))}</b><span>${poEsc(name(t.team))} make the playoffs <b>${poPct(better ? home : away)}</b> ${poEsc(poIfText(t.team, game, better, name))}, <b>${poPct(better ? away : home)}</b> ${poEsc(poIfText(t.team, game, !better, name))}</span></div>`
}).filter(Boolean)
return lines.join("")
}

if (typeof module !== "undefined" && module.exports) {
module.exports = { PO_QUESTIONS, poPct, poRecord, poOrdinal, poOrder, poOpenQuestion, poFinishHtml, poIfText, poGuideRowHtml, poGuideHtml, poTeamBodyHtml, poListHtml, poTodayHtml }
}
