// College Hoops page: pure rendering and the matchup math (no DOM, so it
// is unit-tested in cbb_render.test.js). cbb.js loads docs/data/cbb.json
// (src/mlb_metrics/cbb_pipeline.py) and wires these to the page.
//
// A team's rating is points per 100 possessions better than the average
// Division I team: `offense` scored above average, `defense` allowed below
// it (so a good defense is positive), `net` the two added.

function cbbEsc(s){ return String(s === undefined || s === null ? "" : s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])) }

// Standard normal CDF (Abramowitz-Stegun 7.1.26; within 1e-7).
function cbbNormCdf(x){
const t = 1 / (1 + 0.3275911 * Math.abs(x) / Math.SQRT2)
const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x / 2)
return x >= 0 ? (1 + y) / 2 : (1 - y) / 2
}

// "61%", never 0% or 100% for something that can still happen. The
// result goes into HTML, so the "<" and ">" are entities.
function cbbPct(p){
if(p === null || p === undefined || Number.isNaN(Number(p))){ return "-" }
const v = Number(p)
if(v <= 0){ return "0%" }
if(v >= 1){ return "100%" }
if(v < 0.005){ return "&lt;1%" }
if(v > 0.995){ return "&gt;99%" }
return `${Math.round(v * 100)}%`
}

function cbbSigned(x, digits = 1){
const v = Number(x)
if(Number.isNaN(v)){ return "-" }
const shown = Math.abs(v).toFixed(digits)
return Number(shown) === 0 ? shown : `${v > 0 ? "+" : "−"}${shown}`
}

function cbbOrdinal(n){
const v = n % 100
return `${n}${v >= 11 && v <= 13 ? "th" : ({1: "st", 2: "nd", 3: "rd"}[n % 10] || "th")}`
}

// Team a against team b. `site` is "neutral", "a" (a at home) or "b".
// Returns the expected margin for a, each side's expected points, the pace
// and a's win chance - the same sums as cbb_ratings.predict_games.
function cbbMatchup(a, b, site, league){
const possessions = a.tempo + b.tempo - league.tempo
const edge = site === "a" ? league.home_edge : site === "b" ? -league.home_edge : 0
const pointsA = possessions / 100 * (league.efficiency + a.offense - b.defense + edge)
const pointsB = possessions / 100 * (league.efficiency + b.offense - a.defense - edge)
const margin = (a.net - b.net + 2 * edge) / 100 * possessions
return {margin, possessions, pointsA, pointsB, winA: cbbNormCdf(margin / league.sigma)}
}

function cbbTeamIndex(teams){
const byId = new Map()
;(teams || []).forEach(t => byId.set(Number(t.team_id), t))
return byId
}

function cbbDot(team){
const color = team && /^[0-9a-fA-F]{6}$/.test(team.color || "") ? `#${team.color}` : "var(--text-dim)"
return `<span class="cbbDot" style="background:${color}"></span>`
}

// A team's chance of beating an average Division I team on a neutral
// floor, from its rating and pace (the same idea as Bart Torvik's
// "Barthag", computed from our own numbers).
function cbbBeatsAverage(team, league){
return cbbNormCdf(team.net / 100 * team.tempo / league.sigma)
}

// The rankings table. `filter` = {search, conference, limit, league};
// with `league`, Deep dive adds each team's adjusted efficiency (points
// scored and allowed per 100 possessions against an average team) and its
// chance of beating an average team.
function cbbRankingsHtml(teams, filter = {}){
const league = filter.league
const search = (filter.search || "").trim().toLowerCase()
let rows = (teams || []).filter(t => (!filter.conference || t.conference === filter.conference)
&& (!search || t.team.toLowerCase().includes(search)))
const total = rows.length
if(filter.limit){ rows = rows.slice(0, filter.limit) }
if(!rows.length){ return '<div class="empty-note">No teams match.</div>' }
const body = rows.map(t => `<tr>
<td>${t.rank}</td>
<td class="cbbTeamCell">${cbbDot(t)}${cbbEsc(t.team)}</td>
<td>${cbbEsc(t.conference)}</td>
<td>${t.wins}–${t.losses}</td>
<td><b>${cbbSigned(t.net)}</b></td>
<td>${cbbSigned(t.offense)} <span class="dim">${cbbOrdinal(t.offense_rank)}</span></td>
<td>${cbbSigned(t.defense)} <span class="dim">${cbbOrdinal(t.defense_rank)}</span></td>
${league ? `<td class="deep-only">${(league.efficiency + t.offense).toFixed(1)}</td>
<td class="deep-only">${(league.efficiency - t.defense).toFixed(1)}</td>
<td class="deep-only">${cbbPct(cbbBeatsAverage(t, league))}</td>` : ""}
<td class="deep-only">${Number(t.tempo).toFixed(1)}</td>
<td class="deep-only">${t.last_season_net === null || t.last_season_net === undefined ? "-" : cbbSigned(t.last_season_net)}</td>
</tr>`).join("")
return `<table class="cbbTable">
<thead><tr><th>#</th><th>Team</th><th>Conference</th><th>Record</th><th>Rating</th><th>Offense</th><th>Defense</th>${league ? '<th class="deep-only" title="Points per 100 possessions against an average defense">Scores</th><th class="deep-only" title="Points allowed per 100 possessions against an average offense">Allows</th><th class="deep-only" title="Chance of beating an average Division I team on a neutral floor">Beats avg</th>' : ""}<th class="deep-only">Pace</th><th class="deep-only">Last season</th></tr></thead>
<tbody>${body}</tbody>
</table>${filter.limit && total > rows.length ? `<div class="cbbMore">Showing ${rows.length} of ${total}.</div>` : ""}`
}

// The matchup tool's answer for two teams.
function cbbMatchupHtml(a, b, site, league){
if(!a || !b || a.team_id === b.team_id){ return '<div class="empty-note">Pick two different teams.</div>' }
const m = cbbMatchup(a, b, site, league)
const fav = m.winA >= 0.5 ? a : b, dog = m.winA >= 0.5 ? b : a
const favWin = Math.max(m.winA, 1 - m.winA)
const favPts = m.winA >= 0.5 ? m.pointsA : m.pointsB, dogPts = m.winA >= 0.5 ? m.pointsB : m.pointsA
const where = site === "neutral" ? "on a neutral floor" : `at ${cbbEsc((site === "a" ? a : b).team)}`
const by = Math.abs(m.margin)
const edges = []
const versus = (off, def) => {
const gap = off.offense - def.defense
if(Math.abs(gap) >= 4){
edges.push(gap > 0
? `${cbbEsc(off.team)}'s offense (${cbbOrdinal(off.offense_rank)}) has the edge on ${cbbEsc(def.team)}'s defense (${cbbOrdinal(def.defense_rank)})`
: `${cbbEsc(def.team)}'s defense (${cbbOrdinal(def.defense_rank)}) has the edge on ${cbbEsc(off.team)}'s offense (${cbbOrdinal(off.offense_rank)})`)
}
}
versus(a, b); versus(b, a)
return `<div class="cbbMatchup">
<div class="cbbMatchupHead">${cbbEsc(fav.team)} <b>${cbbPct(favWin)}</b> <span class="dim">${where}</span></div>
<div class="pickBarTrack cbbBar"><span class="pickBarAway${m.winA >= 0.5 ? " picked" : ""}" style="width:${(m.winA * 100).toFixed(1)}%"></span><span class="pickBarHome${m.winA >= 0.5 ? "" : " picked"}"></span></div>
<div class="pickBarLabels"><span>${cbbEsc(a.team)} <b>${cbbPct(m.winA)}</b></span><span><b>${cbbPct(1 - m.winA)}</b> ${cbbEsc(b.team)}</span></div>
<div class="cbbMatchupLine">Expected score: ${cbbEsc(fav.team)} ${Math.round(favPts)}, ${cbbEsc(dog.team)} ${Math.round(dogPts)}${by < 0.5 ? " (a toss-up)" : ` (${cbbEsc(fav.team)} by ${by.toFixed(1)})`}</div>
<div class="cbbMatchupLine dim">About ${Math.round(m.possessions)} possessions each. Games land about ${Math.round(league.sigma)} points either side of the expected margin, which is where the win chance comes from.</div>
${edges.length ? `<ul class="cbbEdges">${edges.map(e => `<li>${e}</li>`).join("")}</ul>` : ""}
</div>`
}

// One game from the picks log: the pick, the expected score and, once
// played, the result.
function cbbGameRowHtml(g, byId){
const home = byId.get(Number(g.home_id)), away = byId.get(Number(g.away_id))
if(!home || !away){ return "" }
const p = Number(g.home_win_probability)
const pick = p >= 0.5 ? home : away
const done = g.home_score !== null && g.home_score !== undefined && g.away_score !== null && g.away_score !== undefined
const homeWon = done && Number(g.home_score) > Number(g.away_score)
const right = done && ((p >= 0.5) === homeWon)
const expected = g.predicted_home_points === null || g.predicted_home_points === undefined ? ""
: `${Math.round(p >= 0.5 ? g.predicted_home_points : g.predicted_away_points)}–${Math.round(p >= 0.5 ? g.predicted_away_points : g.predicted_home_points)}`
const rank = t => t.rank <= 25 ? `<span class="cbbRank">${t.rank}</span>` : ""
return `<div class="cbbGame${done ? (right ? " right" : " wrong") : ""}">
<div class="cbbGameTeams">${rank(away)}<span class="${pick === away ? "winner" : ""}">${cbbEsc(away.team)}</span> ${g.neutral ? "vs" : "at"} ${rank(home)}<span class="${pick === home ? "winner" : ""}">${cbbEsc(home.team)}</span></div>
<div class="cbbGamePick"><span class="pickMeter" aria-hidden="true"><span class="pickMeterFill" style="width:${(Math.min(1, Math.abs(p - 0.5) * 2) * 100).toFixed(1)}%"></span></span>We say <b>${cbbEsc(pick.team)} <span class="probFig">${cbbPct(Math.max(p, 1 - p))}</span></b>${expected ? `<span class="dim">&nbsp;&middot; ${expected}</span>` : ""}</div>
${done ? `<div class="cbbGameFinal">Final: ${cbbEsc(away.team)} ${Math.round(g.away_score)}, ${cbbEsc(home.team)} ${Math.round(g.home_score)}&nbsp;&middot; <b>${right ? "right" : "wrong"}</b></div>` : ""}
</div>`
}

function cbbDateLabel(iso){
const d = new Date(`${iso}T12:00:00`)
return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString("en-US", {weekday: "long", month: "short", day: "numeric"})
}

// The games list for one day, best games (by the two ratings) first.
// `limit` caps how many show.
function cbbGamesHtml(games, byId, date, limit){
const day = (games || []).filter(g => g.date === date && byId.get(Number(g.home_id)) && byId.get(Number(g.away_id)))
if(!day.length){ return '<div class="empty-note">No games between Division I teams.</div>' }
const quality = g => byId.get(Number(g.home_id)).net + byId.get(Number(g.away_id)).net
day.sort((x, y) => quality(y) - quality(x))
const shown = limit ? day.slice(0, limit) : day
return shown.map(g => cbbGameRowHtml(g, byId)).join("")
+ (shown.length < day.length ? `<div class="cbbMore">The best ${shown.length} of ${day.length} games by rating.</div>` : "")
}

// "Right on 212 of 301 games (70%)", then by how sure we were.
function cbbRecordHtml(record){
if(!record || !record.games){ return "No picks graded yet this season." }
const head = `Right on <b>${record.right} of ${record.games}</b> games (${Math.round(100 * record.right / record.games)}%)`
+ (record.margin_miss !== null && record.margin_miss !== undefined ? `, margins off by ${record.margin_miss} points on average.` : ".")
const bands = (record.bands || []).filter(b => b.games)
if(!bands.length){ return head }
return `${head}<table class="trackRecord cbbRecord"><thead><tr><th>When we say</th><th>Right</th></tr></thead><tbody>${
bands.map(b => `<tr><td>${cbbEsc(b.label)}</td><td>${b.right} of ${b.games} <span class="dim">${Math.round(100 * b.right / b.games)}%</span></td></tr>`).join("")
}</tbody></table>`
}

const CBB_ROUND_LABELS = [["round_of_32", "Win a game"], ["sweet_16", "Sweet 16"], ["elite_8", "Elite 8"], ["final_four", "Final Four"], ["final", "Title game"], ["champion", "Champion"]]

// Each team's chance of reaching each round, title favorites first.
function cbbBracketOddsHtml(bracket, byId, limit){
const teams = ((bracket && bracket.teams) || []).slice().sort((x, y) => y.champion - x.champion || y.final_four - x.final_four || x.seed - y.seed)
if(!teams.length){ return '<div class="empty-note">No bracket yet.</div>' }
const shown = limit ? teams.slice(0, limit) : teams
const body = shown.map(t => {
const team = byId.get(Number(t.team_id)) || {team: `Team ${t.team_id}`}
return `<tr><td>${t.seed}</td><td class="cbbTeamCell">${cbbDot(team)}${cbbEsc(team.team)}${t.play_in ? ' <span class="dim">First Four</span>' : ""}</td><td>${cbbEsc(t.region)}</td>${
CBB_ROUND_LABELS.map(([key]) => `<td${key === "champion" ? ' class="cbbTitle"' : ""}>${cbbPct(t[key])}</td>`).join("")}</tr>`
}).join("")
return `<table class="cbbTable cbbOdds">
<thead><tr><th>Seed</th><th>Team</th><th>Region</th>${CBB_ROUND_LABELS.map(([, label]) => `<th>${label}</th>`).join("")}</tr></thead>
<tbody>${body}</tbody></table>${shown.length < teams.length ? `<div class="cbbMore">Showing ${shown.length} of ${teams.length} teams.</div>` : ""}`
}

const CBB_SEED_ORDER = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]

// One region's first-round games, top of the bracket to the bottom, with
// each side's chance. A First Four pair shows as "A or B".
function cbbRegionHtml(bracket, byId, region, league){
const inRegion = ((bracket && bracket.teams) || []).filter(t => t.region === region)
if(!inRegion.length){ return "" }
const slot = seed => inRegion.filter(t => t.seed === seed).sort((x, y) => y.round_of_64 - x.round_of_64)
const name = t => (byId.get(Number(t.team_id)) || {team: `Team ${t.team_id}`}).team
const games = []
for(let i = 0; i < CBB_SEED_ORDER.length; i += 2){
const top = slot(CBB_SEED_ORDER[i]), bottom = slot(CBB_SEED_ORDER[i + 1])
if(!top.length || !bottom.length){ continue }
// The chance each slot wins its first game: its teams' chances of reaching the round of 32.
const topWin = top.reduce((s, t) => s + t.round_of_32, 0), bottomWin = bottom.reduce((s, t) => s + t.round_of_32, 0)
const label = entry => entry.map(t => cbbEsc(name(t))).join(" or ")
games.push(`<div class="cbbSlot">
<div class="cbbSlotTeam${topWin >= bottomWin ? " winner" : ""}"><span class="cbbSeed">${CBB_SEED_ORDER[i]}</span><span class="cbbSlotName">${label(top)}</span><b>${cbbPct(topWin)}</b></div>
<div class="cbbSlotTeam${bottomWin > topWin ? " winner" : ""}"><span class="cbbSeed">${CBB_SEED_ORDER[i + 1]}</span><span class="cbbSlotName">${label(bottom)}</span><b>${cbbPct(bottomWin)}</b></div>
</div>`)
}
const favorite = inRegion.slice().sort((x, y) => y.final_four - x.final_four)[0]
return `<div class="cbbRegion">
<h4>${cbbEsc(region)}</h4>
<div class="cbbRegionNote">Most likely to come out: ${cbbEsc(name(favorite))} (${cbbPct(favorite.final_four)})</div>
${games.join("")}
</div>`
}

// Real bracket only: first-round games where the worse seed has a real
// chance (40% or better, seeds at least two lines apart), likeliest first.
function cbbUpsetsHtml(bracket, byId){
if(!bracket || bracket.kind !== "official"){ return "" }
const name = t => (byId.get(Number(t.team_id)) || {team: `Team ${t.team_id}`}).team
const picks = []
;[...new Set(bracket.teams.map(t => t.region))].forEach(region => {
const inRegion = bracket.teams.filter(t => t.region === region)
for(let i = 0; i < CBB_SEED_ORDER.length; i += 2){
const better = CBB_SEED_ORDER[i], worse = CBB_SEED_ORDER[i + 1]
const dogs = inRegion.filter(t => t.seed === worse), favorites = inRegion.filter(t => t.seed === better)
const chance = dogs.reduce((sum, t) => sum + t.round_of_32, 0)
if(worse - better >= 2 && chance >= 0.4 && dogs.length && favorites.length){
picks.push({chance, text: `${worse} ${dogs.map(t => cbbEsc(name(t))).join(" or ")} over ${better} ${favorites.map(t => cbbEsc(name(t))).join(" or ")}`, region})
}
}
})
if(!picks.length){ return "" }
picks.sort((x, y) => y.chance - x.chance)
return `<div class="cbbUpsets"><b>Upsets to consider:</b> ${picks.map(u => `${u.text} (${cbbPct(u.chance)}, ${cbbEsc(u.region)})`).join("; ")}.</div>`
}

// A small seedable random number generator (mulberry32): the same seed
// plays the same bracket.
function cbbRng(seed){
let a = seed >>> 0
return function(){
a = (a + 0x6D2B79F5) >>> 0
let t = a
t = Math.imul(t ^ (t >>> 15), t | 1)
t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
}

const CBB_REGION_ROUNDS = ["Round of 64", "Round of 32", "Sweet 16", "Elite 8"]

// Plays the whole bracket once. `random` is a function returning 0-1 (a
// game goes to the side whose chance it lands under) or null to take the
// favorite every time. Games already played (bracket.results) keep their
// real winner. Returns {regions: [{region, firstFour: [game], rounds:
// [[game]]}], finalFour: [game], final: game, champion, upsets: [game]}
// where a game is {round, region, winner, loser, chance, upset, played}:
// winner and loser are bracket team rows, `chance` is what the winner had
// going in, and `upset` means the worse seed won.
function cbbPlayBracket(bracket, byId, league, random){
const played = new Map()
;(bracket.results || []).forEach(g => {
const winner = Number(g.home_score) > Number(g.away_score) ? Number(g.home_id) : Number(g.away_id)
played.set(`${Math.min(g.home_id, g.away_id)}-${Math.max(g.home_id, g.away_id)}`, winner)
})
const upsets = []
const play = (a, b, round, region) => {
const teamA = byId.get(Number(a.team_id)), teamB = byId.get(Number(b.team_id))
const chanceA = teamA && teamB ? cbbMatchup(teamA, teamB, "neutral", league).winA : 0.5
const known = played.get(`${Math.min(a.team_id, b.team_id)}-${Math.max(a.team_id, b.team_id)}`)
const aWins = known !== undefined ? known === Number(a.team_id) : random ? random() < chanceA : chanceA >= 0.5
const winner = aWins ? a : b, loser = aWins ? b : a
const game = {round, region, winner, loser, chance: aWins ? chanceA : 1 - chanceA, upset: winner.seed > loser.seed, played: known !== undefined}
if(game.upset){ upsets.push(game) }
return game
}
const regions = [].concat(...(bracket.final_four_pairs || [])).map(region => {
const inRegion = (bracket.teams || []).filter(t => t.region === region)
const firstFour = []
let alive = CBB_SEED_ORDER.map(seed => {
const entry = inRegion.filter(t => t.seed === seed)
if(entry.length < 2){ return entry[0] }
const game = play(entry[0], entry[1], "First Four", region)
firstFour.push(game)
return game.winner
})
const rounds = []
CBB_REGION_ROUNDS.forEach(round => {
const games = []
for(let i = 0; i + 1 < alive.length; i += 2){
if(alive[i] && alive[i + 1]){ games.push(play(alive[i], alive[i + 1], round, region)) }
}
rounds.push(games)
alive = games.map(g => g.winner)
})
return {region, firstFour, rounds, winner: alive[0]}
})
const finalFour = []
for(let i = 0; i + 1 < regions.length; i += 2){
if(regions[i].winner && regions[i + 1].winner){ finalFour.push(play(regions[i].winner, regions[i + 1].winner, "Final Four", null)) }
}
const final = finalFour.length === 2 ? play(finalFour[0].winner, finalFour[1].winner, "Championship", null) : null
return {regions, finalFour, final, champion: final ? final.winner : null, upsets}
}

// One played-out bracket: the champion and the upsets up top, then each
// region round by round.
function cbbPlayedBracketHtml(sim, byId){
if(!sim || !sim.champion){ return '<div class="empty-note">No bracket to play yet.</div>' }
const name = t => cbbEsc((byId.get(Number(t.team_id)) || {team: `Team ${t.team_id}`}).team)
const line = g => `<div class="cbbPlayed${g.upset ? " upset" : ""}"><span class="cbbSeed">${g.winner.seed}</span><span class="cbbSlotName"><b>${name(g.winner)}</b> <span class="dim">over ${g.loser.seed} ${name(g.loser)}</span></span>${
g.played ? '<span class="cbbPlayedTag">final</span>' : g.upset ? `<span class="cbbPlayedTag">upset&nbsp;&middot; ${cbbPct(g.chance)}</span>` : ""}</div>`
const biggest = sim.upsets.filter(g => !g.played).slice().sort((x, y) => x.chance - y.chance)[0]
const made = sim.upsets.length
const head = `<div class="cbbPlayedHead"><b>${name(sim.champion)}</b> wins it all (${sim.champion.seed} seed, ${cbbEsc(sim.champion.region)}). Final Four: ${
sim.regions.map(r => `${name(r.winner)} (${r.winner.seed})`).join(", ")}. ${
made ? `${made} upset${made === 1 ? "" : "s"} by seed${biggest ? `, the biggest ${biggest.winner.seed} ${name(biggest.winner)} over ${biggest.loser.seed} ${name(biggest.loser)} (a ${cbbPct(biggest.chance)} chance)` : ""}.` : "No upsets by seed."}</div>`
const regions = sim.regions.map(r => `<div class="cbbRegion">
<h4>${cbbEsc(r.region)}</h4>
${r.firstFour.length ? `<div class="cbbPlayedRound">First Four</div>${r.firstFour.map(line).join("")}` : ""}
${r.rounds.map((games, i) => games.length ? `<div class="cbbPlayedRound">${CBB_REGION_ROUNDS[i]}</div>${games.map(line).join("")}` : "").join("")}
</div>`).join("")
const last = `<div class="cbbRegion cbbFinalCard">
<h4>Final Four</h4>
${sim.finalFour.map(line).join("")}
<div class="cbbPlayedRound">Championship</div>${line(sim.final)}
</div>`
return `${head}<div class="cbbRegions">${regions}${last}</div>`
}

// ---- Time Machine: any team from any year (docs/data/cbb_history.json) ----

// The floor every cross-era game is played on: an average pace and
// scoring level, so only how far each team stood above its own season's
// average carries over.
const CBB_ERA_LEAGUE = {efficiency: 104, tempo: 68, home_edge: 0}
const CBB_MARCH = ["Missed the tournament", "Lost in the First Four", "Lost in the round of 64", "Lost in the round of 32",
"Lost in the Sweet 16", "Lost in the Elite 8", "Lost in the Final Four", "Lost the title game", "National champion"]

// How a team's March ended, in words. A season with no tournament (2020) says so.
function cbbMarchLabel(team){
return team.tournament === false ? "No tournament that year" : (CBB_MARCH[team.march] || CBB_MARCH[0])
}

// How many of a season's best teams set its yardstick (see cbbEraTeams).
const CBB_ERA_PEERS = 50

// Every team-season in the history file as one flat list, best first. Each
// is a team the matchup math can use: `tempo` is moved onto the shared
// floor (its own pace above or below its season's average), the team is
// named "2015 Kentucky", and `team_id` is its place in the list.
//
// Teams are measured against the CBB_ERA_PEERS best teams of their own
// season, not the average Division I team: lately the top has pulled away
// from the pack (the best 25 teams of 2026 average 31 points better than
// an average team; from 2009 to 2023 it was 22-26), so on the raw scale the
// last two seasons would crowd out everyone else.
function cbbEraTeams(history){
const out = []
const seasons = Object.keys((history && history.seasons) || {})
const peerLevel = {}
seasons.forEach(season => {
const nets = history.seasons[season].teams.map(r => r[1] + r[2]).sort((x, y) => y - x).slice(0, CBB_ERA_PEERS)
peerLevel[season] = nets.reduce((sum, v) => sum + v, 0) / Math.max(nets.length, 1)
})
const everyYear = seasons.reduce((sum, season) => sum + peerLevel[season], 0) / Math.max(seasons.length, 1)
seasons.forEach(season => {
const s = history.seasons[season]
const shift = (everyYear - peerLevel[season]) / 2
s.teams.forEach(row => {
const [id, rawOffense, rawDefense, tempo, wins, losses, march] = row
const offense = Math.round((rawOffense + shift) * 10) / 10, defense = Math.round((rawDefense + shift) * 10) / 10
const name = history.names[String(id)] || `Team ${id}`
out.push({season: Number(season), school_id: id, team: `${season} ${name}`, school: name, color: history.colors[String(id)],
offense, defense, net: Math.round((offense + defense) * 10) / 10, tempo: CBB_ERA_LEAGUE.tempo + tempo - s.tempo,
wins, losses, march, tournament: s.tournament})
})
})
out.sort((x, y) => y.net - x.net)
out.forEach((t, i) => { t.team_id = i; t.rank = i + 1 })
return out
}

function cbbEraLeague(history){
return {...CBB_ERA_LEAGUE, sigma: (history && history.sigma) || 11.2}
}

// The all-time bracket: every national champion gets in, then the best of
// everyone else, `size` teams in all, seeded straight down the ratings
// with the regions snaked. `teams` is cbbEraTeams' list (best first).
function cbbAllTimeBracket(teams, size = 64){
const champions = teams.filter(t => t.march === 8)
const rest = teams.filter(t => t.march !== 8).slice(0, Math.max(0, size - champions.length))
const field = champions.concat(rest).sort((x, y) => y.net - x.net).slice(0, size)
const regions = ["East", "West", "South", "Midwest"]
return {kind: "alltime", results: [], final_four_pairs: [[regions[0], regions[3]], [regions[1], regions[2]]],
teams: field.map((t, i) => {
const line = Math.floor(i / 4), spot = i % 4
return {team_id: t.team_id, seed: line + 1, region: regions[line % 2 === 0 ? spot : 3 - spot]}
})}
}

// Plays the bracket `sims` times: {team_id: {final_four, champion}} as shares of the runs.
function cbbBracketOdds(bracket, byId, league, sims, random){
const count = new Map()
const bump = (id, key) => {
if(!count.has(id)){ count.set(id, {final_four: 0, champion: 0}) }
count.get(id)[key] += 1 / sims
}
for(let i = 0; i < sims; i++){
const sim = cbbPlayBracket(bracket, byId, league, random)
sim.regions.forEach(r => { if(r.winner){ bump(r.winner.team_id, "final_four") } })
if(sim.champion){ bump(sim.champion.team_id, "champion") }
}
return count
}

// The all-time field as a table: seed, team, its record, how its real
// March ended, and its chances here (final_four and champion on each
// bracket team row, as cbbBracketOdds counted them).
function cbbAllTimeOddsHtml(bracket, byId, limit){
const rows = bracket.teams.map(t => ({...t, team: byId.get(t.team_id)}))
.sort((x, y) => (y.champion || 0) - (x.champion || 0) || (y.final_four || 0) - (x.final_four || 0) || x.seed - y.seed)
const shown = limit ? rows.slice(0, limit) : rows
return `<table class="cbbTable cbbOdds cbbEraTable">
<thead><tr><th>Seed</th><th>Team</th><th>Region</th><th>Record</th><th class="cbbMarch">That March</th><th>Final Four here</th><th>Wins it all</th></tr></thead>
<tbody>${shown.map(r => `<tr><td>${r.seed}</td><td class="cbbTeamCell">${cbbDot(r.team)}${cbbEsc(r.team.team)}</td><td>${cbbEsc(r.region)}</td>
<td>${r.team.wins}–${r.team.losses}</td><td class="cbbMarch">${r.team.march === 8 ? "🏆 " : ""}${cbbEsc(cbbMarchLabel(r.team))}</td>
<td>${cbbPct(r.final_four || 0)}</td><td class="cbbTitle">${cbbPct(r.champion || 0)}</td></tr>`).join("")}</tbody>
</table>${shown.length < rows.length ? `<div class="cbbMore">Showing ${shown.length} of ${rows.length} teams.</div>` : ""}`
}

// A standard normal draw from two uniform ones (Box-Muller).
function cbbNormal(random){
return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random())
}

// One game between two teams on the shared floor: a final score drawn
// around the expected one (the margin lands `league.sigma` points either
// side, the total about 15). A tie goes to overtime. Returns {scoreA,
// scoreB, overtime}.
function cbbPlayGame(a, b, league, random){
const m = cbbMatchup(a, b, "neutral", league)
const margin = m.margin + league.sigma * cbbNormal(random)
const total = Math.max(80, m.pointsA + m.pointsB + 15 * cbbNormal(random))
let scoreA = Math.round((total + margin) / 2), scoreB = Math.round((total - margin) / 2)
let overtime = false
if(scoreA === scoreB){
overtime = true
const extra = 6 + Math.floor(random() * 7), edge = 1 + Math.floor(random() * 5)
const aWins = random() < m.winA
scoreA += extra + (aWins ? edge : 0)
scoreB += extra + (aWins ? 0 : edge)
}
return {scoreA, scoreB, overtime}
}

// The cross-era matchup card: the odds, the expected score, each team's
// real record and March, and (once played) the games played so far.
function cbbEraMatchupHtml(a, b, league, tally){
if(!a || !b || a.team_id === b.team_id){ return '<div class="empty-note">Pick two different teams.</div>' }
const m = cbbMatchup(a, b, "neutral", league)
const fav = m.winA >= 0.5 ? a : b, dog = m.winA >= 0.5 ? b : a
const favPts = m.winA >= 0.5 ? m.pointsA : m.pointsB, dogPts = m.winA >= 0.5 ? m.pointsB : m.pointsA
const line = t => `<div class="cbbEraTeam">${cbbDot(t)}<b>${cbbEsc(t.team)}</b> <span class="dim">${t.wins}–${t.losses}&nbsp;&middot; ${t.march === 8 ? "🏆 " : ""}${cbbEsc(cbbMarchLabel(t))}&nbsp;&middot; rated ${cbbSigned(t.net)}, ${cbbOrdinal(t.rank)} of the era</span></div>`
const last = tally && tally.last
const played = tally && tally.games
? `<div class="cbbEraFinal">Final${last.overtime ? " (overtime)" : ""}: <b>${cbbEsc(last.scoreA > last.scoreB ? a.team : b.team)} ${Math.max(last.scoreA, last.scoreB)}</b>, ${cbbEsc(last.scoreA > last.scoreB ? b.team : a.team)} ${Math.min(last.scoreA, last.scoreB)}</div>
<div class="cbbMatchupLine dim">${tally.games === 1 ? "One game played." : `${tally.games} games played: ${cbbEsc(a.team)} ${tally.winsA}, ${cbbEsc(b.team)} ${tally.games - tally.winsA}.`}</div>` : ""
return `<div class="cbbMatchup">
${line(a)}${line(b)}
<div class="pickBarTrack cbbBar"><span class="pickBarAway${m.winA >= 0.5 ? " picked" : ""}" style="width:${(m.winA * 100).toFixed(1)}%"></span><span class="pickBarHome${m.winA >= 0.5 ? "" : " picked"}"></span></div>
<div class="pickBarLabels"><span>${cbbEsc(a.team)} <b>${cbbPct(m.winA)}</b></span><span><b>${cbbPct(1 - m.winA)}</b> ${cbbEsc(b.team)}</span></div>
<div class="cbbMatchupLine">On a neutral floor: ${cbbEsc(fav.team)} ${Math.round(favPts)}, ${cbbEsc(dog.team)} ${Math.round(dogPts)} on average.</div>
${played}
</div>`
}

// The best teams of the era: rank, team, record, rating and how March
// ended. `search` narrows it to schools whose name contains it (each keeps
// its place in the full list).
function cbbBestEverHtml(teams, limit = 25, search = ""){
const wanted = String(search || "").trim().toLowerCase()
const matching = (teams || []).filter(t => !wanted || t.school.toLowerCase().includes(wanted))
const rows = limit ? matching.slice(0, limit) : matching
if(!rows.length){ return '<div class="empty-note">No school by that name.</div>' }
return `<table class="cbbTable cbbEraTable">
<thead><tr><th>#</th><th>Team</th><th>Record</th><th>Rating</th><th>Offense</th><th>Defense</th><th class="cbbMarch">That March</th></tr></thead>
<tbody>${rows.map(t => `<tr><td>${t.rank}</td><td class="cbbTeamCell">${cbbDot(t)}${cbbEsc(t.team)}</td><td>${t.wins}–${t.losses}</td>
<td><b>${cbbSigned(t.net)}</b></td><td>${cbbSigned(t.offense)}</td><td>${cbbSigned(t.defense)}</td><td class="cbbMarch">${t.march === 8 ? "🏆 " : ""}${cbbEsc(cbbMarchLabel(t))}</td></tr>`).join("")}</tbody>
</table>${rows.length < matching.length ? `<div class="cbbMore">Showing ${rows.length} of ${matching.length.toLocaleString("en-US")}.</div>` : ""}`
}

// The headline: the four likeliest champions.
function cbbFavoritesHtml(bracket, byId){
const teams = ((bracket && bracket.teams) || []).slice().sort((x, y) => y.champion - x.champion).slice(0, 4)
return teams.map(t => {
const team = byId.get(Number(t.team_id)) || {team: `Team ${t.team_id}`}
return `<div class="streakStat"><div class="value">${cbbPct(t.champion)}</div><div class="label">${cbbEsc(team.team)}</div><div class="sub">${t.seed} seed, ${cbbEsc(t.region)}&nbsp;&middot; Final Four ${cbbPct(t.final_four)}</div></div>`
}).join("")
}

// What kind of bracket this is, in a sentence or two.
function cbbBracketNote(payload){
const b = payload.bracket || {}
const sims = Number(b.sims || 0).toLocaleString("en-US")
if(b.kind === "official"){
return `The real bracket, played out ${sims} times from our ratings; games already played are counted as they finished.`
+ (b.final_four_pairs_known ? "" : " Which regions meet in the Final Four isn't in our data yet, so that pairing is assumed.")
}
return `The real bracket comes out on Selection Sunday in March. Until then this is a stand-in: the 68 teams our ratings would send if the season ended today (each conference's best-rated team, then the best of the rest), seeded straight down the ratings and played out ${sims} times. The selection committee picks on results, not ratings, so expect the real field to differ by a dozen or so teams, mostly the small-conference champions.`
}

// Past tournaments: how the same model did with the ratings of Selection Sunday.
function cbbBacktestHtml(backtest){
const rows = (backtest || []).filter(r => r.games)
if(!rows.length){ return "" }
const games = rows.reduce((s, r) => s + r.games, 0), right = rows.reduce((s, r) => s + r.right, 0)
const seeded = rows.filter(r => r.seed_games)
const seedLine = seeded.length ? ` Where the data has seeds (${seeded[0].season}&ndash;${seeded[seeded.length - 1].season}), our favorite won ${seeded.reduce((s, r) => s + r.seed_model_right, 0)} of ${seeded.reduce((s, r) => s + r.seed_games, 0)} games between different seeds and the better seed won ${seeded.reduce((s, r) => s + r.seed_chalk_right, 0)}.` : ""
const body = rows.slice().reverse().map(r => `<tr><td>${r.season}</td><td>${r.right} of ${r.games} <span class="dim">${Math.round(100 * r.right / r.games)}%</span></td>
<td>${cbbEsc(r.champion || "-")}</td><td>${r.champion_rank ? cbbOrdinal(r.champion_rank) : "-"}</td><td>${r.champion_title_chance === null || r.champion_title_chance === undefined ? "-" : cbbPct(r.champion_title_chance)}</td></tr>`).join("")
return `<p class="sectionIntro">Each past tournament, picked before it started with only the games played by then: our favorite won <b>${right} of ${games}</b> games (${Math.round(100 * right / games)}%).${seedLine}</p>
<table class="cbbTable cbbBacktest">
<thead><tr><th>Year</th><th>Games right</th><th>Champion</th><th>Our rank for them</th><th>Our title chance</th></tr></thead>
<tbody>${body}</tbody></table>`
}

if (typeof module !== "undefined" && module.exports) {
module.exports = {
cbbNormCdf, cbbPct, cbbSigned, cbbOrdinal, cbbMatchup, cbbBeatsAverage, cbbTeamIndex, cbbRankingsHtml, cbbMatchupHtml, cbbGameRowHtml,
cbbGamesHtml, cbbRecordHtml, cbbBracketOddsHtml, cbbRegionHtml, cbbFavoritesHtml, cbbBracketNote, cbbBacktestHtml,
cbbUpsetsHtml, cbbRng, cbbPlayBracket, cbbPlayedBracketHtml,
cbbEraTeams, cbbEraLeague, cbbAllTimeBracket, cbbBracketOdds, cbbAllTimeOddsHtml, cbbPlayGame, cbbEraMatchupHtml,
cbbBestEverHtml, cbbMarchLabel, cbbNormal,
cbbDateLabel,
}
}
