// NFL playoff odds (docs/data/nfl_playoff_odds.json, built by
// scripts/build_nfl_playoff_odds.py from src/mlb_metrics/nfl_playoffs.py):
// every team's chance of the playoffs, its division, the top seed and the
// title from the rest of the season played out many times, and this
// week's games by how much each moves the playoff picture. Pure functions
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

// [key, long heading, short heading, what it is, Deep dive only]
const PO_COLUMNS = [
["projected_wins", "Projected wins", "Wins", "Wins at the end of the season, averaged over the simulated seasons", true],
["playoffs", "Make the playoffs", "Playoffs", "Seasons in which it was one of its conference's playoff teams", false],
["division_title", "Win the division", "Division", "Seasons in which it won its division", false],
["top_seed", "Top seed", "Top seed", "Seasons in which it was its conference's first seed, with the week off", true],
["conference_title", "Reach the Super Bowl", "Conf.", "Seasons in which it won its conference's playoffs", true],
["super_bowl", "Win the Super Bowl", "Title", "Seasons in which it won the Super Bowl", false],
]

function poSort(teams, key, dir){
const value = t => key === "team" ? String(t.name || t.team) : Number(t[key])
return teams.slice().sort((a, b) => {
const x = value(a), y = value(b)
const order = key === "team" ? x.localeCompare(y) : x - y
return (order || Number(b.playoffs) - Number(a.playoffs) || String(a.team).localeCompare(String(b.team))) * (order ? dir : 1)
})
}

// opts: {conference: "all" | "AFC" | "NFC", sort, dir, name: code => name, logo: code => html}
function poOddsHtml(data, opts = {}){
const teams = data && data.teams
if(!teams || !teams.length){ return "" }
const name = opts.name || (code => code), logo = opts.logo || (() => "")
const conference = opts.conference === "AFC" || opts.conference === "NFC" ? opts.conference : "all"
const key = opts.sort === "team" || PO_COLUMNS.some(c => c[0] === opts.sort) ? opts.sort : "playoffs"
const dir = opts.dir === 1 ? 1 : -1
const arrow = dir < 0 ? " ▼" : " ▲"
const settled = Number(data.games_left) === 0
const rows = poSort(teams.filter(t => conference === "all" || t.conference === conference).map(t => ({...t, name: name(t.team)})), key, dir)
const head = `<th><button class="sortHead${key === "team" ? " sorted" : ""}" data-po-sort="team">Team${key === "team" ? arrow : ""}</button></th>`
+ PO_COLUMNS.map(([col, label, short, tip, deep]) => `<th class="num${deep ? " deep-only" : ""}"><button class="sortHead${key === col ? " sorted" : ""}" data-po-sort="${col}" data-tip="${poEsc(tip)}"><span class="headLong">${label}</span><span class="headShort">${short}</span>${key === col ? arrow : ""}</button></th>`).join("")
const body = rows.map((t, i) => `<tr>
<td><span class="statWho pvWho"><span class="rankNo">${i + 1}</span><span class="rankWho"><b>${logo(t.team)} ${poEsc(t.name)}</b><small>${poEsc(poRecord(t))} &middot; ${poEsc(t.division)}</small></span></span></td>
${PO_COLUMNS.map(([col, , , , deep]) => {
const v = Number(t[col])
const text = col === "projected_wins" ? v.toFixed(1) : poPct(v, settled)
const bar = col === "playoffs" ? `<span class="cellBar" style="--v:${Math.max(0, Math.min(1, v)).toFixed(3)}"></span>` : ""
return `<td class="num${deep ? " deep-only" : ""}${col === "playoffs" ? " pvWar" : ""}">${bar}${col === "playoffs" ? `<b>${text}</b>` : text}</td>`
}).join("")}
</tr>`).join("")
return `<div class="scrollbox statTableBox"><table class="statTable pvTable poTable"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`
}

// "with a win" for a team in the game, "if the Bears win" for one watching.
function poIfText(team, game, homeWins, name){
const winner = homeWins ? game.home : game.away
if(team === game.home || team === game.away){ return team === winner ? "with a win" : "with a loss" }
return `if the ${name(winner)} win`
}

// One team's line in a game: its two chances and the stretch between them.
function poSwingRowHtml(t, game, name){
const home = Number(t.with_home_win), away = Number(t.with_away_win)
const low = Math.min(home, away), high = Math.max(home, away)
const better = home >= away                                     // which result helps this team
const label = `${name(t.team)}: ${poPct(better ? home : away)} ${poIfText(t.team, game, better, name)}, ${poPct(better ? away : home)} ${poIfText(t.team, game, !better, name)}`
return `<div class="poSwing">
<span class="poSwingTeam">${poEsc(name(t.team))}</span>
<span class="poSwingTrack" role="img" aria-label="${poEsc(label)}"><span class="poSwingSpan" style="left:${(low * 100).toFixed(1)}%;width:${((high - low) * 100).toFixed(1)}%"></span><span class="poSwingDot poSwingLow" style="left:${(low * 100).toFixed(1)}%"></span><span class="poSwingDot" style="left:${(high * 100).toFixed(1)}%"></span></span>
<span class="poSwingText"><b>${poPct(better ? home : away)}</b> ${poEsc(poIfText(t.team, game, better, name))}, <b>${poPct(better ? away : home)}</b> ${poEsc(poIfText(t.team, game, !better, name))}</span>
</div>`
}

// This week's games, the one that moves the playoff picture most first.
// opts: {name, limit (games), teams (lines a game), minimum (a team's move to be listed)}
function poStakesHtml(data, opts = {}){
const games = data && data.games
if(!games || !games.length){ return "" }
const name = opts.name || (code => code)
const perGame = opts.teams || 4, minimum = opts.minimum === undefined ? 0.03 : opts.minimum
const shown = games.slice(0, opts.limit || games.length).map(game => {
const teams = game.teams.filter(t => Math.abs(Number(t.with_home_win) - Number(t.with_away_win)) >= minimum).slice(0, perGame)
if(!teams.length){ return "" }
return `<div class="poGame">
<div class="poGameHead"><b>${poEsc(name(game.away))} at ${poEsc(name(game.home))}</b><span class="poGameMeta">We say ${poEsc(name(Number(game.home_win_probability) >= 0.5 ? game.home : game.away))} ${poPct(Math.max(Number(game.home_win_probability), 1 - Number(game.home_win_probability)))}</span></div>
${teams.map(t => poSwingRowHtml(t, game, name)).join("")}
</div>`
}).filter(Boolean)
if(!shown.length){ return `<p class="poNone">No game this week moves any team's playoff chance by much.</p>` }
return `<div class="poScale" aria-hidden="true"><span></span><span class="poScaleTrack"><i>0%</i><i>50%</i><i>100%</i></span><span>Chance to make the playoffs</span></div>${shown.join("")}`
}

// The Today page's short list: the games with the most at stake, one line each.
function poTodayHtml(data, opts = {}){
const games = data && data.games
if(!games || !games.length){ return "" }
const name = opts.name || (code => code)
const lines = games.slice(0, opts.limit || 3).map(game => {
const t = game.teams.slice().sort((a, b) => Math.abs(b.with_home_win - b.with_away_win) - Math.abs(a.with_home_win - a.with_away_win))[0]
if(!t || Math.abs(t.with_home_win - t.with_away_win) < 0.05){ return "" }
const better = Number(t.with_home_win) >= Number(t.with_away_win)
return `<div class="poLine"><b>${poEsc(name(game.away))} at ${poEsc(name(game.home))}</b><span>${poEsc(name(t.team))} make the playoffs <b>${poPct(better ? t.with_home_win : t.with_away_win)}</b> ${poEsc(poIfText(t.team, game, better, name))}, <b>${poPct(better ? t.with_away_win : t.with_home_win)}</b> ${poEsc(poIfText(t.team, game, !better, name))}</span></div>`
}).filter(Boolean)
return lines.join("")
}

if (typeof module !== "undefined" && module.exports) {
module.exports = { PO_COLUMNS, poPct, poRecord, poSort, poOddsHtml, poIfText, poSwingRowHtml, poStakesHtml, poTodayHtml }
}
