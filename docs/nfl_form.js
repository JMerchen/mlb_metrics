// NFL team form over time (docs/data/nfl_form.json, built by
// scripts/build_nfl_form.py from src/mlb_metrics/nfl_form.py): one running
// rating a team, game by game since 2020, charted, with its change by
// season or month and a trend score. Pure functions returning HTML and
// SVG strings, so node tests can check them; the block at the end puts
// them on the NFL Stats tab.
//
// A rating is net EPA per play against an average team. The page shows it
// as points per 100 plays (x100), which reads as a number: +12.6.
// A team's games are [season, week, day, opponent, at home, net EPA per
// play that day, rating after it].

function nfEsc(s){ return String(s === undefined || s === null ? "" : s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[c])) }

// 0.1263 -> "+12.6"; a real minus sign; zero carries neither.
function nfPer100(v, digits = 1){
const x = Number(v) * 100
if(!Number.isFinite(x)){ return "-" }
const text = Math.abs(x).toFixed(digits)
return Number(text) === 0 ? text : `${x > 0 ? "+" : "−"}${text}`
}

// What a trend score (0-100: the share of six-game stretches that added less) is called.
function nfTrendWord(score){
const s = Number(score)
return s >= 85 ? "Rising fast" : s >= 65 ? "Rising" : s <= 15 ? "Falling fast" : s <= 35 ? "Falling" : "Steady"
}

const NF_RANGES = [["all", "Since 2020"], ["two", "Last two seasons"], ["season", "This season"]]
const NF_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

function nfShortDay(day){ return `${NF_MONTHS[Number(day.slice(5, 7)) - 1]} ${Number(day.slice(8, 10))}, ${day.slice(0, 4)}` }

// The first season a range shows.
function nfFirstSeason(data, range){
return range === "season" ? data.season : range === "two" ? data.season - 1 : data.first_season
}

// A team's games with what each did to its rating: {season, week, day, opp,
// home, net, rating, start (its rating going in, after any offseason pull),
// change}. The first game of a season starts from the last one's rating
// times the share kept between seasons.
function nfSteps(data, team){
let last = 0, season = null
return (team.games || []).map(([s, week, day, opp, home, net, rating]) => {
const start = season !== null && s !== season ? last * Number(data.season_keep) : last
const step = {season: s, week, day, opp, home, net, rating, start, change: rating - start}
last = rating
season = s
return step
})
}

// A team's change over each season (or each month of this season) in the
// range: [{label, change}], oldest first.
function nfChanges(data, team, range){
const first = nfFirstSeason(data, range)
const steps = nfSteps(data, team).filter(g => g.season >= first)
const key = range === "season" ? g => `${NF_MONTHS[Number(g.day.slice(5, 7)) - 1]}` : g => String(g.season)
const out = []
steps.forEach(g => {
const label = key(g)
if(!out.length || out[out.length - 1].label !== label){ out.push({label, change: 0, games: 0}) }
out[out.length - 1].change += g.change
out[out.length - 1].games += 1
})
return out
}

// The rating scale a chart needs: a round step and the ticks either side of zero.
function nfScale(low, high){
const reach = Math.max(Math.abs(low), Math.abs(high), 0.05)
const step = reach > 0.24 ? 0.1 : reach > 0.12 ? 0.05 : 0.025
const top = Math.ceil(reach / step) * step
const ticks = []
for(let v = -top; v <= top + 1e-9; v += step){ ticks.push(Math.round(v * 1000) / 1000 + 0) }      // + 0: no "-0"
return {top, ticks}
}

// The chart: the chosen team's rating after every game, over the other 31
// in grey, with a dashed drop where each offseason pulls it toward
// average. opts: {width, name: code => name}
function nfChartSvg(data, code, range, opts = {}){
const teams = data && data.teams
const team = teams && teams.find(t => t.team === code)
if(!team){ return "" }
const name = opts.name || (c => c)
const width = Math.max(300, Math.round(opts.width || 900)), height = width < 520 ? 240 : 320
const pad = {left: 40, right: 54, top: 14, bottom: 28}
const first = nfFirstSeason(data, range)
const own = nfSteps(data, team).filter(g => g.season >= first)
if(!own.length){ return "" }
const others = teams.filter(t => t.team !== code).map(t => nfSteps(data, t).filter(g => g.season >= first))
const everyone = [own, ...others].flat()
// Along the bottom: weeks played, each season the same width with a short
// gap for the winter (by date the seasons would be seven thin clusters).
const weeks = Math.max(...everyone.map(g => g.week)), gap = 3
const seasonCount = data.season - first + 1
const span = Math.max(1, seasonCount * weeks + (seasonCount - 1) * gap - 1)
const at = (season, week) => pad.left + ((season - first) * (weeks + gap) + week - 1) / span * (width - pad.left - pad.right)
const scale = nfScale(Math.min(...everyone.map(g => Math.min(g.rating, g.start))), Math.max(...everyone.map(g => Math.max(g.rating, g.start))))
const x = g => at(g.season, g.week)
const y = v => pad.top + (scale.top - v) / (2 * scale.top) * (height - pad.top - pad.bottom)
const f = n => n.toFixed(1)
// One path a season; the chosen team also gets the offseason drop, dashed.
const seasons = steps => { const out = []; steps.forEach(g => { if(!out.length || out[out.length - 1][0].season !== g.season){ out.push([]) } out[out.length - 1].push(g) }); return out }
const path = steps => steps.map((g, i) => `${i ? "L" : "M"}${f(x(g))},${f(y(g.rating))}`).join("")
const grey = others.map(steps => seasons(steps).map(s => `<path class="nfOther" d="${path(s)}"/>`).join("")).join("")
const ownSeasons = seasons(own)
const drops = ownSeasons.slice(1).map((s, i) => {
const before = ownSeasons[i][ownSeasons[i].length - 1]
return `<path class="nfDrop" d="M${f(x(before))},${f(y(before.rating))}L${f(at(s[0].season, s[0].week - 1))},${f(y(s[0].start))}L${f(x(s[0]))},${f(y(s[0].rating))}"/>`
}).join("")
const line = ownSeasons.map(s => `<path class="nfLine" d="${path(s)}"/>`).join("")
const grid = scale.ticks.map(v => `<line class="${v === 0 ? "nfZero" : "nfGrid"}" x1="${pad.left}" x2="${width - pad.right}" y1="${f(y(v))}" y2="${f(y(v))}"/><text class="nfTick" x="${pad.left - 6}" y="${f(y(v) + 4)}" text-anchor="end">${nfPer100(v, 0)}</text>`).join("")
// Along the bottom: the seasons, or this season's months.
const marks = []
if(range === "season"){
const seen = {}
own.forEach(g => { const m = g.day.slice(0, 7); if(!seen[m]){ seen[m] = true; marks.push([x(g), NF_MONTHS[Number(g.day.slice(5, 7)) - 1]]) } })
}else{
ownSeasons.forEach(s => marks.push([(at(s[0].season, 1) + at(s[0].season, weeks)) / 2, String(s[0].season)]))
}
const axis = marks.map(([at, label]) => `<text class="nfTick" x="${f(at)}" y="${height - 8}" text-anchor="${range === "season" ? "start" : "middle"}">${label}</text>`).join("")
const dots = range === "season" ? own.map(g => `<circle class="nfDot" cx="${f(x(g))}" cy="${f(y(g.rating))}" r="4"/>`).join("") : ""
const end = own[own.length - 1]
const label = `<circle class="nfDot" cx="${f(x(end))}" cy="${f(y(end.rating))}" r="4"/><text class="nfEnd" x="${f(x(end) + 8)}" y="${f(y(end.rating) + 4)}">${nfPer100(end.rating)}</text>`
// A strip over each game, for the tooltip.
const strip = Math.max(4, (width - pad.left - pad.right) / span)
const hits = own.map(g => `<rect class="nfHit" tabindex="0" x="${f(x(g) - strip / 2)}" y="${pad.top}" width="${f(strip)}" height="${height - pad.top - pad.bottom}" data-tip="${nfEsc(`${nfShortDay(g.day)}, ${g.home ? "v" : "at"} ${name(g.opp)}: ${nfPer100(g.net)} that day, rating ${nfPer100(g.start)} to ${nfPer100(g.rating)}`)}"/>`).join("")
const summary = `${name(code)}: rating ${nfPer100(end.rating)} points per 100 plays against an average team after ${nfShortDay(end.day)}; ${nfPer100(own[0].start)} at the start of the period shown`
return `<svg class="nfSvg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="${nfEsc(summary)}">${grid}${grey}${drops}${line}${dots}${label}${axis}${hits}</svg>`
}

// The change over each season or month, as bars from a middle line.
function nfChangesHtml(data, code, range){
const team = data && data.teams && data.teams.find(t => t.team === code)
if(!team){ return "" }
const rows = nfChanges(data, team, range)
const reach = Math.max(0.01, ...rows.map(r => Math.abs(r.change)))
return `<div class="nfChanges">${rows.map(r => `<div class="nfChange"><span>${nfEsc(r.label)}</span><span class="cellDiv${r.change < 0 ? " neg" : ""}" style="--v:${(Math.abs(r.change) / reach).toFixed(3)}"></span><b>${nfPer100(r.change)}</b></div>`).join("")}</div>`
}

// The sentence above the chart: where the team stands and its trend.
function nfHeadlineHtml(data, code, name = c => c){
const t = data && data.teams && data.teams.find(x => x.team === code)
if(!t){ return "" }
return `<b>${nfEsc(name(code))}</b>: ${nfPer100(t.rating)} points per 100 plays against an average team, <b>${t.rank}${["th", "st", "nd", "rd"][t.rank % 100 >= 11 && t.rank % 100 <= 13 ? 0 : t.rank % 10] || "th"}</b> of ${data.teams.length}. Trend score <b>${t.trend_score}</b> of 100 (${nfTrendWord(t.trend_score).toLowerCase()}): ${nfPer100(t.trend)} over its last ${data.trend_games} games.`
}

// A team's season so far as a small line.
function nfSparkSvg(data, team){
const steps = nfSteps(data, team).filter(g => g.season === data.season)
if(steps.length < 2){ return "" }
const values = [steps[0].start, ...steps.map(g => g.rating)]
const low = Math.min(...values), high = Math.max(...values), span = high - low || 1
const points = values.map((v, i) => `${(2 + i / (values.length - 1) * 76).toFixed(1)},${(2 + (high - v) / span * 16).toFixed(1)}`).join(" ")
return `<svg class="nfSpark" viewBox="0 0 80 20" width="80" height="20" aria-hidden="true"><polyline points="${points}"/></svg>`
}

// [key, long heading, short heading, what it is]
const NF_COLUMNS = [
["rating", "Rating", "Rating", "Points per 100 plays better than an average team: a running score that every game since 2020 has moved"],
["trend_score", "Trend score", "Trend", "0 to 100: the share of six-game stretches since 2020, any team, that added less than this team's last six. 50 is flat"],
["trend", "Last six games", "Last 6", "What the team's last six games added to its rating"],
["season_change", "This season", "Season", "The change in its rating since the season began"],
]

// opts: {sort, dir, name: code => name, logo: code => html, selected: code}
function nfTableHtml(data, opts = {}){
const teams = data && data.teams
if(!teams || !teams.length){ return "" }
const name = opts.name || (c => c), logo = opts.logo || (() => "")
const key = opts.sort === "team" || NF_COLUMNS.some(c => c[0] === opts.sort) ? opts.sort : "rating"
const dir = opts.dir === 1 ? 1 : -1
const arrow = dir < 0 ? " ▼" : " ▲"
const rows = teams.map(t => ({...t, name: name(t.team)})).sort((a, b) =>
(key === "team" ? a.name.localeCompare(b.name) : Number(a[key]) - Number(b[key])) * dir || a.rank - b.rank)
const reach = col => Math.max(0.001, ...teams.map(t => Math.abs(Number(t[col]))))
const head = `<th><button class="sortHead${key === "team" ? " sorted" : ""}" data-nf-sort="team">Team${key === "team" ? arrow : ""}</button></th>`
+ NF_COLUMNS.map(([col, label, short, tip]) => `<th class="num"><button class="sortHead${key === col ? " sorted" : ""}" data-nf-sort="${col}" data-tip="${nfEsc(tip)}"><span class="headLong">${label}</span><span class="headShort">${short}</span>${key === col ? arrow : ""}</button></th>`).join("")
+ `<th class="nfSparkHead">This season</th>`
const cell = (t, col) => col === "trend_score"
? `<b>${t.trend_score}</b> <small>${nfTrendWord(t.trend_score)}</small>`
: `<span class="cellDiv${Number(t[col]) < 0 ? " neg" : ""}" style="--v:${(Math.abs(Number(t[col])) / reach(col)).toFixed(3)}"></span>${col === "rating" ? `<b>${nfPer100(t[col])}</b>` : nfPer100(t[col])}`
const body = rows.map(t => `<tr class="nfRow${t.team === opts.selected ? " nfPicked" : ""}" data-nf-team="${nfEsc(t.team)}" tabindex="0">
<td><span class="statWho pvWho"><span class="rankNo">${t.rank}</span><span class="rankWho"><b>${logo(t.team)} ${nfEsc(t.name)}</b></span></span></td>
${NF_COLUMNS.map(([col]) => `<td class="num${col === "trend_score" ? " nfTrendCell" : ""}">${cell(t, col)}</td>`).join("")}
<td class="nfSparkCell">${nfSparkSvg(data, t)}</td>
</tr>`).join("")
return `<div class="scrollbox statTableBox"><table class="statTable pvTable nfTable"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`
}

if (typeof module !== "undefined" && module.exports) {
module.exports = { NF_RANGES, NF_COLUMNS, nfPer100, nfTrendWord, nfFirstSeason, nfSteps, nfChanges, nfScale, nfChartSvg, nfChangesHtml, nfHeadlineHtml, nfSparkSvg, nfTableHtml }
}

// ---- the page ----
if (typeof document !== "undefined") {
(function(){
const section = document.getElementById("nflFormSection")
if(!section){ return }
const state = {data: null, team: null, range: "all", sort: "rating", dir: -1, width: 0}
const name = code => typeof teamName === "function" ? teamName(code, "nfl") : code
const logo = code => typeof nflLogo === "function" ? nflLogo(code, "xs") : ""
const chart = document.getElementById("nflFormChart")
function draw(){
if(!state.data){ return }
state.width = chart.clientWidth
if(!state.width){ return }                                   // the tab is hidden: drawn when it shows
chart.innerHTML = nfChartSvg(state.data, state.team, state.range, {width: state.width - 24, name})
document.getElementById("nflFormHeadline").innerHTML = nfHeadlineHtml(state.data, state.team, name)
document.getElementById("nflFormChanges").innerHTML = nfChangesHtml(state.data, state.team, state.range)
document.getElementById("nflFormChangesTitle").textContent = state.range === "season" ? "Change by month" : "Change by season"
document.getElementById("nflFormTable").innerHTML = nfTableHtml(state.data, {sort: state.sort, dir: state.dir, name, logo, selected: state.team})
document.getElementById("nflFormTeam").value = state.team
section.querySelectorAll("[data-nf-range]").forEach(b => b.classList.toggle("active", b.dataset.nfRange === state.range))
if(typeof installVizTips === "function"){ installVizTips() }
}
// nfl.js calls this when the Stats tab shows; a resize redraws to the new width.
window.renderNflForm = () => { if(chart.clientWidth !== state.width){ draw() } }
window.addEventListener("resize", window.renderNflForm)
section.addEventListener("click", e => {
const sort = e.target.closest("[data-nf-sort]"), range = e.target.closest("[data-nf-range]"), row = e.target.closest("[data-nf-team]")
if(sort){
const key = sort.dataset.nfSort
state.dir = state.sort === key ? -state.dir : (key === "team" ? 1 : -1)
state.sort = key
}else if(range){ state.range = range.dataset.nfRange }
else if(row){ state.team = row.dataset.nfTeam }
else{ return }
draw()
})
section.addEventListener("keydown", e => {
const row = e.key === "Enter" && e.target.closest ? e.target.closest("tr[data-nf-team]") : null
if(row){ state.team = row.dataset.nfTeam; draw() }
})
document.getElementById("nflFormTeam").addEventListener("change", e => { state.team = e.target.value; draw() })
fetch(`./data/nfl_form.json?t=${Date.now()}`, {cache: "no-store"})
.then(r => r.ok ? r.json() : Promise.reject(r.status))
.then(data => {
state.data = data
state.team = data.teams[0].team
document.getElementById("nflFormTeam").innerHTML = data.teams.map(t => [name(t.team), t.team]).sort((a, b) => a[0].localeCompare(b[0]))
.map(([label, code]) => `<option value="${nfEsc(code)}">${nfEsc(label)}</option>`).join("")
section.style.display = ""
draw()
})
.catch(e => console.log("no nfl_form.json yet", e))
})()
}
