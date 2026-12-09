// MLB preseason projections (docs/data/mlb_projections.json, built by
// scripts/build_mlb_projections.py from src/mlb_metrics/mlb_projections.py):
// each team's projected wins for next season, the range most seasons land
// in, and its playoff chances. Pure functions returning HTML strings, so
// node tests can check them; the block at the end puts them on the MLB
// Picks page.

function mpEsc(s){ return String(s === undefined || s === null ? "" : s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[c])) }

// A chance as a whole percent; the ends say "<1%" and ">99%" (a
// simulation cannot tell a sure thing from a nearly sure one).
function mpPct(p){
const v = Number(p)
if(!Number.isFinite(v)){ return "-" }
if(v < 0.005){ return "<1%" }
if(v > 0.995){ return ">99%" }
return `${Math.round(v * 100)}%`
}

// The win scale the range bars are drawn on.
const MP_SCALE = [50, 110]
function mpAt(wins){ return Math.max(0, Math.min(100, (Number(wins) - MP_SCALE[0]) / (MP_SCALE[1] - MP_SCALE[0]) * 100)) }

// [key, long heading, short heading, what it is, Deep dive only]
const MP_COLUMNS = [
["projected_wins", "Projected wins", "Wins", "Average wins over the simulated seasons, with the range 8 seasons in 10 land in", false],
["playoffs", "Make the playoffs", "Playoffs", "Seasons in which it was one of its league's six playoff teams", false],
["division_title", "Win the division", "Division", "Seasons in which it won its division", false],
["bye", "First-round bye", "Bye", "Seasons in which it was one of its league's top two division winners", true],
["pennant", "Win the pennant", "Pennant", "Seasons in which it reached the World Series", true],
["world_series", "Win the World Series", "Title", "Seasons in which it won the World Series", false],
]

function mpSort(teams, key, dir){
const value = t => key === "team" ? String(t.name || t.team) : Number(t[key])
return teams.slice().sort((a, b) => {
const x = value(a), y = value(b)
const order = key === "team" ? x.localeCompare(y) : x - y
return order ? order * dir : Number(b.projected_wins) - Number(a.projected_wins) || String(a.team).localeCompare(String(b.team))
})
}

// One team's wins: the figure, the range in words, and a bar from the low
// end to the high end with a dot at the average.
function mpWinsHtml(t){
const low = mpAt(t.wins_low), high = mpAt(t.wins_high)
const label = `${Math.round(t.projected_wins)} wins; 8 seasons in 10 between ${t.wins_low} and ${t.wins_high}`
return `<span class="mpWins"><span class="mpRange" role="img" aria-label="${mpEsc(label)}"><span class="mpRangeSpan" style="left:${low.toFixed(1)}%;width:${(high - low).toFixed(1)}%"></span><span class="mpRangeDot" style="left:${mpAt(t.projected_wins).toFixed(1)}%"></span></span><b>${Math.round(t.projected_wins)}</b><small>${t.wins_low}&ndash;${t.wins_high}</small></span>`
}

// opts: {league: "all" | "AL" | "NL", sort, dir, name: code => name, logo: code => html}
function mpTableHtml(data, opts = {}){
const teams = data && data.teams
if(!teams || !teams.length){ return "" }
const name = opts.name || (code => code), logo = opts.logo || (() => "")
const league = opts.league === "AL" || opts.league === "NL" ? opts.league : "all"
const key = opts.sort === "team" || MP_COLUMNS.some(c => c[0] === opts.sort) ? opts.sort : "projected_wins"
const dir = opts.dir === 1 ? 1 : -1
const arrow = dir < 0 ? " ▼" : " ▲"
const rows = mpSort(teams.filter(t => league === "all" || t.league === league).map(t => ({...t, name: name(t.team)})), key, dir)
const head = `<th><button class="sortHead${key === "team" ? " sorted" : ""}" data-mp-sort="team">Team${key === "team" ? arrow : ""}</button></th>`
+ MP_COLUMNS.map(([col, label, short, tip, deep]) => `<th class="num${deep ? " deep-only" : ""}${col === "division_title" ? " mpWide" : ""}"><button class="sortHead${key === col ? " sorted" : ""}" data-mp-sort="${col}" data-tip="${mpEsc(tip)}"><span class="headLong">${label}</span><span class="headShort">${short}</span>${key === col ? arrow : ""}</button></th>`).join("")
const body = rows.map((t, i) => {
const last = t.last_wins === undefined ? "" : `${t.last_wins}-${t.last_losses} last year &middot; `
return `<tr>
<td><span class="statWho pvWho"><span class="rankNo">${i + 1}</span><span class="rankWho"><b>${logo(t.team)} ${mpEsc(t.name)}</b><small>${last}${mpEsc(t.division)}</small></span></span></td>
${MP_COLUMNS.map(([col, , , , deep]) => `<td class="num${deep ? " deep-only" : ""}${col === "projected_wins" ? " mpWinsCell" : ""}${col === "division_title" ? " mpWide" : ""}">${col === "projected_wins" ? mpWinsHtml(t) : mpPct(t[col])}</td>`).join("")}
</tr>`
}).join("")
return `<div class="scrollbox statTableBox"><table class="statTable pvTable mpTable"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`
}

// A sentence above the table: the season, and the favorites.
function mpSummaryHtml(data, name = code => code){
const teams = data && data.teams
if(!teams || !teams.length){ return "" }
const top = teams.slice().sort((a, b) => b.world_series - a.world_series).slice(0, 3)
return `The ${data.season} season played out <b>${Number(data.sims).toLocaleString("en-US")}</b> times from the last three seasons' results. Likeliest champions: ${top.map(t => `${mpEsc(name(t.team))} ${mpPct(t.world_series)}`).join(", ")}.`
}

if (typeof module !== "undefined" && module.exports) {
module.exports = { MP_COLUMNS, mpPct, mpAt, mpSort, mpWinsHtml, mpTableHtml, mpSummaryHtml }
}

// ---- the page ----
if (typeof document !== "undefined") {
(function(){
const section = document.getElementById("mlbProjectionSection")
if(!section){ return }
const state = {data: null, league: "all", sort: "projected_wins", dir: -1}
const table = document.getElementById("mlbProjectionTable")
const name = code => typeof teamName === "function" ? teamName(code, "mlb") : code
const logo = code => typeof mlbLogo === "function" ? mlbLogo(code, "xs") : ""
function render(){
if(!state.data){ return }
table.innerHTML = mpTableHtml(state.data, {league: state.league, sort: state.sort, dir: state.dir, name, logo})
document.getElementById("mlbProjectionTitle").textContent = `${state.data.season} projections`
document.getElementById("mlbProjectionSummary").innerHTML = mpSummaryHtml(state.data, name)
section.querySelectorAll("[data-mp-league]").forEach(b => b.classList.toggle("active", b.dataset.mpLeague === state.league))
if(typeof installVizTips === "function"){ installVizTips() }
}
section.addEventListener("click", e => {
const sort = e.target.closest("[data-mp-sort]"), league = e.target.closest("[data-mp-league]")
if(sort){
const key = sort.dataset.mpSort
state.dir = state.sort === key ? -state.dir : (key === "team" ? 1 : -1)
state.sort = key
render()
}else if(league){
state.league = league.dataset.mpLeague
render()
}
})
fetch(`./data/mlb_projections.json?t=${Date.now()}`, {cache: "no-store"})
.then(r => r.ok ? r.json() : Promise.reject(r.status))
.then(data => {
// A preseason projection: shown until that season's last regular-season day.
const over = new Date(`${data.season}-10-05T00:00:00`)
if(new Date() > over){ return }
state.data = data
section.style.display = ""
render()
})
.catch(e => console.log("no mlb_projections.json yet", e))
})()
}
