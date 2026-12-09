// Today - the site's landing page. A distilled, read-only snapshot
// (stats + Beat the Streak picks + MLB/NFL game picks + college hoops)
// built from the same live docs/data files every other page reads.

// When the newest of the files read here was last written, from the
// server's Last-Modified header: what "Updated" at the top of the page
// means. (It used to be the latest game date in the files, which for a
// football week is next Monday.)
let filesUpdated = null

async function loadCSV(path){

const response = await fetch(`${path}?t=${Date.now()}`, {cache:"no-store"})

if(!response.ok){
throw new Error(`Failed to load ${path}: ${response.status}`)
}

const modified = new Date(response.headers.get("last-modified") || "")
if(!Number.isNaN(modified.getTime()) && (!filesUpdated || modified > filesUpdated)){ filesUpdated = modified }

const text = await response.text()

return Papa.parse(text, {header:true, skipEmptyLines:true}).data

}

function fmtPct(x){ return (Number(x) * 100).toFixed(1) + '%' }

function esc(s){ return String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])) }

// The one real date/slate column every picks CSV here has is "date" -
// simple lexicographic max works since it's always YYYY-MM-DD.
// "2026-10-07" -> "Wed, Oct 7"
function friendlyDate(iso){
const d = new Date(iso + 'T12:00:00')
return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString('en-US', {weekday: 'short', month: 'short', day: 'numeric'})
}

// Today's date on the viewer's clock, as the daily files write it.
function localIsoDate(d = new Date()){
return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

function latestDateStr(rows){
const dates = rows.map(r => r.date).filter(Boolean).sort()
return dates.length ? dates[dates.length - 1] : null
}

async function loadTodaysBeatTheStreak(){

const [picks, summaryRows, wave] = await Promise.all([
loadCSV("./data/beat_the_streak_picks.csv"),
loadCSV("./data/beat_the_streak_summary.csv"),
loadCSV("./data/wave.csv"),
])

const asOf = latestDateStr(picks)

const todaysPicks = picks
.filter(p => p.date === asOf)
.sort((a, b) => Number(a.rank) - Number(b.rank))

// beat_the_streak_summary.csv carries exactly one row (the all_time
// aggregate) - beat_the_streak_summary_by_version.csv is the one with a
// row per model version, not needed here.
const summary = summaryRows[0] || {}

// Qualifier: PA_L+PA_R >= 30, name = first + last, ranked by
// Approach - "today's top approach" is just the #1 row.
const qualified = wave
.filter(w => (Number(w.PA_L) + Number(w.PA_R)) >= 30)
.map(w => ({
...w,
name: `${w.name_first} ${w.name_last}`,
Approach: Number(w.Approach),
Game_Hit_Probability: Number(w.Game_Hit_Probability),
}))
.sort((a, b) => b.Approach - a.Approach)

return {asOf, todaysPicks, summary, topApproach: qualified[0] || null}

}

// groupByWeek (NFL only) groups "upcoming" by the whole (season, week) slate instead
// of a single date, since real NFL weeks span Thu/Sun/Mon (see
// how docs/summary_render.js matchupOptions picks the week for the NFL page).
async function loadGamePicksSection(prefix, {groupByWeek = false} = {}){

const [picks, summaryRows, byVersion, confidence] = await Promise.all([
loadCSV(`./data/${prefix}_picks.csv`),
loadCSV(`./data/${prefix}_summary.csv`),
loadCSV(`./data/${prefix}_summary_by_version.csv`).catch(() => []),
// NFL: how picks this sure, and picks against Vegas, have done.
prefix === 'nfl_game_picks' ? loadCSV('./data/nfl_pick_confidence.csv').catch(() => []) : Promise.resolve([]),
])

const summary = summaryRows[0] || {}
// The row for the model making picks now (by-version holds "all_time"
// plus that one).
summary.current = byVersion.find(r => r.model_version && r.model_version !== 'all_time') || null

if(!picks.length){
return {asOf: null, upcomingPicks: [], summary, confidence}
}

let upcoming
const asOf = latestDateStr(picks)

if(groupByWeek){
const slateKey = p => `${p.season}_${String(p.week).padStart(2, "0")}`
const latestSlate = picks.map(slateKey).sort().slice(-1)[0]
upcoming = picks.filter(p => slateKey(p) === latestSlate)
} else {
upcoming = picks.filter(p => p.date === asOf)
}

upcoming = upcoming.slice().sort((a, b) => a.home_team.localeCompare(b.home_team))

return {asOf, upcomingPicks: upcoming, summary, confidence}

}

// Rendering lives in summary_render.js.
function renderStats(all, top){
document.getElementById('stat-row').innerHTML = streakTilesHtml(all, top)
}

function renderPicks(todaysPicks){
document.getElementById('picks-list').innerHTML = btsPicksHtml(todaysPicks)
}

function renderGamePicks(sport, data){
const listEl = document.getElementById(`${sport}-gp-list`)
const statEl = document.getElementById(`${sport}-gp-stat-line`)
if(!data.asOf){
listEl.innerHTML = '<div class="empty-note">No games scheduled yet.</div>'
statEl.textContent = ''
return
}
// The files keep the last slate they had: in the off-season that is a game
// from weeks ago. So a sport with nothing coming drops to the bottom of
// the page as one line, instead of leading it with a stale game.
const today = localIsoDate()
if(!data.upcomingPicks.some(p => p.date >= today)){
const panel = document.getElementById(`${sport}-panel`)
const [page, name, games] = sport === "mlb" ? ["./predictive.html", "Baseball", "Beat the Streak and game picks"] : ["./nfl.html", "Football", "Game picks"]
const days = Math.round((new Date(today + "T12:00:00") - new Date(data.asOf + "T12:00:00")) / 86400000)
document.getElementById(`${sport}-gp-head`).textContent = name
statEl.innerHTML = days > 7
? `The season is over. ${games} return on ${sport === "mlb" ? "Opening Day" : "opening weekend"}. <a href="${page}">See how our picks did this year${sport === "mlb" ? " and next season's projections" : ""}</a>`
: `No ${sport === "mlb" ? "games today" : "games left this week"}. <a href="${page}">The ${sport === "mlb" ? "MLB" : "NFL"} page</a> has the season so far.`
listEl.innerHTML = ""
const key = document.getElementById(`${sport}-gp-key`)
if(key){ key.style.display = "none" }
panel.classList.add("panelQuiet")
panel.parentNode.appendChild(panel)
return
}
statEl.innerHTML = gamePicksRecordHtml(data.summary, data.summary.current)
listEl.innerHTML = gamePicksListHtml(data.upcomingPicks, sport, {confidence: data.confidence})
}

// College hoops: today's five best games by rating (cbb_render.js), shown
// only on a day with games. The full list and the bracket odds are on the
// College Hoops page.
async function loadCollegeHoops(){
try{
const response = await fetch(`./data/cbb.json?t=${Date.now()}`, {cache: "no-store"})
if(!response.ok){ return }
const data = await response.json()
const byId = cbbTeamIndex(data.teams)
const today = localIsoDate()
const games = (data.games || []).filter(g => g.date === today)
if(!games.length){ return }
document.getElementById('cbb-list').innerHTML = cbbGamesHtml(games, byId, today, 5).replace(/<div class="cbbMore">[\s\S]*?<\/div>/, "")
const record = data.record || {}
document.getElementById('cbb-stat-line').innerHTML = record.games ? `Right on <b>${record.right} of ${record.games}</b> games so far.` : ""
document.getElementById('cbb-panel').style.display = ""
}catch(e){ console.log("no cbb.json yet", e) }
}

// Football: the games that move the playoff race most (nfl_playoffs.js),
// above the week's picks. Shown only while there is a race.
async function loadPlayoffStakes(){
try{
const response = await fetch(`./data/nfl_playoff_odds.json?t=${Date.now()}`, {cache: "no-store"})
if(!response.ok){ return }
const html = poTodayHtml(await response.json(), {name: code => teamName(code, "nfl"), limit: 3})
if(!html){ return }
document.getElementById('stakes-list').innerHTML = html
document.getElementById('stakes-panel').style.display = ""
}catch(e){ console.log("no nfl_playoff_odds.json yet", e) }
}

(async () => {

const [bts, mlb, nfl] = await Promise.all([
loadTodaysBeatTheStreak(),
loadGamePicksSection('game_picks'),
loadGamePicksSection('nfl_game_picks', {groupByWeek: true}),
])

// Beat the Streak (its record tiles and today's picks) shows only on a day
// with picks - so not on off days, and not all offseason.
const btsToday = bts.asOf === localIsoDate() && bts.todaysPicks.length > 0
const latest = [bts.asOf, mlb.asOf, nfl.asOf].filter(Boolean).sort().slice(-1)[0]
// Never a date still to come: without the header, the latest game date up to today.
const updated = filesUpdated ? localIsoDate(filesUpdated) : latest && latest > localIsoDate() ? localIsoDate() : latest
document.getElementById('asof-badge').textContent = updated ? 'Updated ' + friendlyDate(updated) : 'No data yet'
if(btsToday){
renderStats(bts.summary, bts.topApproach)
renderPicks(bts.todaysPicks)
}else{
document.getElementById('stat-row').style.display = 'none'
document.getElementById('bts-panel').style.display = 'none'
}
renderGamePicks('mlb', mlb)
renderGamePicks('nfl', nfl)
loadCollegeHoops()
if(nfl.upcomingPicks.some(p => p.date >= localIsoDate())){ loadPlayoffStakes() }

})()
