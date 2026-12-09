// NFL page - separate from app.js/age-curves.js since this page is
// standalone (see docs/nfl.html). loadCSV/buildTable are copied (not
// shared - no build step in docs/, same convention every other page's JS
// already documents).

async function loadCSV(path){
const response = await fetch(`${path}?t=${Date.now()}`, {cache:"no-store"})
if(!response.ok){ throw new Error(`Failed to load ${path}: ${response.status}`) }
const text = await response.text()
return Papa.parse(text, {header:true, skipEmptyLines:true}).data
}

function buildTable(data, id, limit=null){
if(limit){ data = data.slice(0, limit) }
const el = document.getElementById(id)
if(!data.length){ el.innerHTML = "No data"; return }
let html = "<table><tr>"
Object.keys(data[0]).forEach(k=>{ html += `<th>${k}</th>` })
html += "</tr>"
data.forEach(row=>{
html += "<tr>"
Object.values(row).forEach(v=>{ html += `<td>${v}</td>` })
html += "</tr>"
})
html += "</table>"
el.innerHTML = html
}

// Copied from app.js (same "no shared build step in docs/" convention
// as loadCSV/buildTable above).
function ciLabel(low, high){
if(low === undefined || low === "" || high === undefined || high === ""){
return ""
}
return `95% CI ${(Number(low) * 100).toFixed(0)}–${(Number(high) * 100).toFixed(0)}%`
}

function significanceLabel(p){
if(p === undefined || p === "" || Number.isNaN(Number(p))){
return ""
}
const value = Number(p)
return value < 0.05
? `significant (p=${value.toFixed(3)})`
: `not significant (p=${value.toFixed(2)})`
}

const NFL_TABS = ["picks", "playoffs", "stats", "playerprops", "prospects", "payroll"]
// Old tab names in links: "#gamepicks" (now Picks), "#teamunits" (now
// Stats), "#draftboard" (now Prospects).
const NFL_TAB_ALIASES = {gamepicks: "picks", teamunits: "stats", draftboard: "prospects"}

// Which tab the page opens on: a "#stats"-style link, else Picks.
function nflDefaultTab(hash){
const name = (hash || "").replace("#", "")
const tab = NFL_TAB_ALIASES[name] || name
return NFL_TABS.includes(tab) ? tab : "picks"
}

function selectNflTab(tab){
document.querySelectorAll("#nflTabs .tabButton").forEach(btn=>{
btn.classList.toggle("active", btn.dataset.nflTab === tab)
})
// Keep the open tab in the address, so a link or a refresh lands on it.
if(window.history && window.history.replaceState){
window.history.replaceState(null, "", `#${tab}`)
}
document.getElementById("gamePicksSection").style.display = tab === "picks" ? "" : "none"
document.getElementById("nflPlayoffsSection").style.display = tab === "playoffs" ? "" : "none"
document.getElementById("draftBoardSection").style.display = tab === "prospects" ? "" : "none"
document.getElementById("playerPropsSection").style.display = tab === "playerprops" ? "" : "none"
document.getElementById("teamUnitsSection").style.display = tab === "stats" ? "" : "none"
document.getElementById("nflPayrollSection").style.display = tab === "payroll" ? "" : "none"
// The play-calling tree is drawn to the tab's width, which it only has once shown.
if(tab === "stats" && typeof renderNflTeamCalls === "function" && document.getElementById("nflTeamCalls") && document.getElementById("nflTeamCalls").clientWidth !== nflCallsWidth){ renderNflTeamCalls() }
// The form chart is drawn to the tab's width too (nfl_form.js).
if(tab === "stats" && typeof window.renderNflForm === "function"){ window.renderNflForm() }
// The Payroll tab (payroll.js) loads the first time it's opened.
if(tab === "payroll" && !nflPayrollStarted && typeof payrollView === "function"){
nflPayrollStarted = true
payrollView(PAY_NFL, "nflPay", "nflPayrollView")
}
}

let nflPayrollStarted = false

// --- NFL Automated Game Picks (nfl_game_evaluation.build_game_picks_export's
// own docs/data/nfl_game_picks_*.csv exports) - direct structural mirror
// of app.js's own game-picks section, adapted for game_id/season/week in
// place of game_pk/date-only, and "This Week's Picks" (the most recent
// real week logged, not necessarily "today" the way MLB's daily cadence
// means) in place of "Today's Picks". ---

async function loadNflGamePicks(){

let summary = []
let picks = []

try{
summary = await loadCSV("./data/nfl_game_picks_summary.csv")
}catch(e){
console.log("no nfl_game_picks_summary.csv yet", e)
}

try{
picks = await loadCSV("./data/nfl_game_picks_picks.csv")
}catch(e){
console.log("no nfl_game_picks_picks.csv yet", e)
}

let confidence = []
try{
confidence = await loadCSV("./data/nfl_pick_confidence.csv")
}catch(e){
console.log("no nfl_pick_confidence.csv yet", e)
}

let meetings = []
try{
meetings = await loadCSV("./data/nfl_matchup_history.csv")
}catch(e){
console.log("no nfl_matchup_history.csv yet", e)
}

renderNflGamePickStats(summary)
renderNflTrackRecord(confidence, summary[0], picks)
loadNflEvidence()
loadNflRanges().then(ranges => { if(ranges){ renderNflMatchup() } })
renderNflGamePickHistory(picks)
Object.assign(nflMatchup, {picks, confidence, meetings, summary: summary[0]})
startNflMatchupPicker()
loadNflWhatIf(picks)

}

// The Picks tab's matchup view: one game at a time, chosen from the
// dropdown (or a bet's button under it) - its pick card, units matchup,
// last meetings at the same home, What if? and the simulation, and any
// bets. `selected` is the game's id.
const nflMatchup = {picks: [], confidence: [], meetings: [], summary: null, selected: null}

function nflMatchupGame(){
return nflMatchup.picks.find(p => p.game_id === nflMatchup.selected) || null
}

function startNflMatchupPicker(){
const select = document.getElementById("nflMatchup")
const view = document.getElementById("nflMatchupView")
if(!select || !view){ return }
const options = matchupOptions(nflMatchup.picks)
if(!options.games.length){
select.hidden = true
view.innerHTML = "No game picks yet"
return
}
select.innerHTML = options.games.map(g => `<option value="${g.id}">${g.label}</option>`).join("")
const bets = document.getElementById("nflWeekBets")
if(bets){
bets.innerHTML = weekBetsHtml(nflMatchup.picks)
bets.onclick = event => {
const chip = event.target.closest("button[data-matchup]")
if(chip){ selectNflMatchup(chip.dataset.matchup) }
}
}
select.onchange = () => selectNflMatchup(select.value)
selectNflMatchup(options.selected)
}

// Open one game: every part of the view follows it, and What if? and the
// simulation go back to that game as posted.
function selectNflMatchup(gameId){
nflMatchup.selected = gameId
const select = document.getElementById("nflMatchup")
if(select && select.value !== gameId){ select.value = gameId }
renderNflMatchup()
if(nflWhatIf.data.this){
nflWhatIf.mode = "this"
nflWhatIf.game.this = gameId
const game = nflWhatIfGameData("this")
if(game){ nflWhatIf.state.this = whatifPostedState(game) }
renderNflWhatIf()
}
if(nflSim.profiles){ renderNflSimIdle() }
}

function renderNflMatchup(){
const p = nflMatchupGame()
const set = (id, html) => { const el = document.getElementById(id); if(el){ el.innerHTML = html } }
if(!p){ return }
set("nflMatchupPick", nflPickCardHtml(p, nflMatchup.confidence))
set("nflMatchupMeetings", pastMeetingsHtml(nflMatchup.meetings, p, "nfl"))
set("nflMatchupMeetingsTitle", `The last meetings at the ${teamName(p.home_team, "nfl")}`)
set("nflBets", betsPanelHtml([p], nflMatchup.summary, {single: true}))
renderNflMatchupUnits()
}

// The units for the open game (docs/nfl_units.js), in the default view:
// recent games weighted more, adjusted for schedule.
function renderNflMatchupUnits(){
const el = document.getElementById("nflMatchupUnits")
const p = nflMatchupGame()
if(!el || !p){ return }
const rows = unitsView(nflTeamUnits, unitsViewKey(true, true))
el.innerHTML = unitsMatchupHtml(rows, p.home_team, p.away_team)
|| `<div class="pickCard matchupCard">Unit ratings for this game aren't in yet${p.status === "pending" ? "" : " (it has been played)"}.</div>`
}

// "What if?" panel (docs/nfl_whatif.js): this week's games, or last week's
// replayed as a test case; per view, the chosen game, QBs and absences.
const NFL_WHATIF_MODES = [
{key: "this", label: "This week", file: "nfl_whatif"},
{key: "last", label: "Last week (with results)", file: "nfl_whatif_last_week"},
]
const nflWhatIf = {mode: "this", data: {}, game: {}, state: {}}

async function loadNflWhatIfFile(file){
if(window.SITE_DATA && window.SITE_DATA[file]){ return window.SITE_DATA[file] }
const response = await fetch(`./data/${file}.json?t=${Date.now()}`, {cache:"no-store"})
if(!response.ok){ throw new Error(`HTTP ${response.status}`) }
return response.json()
}

async function loadNflWhatIf(picks){

const el = document.getElementById("nflWhatIf")
loadNflSim(picks)

for(const m of NFL_WHATIF_MODES){
try{
nflWhatIf.data[m.key] = await loadNflWhatIfFile(m.file)
if(m.key === "this" && nflMatchup.selected){ nflWhatIf.game.this = nflMatchup.selected }
nflWhatIf.state[m.key] = whatifPostedState(nflWhatIfGameData(m.key) || (nflWhatIf.data[m.key].games || [])[0])
}catch(e){
console.log(`no ${m.file}.json yet`, e)
}
}
if(!nflWhatIf.data.this && !nflWhatIf.data.last){
el.innerHTML = "No upcoming games to try yet"
return
}
if(!nflWhatIf.data.this){ nflWhatIf.mode = "last" }

renderNflWhatIf()
if(nflSim.profiles && !nflSim.run){ renderNflSimIdle() }
el.addEventListener("change", onNflWhatIfChange)
el.addEventListener("click", onNflWhatIfClick)

}

function renderNflWhatIf(focusSelector){

const el = document.getElementById("nflWhatIf")
const mode = nflWhatIf.mode
const modes = NFL_WHATIF_MODES.filter(m => nflWhatIf.data[m.key]).map(m => ({...m, active: m.key === mode}))
// This week's game is the page's (the matchup dropdown); last week's
// replays have their own picker.
el.innerHTML = whatifPanelHtml(nflWhatIf.data[mode], nflWhatIf.game[mode], nflWhatIf.state[mode], {modes, follow: mode === "this"})
// Re-rendering replaces the control that changed; keep keyboard focus on it.
const again = focusSelector ? el.querySelector(focusSelector) : null
if(again){ again.focus() }
nflSimSyncSettings()

}

function onNflWhatIfChange(event){

const t = event.target
const mode = nflWhatIf.mode
const state = nflWhatIf.state[mode]
let focus = null
if(t.dataset.whatif === "game"){
nflWhatIf.game[mode] = t.value
nflWhatIf.state[mode] = whatifPostedState(nflWhatIfGameData(mode))
if(nflSim.profiles && !nflSim.run){ renderNflSimIdle() }
focus = '[data-whatif="game"]'
}else if(t.dataset.whatifQb){
state[t.dataset.whatifQb === "home" ? "homeQb" : "awayQb"] = t.value
focus = `[data-whatif-qb="${t.dataset.whatifQb}"]`
}else if(t.dataset.whatifOut){
const out = state.out[t.dataset.whatifOut]
if(t.checked){ out.add(t.value) }else{ out.delete(t.value) }
focus = `[data-whatif-out="${t.dataset.whatifOut}"][value="${CSS.escape(t.value)}"]`
}else if(t.dataset.whatifUnit){
// A unit's percent typed over (blank goes back to the absences' percent).
const [side, unit] = t.dataset.whatifUnit.split("|")
const pct = whatifParsePct(t.value)
if(pct === undefined){ delete state.unitPct[side][unit] }else{ state.unitPct[side][unit] = pct }
focus = `[data-whatif-unit="${t.dataset.whatifUnit}"]`
}else if(t.dataset.whatifPlayer){
// A player's percent for one unit (blank goes back to his default).
const [side, id, unit] = t.dataset.whatifPlayer.split("|")
const pct = whatifParsePct(t.value)
if(pct === undefined){ delete state.playerPct[side][`${id}|${unit}`] }else{ state.playerPct[side][`${id}|${unit}`] = pct }
focus = `[data-whatif-player="${CSS.escape(t.dataset.whatifPlayer)}"]`
}else{
return
}
renderNflWhatIf(focus)

}

// The game the view has open. This week's is the matchup dropdown's (none
// when that game has been played); last week's is its own picker's, the
// first until one is picked.
function nflWhatIfGameData(mode){
const games = (nflWhatIf.data[mode] || {}).games || []
const found = games.find(g => g.game_id === nflWhatIf.game[mode])
return found || (mode === "this" && nflWhatIf.game[mode] ? null : games[0])
}

function onNflWhatIfClick(event){

const t = event.target.closest("button")
if(!t){ return }
if(t.dataset.whatifMode){
nflWhatIf.mode = t.dataset.whatifMode
renderNflWhatIf(`[data-whatif-mode="${t.dataset.whatifMode}"]`)
if(nflSim.profiles && !nflSim.run){ renderNflSimIdle() }
}else if(t.dataset.whatifAction === "missed"){
const mode = nflWhatIf.mode
nflWhatIf.state[mode] = whatifMissedState(nflWhatIfGameData(mode))
renderNflWhatIf('[data-whatif-action="missed"]')
}else if(t.dataset.whatifAction === "reset"){
// Back to the game as posted (with its injury report, if it has one).
nflWhatIf.state[nflWhatIf.mode] = whatifPostedState(nflWhatIfGameData(nflWhatIf.mode))
renderNflWhatIf('[data-whatif-action="reset"]')
}else if(t.dataset.whatifAction === "clear"){
nflWhatIf.state[nflWhatIf.mode] = whatifEmptyState()
renderNflWhatIf('[data-whatif-action="clear"]')
}

}

// Game simulation (docs/nfl_sim.js): the What if? panel's game, as set
// there, played snap by snap and shown over about five minutes, or 1,000
// times at once. It's tuned so the average simulated game lands on the
// panel's win chance (as a point margin) and our predicted total; players
// marked out sit out, and the chosen QBs play.
const NFL_SIM_SECONDS = 300
const NFL_SIM_SUMMARY_GAMES = 1000
const NFL_SIM_SPEEDS = [1, 4, 16]
const nflSim = {profiles: null, totals: {}, margins: {}, weather: {}, choice: {}, run: null}

async function loadNflSim(picks){

const el = document.getElementById("nflSim")
if(!el || typeof simulateGame !== "function"){ return }
try{
nflSim.profiles = await loadNflWhatIfFile("nfl_sim_profiles")
}catch(e){
console.log("no nfl_sim_profiles.json yet", e)
return
}
for(const p of picks || []){
const total = Number(p.predicted_total) || Number(p.market_total)
if(total > 0){ nflSim.totals[p.game_id] = total }
if(p.predicted_margin !== "" && p.predicted_margin !== null && p.predicted_margin !== undefined && !Number.isNaN(Number(p.predicted_margin))){
nflSim.margins[p.game_id] = Number(p.predicted_margin)
}
const weather = srWeather(p)
if(weather){ nflSim.weather[p.game_id] = weather }
}
el.hidden = false
renderNflSimIdle()
el.addEventListener("click", onNflSimClick)
el.addEventListener("change", onNflSimWeatherChange)

}

function renderNflSimIdle(){

stopNflSim()
nflSim.run = null
const game = nflWhatIfGameData(nflWhatIf.mode)
const el = document.getElementById("nflSim")
if(!nflWhatIf.data[nflWhatIf.mode]){
el.innerHTML = ""       // the games aren't loaded yet
return
}
if(!game){
el.innerHTML = `<h4>Simulate the game</h4>
<p class="simIntro">This game has been played, so there is nothing to simulate. Pick a game still to come.</p>`
return
}
el.innerHTML = `<h4>Simulate ${whatifEsc(whatifGameLabel(game))}</h4>
<p class="simIntro helpText">Play this game out snap by snap, with its QBs and the players the injury report has out<span class="deep-only"> (or as you set them in What if? above)</span>. It takes about five minutes: a drive chart builds as it goes, and the final score comes with each team's box score and every player's stat line. Speed it up or skip to the end anytime. Or play it 1,000 times at once for how often each team wins, the likely scores and what each player averages.</p>
${nflSimWeatherHtml()}
<div class="simControls"><button class="whatIfAction" data-sim-action="start">Simulate this game</button>
<button class="whatIfAction" data-sim-action="summary">Simulate it 1,000 times</button></div>`

}

// The weather the game will be simulated in: its forecast, indoors, or -
// with no forecast yet (it comes the day before) - a dropdown to choose.
function nflSimWeatherHtml(){

const game = nflWhatIfGameData(nflWhatIf.mode)
if(!game){ return "" }
const forecast = nflSim.weather[game.game_id]
if(forecast){
return `<p class="simIntro simWeatherLine">${forecast.icon || ""} Weather: ${whatifEsc(forecast.label)}${forecast.indoor ? "" : " (the forecast)"}.</p>`
}
const chosen = nflSim.choice[game.game_id] || "typical"
const options = SIM_WEATHER_CHOICES.map(c => `<option value="${c.id}"${c.id === chosen ? " selected" : ""}>${whatifEsc(c.name)}</option>`).join("")
return `<label class="simWeatherPick">Weather <span>(no forecast yet - it comes the day before the game)</span>
<select data-sim-weather="${whatifEsc(game.game_id)}">${options}</select></label>`

}

function onNflSimWeatherChange(event){

const select = event.target.closest("select[data-sim-weather]")
if(!select){ return }
nflSim.choice[select.dataset.simWeather] = select.value

}

// The What if? game as set now: who plays, the targets, and the
// calibration to them. run(prepared) gets it once "Setting up" has painted.
function prepareNflSim(run){

const mode = nflWhatIf.mode
const data = nflWhatIf.data[mode]
const game = nflWhatIfGameData(mode)
if(!data || !game){ return }
const state = nflWhatIf.state[mode]
const p = Math.min(0.995, Math.max(0.005, whatifProbability(game, data, state).probability))
// A forecast is already in the pick's total; a chosen weather moves it
// by the points model's weather terms.
const forecast = nflSim.weather[game.game_id] || null
const chosen = forecast ? null : simWeatherChoice(nflSim.choice[game.game_id])
const weather = forecast || chosen
// The margin is the win model's (the pick's own, in points) and the total
// the points model's; What if? changes move the margin by as much as they
// move the panel's win chance from its posted one. Without a logged
// margin, it is the panel's win chance turned into points.
//
// Why (2026-11-20): the margin used to be the points model's two team
// scores apart, which run much closer together than games do (this
// season's real margins were 1.7 times as wide as it said, against 1.2
// for the win model, and it missed by more: 12.8 points to 12.1). So a
// game the pick had at 88% was simulated around a 6-point favorite and
// came out 67%.
const perPoint = Number(data.logodds_per_point) || 0.137
const asPoints = q => { const c = Math.min(0.995, Math.max(0.005, q)); return Math.log(c / (1 - c)) / perPoint }
const logged = nflSim.margins[game.game_id]
const posted = logged !== undefined ? whatifProbability(game, data, whatifPostedState(game)).probability : null
const target = {
margin: logged !== undefined ? logged + asPoints(p) - asPoints(posted) : asPoints(p),
total: (nflSim.totals[game.game_id] || 45) + simWeatherTotalShift(chosen),
probability: p,
}
const unitPcts = {home: whatifUnitPcts(game, "home", data, state), away: whatifUnitPcts(game, "away", data, state)}
const lineups = {}
for(const side of ["home", "away"]){
const id = (side === "home" ? state.homeQb : state.awayQb) || whatifListedQb(game[side])
const q = (game[side].qbs || []).find(x => x.id === id)
const qb = !q ? null : id === "average" ? {id, name: "Average starter", short: "QB"} : {id, name: q.name}
lineups[side] = simLineup(nflSim.profiles, game[side].team, state.out[side], qb)
}
const settings = {
mode, gameId: game.game_id, key: whatifStateKey(state), probability: p,
changes: whatifSettingsSummary(game, data, state), home: game.home.team,
}
const el = document.getElementById("nflSim")
stopNflSim()
el.innerHTML = `<h4>${whatifEsc(whatifGameLabel(game))}</h4><p class="simIntro">Setting up the game…</p>`
// Let "Setting up" paint before the calibration's few hundred games run.
setTimeout(() => {
const calibration = simCalibrate(nflSim.profiles, game.home.team, game.away.team, target.margin, target.total, {unitPcts, lineups, weather})
run({game, target, unitPcts, lineups, weather, settings, calibration, label: whatifGameLabel(game)})
}, 30)

}

function startNflSim(){

prepareNflSim(prep => {
const sim = simulateGame(nflSim.profiles, prep.game.home.team, prep.game.away.team, {
seed: Math.floor(Math.random() * 2147483647), edge: prep.calibration.edge, scale: prep.calibration.scale,
unitPcts: prep.unitPcts, lineups: prep.lineups, weather: prep.weather,
})
nflSim.run = {...prep, kind: "game", sim, index: 0, speed: nflSim.run && nflSim.run.speed ? nflSim.run.speed : 1, paused: false, timer: null}
renderNflSimShell()
renderNflSimFrame()
scheduleNflSim()
})

}

function startNflSimSummary(){

prepareNflSim(prep => {
const summary = simSummary(nflSim.profiles, prep.game.home.team, prep.game.away.team, {
seed: Math.floor(Math.random() * 2147483647), edge: prep.calibration.edge, scale: prep.calibration.scale,
unitPcts: prep.unitPcts, lineups: prep.lineups, weather: prep.weather,
}, NFL_SIM_SUMMARY_GAMES)
nflSim.run = {...prep, kind: "summary", summary, speed: nflSim.run && nflSim.run.speed ? nflSim.run.speed : 1}
document.getElementById("nflSim").innerHTML = `<h4>${whatifEsc(prep.label)}, ${NFL_SIM_SUMMARY_GAMES.toLocaleString()} times</h4>
${nflSimSettingsHtml(nflSim.run)}
<div class="simControls"><button class="whatIfAction" data-sim-action="start">Watch one game</button>
<button class="whatIfAction" data-sim-action="close">Done</button></div>
${simSummaryHtml(summary, prep.target)}`
nflSimSyncSettings()
})

}

function stopNflSim(){

if(nflSim.run && nflSim.run.timer){
clearTimeout(nflSim.run.timer)
nflSim.run.timer = null
}

}

function scheduleNflSim(){

const run = nflSim.run
if(!run || run.paused || run.index >= run.sim.plays.length - 1){ return }
const delay = NFL_SIM_SECONDS * 1000 / run.sim.plays.length / run.speed
run.timer = setTimeout(() => {
run.timer = null
run.index += 1
renderNflSimFrame()
scheduleNflSim()
}, delay)

}

// The controls render once per game (so keyboard focus stays put); each
// play only redraws the live part below them.
function renderNflSimShell(){

const run = nflSim.run
const speeds = NFL_SIM_SPEEDS.map(s => `<button class="tabButton${s === run.speed ? " active" : ""}" data-sim-speed="${s}">${s}×</button>`).join("")
document.getElementById("nflSim").innerHTML = `<h4>${whatifEsc(run.label)}</h4>
<div class="simControls"><div class="tabGroup">${speeds}</div>
<button class="whatIfAction" data-sim-action="pause">${run.paused ? "Resume" : "Pause"}</button>
<button class="whatIfAction" data-sim-action="skip">Skip to the final</button></div>
${nflSimSettingsHtml(run)}
<div class="simLive"></div>`
nflSimSyncSettings()

}

function renderNflSimFrame(){

const run = nflSim.run
const el = document.getElementById("nflSim")
const sim = run.sim
const play = sim.plays[run.index]
const live = el.querySelector(".simLive")
if(run.index >= sim.plays.length - 1){
el.innerHTML = `<h4>${whatifEsc(run.label)}</h4>
${simFinalHtml(sim)}
<p class="simIntro">${simCalibrationNote(sim, run.calibration, run.target)}</p>
${nflSimSettingsHtml(run)}
<div class="simControls"><button class="whatIfAction" data-sim-action="start">Simulate it again</button>
<button class="whatIfAction" data-sim-action="summary">Simulate it 1,000 times</button>
<button class="whatIfAction" data-sim-action="close">Done</button></div>
${simScoreboardHtml(sim, play)}
<h4>Team stats</h4><div class="scrollbox">${simBoxScoreHtml(sim)}</div>
<h3 class="simSubhead">Player stats</h3>${simPlayerStatsHtml(sim)}
<h4>Drive chart</h4><div class="scrollbox simDriveBox">${simDriveChartHtml(sim)}</div>
<details class="simAllPlays"><summary>Every play</summary>${simTickerHtml(sim, run.index)}</details>`
nflSimSyncSettings()
return
}
live.innerHTML = `${simScoreboardHtml(sim, play, sim.plays[run.index + 1])}
${simFieldSvg(play, sim.home, sim.away, run.weather)}
${simTickerHtml(sim, run.index, 5)}
<h4>Drive chart</h4><div class="scrollbox simDriveBox">${simDriveChartHtml(sim, run.index)}</div>`

}

// Which What if? settings a simulation was run with, and a slot for the
// note that they've since changed.
function nflSimSettingsHtml(run){

const s = run.settings
const home = typeof teamName === "function" ? teamName(s.home, "nfl") : s.home
return `<p class="simIntro simSettings">${s.changes.length
? `Simulated with ${whatifEsc(s.changes.join("; "))}`
: "Simulated as posted, with no What if? changes"} (${whatifEsc(home)} ${whatifPct(s.probability)} in the panel).${run.weather ? ` Weather: ${whatifEsc(run.weather.label)}.` : ""}</p>
<div class="simNotice"></div>`

}

// After any What if? change: a different game (or view) puts the
// simulation back to its button; new settings for the same game offer a
// rerun with them.
function nflSimSyncSettings(){

const run = nflSim.run
const el = document.getElementById("nflSim")
if(!el){ return }
// Idle: the weather line or dropdown follows the game picked above.
if(!run){
if(!el.hidden){ renderNflSimIdle() }
return
}
const mode = nflWhatIf.mode
const game = nflWhatIfGameData(mode)
if(mode !== run.settings.mode || !game || game.game_id !== run.settings.gameId){
renderNflSimIdle()
return
}
const notice = el.querySelector(".simNotice")
if(!notice){ return }
const changed = whatifStateKey(nflWhatIf.state[mode]) !== run.settings.key
notice.innerHTML = changed
? `<div class="simStale">The What if? settings have changed since ${run.kind === "summary" ? "these games were" : "this game was"} simulated. <button class="whatIfAction" data-sim-action="${run.kind === "summary" ? "summary" : "start"}">Simulate again with them</button></div>`
: ""

}

function onNflSimClick(event){

const t = event.target.closest("button")
if(!t){ return }
const run = nflSim.run
if(t.dataset.simAction === "start"){
startNflSim()
}else if(t.dataset.simAction === "summary"){
startNflSimSummary()
}else if(t.dataset.simAction === "close"){
renderNflSimIdle()
}else if(!run || run.kind !== "game"){
return
}else if(t.dataset.simAction === "pause"){
run.paused = !run.paused
t.textContent = run.paused ? "Resume" : "Pause"
stopNflSim()
scheduleNflSim()
}else if(t.dataset.simAction === "skip"){
stopNflSim()
run.index = run.sim.plays.length - 1
renderNflSimFrame()
}else if(t.dataset.simSpeed){
run.speed = Number(t.dataset.simSpeed)
t.parentElement.querySelectorAll("[data-sim-speed]").forEach(b => b.classList.toggle("active", b === t))
stopNflSim()
scheduleNflSim()
}

}

function renderNflGamePickStats(summary){

const el = document.getElementById("nflGamePickStats")
const line = document.getElementById("nflGamePickLine")

if(!summary.length){
el.innerHTML = "No picks tracked yet"
if(line){ line.textContent = "No picks tracked yet." }
return
}

const s = summary[0]

// Basic shows the record as one sentence; the tiles below are Deep dive's.
if(line){
const games = Number(s.model_vs_market_n) || 0
const picks = games ? `Right on <b>${Math.round(Number(s.model_pick_accuracy) * games)} of ${games}</b> games so far (Vegas: ${Math.round(Number(s.market_pick_accuracy) * games)} of ${games}). ` : ""
const settled = Number(s.n_bets_advised) || 0
line.innerHTML = picks + (settled ? `Bets: won <b>${s.bets_won} of ${settled}</b>.` : "No bets settled yet.") + totalLeansRecordHtml(s)
}

// `deep` tiles show only in Deep dive (docs/mode.js).
const stat = (value, label, sub, deep = false) =>
`<div class="streakStat${deep ? " deep-only" : ""}"><div class="value">${value}</div><div class="label">${label}</div>${sub ? `<div class="sub">${sub}</div>` : ""}</div>`
const pct0 = v=>v === undefined || v === "" || Number.isNaN(Number(v)) ? "-" : Math.round(Number(v) * 100) + "%"

// Plain-language headline: our picks next to Vegas's on the same games,
// then the bet record as "won N of M" and units up or down.
let html = ""
const n = Number(s.model_vs_market_n) || 0
if(n){
html += stat(`${Math.round(Number(s.model_pick_accuracy) * n)} of ${n}`, "Our picks right", "games with a Vegas line")
html += stat(`${Math.round(Number(s.market_pick_accuracy) * n)} of ${n}`, "Vegas's picks right", "same games")
}
const bets = Number(s.n_bets_advised) || 0
if(bets){
const units = Number(s.total_profit_units)
html += stat(`${s.bets_won} of ${bets}`, "Bets won", `the odds said about ${pct0(s.odds_implied_win_rate)} would win`)
html += `<div class="streakStat deep-only"><div class="value" style="color:${units >= 0 ? "var(--success)" : "var(--danger)"}">${units >= 0 ? "+" : "−"}${Math.abs(units).toFixed(1)}</div><div class="label">Units won or lost</div><div class="sub">${bets < 100 ? "too few bets to judge yet" : ""}</div></div>`
}else{
html += stat("-", "Bets won", "no bets settled yet")
}
const totals = Number(s.points_total_n) || 0
if(totals){
const inRange = Number(s.points_total_in_range)
if(Number.isFinite(inRange)){
html += stat(pct0(inRange), "Totals inside our range", `of ${totals} games &middot; the same range around Vegas's total: ${pct0(s.market_points_total_in_range)}`, true)
}
const leans = (Number(s.total_leans_won) || 0) + (Number(s.total_leans_lost) || 0)
if(leans){
const units = Number(s.total_lean_units) || 0
html += stat(`${s.total_leans_won} of ${leans}`, "Over/under leans won", `${units >= 0 ? "+" : "−"}${Math.abs(units).toFixed(1)} units at −110 &middot; 52.4% breaks even${Number(s.total_leans_pushed) ? ` &middot; ${s.total_leans_pushed} push` : ""}`)
}
const tueN = Number(s.tuesday_total_lean_clv_n) || 0
if(tueN){
const avg = Number(s.tuesday_total_lean_clv_mean) || 0
html += stat(`${avg >= 0 ? "+" : "−"}${Math.abs(avg).toFixed(1)} pts`, "Tuesday leans vs the closing line", `the earliest line &middot; ${tueN} lean${tueN === 1 ? "" : "s"}, beat the close ${s.tuesday_total_lean_clv_beat}, worse ${s.tuesday_total_lean_clv_worse}`, true)
}
const clvN = Number(s.total_lean_clv_n) || 0
if(clvN){
const avg = Number(s.total_lean_clv_mean) || 0
html += stat(`${avg >= 0 ? "+" : "−"}${Math.abs(avg).toFixed(1)} pts`, "Leans vs the closing line", `average move our way over ${clvN} lean${clvN === 1 ? "" : "s"} &middot; beat the close ${s.total_lean_clv_beat}, worse ${s.total_lean_clv_worse}`, true)
}
html += stat(`${Number(s.points_total_mae).toFixed(1)} pts`, "Our point totals missed by", `on average over ${totals} games &middot; Vegas missed by ${Number(s.market_points_total_mae).toFixed(1)}`, true)
}
el.innerHTML = html

}

// Ranges with a stated hit rate (nfl_ranges.json, ranges.js): the total and
// margin lines on a pick card, and each player prop's range and line
// checker. Loaded once; what is already drawn is redrawn when it arrives.
let nflRanges = null
let nflRangesLoading = null

function loadNflRanges(){
if(!nflRangesLoading){
nflRangesLoading = loadNflWhatIfFile("nfl_ranges").then(data => { nflRanges = data; return data }).catch(() => null)
}
return nflRangesLoading
}

// The line a reader types on a prop card: the chance over and under it.
document.addEventListener("input", event => {
const input = event.target
const box = input && input.closest ? input.closest(".propRange") : null
if(!box || !nflRanges || input.tagName !== "INPUT"){ return }
const cal = (nflRanges.props || {})[box.dataset.propCategory]
const out = box.querySelector("output")
if(cal && out){ out.innerHTML = propLineText(cal, Number(box.dataset.propProjection), input.value) }
})

// The play-calling tree under the schedule sheet on the Stats tab
// (nfl_play_calling.json, nfl_play_calling.js): the tree of the team whose
// schedule is showing (user request, 2026-11-22), drawn to the width of
// the page.
let nflPlayCalling = null
let nflCallsSide = "offense"
let nflCallsMode = "plays"
let nflCallsWidth = 0

function renderNflTeamCalls(){
const section = document.getElementById("nflTeamCallsSection"), el = document.getElementById("nflTeamCalls")
if(!section || !el){ return }
const teams = nflPlayCalling && nflPlayCalling.teams && nflPlayCalling.teams[nflScheduleTeam] ? [nflScheduleTeam] : []
section.style.display = teams.length ? "" : "none"
if(!teams.length){ el.innerHTML = ""; return }
document.querySelectorAll("#nflCallsSide [data-calls-side]").forEach(b => b.classList.toggle("active", b.dataset.callsSide === nflCallsSide))
document.querySelectorAll("#nflCallsMode [data-calls-mode]").forEach(b => b.classList.toggle("active", b.dataset.callsMode === nflCallsMode))
// The card's padding and border come off the width; a hidden tab has none yet.
nflCallsWidth = el.clientWidth
const width = Math.max(320, Math.min(886, (nflCallsWidth || 760) - 34))
el.innerHTML = teams.map(t => playCallingTreeHtml(nflPlayCalling, t, {mode: nflCallsMode, side: nflCallsSide, width, names: code => teamName(code, "nfl")})).join("")
if(typeof installVizTips === "function"){ installVizTips() }
}

function loadNflPlayCalling(){
loadNflWhatIfFile("nfl_play_calling").then(data => { nflPlayCalling = data; renderNflTeamCalls() }).catch(() => {})
}

// The wins-above-replacement table on the Stats tab (nfl_player_value.js;
// one data file per season, fetched when first chosen).
const nflValue = {seasons: [], data: {}, state: {season: null}, teamSort: "expected", teamDir: -1}

function renderNflValueTeams(){
const el = document.getElementById("nflValueTeams"), data = nflValue.data[nflValue.state.season]
if(!el || typeof wtTeamsHtml !== "function"){ return }
el.innerHTML = data ? wtTeamsHtml(data, {unit: "points", seasonGames: 17, sort: nflValue.teamSort, dir: nflValue.teamDir,
name: code => teamName(code, "nfl"), logo: code => nflLogo(code, "xs")}) : ""
}

function renderNflValue(controls = true){
const table = document.getElementById("nflValueTable")
if(!table){ return }
nflValue.state = pvState(nflValue.state)
if(controls){ document.getElementById("nflValueControls").innerHTML = pvControlsHtml(nflValue.seasons, nflValue.state) }
const data = nflValue.data[nflValue.state.season]
table.innerHTML = data ? pvTableHtml(data, nflValue.state) : "Loading..."
renderNflValueTeams()
if(typeof installVizTips === "function"){ installVizTips() }
}

function showNflValueSeason(season){
nflValue.state.season = season
if(nflValue.data[season]){ renderNflValue(); return }
renderNflValue()
loadNflWhatIfFile(`nfl_player_value_${season}`).then(data => { nflValue.data[season] = data; if(nflValue.state.season === season){ renderNflValue() } })
.catch(() => { document.getElementById("nflValueTable").innerHTML = "Player values appear after the next weekly update." })
}

// ---- Playoffs tab (nfl_playoffs.js draws it) ----
// `open`: the teams opened, each with the question its guide is on.
const nflPlayoffs = {data: null, conference: "all", open: {}}

function renderNflPlayoffs(){
const odds = document.getElementById("nflPlayoffOdds"), data = nflPlayoffs.data
if(!odds || !data){ return }
odds.innerHTML = poListHtml(data, {conference: nflPlayoffs.conference, open: nflPlayoffs.open,
name: code => teamName(code, "nfl"), logo: code => nflLogo(code, "xs")})
document.querySelectorAll("#nflPlayoffConference .tabButton").forEach(b => b.classList.toggle("active", b.dataset.poConference === nflPlayoffs.conference))
document.getElementById("nflPlayoffNote").innerHTML = data.week
? `Going into week ${data.week}: <b>${data.games_left}</b> games left, ${data.playoff_teams} playoff teams a conference.`
: `The regular season is over; this is how it finished.`
}

function loadNflPlayoffs(){
const odds = document.getElementById("nflPlayoffOdds")
if(!odds || typeof poListHtml !== "function"){ return }
loadNflWhatIfFile("nfl_playoff_odds").then(data => { nflPlayoffs.data = data; renderNflPlayoffs() })
.catch(() => { odds.innerHTML = "Playoff odds appear after the next weekly update." })
// Opening and closing a team is the browser's own; remember which are open
// so the conference buttons don't close them.
odds.addEventListener("toggle", e => {
const team = e.target.dataset && e.target.dataset.poTeam
if(!team){ return }
if(e.target.open){ if(!(team in nflPlayoffs.open)){ nflPlayoffs.open[team] = undefined } }
else{ delete nflPlayoffs.open[team] }
}, true)
// A question button redraws that team's guide only.
odds.addEventListener("click", e => {
const button = e.target.closest("[data-po-question]")
if(!button){ return }
const row = button.closest("[data-po-team]"), team = row.dataset.poTeam
nflPlayoffs.open[team] = button.dataset.poQuestion
const t = nflPlayoffs.data.teams.find(x => x.team === team)
row.querySelector(".poTeamBody").innerHTML = poTeamBodyHtml(nflPlayoffs.data, t, nflPlayoffs.open[team], code => teamName(code, "nfl"))
})
document.getElementById("nflPlayoffConference").addEventListener("click", e => {
const button = e.target.closest("[data-po-conference]")
if(button){ nflPlayoffs.conference = button.dataset.poConference; renderNflPlayoffs() }
})
}

function loadNflValue(){
if(!document.getElementById("nflValueTable")){ return }
loadNflWhatIfFile("nfl_player_value").then(index => {
nflValue.seasons = index.seasons || []
if(nflValue.seasons.length){ showNflValueSeason(nflValue.seasons[0]) }
}).catch(() => { document.getElementById("nflValueTable").innerHTML = "Player values appear after the next weekly update." })
}

function wireNflValue(){
const controls = document.getElementById("nflValueControls"), table = document.getElementById("nflValueTable")
if(!controls || !table){ return }
const set = changes => { Object.assign(nflValue.state, changes, {limit: 50}); renderNflValue() }
controls.addEventListener("click", e => {
const side = e.target.closest("[data-pv-side]")
if(side){ set({side: side.dataset.pvSide, pos: "all"}) }
})
controls.addEventListener("change", e => {
const field = e.target.closest("select[data-pv]")
if(!field){ return }
if(field.dataset.pv === "season"){ showNflValueSeason(Number(field.value)) }
else if(field.dataset.pv === "pos"){ set({pos: field.value, side: field.value === "all" ? nflValue.state.side : pvSideOf(field.value)}) }
else{ set({[field.dataset.pv]: field.value}) }
})
// Typing redraws the table only, so the box keeps its cursor.
controls.addEventListener("input", e => {
const field = e.target.closest("input[data-pv='search']")
if(field){ Object.assign(nflValue.state, {search: field.value, limit: 50}); renderNflValue(false) }
})
table.addEventListener("click", e => {
const sort = e.target.closest("[data-sort]")
if(sort){
const key = sort.dataset.sort
nflValue.state.dir = nflValue.state.sort === key ? -nflValue.state.dir : -1
nflValue.state.sort = key
renderNflValue(false)
return
}
if(e.target.closest("[data-pv-more]")){ nflValue.state.limit = 100000; renderNflValue(false) }
})
const teams = document.getElementById("nflValueTeams")
if(teams){ teams.addEventListener("click", e => {
const sort = e.target.closest("[data-team-sort]")
if(!sort){ return }
nflValue.teamDir = nflValue.teamSort === sort.dataset.teamSort ? -nflValue.teamDir : -1
nflValue.teamSort = sort.dataset.teamSort
renderNflValueTeams()
if(typeof installVizTips === "function"){ installVizTips() }
}) }
}

function wireNflTeamCalls(){
const pick = (id, key, set) => {
const group = document.getElementById(id)
if(group){ group.addEventListener("click", e => { const b = e.target.closest(`[data-${key}]`); if(b){ set(b); renderNflTeamCalls() } }) }
}
pick("nflCallsSide", "calls-side", b => { nflCallsSide = b.dataset.callsSide })
pick("nflCallsMode", "calls-mode", b => { nflCallsMode = b.dataset.callsMode })
// Redraw when the page's width changes (a turned phone, a resized window).
let timer = null
window.addEventListener("resize", () => {
clearTimeout(timer)
timer = setTimeout(() => { const el = document.getElementById("nflTeamCalls"); if(el && el.clientWidth && el.clientWidth !== nflCallsWidth){ renderNflTeamCalls() } }, 150)
})
}

// How strong the evidence is behind each kind of bet (bet_evidence.json):
// its own section under the track record, left out if the file is missing.
async function loadNflEvidence(){
const el = document.getElementById("nflEvidence")
const section = document.getElementById("nflEvidenceSection")
if(!el || !section){ return }
try{
const data = await loadNflWhatIfFile("bet_evidence")
const rows = (data.series || []).filter(s => s.key.startsWith("nfl_"))
const html = evidenceHtml({...data, series: rows}, "nfl_spread_replay", Math.min(720, Math.max(300, el.clientWidth || 720)))
el.innerHTML = html
section.style.display = html ? "" : "none"
if(typeof installVizTips === "function"){ installVizTips() }
}catch(e){
section.style.display = "none"
}
}

// How our picks have done this season: our confidence against Vegas's as
// a cross tab, then the other kinds of pick.
function renderNflTrackRecord(confidence, summary, picks){
const el = document.getElementById("nflTrackRecord")
if(!el){ return }
const html = pickCrossTabHtml(picks) + trackRecordTableHtml(confidence, summary)
el.innerHTML = html
document.getElementById("nflTrackRecordSection").style.display = html ? "" : "none"
}

// One game's pick card: who we say and Vegas says, the case for and
// against, who's out, the spread and total next to ours, each team's EPA.
function nflPickCardHtml(p, confidence){

const statusLabels = {
win: "We were right",
loss: "We were wrong",
not_played: "Postponed",
pending: "Not played yet",
}
const pct0 = v=>v !== undefined && v !== null && v !== "" && !Number.isNaN(Number(v)) ? Math.round(Number(v) * 100) + "%" : ""

const away = teamName(p.away_team, "nfl")
const home = teamName(p.home_team, "nfl")
const pick = teamName(p.predicted_winner, "nfl")
const rangeLines = gameRangeLines(nflRanges, p, home, away)
const matchup = p.predicted_winner === p.home_team ? `${away} at <b>${home}</b>` : `<b>${away}</b> at ${home}`
const vegas = pct0(p.market_predicted_winner_probability)

const betUnits = Number(p.bet_units)
const betAdvised = betUnits > 0
const betLine = betAdvised
? `<div class="pickStatus">Bet ${teamName(p.bet_team, "nfl")} &middot; ${betUnits.toFixed(1)} units</div>`
: ""

const report = p.injury_report === "after" ? "after" : "before"
const changed = report === "after" && p.before_report_winner
&& (p.before_report_winner !== p.predicted_winner || Math.round(Number(p.before_report_probability) * 100) !== Math.round(Number(p.predicted_probability) * 100))
const reportNote = report === "after"
? `<div class="reportNote"><b>After the final injury report</b>${changed ? ` &middot; before it: ${teamName(p.before_report_winner, "nfl")} ${pct0(p.before_report_probability)}` : ""}</div>`
: `<div class="reportNote"><b>Before the final injury report</b></div>`

// The numbers under the case, as three small tiles instead of a run of
// sentences: the spread, how the margin is likely to land, the total.
const spread = spreadInfo(p, "nfl")
const marginLine = rangeLines.find(line => line.startsWith("Margin")) || ""
const [marginHalf, marginMost] = marginLine.replace(/^Margin: /, "").split("; ")
const totalWide = rangeLines.find(line => !line.startsWith("Margin")) || ""
const total = totalPointsText(p).replace(/^Total points: we say /, "").split("&nbsp;&middot; ")
const sentence = t => t ? t.charAt(0).toUpperCase() + t.slice(1) : ""
const tiles = [
spread ? `<div class="mcTile"><div class="mcLabel">Spread</div>
<div class="mcValue">${spread.ours === "it even" ? "Even" : sentence(spread.ours)}</div>
<div class="mcSub">Vegas has ${spread.vegas}${spread.side ? ` &middot; our side: ${spread.side} ${spread.sideLine}${({win: ", covered", loss: ", didn't cover", push: ", push"})[spread.result] || ""}` : ""} ${spreadBetBadgeHtml(p, "nfl")}</div>
${spreadBet(p, "nfl") || p.spread_bet_held ? `<div class="mcSub">${spreadNote(p, "nfl")}</div>` : ""}</div>` : "",
marginHalf ? `<div class="mcTile"><div class="mcLabel">Likely margin</div>
<div class="mcValue">${sentence(marginHalf.replace(/^half the time /, ""))}</div>
<div class="mcSub">Half the time it lands there${marginMost ? `; ${marginMost}` : ""}.</div></div>` : "",
totalPointsText(p) ? `<div class="mcTile"><div class="mcLabel">Total points</div>
<div class="mcValue">${total[0]} ${totalLeanBadgeHtml(p)}</div>
<div class="mcSub">${total[1] ? `${total[1]} &middot; ` : ""}half the time it lands in our range${totalWide ? `; ${totalWide.charAt(0).toLowerCase() + totalWide.slice(1)}` : ""}.</div></div>` : "",
].join("")

return `
<div class="pickCard matchCard ${p.status} report-${report}${betAdvised ? " recommended" : ""}">
<div class="mcHead"><div class="pickName">${matchup}</div><div class="pickStatus mcStatus">${statusLabels[p.status] || p.status}</div></div>
<div class="mcHero">
<div class="mcFig"><b>${pct0(p.predicted_probability)}</b><span>${pick} to win${vegas ? ` &middot; Vegas ${vegas}` : ""}</span></div>
${pickBarHtml(p, "nfl")}
</div>
${trackRecordNote(p, confidence) ? `<div class="pickNote">${trackRecordNote(p, confidence)}</div>` : ""}
${pickReasonsHtml(p, "nfl")}
${injuryLineHtml(p, "nfl")}
${tiles ? `<div class="mcTiles">${tiles}</div>` : ""}
${teamEpaHtml(p, "nfl")}
${reportNote}
${betLine}
</div>
`

}

function renderNflGamePickHistory(picks){

const sorted = picks
.slice()
.sort((a,b)=>b.date.localeCompare(a.date) || Number(b.predicted_probability) - Number(a.predicted_probability))

const results = {
win: "✓ Right",
loss: "✗ Wrong",
not_played: "Postponed",
pending: "Not played yet",
}
const pct0 = v=>v !== undefined && v !== null && v !== "" && !Number.isNaN(Number(v)) ? Math.round(Number(v) * 100) + "%" : "-"

const shown = sorted.slice(0, 100)
const anyBets = shown.some(p=>Number(p.bet_units) > 0)
const anyTotals = shown.some(p=>p.predicted_total !== undefined && p.predicted_total !== "")
const betCell = p=>{
if(!(Number(p.bet_units) > 0)){ return "-" }
const profit = Number(p.bet_profit_units)
const settled = p.bet_profit_units !== undefined && p.bet_profit_units !== "" && !Number.isNaN(profit)
? (profit >= 0 ? `, won ${profit.toFixed(1)}` : `, lost ${Math.abs(profit).toFixed(1)}`)
: ""
return `${teamName(p.bet_team, "nfl")} ${Number(p.bet_units).toFixed(1)} units${settled}`
}

const formatted = shown.map(p=>{
const row = {
"Week": p.week,
"Game": `${teamName(p.away_team, "nfl")} at ${teamName(p.home_team, "nfl")}`,
"Our pick": teamName(p.predicted_winner, "nfl"),
"We said": pct0(p.predicted_probability),
"Vegas said": pct0(p.market_predicted_winner_probability),
"Result": results[p.status] || p.status,
}
if(anyTotals){
const num = v=>v !== undefined && v !== "" && !Number.isNaN(Number(v)) ? Number(v) : null
const low = num(p.predicted_total_low), high = num(p.predicted_total_high), actual = num(p.actual_total)
row["Total: we said"] = num(p.predicted_total) === null ? "-" : low !== null && high !== null ? `${low}–${high}` : Math.round(num(p.predicted_total))
row["Total: Vegas"] = num(p.market_total) === null ? "-" : num(p.market_total)
row["Total: actual"] = actual === null ? "-" : actual
row["In our range"] = actual === null || low === null || high === null ? "-"
: p.total_range_result === "over" || p.total_range_result === "under" ? `No: ${num(p.total_range_miss)} ${p.total_range_result}` : "Yes"
const lean = totalLean(p)
const tue = p.tuesday_total_lean === "over" || p.tuesday_total_lean === "under" ? p.tuesday_total_lean : null
const tueClv = num(p.tuesday_total_lean_clv)
row["Tuesday lean"] = p.tuesday_total_lean_held ? "Held (starters in doubt)" : !tue ? "-" : `${tue === "over" ? "Over" : "Under"} ${num(p.tuesday_total_lean_line)}${{win: ", won", loss: ", lost", push: ", push"}[p.tuesday_total_lean_result] || ""}${tueClv !== null ? ` (${tueClv > 0 ? "+" : tueClv < 0 ? "−" : ""}${Math.abs(tueClv)} vs close)` : ""}`
row["Total lean"] = !lean ? "-" : `${lean.side === "over" ? "Over" : "Under"} ${lean.line}${{win: ", won", loss: ", lost", push: ", push"}[lean.result] || ""}${lean.close !== null && lean.clv !== null ? ` (closed ${lean.close}, ${lean.clv > 0 ? "+" : lean.clv < 0 ? "−" : ""}${Math.abs(lean.clv)})` : ""}`
}
if(anyBets){ row["Bet"] = betCell(p) }
return row
})

buildTable(
formatted,
"nflGamePickHistoryTable"
)

}

// Real NFL draft-eligible college consensus board - rendering logic
// (prepareConsensusColumns/formatConsensusValue/buildConsensusTable)
// lives in docs/consensus_board.js (loaded via its own script tag
// before this file - see that file's own comment for why), shared with
// docs/prospects.js's own two MLB boards rather than reimplemented here.
async function loadNflDraftBoard(){
try{
const draftBoard = await loadCSV("./data/nfl_draft_board.csv")
buildConsensusTable(draftBoard, "nflDraftBoardTable",
"The big boards for the next NFL draft haven't been published yet - this board fills in once they are.")
}catch(e){
console.log("no nfl_draft_board.csv yet", e)
buildConsensusTable([], "nflDraftBoardTable")
}
}

// Real, matchup-based player prop rankings - rendering logic
// (formatPlayerPropsValue/buildPlayerPropsTable) lives in
// docs/player_props.js (loaded via its own script tag before this
// file - see that file's own comment for why), a different real shape
// from a consensus board's own "multiple sources agree on one rank"
// output, so it isn't forced through consensus_board.js's
// buildConsensusTable.
let nflTeamUnits = []
let nflTeamUnitsSort = "team"

function renderNflTeamUnits(){
const recency = document.getElementById("nflUnitsRecency")
const sos = document.getElementById("nflUnitsSos")
const rows = unitsView(nflTeamUnits, unitsViewKey(recency && recency.checked, sos && sos.checked))
document.getElementById("nflUnitByes").innerHTML =
rows.length ? byeTableHtml(rows) : ""
const el = document.getElementById("nflTeamUnitsTable")
el.innerHTML = unitsTableHtml(rows, nflTeamUnitsSort)
el.querySelectorAll("th[data-units-sort]").forEach(th=>{
th.onclick = ()=>{ nflTeamUnitsSort = th.dataset.unitsSort; renderNflTeamUnits() }
})
}

;["nflUnitsRecency", "nflUnitsSos"].forEach(id=>{
const box = document.getElementById(id)
if(box){ box.onchange = ()=>renderNflTeamUnits() }
})

async function loadNflTeamUnits(){
try{
nflTeamUnits = await loadCSV("./data/nfl_team_units.csv")
}catch(e){
console.log("no nfl_team_units.csv yet", e)
nflTeamUnits = []
}
const week = nflTeamUnits.length ? nflTeamUnits[0].week : ""
const asOf = document.getElementById("nflTeamUnitsWeek")
if(asOf){ asOf.textContent = week ? `Going into week ${week}.` : "" }
renderNflTeamUnits()
renderNflMatchupUnits()
}

// Cards (the default) or the sortable table, same rows either way.
function selectNflPropView(view){
document.querySelectorAll(".propViewSwitch .tabButton").forEach(btn=>{
btn.classList.toggle("active", btn.dataset.propView === view)
})
document.getElementById("nflPropCardsView").style.display = view === "cards" ? "" : "none"
document.getElementById("nflPlayerPropsTable").style.display = view === "table" ? "" : "none"
}

async function loadNflPlayerProps(){
// Team units first, so each prop row can show the units behind it.
await loadNflTeamUnits()
try{
const props = await loadCSV("./data/nfl_player_props.csv")
const units = unitsByTeam(nflTeamUnits)
const ranges = await loadNflRanges()
buildPlayerPropsSection(props, "nflPlayerPropsGame", "nflPlayerPropsTable", units, rows=>{
document.getElementById("nflPropLean").innerHTML = leanChartHtml(rows)
document.getElementById("nflPropCards").innerHTML = propCardsHtml(rows, units, ranges)
})
}catch(e){
console.log("no nfl_player_props.csv yet", e)
buildPlayerPropsSection([], "nflPlayerPropsGame", "nflPlayerPropsTable", null, ()=>{
document.getElementById("nflPropLean").innerHTML = ""
document.getElementById("nflPropCards").innerHTML = propCardsHtml([], null)
})
}
try{
const floors = await loadCSV("./data/nfl_position_floors.csv")
buildPositionFloorsSection(floors, "nflPositionFloorTabs", "nflPositionFloorGame", "nflPositionFloorTable")
}catch(e){
console.log("no nfl_position_floors.csv yet", e)
buildPositionFloorsSection([], "nflPositionFloorTabs", "nflPositionFloorGame", "nflPositionFloorTable")
}
}

// ---- Stats tab (nfl_stats.js) ----
// Picking a team crumples the schedule sheet on show and unfolds the new
// one (CSS animations shared with the MLB Stats page).

let nflScheduleRows = []
let nflScheduleTeam = ""
let nflTeamRowsCache = []
let nflSelectedTeams = []
let nflPlayers = []
let nflPlayerPosition = "QB"
let nflPlayerView = "season"
let nflPlayerSort = ""
let nflPlayerMatches = []
let nflUnfoldTimer = null

function showNflSchedule(team){
const sheet = document.getElementById("nflScheduleSheet")
if(!sheet){ return }
nflScheduleTeam = team
renderNflTeamCalls()
document.getElementById("nflSchedulePicker").innerHTML =
nflSchedulePickerHtml([...new Set(nflScheduleRows.map(r => r.team))], team)
const unfold = () => {
sheet.classList.remove("crumpling", "unfolding")
sheet.innerHTML = nflScheduleSheetHtml(nflScheduleRows, team)
void sheet.offsetWidth
sheet.classList.add("unfolding")
clearTimeout(nflUnfoldTimer)
nflUnfoldTimer = setTimeout(() => sheet.classList.remove("unfolding"), 1400)
}
const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
if(sheet.childElementCount && !reduced){
sheet.classList.remove("unfolding")
sheet.classList.add("crumpling")
setTimeout(unfold, 650)
}else{
unfold()
}
}

function renderNflTeams(){
document.getElementById("nflPowerRankings").innerHTML = nflPowerRankingsHtml(nflTeamRowsCache, nflSelectedTeams)
document.getElementById("nflTeamProfile").innerHTML = nflTeamProfileHtml(nflSelectedTeams, nflTeamRowsCache)
}

function renderNflPlayers(){
document.querySelectorAll("#nflPlayerPositions [data-position]").forEach(b => b.classList.toggle("active", b.dataset.position === nflPlayerPosition))
document.querySelectorAll("#nflPlayerView [data-player-view]").forEach(b => b.classList.toggle("active", b.dataset.playerView === nflPlayerView))
document.getElementById("nflPlayerTable").innerHTML = nflPlayerTableHtml(nflPlayers, nflPlayerPosition, nflPlayerSort, nflPlayerView)
}

function showNflPlayer(player){
document.getElementById("nflPlayerResult").innerHTML = player ? nflPlayerCardHtml(player, nflPlayers, nflPlayerView) : ""
}

function wireNflStats(){
document.getElementById("nflSchedulePicker").addEventListener("click", e => {
const button = e.target.closest("[data-sched-team]")
if(button && button.dataset.schedTeam !== nflScheduleTeam){ showNflSchedule(button.dataset.schedTeam) }
})
document.getElementById("nflPowerRankings").addEventListener("click", e => {
const button = e.target.closest("[data-team]")
if(!button){ return }
const team = button.dataset.team
if(nflSelectedTeams.includes(team) && nflSelectedTeams.length > 1){
nflSelectedTeams = nflSelectedTeams.filter(t => t !== team)
}else{
nflSelectedTeams = nflSelectedTeams.filter(t => t !== team).concat(team).slice(-2)
}
renderNflTeams()
document.getElementById("nflTeamProfile").scrollIntoView({ behavior: "smooth", block: "nearest" })
})
document.getElementById("nflPlayerPositions").addEventListener("click", e => {
const button = e.target.closest("[data-position]")
if(button){ nflPlayerPosition = button.dataset.position; nflPlayerSort = ""; renderNflPlayers() }
})
document.getElementById("nflPlayerView").addEventListener("click", e => {
const button = e.target.closest("[data-player-view]")
if(button){ nflPlayerView = button.dataset.playerView; renderNflPlayers() }
})
document.getElementById("nflPlayerTable").addEventListener("click", e => {
const head = e.target.closest("[data-sort]")
if(head){ nflPlayerSort = head.dataset.sort; renderNflPlayers() }
})
const input = document.getElementById("nflPlayerSearch")
const search = () => {
const query = input.value.trim().toLowerCase()
nflPlayerMatches = query ? nflPlayers.filter(p => String(p.player_name).toLowerCase().includes(query)).slice(0, 8) : []
document.getElementById("nflPlayerChoices").innerHTML = query ? nflPlayerSuggestionsHtml(nflPlayerMatches) : ""
}
input.addEventListener("input", search)
input.addEventListener("keydown", e => {
if(e.key === "Enter"){ search(); showNflPlayer(nflPlayerMatches[0]); document.getElementById("nflPlayerChoices").innerHTML = "" }
})
document.getElementById("nflPlayerChoices").addEventListener("click", e => {
const button = e.target.closest(".playerChoice")
if(!button){ return }
showNflPlayer(nflPlayerMatches[Number(button.dataset.index)])
document.getElementById("nflPlayerChoices").innerHTML = ""
})
}

async function loadNflStats(){
if(!document.getElementById("nflScheduleSheet")){ return }
const optional = async path => { try{ return await loadCSV(path) }catch(e){ console.log(`no ${path} yet`, e); return [] } }
const [schedule, stats, players, units] = await Promise.all([
optional("./data/nfl_team_schedule.csv"), optional("./data/nfl_team_stats.csv"),
optional("./data/nfl_player_stats.csv"), optional("./data/nfl_team_units.csv"),
])
nflScheduleRows = schedule
nflTeamRowsCache = nflTeamRows(stats, units)
nflPlayers = players
const top = nflTeamRowsCache.slice().sort((a, b) => Number(b.net_epa_play) - Number(a.net_epa_play))[0]
if(top){ nflSelectedTeams = [top.team] }
renderNflTeams()
loadNflPlayCalling()
loadNflValue()
loadNflPlayoffs()
renderNflPlayers()
const best = players.filter(p => p.position === "QB").sort((a, b) => Number(b.epa_db) - Number(a.epa_db))[0]
showNflPlayer(best)
if(schedule.length){ showNflSchedule(top && schedule.some(r => r.team === top.team) ? top.team : schedule[0].team) }
else{ document.getElementById("nflSchedulePicker").innerHTML = "Schedules appear after the next weekly update." }
}

installVizTips()
wireNflStats()
wireNflTeamCalls()
wireNflValue()


loadNflStats()

loadNflGamePicks()

loadNflDraftBoard()

loadNflPlayerProps()

selectNflTab(nflDefaultTab(window.location.hash))
