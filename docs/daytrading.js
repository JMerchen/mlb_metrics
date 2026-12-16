// The day-trading page (daytrading/index.html): the stocks likeliest to
// make a big move in the next session, each opening into its last three
// months of forecast against what happened, and how the forecast has done.
// scripts/build_daytrading.py writes the data (docs/data/daytrading.json);
// src/mlb_metrics/daytrading.py has the method.

const DT_DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
const DT_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

function dtEsc(text){
return String(text == null ? "" : text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;")
}

// "2026-12-15" -> "Tue, Dec 15" (the date as written, whatever the reader's time zone).
function dtDay(iso, weekday = true){
const [y, m, d] = String(iso).slice(0, 10).split("-").map(Number)
if(!y || !m || !d){ return "" }
const date = new Date(Date.UTC(y, m - 1, d))
return `${weekday ? DT_DAYS[date.getUTCDay()] + ", " : ""}${DT_MONTHS[m - 1]} ${d}`
}

function dtPct(value, digits = 1){
return Number.isFinite(Number(value)) ? `${Number(value).toFixed(digits)}%` : "-"
}

// A chance, never shown as a certainty.
function dtChance(value){
const v = Number(value)
if(!Number.isFinite(v)){ return "-" }
return v >= 99.5 ? "&gt;99%" : v < 0.5 ? "&lt;1%" : `${Math.round(v)}%`
}

function dtDollars(millions){
const m = Number(millions)
if(!Number.isFinite(m)){ return "-" }
return m >= 1000 ? `$${(m / 1000).toFixed(1)} billion` : `$${Math.round(m)} million`
}

function dtTimes(value){
return Number.isFinite(Number(value)) ? `${Number(value).toFixed(1)}&times;` : "-"
}

// Is the list for a day already gone? `today` is the reader's date, "YYYY-MM-DD".
function dtIsStale(data, today){
return Boolean(data && data.for_date && today && String(data.for_date) < String(today))
}

// The lines under the page title: the day, and what kind of day it looks like.
function dtHeadlineHtml(data, today){
if(!data || !data.stocks || !data.stocks.length){ return "" }
const big = Math.round(data.big_range_pct)
const mood = data.typical.expected >= data.typical.usual * 1.1 ? "a busier day than usual" : data.typical.expected <= data.typical.usual * 0.9 ? "a quieter day than usual" : "about a normal day"
const stale = dtIsStale(data, today) ? `<p class="recordLine dtStale"><b>This list was for ${dtEsc(dtDay(data.for_date))}.</b> The next one has not been built yet; it is made each trading day before the open.</p>` : ""
const movers = data.movers_count || data.stocks.filter(s => s.rank != null).length
const inPlay = data.in_play_count != null ? `, and the ${data.in_play_count} in play: expected to move furthest beyond their own last month` : ""
return `${stale}<p class="recordLine">For <b>${dtEsc(dtDay(data.for_date))}</b>, from prices through ${dtEsc(dtDay(data.prices_through))}'s close: `
+ `the ${movers} stocks most likely to move at least ${big}% between their low and high${inPlay}. The typical stock we watch is expected to move ${dtPct(data.typical.expected)} (its usual is ${dtPct(data.typical.usual)}): ${mood}. `
+ `${data.likely} of ${data.watched} have a better-than-even chance of a ${big}% day.</p>`
}

// One stock's last months: each day's real range as a thin bar, what we
// expected that morning as a line, and the coming session's forecast with
// its band at the right edge.
function dtChartSvg(stock, opts = {}){
const history = stock && stock.history
if(!history || history.length < 5){ return "" }
const width = Math.max(300, Math.round(opts.width || 720)), height = width < 520 ? 200 : 240
const pad = {left: 40, right: 58, top: 12, bottom: 26}
const n = history.length
const top = dtNiceTop(Math.max(stock.high, ...history.map(h => Math.max(h[1], h[2]))))
const step = (width - pad.left - pad.right) / (n + 1)
const x = i => pad.left + (i + 0.5) * step
const y = v => pad.top + (1 - Math.min(v, top.max) / top.max) * (height - pad.top - pad.bottom)
const f = v => v.toFixed(1)
const base = y(0)
const grid = top.ticks.map(v => `<line class="${v === 0 ? "nfZero" : "nfGrid"}" x1="${pad.left}" x2="${width - pad.right}" y1="${f(y(v))}" y2="${f(y(v))}"/><text class="nfTick" x="${pad.left - 6}" y="${f(y(v) + 4)}" text-anchor="end">${v}%</text>`).join("")
const barWidth = Math.max(1.5, Math.min(6, step - 2))
const bars = history.map((h, i) => `<rect class="dtBar${h[3] ? " dtReport" : ""}" x="${f(x(i) - barWidth / 2)}" y="${f(y(h[1]))}" width="${f(barWidth)}" height="${f(Math.max(1, base - y(h[1])))}" rx="${Math.min(2, barWidth / 2).toFixed(1)}"/>`).join("")
const line = `<path class="nfLine" d="${history.map((h, i) => `${i ? "L" : "M"}${f(x(i))},${f(y(h[2]))}`).join("")}L${f(x(n))},${f(y(stock.expected))}"/>`
const next = `<line class="dtBand" x1="${f(x(n))}" x2="${f(x(n))}" y1="${f(y(stock.high))}" y2="${f(y(stock.low))}"/><circle class="nfDot" cx="${f(x(n))}" cy="${f(y(stock.expected))}" r="4"/>`
+ `<text class="nfEnd" x="${f(x(n) + 8)}" y="${f(y(stock.expected) + 4)}">${dtPct(stock.expected)}</text>`
// Along the bottom: the first trading day of each month.
const marks = []
history.forEach((h, i) => { if(i && h[0].slice(0, 7) !== history[i - 1][0].slice(0, 7)){ marks.push([x(i), DT_MONTHS[Number(h[0].slice(5, 7)) - 1]]) } })
const axis = marks.map(([at, label]) => `<text class="nfTick" x="${f(at)}" y="${height - 8}">${label}</text>`).join("")
const hits = history.map((h, i) => `<rect class="nfHit" tabindex="0" x="${f(x(i) - step / 2)}" y="${pad.top}" width="${f(step)}" height="${height - pad.top - pad.bottom}" data-tip="${dtEsc(`${dtDay(h[0])}: moved ${dtPct(h[1])}, expected ${dtPct(h[2])}${h[3] ? " (earnings day)" : ""}`)}"/>`).join("")
+ `<rect class="nfHit" tabindex="0" x="${f(x(n) - step / 2)}" y="${pad.top}" width="${f(step + pad.right - 4)}" height="${height - pad.top - pad.bottom}" data-tip="${dtEsc(`${dtDay(opts.forDate || "")}: expected ${dtPct(stock.expected)}, 8 days in 10 between ${dtPct(stock.low)} and ${dtPct(stock.high)}`)}"/>`
const missed = history.reduce((sum, h) => sum + Math.abs(h[1] - h[2]), 0) / n
const summary = `${stock.symbol}: daily range over the last ${n} trading days against what was expected each morning (off by ${missed.toFixed(1)} points on average); expected next: ${stock.expected}%`
return `<svg class="nfSvg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="${dtEsc(summary)}">${grid}${bars}${line}${next}${axis}${hits}</svg>`
}

// A round top for a percent axis, and its tick marks.
function dtNiceTop(value){
const steps = [1, 2, 2.5, 5, 10, 20, 25, 50]
const step = steps.find(s => value / s <= 4.2) || 100
const max = Math.max(step, Math.ceil(value / step - 1e-9) * step)
const ticks = []
for(let v = 0; v <= max + 1e-9; v += step){ ticks.push(Number(v.toFixed(2))) }
return {max, ticks}
}

// The typical stock's range over the last year: real against expected.
function dtMarketSvg(data, opts = {}){
const rows = data && data.market
if(!rows || rows.length < 20){ return "" }
const width = Math.max(300, Math.round(opts.width || 900)), height = width < 520 ? 200 : 260
const pad = {left: 40, right: 58, top: 12, bottom: 26}
const top = dtNiceTop(Math.max(...rows.map(r => Math.max(r[1], r[2]))))
const x = i => pad.left + i / (rows.length - 1) * (width - pad.left - pad.right)
const y = v => pad.top + (1 - v / top.max) * (height - pad.top - pad.bottom)
const f = v => v.toFixed(1)
const grid = top.ticks.map(v => `<line class="${v === 0 ? "nfZero" : "nfGrid"}" x1="${pad.left}" x2="${width - pad.right}" y1="${f(y(v))}" y2="${f(y(v))}"/><text class="nfTick" x="${pad.left - 6}" y="${f(y(v) + 4)}" text-anchor="end">${v}%</text>`).join("")
const path = col => rows.map((r, i) => `${i ? "L" : "M"}${f(x(i))},${f(y(r[col]))}`).join("")
const marks = []
rows.forEach((r, i) => { if(i && r[0].slice(0, 7) !== rows[i - 1][0].slice(0, 7)){ marks.push([x(i), DT_MONTHS[Number(r[0].slice(5, 7)) - 1]]) } })
const every = marks.length > 8 && width < 520 ? 2 : 1
const axis = marks.filter((m, i) => i % every === 0).map(([at, label]) => `<text class="nfTick" x="${f(at)}" y="${height - 8}">${label}</text>`).join("")
const end = rows[rows.length - 1]
const strip = (width - pad.left - pad.right) / (rows.length - 1)
const hits = rows.map((r, i) => `<rect class="nfHit" tabindex="0" x="${f(x(i) - strip / 2)}" y="${pad.top}" width="${f(strip)}" height="${height - pad.top - pad.bottom}" data-tip="${dtEsc(`${dtDay(r[0])}: the typical stock moved ${dtPct(r[1], 2)}, expected ${dtPct(r[2], 2)}`)}"/>`).join("")
const summary = `The typical stock's daily range over the last ${rows.length} trading days, real against expected; latest ${end[1]}% against ${end[2]}% expected`
return `<svg class="nfSvg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="${dtEsc(summary)}"><g>${grid}</g><path class="dtActual" d="${path(1)}"/><path class="nfLine" d="${path(2)}"/>`
+ `<circle class="nfDot" cx="${f(x(rows.length - 1))}" cy="${f(y(end[2]))}" r="4"/><text class="nfEnd" x="${f(x(rows.length - 1) + 8)}" y="${f(y(end[2]) + 4)}">${dtPct(end[2])}</text>${axis}${hits}</svg>`
}

// What opens under a stock: the chart and the guides a trader would use.
function dtStockBodyHtml(data, stock, opts = {}){
const chart = dtChartSvg(stock, {width: opts.width, forDate: data.for_date})
const facts = [
["Expected range", `${dtPct(stock.expected)}`, `8 days in 10 it should land between ${dtPct(stock.low)} and ${dtPct(stock.high)}; its usual is ${dtPct(stock.usual)}${stock.month != null ? `, and it averaged ${dtPct(stock.month)} a day over the last month` : ""}.`],
["Stop guide", `${dtPct(stock.stop)} from the open`, `3 days in 4, a stock's smaller move from its open (up or down) stayed inside this, so a stop set tighter is mostly hit by noise. Not a stop for a long: placed this far below the open, it was hit on 60% of days.`],
["Target guide", `${dtPct(stock.target)} from the open`, `Half of days, a stock's larger move from its open (up or down) reached this. Above the open as a long's target, it was reached on 26% of days.`],
["Position size", `${dtTimes(stock.size)}`, `Against the average stock among the biggest movers, for the same money at risk: the further a stock is expected to move, the smaller the position.`],
["Trades", `${dtDollars(stock.dollar_volume_m)} a day`, `Its average over the last month. Last close $${Number(stock.close).toFixed(2)}.`],
]
return `${stock.earnings ? `<p class="dtNote"><b>Earnings day.</b> ${dtEsc(dtDay(data.for_date))} is the first session after its quarterly report. On those days the range has run about twice the usual, and much of it can come at the open.</p>` : ""}`
+ `<div class="dtChart">${chart}</div>`
+ `<div class="vizKey dtKey"><span><i class="dtKeyBar"></i>What it moved, low to high</span><span><i class="dtKeyReport"></i>Earnings day</span><span><i class="dtKeyLine"></i>What we expected that morning</span><span><i class="dtKeyBand"></i>Where 8 days in 10 should land</span></div>`
+ `<dl class="dtFacts">${facts.map(([label, value, note]) => `<div><dt>${label}</dt><dd><b>${value}</b><small>${note}</small></dd></div>`).join("")}</dl>`
}

// The two lists. "movers": the likeliest to make a big move, best chance
// first. "in_play": those expected to move furthest beyond their own last
// month. A stock can be on both.
const DT_VIEWS = {
movers: {label: "Biggest movers", note: "The stocks most likely to move 3% or more today: mostly stocks that are always active. Tested on 2019&ndash;2026 prices, pullback set-ups (buying a dip back to the day&rsquo;s average price) did better on these."},
in_play: {label: "In play", note: "Stocks expected to move furthest beyond their own last month, among those expected to move 3% or more: something is different about them today. Tested on 2019&ndash;2026 prices, breakout set-ups (buying a break above the early high) did better on these, in seven years of eight."},
}

function dtViewStocks(data, view){
if(!data || !data.stocks){ return [] }
if(view === "in_play"){ return data.stocks.filter(s => s.in_play_rank != null).sort((a, b) => a.in_play_rank - b.in_play_rank) }
return data.stocks.filter(s => s.rank != null).sort((a, b) => a.rank - b.rank)
}

function dtViewNoteHtml(data, view){
const v = DT_VIEWS[view] || DT_VIEWS.movers
return `<p class="dtText dtViewNote">${v.note}</p>`
}

function dtListHtml(data, opts = {}){
const view = opts.view === "in_play" ? "in_play" : "movers"
const stocks = dtViewStocks(data, view)
if(!stocks.length){ return view === "in_play" ? `<p class="recordLine">No stock is in play today: none expected to move ${data ? Math.round(data.big_range_pct) : 3}% stands out from its own last month.</p>` : "" }
const open = opts.open || {}
const big = Math.round(data.big_range_pct)
const chance = s => `<span class="prob dtChance"><span class="cellBar" style="--v:${(Math.min(100, Math.max(0, s.confidence)) / 100).toFixed(3)}"></span><span class="srOnly">Chance of a ${big}% day </span><b class="probFig">${dtChance(s.confidence)}</b></span>`
const month = s => `<span class="prob dtChance dtMonth"><span class="cellBar" style="--v:${Math.min(1, Math.max(0, ((s.vs_month || 1) - 0.5) / 1.5)).toFixed(3)}"></span><span class="srOnly">Against its last month </span><b class="probFig">${dtTimes(s.vs_month)}</b></span>`
const range = s => `<span class="mkt"><span class="srOnly">Expected range </span><b>${dtPct(s.expected)}</b><small class="dtBandText"> ${s.low.toFixed(1)}&ndash;${s.high.toFixed(1)}</small></span>`
const head = view === "in_play"
? `<div class="gameListHead dtListHead" aria-hidden="true"><span>Stock</span><span>Against its last month</span><span>Expected range</span><span>Chance of a ${big}%+ day</span><span></span></div>`
: `<div class="gameListHead dtListHead" aria-hidden="true"><span>Stock</span><span>Chance of a ${big}%+ day</span><span>Expected range</span><span>Against its usual</span><span></span></div>`
return head + stocks.map(s => {
const number = view === "in_play" ? s.in_play_rank : s.rank
const both = view === "in_play" ? (s.rank != null ? ` &middot; <span class="dtTag">Also a mover</span>` : "") : (s.in_play_rank != null ? ` &middot; <span class="dtTag">In play</span>` : "")
const cells = view === "in_play"
? `${month(s)}${range(s)}<span class="mkt dtUsual"><span class="srOnly">Chance of a ${big}% day </span>${dtChance(s.confidence)}</span>`
: `${chance(s)}${range(s)}<span class="mkt dtUsual"><span class="srOnly">Against its usual </span>${dtTimes(s.expected / s.usual)}</span>`
return `<details class="game dtStock" data-dt-stock="${dtEsc(s.symbol)}"${s.symbol in open ? " open" : ""}>
<summary>
<div class="poTeamName dtName"><span class="rankNo">${number}</span><b>${dtEsc(s.symbol)}</b><small>${dtEsc(s.name)}${s.earnings ? ` &middot; <span class="dtTag">Earnings</span>` : ""}${both}</small></div>
${cells}
<span class="gameMore" aria-hidden="true"></span>
</summary>
<div class="gameDetail poTeamBody dtBody">${s.symbol in open ? dtStockBodyHtml(data, s, opts) : ""}</div>
</details>`
}).join("")
}

// How the published lists have done so far, in a sentence.
function dtRecordHtml(record, backtest){
const tested = backtest ? `Replayed over ${backtest.first_year}&ndash;${backtest.last_year}, the daily ${backtest.list_size} were given a ${dtPct(backtest.list.said, 0)} chance on average and made the move ${dtPct(backtest.list.happened, 0)} of the time.` : ""
if(!record || !record.picks){
return `<p class="recordLine">No published list has been graded yet: each day's list is checked against what the stocks did once the session is over, and the running count will show here. ${tested}</p>`
}
const days = record.days === 1 ? "1 day" : `${record.days} days`
return `<p class="recordLine"><b>Since ${dtEsc(dtDay(record.first_day, false))}:</b> ${record.picks.toLocaleString("en-US")} picks over ${days}. We gave them a <b>${dtPct(record.said, 0)}</b> chance of a big day on average and <b>${dtPct(record.happened, 0)}</b> had one. `
+ `They moved ${dtPct(record.actual_range)} on average against ${dtPct(record.expected_range)} expected, and ${dtPct(record.in_band, 0)} landed inside the band meant to hold 80%. ${tested}</p>`
}

function dtTable(head, rows){
return `<div class="scrollbox statTableBox"><table class="statTable pvTable dtTable"><thead><tr>${head.map((h, i) => `<th${i ? ` class="num"` : ""}>${h}</th>`).join("")}</tr></thead><tbody>`
+ rows.map(r => `<tr>${r.map((c, i) => `<td${i ? ` class="num"` : ""}>${c}</td>`).join("")}</tr>`).join("") + `</tbody></table></div>`
}

function dtBar(value){
return `<span class="cellBar" style="--v:${(Math.min(100, Math.max(0, value)) / 100).toFixed(3)}"></span>`
}

// The test on years the model was not fitted on: said against happened,
// by place on the list, and year by year.
function dtBacktestHtml(test){
if(!test || !test.bands){ return "" }
const big = Math.round(test.big_range_pct)
const said = dtTable(["When we said", "Stock-days", `A ${big}%+ day came`], test.bands.map(b => [`${b.from}&ndash;${b.to}% (average ${dtPct(b.said, 0)})`, b.n.toLocaleString("en-US"), `${dtBar(b.happened)}<b>${dtPct(b.happened, 0)}</b>`]))
const ranks = dtTable(["Place on the day's ranking", "We said", `A ${big}%+ day came`, "Average range"], test.ranks.map(r => [`${r.from}&ndash;${r.to}${r.from > test.list_size ? " (off the list)" : ""}`, dtPct(r.said, 0), `${dtBar(r.happened)}<b>${dtPct(r.happened, 0)}</b>`, dtPct(r.range, 2)]))
const years = dtTable(["Year", "We said", `A ${big}%+ day came`, "The list's average range", "A typical stock's"], test.years.map(y => [String(y.year), dtPct(y.said, 0), `${dtBar(y.happened)}<b>${dtPct(y.happened, 0)}</b>`, dtPct(y.range, 2), dtPct(y.typical_range, 2)]))
return `<p class="sectionIntro">Every trading day from ${test.first_year} through ${dtEsc(dtDay(test.through, false))}, ${test.last_year}, forecast by a model that had seen only the years before it: ${test.stock_days.toLocaleString("en-US")} stock-days. `
+ `Any stock on any day made a ${big}% move ${dtPct(test.base_rate, 0)} of the time. The ${test.list_size} we would have listed made one <b>${dtPct(test.list.happened, 0)}</b> of the time, against the ${dtPct(test.list.said, 0)} we gave them, `
+ `and moved ${dtPct(test.list.range, 2)} on average: a typical stock moved ${dtPct(test.list.typical_range, 2)}, simply listing last month's ${test.list_size} widest movers got ${dtPct(test.list.last_month_list_range, 2)}, and knowing the answers in advance would have got ${dtPct(test.list.best_possible_range, 2)}. `
+ `The band meant to hold 80% of ranges held ${dtPct(test.in_band, 0)}.</p>`
+ `<h4>Did the chances hold up?</h4>${said}`
+ `<h4>Why ${test.list_size} stocks?</h4><p class="sectionIntro">Past place ${test.list_size} the chance of a big day drops to a coin flip, so a longer list would be adding stocks we have no real reason to expect a move from.</p>${ranks}`
+ `<h4>Year by year</h4>${years}`
}

if (typeof module !== "undefined") {
module.exports = { DT_VIEWS, dtEsc, dtDay, dtPct, dtChance, dtDollars, dtTimes, dtIsStale, dtHeadlineHtml, dtNiceTop, dtChartSvg, dtMarketSvg, dtStockBodyHtml, dtViewStocks, dtViewNoteHtml, dtListHtml, dtRecordHtml, dtBacktestHtml }
}

// ---- the page ----
if (typeof document !== "undefined") {
(function(){
const section = document.getElementById("dayTrading")
if(!section){ return }
const base = section.dataset.base || "."
const state = {data: null, test: null, open: {}, width: 0, view: "movers"}
const list = document.getElementById("dtList"), market = document.getElementById("dtMarket")
const today = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}` }
const bodyWidth = () => Math.max(280, list.clientWidth - (list.clientWidth < 560 ? 12 : 56))
function draw(){
if(!state.data){ return }
state.width = list.clientWidth
document.getElementById("dtHeadline").innerHTML = dtHeadlineHtml(state.data, today())
list.innerHTML = dtListHtml(state.data, {open: state.open, width: bodyWidth(), view: state.view})
const views = document.getElementById("dtView")
if(views){
views.innerHTML = Object.entries(DT_VIEWS).map(([key, v]) => {
const count = dtViewStocks(state.data, key).length
return `<button type="button" class="tabButton${key === state.view ? " active" : ""}" data-dt-view="${key}" aria-pressed="${key === state.view}">${v.label} <span class="dtCount">${count}</span></button>`
}).join("")
document.getElementById("dtViewNote").innerHTML = dtViewNoteHtml(state.data, state.view)
}
market.innerHTML = dtMarketSvg(state.data, {width: market.clientWidth - 24})
document.getElementById("dtRecord").innerHTML = dtRecordHtml(state.data.record, state.test)
document.getElementById("dtBacktest").innerHTML = dtBacktestHtml(state.test)
if(typeof installVizTips === "function"){ installVizTips() }
}
// Opening a stock draws its chart then, not fifty charts up front.
list.addEventListener("toggle", e => {
const row = e.target.closest ? e.target.closest("[data-dt-stock]") : null
if(!row || !state.data){ return }
const symbol = row.dataset.dtStock
if(row.open){
state.open[symbol] = true
const stock = state.data.stocks.find(s => s.symbol === symbol)
row.querySelector(".dtBody").innerHTML = dtStockBodyHtml(state.data, stock, {width: bodyWidth()})
if(typeof installVizTips === "function"){ installVizTips() }
}else{ delete state.open[symbol] }
}, true)
const viewSwitch = document.getElementById("dtView")
if(viewSwitch){
viewSwitch.addEventListener("click", e => {
const button = e.target.closest ? e.target.closest("[data-dt-view]") : null
if(!button || button.dataset.dtView === state.view){ return }
state.view = button.dataset.dtView
state.open = {}
draw()
})
}
window.addEventListener("resize", () => { if(list.clientWidth !== state.width){ draw() } })
window.addEventListener("srmodechange", draw)                 // the yearly chart is hidden, and so unmeasured, in Basic
const load = name => fetch(`${base}/data/${name}.json?t=${Date.now()}`, {cache: "no-store"}).then(r => r.ok ? r.json() : Promise.reject(r.status))
load("daytrading_backtest").catch(() => null).then(test => { state.test = test; return load("daytrading") })
.then(data => { state.data = data; section.classList.add("dtReady"); draw() })
.catch(e => { document.getElementById("dtHeadline").innerHTML = `<p class="recordLine">The list has not been built yet.</p>`; console.log("no daytrading.json yet", e) })
})()
}
