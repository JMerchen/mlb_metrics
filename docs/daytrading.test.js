// Tests for docs/daytrading.js: the day-trading page's list, charts and record.
const test = require("node:test")
const assert = require("node:assert")
const dt = require("./daytrading.js")

const text = html => html.replace(/<\/?[a-zA-Z][^>]*>/g, " ").replace(/&middot;/g, "·").replace(/&ndash;/g, "-").replace(/&times;/g, "x").replace(/&gt;/g, ">").replace(/&lt;/g, "<").replace(/\s+/g, " ").trim()

function stock(over = {}){
const history = []
for(let i = 0; i < 30; i++){
const day = new Date(Date.UTC(2026, 10, 2 + i))
history.push([day.toISOString().slice(0, 10), 3 + (i % 5), 4, i === 12 ? 1 : 0])
}
return {rank: 1, symbol: "AAA", name: "Triple A & Sons", sector: "Tech", confidence: 91.4, expected: 5.2, low: 3.3, high: 8.6, usual: 4.0, earnings: false,
stop: 1.7, target: 3.9, size: 0.8, dollar_volume_m: 1974, close: 252.12, history, ...over}
}

function page(over = {}){
return {for_date: "2026-12-15", prices_through: "2026-12-14", big_range_pct: 3, watched: 503, likely: 175, typical: {expected: 2.6, usual: 2.7},
stocks: [stock(), stock({rank: 2, symbol: "BBB", name: "Bee", confidence: 99.8, earnings: true, dollar_volume_m: 86})],
market: Array.from({length: 40}, (_, i) => [new Date(Date.UTC(2026, 9, 1 + i)).toISOString().slice(0, 10), 2 + (i % 3) * 0.2, 2.2]),
record: {picks: 0, days: 0}, ...over}
}

test("a date reads as written, whatever the reader's time zone", () => {
assert.strictEqual(dt.dtDay("2026-12-15"), "Tue, Dec 15")
assert.strictEqual(dt.dtDay("2026-12-15", false), "Dec 15")
assert.strictEqual(dt.dtDay(""), "")
})

test("a chance is never shown as a certainty", () => {
assert.strictEqual(dt.dtChance(99.7), "&gt;99%")
assert.strictEqual(dt.dtChance(0.3), "&lt;1%")
assert.strictEqual(dt.dtChance(86.4), "86%")
assert.strictEqual(dt.dtChance(undefined), "-")
})

test("dollars traded read in millions or billions", () => {
assert.strictEqual(dt.dtDollars(86), "$86 million")
assert.strictEqual(dt.dtDollars(3317), "$3.3 billion")
})

test("the headline names the day, the prices it came from and the kind of day it looks like", () => {
const line = text(dt.dtHeadlineHtml(page(), "2026-12-15"))
assert.match(line, /For Tue, Dec 15 ?, from prices through Mon, Dec 14's close: the 2 stocks most likely to move at least 3% between their low and high\./)
assert.match(text(dt.dtHeadlineHtml(page({movers_count: 2, in_play_count: 3}), "2026-12-15")), /the 2 stocks most likely to move at least 3% between their low and high, and the 3 in play: expected to move furthest beyond their own last month\./)
assert.match(line, /from prices through Mon, Dec 14's close/)
assert.match(line, /expected to move 2\.6% \(its usual is 2\.7%\): about a normal day/)
assert.match(line, /175 of 503 have a better-than-even chance/)
assert.match(text(dt.dtHeadlineHtml(page({typical: {expected: 3.4, usual: 2.7}}), "2026-12-15")), /a busier day than usual/)
assert.match(text(dt.dtHeadlineHtml(page({typical: {expected: 2.0, usual: 2.7}}), "2026-12-15")), /a quieter day than usual/)
assert.strictEqual(dt.dtHeadlineHtml(null, "2026-12-15"), "")
})

test("a list for a day already gone says so", () => {
assert.ok(dt.dtIsStale(page(), "2026-12-16"))
assert.ok(!dt.dtIsStale(page(), "2026-12-15") && !dt.dtIsStale(page(), "2026-12-13"))
assert.match(text(dt.dtHeadlineHtml(page(), "2026-12-16")), /This list was for Tue, Dec 15\. The next one has not been built yet/)
assert.doesNotMatch(text(dt.dtHeadlineHtml(page(), "2026-12-15")), /This list was for/)
})

test("the list is a row a stock with its chance, range and how that compares with its usual", () => {
const html = dt.dtListHtml(page())
assert.strictEqual((html.match(/<details class="game dtStock"/g) || []).length, 2)
const rows = text(html)
assert.match(rows, /Stock Chance of a 3%\+ day Expected range Against its usual/)
assert.match(rows, /1 AAA Triple A &amp; Sons Chance of a 3% day 91% Expected range 5\.2% 3\.3-8\.6 Against its usual 1\.3x/)
assert.match(rows, /2 BBB Bee · Earnings Chance of a 3% day >99%/)
assert.match(html, /--v:0\.914/)                                // the bar is the chance
assert.doesNotMatch(html, /<svg/)                              // charts are drawn when a stock is opened
assert.match(dt.dtListHtml(page(), {open: {BBB: true}}), /data-dt-stock="BBB" open>[\s\S]*<svg/)
assert.strictEqual(dt.dtListHtml({stocks: []}), "")
})

test("an opened stock shows its chart and the guides, in words", () => {
const body = text(dt.dtStockBodyHtml(page(), stock(), {width: 700}))
assert.match(body, /Expected range 5\.2% 8 days in 10 it should land between 3\.3% and 8\.6%; its usual is 4\.0%/)
assert.match(body, /Stop guide 1\.7% from the open 3 days in 4/)
assert.match(body, /Target guide 3\.9% from the open Half of days/)
assert.match(body, /Position size 0\.8x/)
assert.match(body, /Trades \$2\.0 billion a day .* Last close \$252\.12/)
assert.doesNotMatch(body, /Earnings day\. /)
assert.match(text(dt.dtStockBodyHtml(page(), stock({earnings: true}), {width: 700})), /Earnings day\. Tue, Dec 15 is the first session after its quarterly report/)
})

test("the stock chart has a bar a day, the forecast line and the coming day's band", () => {
const svg = dt.dtChartSvg(stock(), {width: 700, forDate: "2026-12-15"})
assert.strictEqual((svg.match(/class="dtBar/g) || []).length, 30)
assert.strictEqual((svg.match(/class="dtBar dtReport"/g) || []).length, 1)      // the earnings day stands out
assert.strictEqual((svg.match(/class="nfLine"/g) || []).length, 1)
assert.match(svg, /class="dtBand"/)
assert.match(svg, /class="nfEnd"[^>]*>5\.2%</)                    // the coming day is labeled
assert.strictEqual((svg.match(/class="nfHit"/g) || []).length, 31)              // a tooltip a day, and one for the forecast
assert.match(svg, /data-tip="Mon, Nov 2: moved 3\.0%, expected 4\.0%"/)
assert.match(svg, /data-tip="Sat, Nov 14: moved 5\.0%, expected 4\.0% \(earnings day\)"/)
assert.match(svg, /data-tip="Tue, Dec 15: expected 5\.2%, 8 days in 10 between 3\.3% and 8\.6%"/)
assert.match(svg, /aria-label="AAA: daily range over the last 30 trading days/)
assert.match(svg, />Dec</)                                        // months along the bottom
assert.strictEqual(dt.dtChartSvg(stock({history: []})), "")
})

test("the axis tops out on a round number above the data", () => {
assert.deepStrictEqual(dt.dtNiceTop(19.3), {max: 20, ticks: [0, 5, 10, 15, 20]})
assert.deepStrictEqual(dt.dtNiceTop(3.1), {max: 4, ticks: [0, 1, 2, 3, 4]})
assert.deepStrictEqual(dt.dtNiceTop(8.6).ticks, [0, 2.5, 5, 7.5, 10])
})

test("the market chart draws the typical stock's real range against the expected one", () => {
const svg = dt.dtMarketSvg(page(), {width: 900})
assert.strictEqual((svg.match(/class="dtActual"/g) || []).length, 1)
assert.strictEqual((svg.match(/class="nfLine"/g) || []).length, 1)
assert.strictEqual((svg.match(/class="nfHit"/g) || []).length, 40)
assert.match(svg, /data-tip="Thu, Oct 1: the typical stock moved 2\.00%, expected 2\.20%"/)
assert.strictEqual(dt.dtMarketSvg({market: []}), "")
})

const TEST = {first_year: 2019, last_year: 2026, through: "2026-12-14", stock_days: 978058, big_range_pct: 3, list_size: 50, base_rate: 27.5,
list: {said: 74.5, happened: 75.1, range: 4.91, typical_range: 2.66, best_possible_range: 5.86, last_month_list_range: 4.71},
in_band: 80.5, bands: [{from: 0, to: 10, n: 314000, said: 5.0, happened: 4.7}, {from: 70, to: 80, n: 31000, said: 74.9, happened: 74.5}],
ranks: [{from: 1, to: 10, said: 92.4, happened: 93.1, range: 6.75}, {from: 51, to: 100, said: 49.4, happened: 48.7, range: 3.4}],
years: [{year: 2019, said: 55.1, happened: 53.2, range: 3.62, typical_range: 2.04}]}

test("before any list is graded the record says so and gives the replay", () => {
const line = text(dt.dtRecordHtml({picks: 0, days: 0}, TEST))
assert.match(line, /No published list has been graded yet/)
assert.match(line, /Replayed over 2019-2026, the daily 50 were given a 75% chance on average and made the move 75% of the time/)
assert.match(text(dt.dtRecordHtml(null, null)), /No published list has been graded yet/)
})

test("the record gives what was said against what happened", () => {
const line = text(dt.dtRecordHtml({picks: 1500, days: 30, first_day: "2026-12-15", last_day: "2027-01-28", said: 74.2, happened: 76.9, expected_range: 4.8, actual_range: 5.1, in_band: 79.2}, TEST))
assert.match(line, /Since Dec 15: 1,500 picks over 30 days\. We gave them a 74% chance of a big day on average and 77% had one/)
assert.match(line, /They moved 5\.1% on average against 4\.8% expected, and 79% landed inside the band meant to hold 80%/)
assert.match(text(dt.dtRecordHtml({picks: 50, days: 1, first_day: "2026-12-15", said: 74, happened: 76, expected_range: 4.8, actual_range: 5.1, in_band: 80}, null)), /50 picks over 1 day\./)
})

test("the replay is told in a paragraph and three tables", () => {
const html = dt.dtBacktestHtml(TEST)
const words = text(html)
assert.match(words, /Every trading day from 2019 through Dec 14, 2026, forecast by a model that had seen only the years before it: 978,058 stock-days/)
assert.match(words, /Any stock on any day made a 3% move 28% of the time\. The 50 we would have listed made one 75% of the time, against the 75% we gave them/)
assert.match(words, /moved 4\.91% on average: a typical stock moved 2\.66%, simply listing last month's 50 widest movers got 4\.71%, and knowing the answers in advance would have got 5\.86%/)
assert.match(words, /The band meant to hold 80% of ranges held 81%/)
assert.strictEqual((html.match(/<table/g) || []).length, 3)
assert.match(words, /70-80% \(average 75%\) 31,000 75%/)
assert.match(words, /51-100 \(off the list\) 49% 49% 3\.40%/)
assert.match(words, /2019 55% 53% 3\.62% 2\.04%/)
assert.strictEqual(dt.dtBacktestHtml(null), "")
})

test("the two lists: movers by their chance, in play by how far beyond their own last month", () => {
const data = page({stocks: [
stock({rank: 1, in_play_rank: null, symbol: "AAA", confidence: 99, vs_month: 1.0}),
stock({rank: 2, in_play_rank: 2, symbol: "BBB", confidence: 90, vs_month: 1.2}),
stock({rank: null, in_play_rank: 1, symbol: "CCC", confidence: 70, vs_month: 1.5, month: 2.6}),
], movers_count: 2, in_play_count: 2})
assert.deepStrictEqual(dt.dtViewStocks(data, "movers").map(s => s.symbol), ["AAA", "BBB"])
assert.deepStrictEqual(dt.dtViewStocks(data, "in_play").map(s => s.symbol), ["CCC", "BBB"])
const movers = text(dt.dtListHtml(data))
assert.match(movers, /Stock Chance of a 3%\+ day Expected range Against its usual/)
assert.match(movers, /2 BBB Triple A &amp; Sons · In play Chance/)
assert.doesNotMatch(movers, /CCC/)
const inPlay = text(dt.dtListHtml(data, {view: "in_play"}))
assert.match(inPlay, /Stock Against its last month Expected range Chance of a 3%\+ day/)
assert.match(inPlay, /1 CCC Triple A &amp; Sons Against its last month 1\.5x Expected range 5\.2%.* Chance of a 3% day 70%/)
assert.match(inPlay, /2 BBB Triple A &amp; Sons · Also a mover/)
assert.doesNotMatch(inPlay, /AAA/)
assert.match(text(dt.dtViewNoteHtml(data, "in_play")), /breakout set-ups/)
assert.match(text(dt.dtViewNoteHtml(data, "movers")), /pullback set-ups/)
assert.match(text(dt.dtListHtml(page({stocks: [stock()]}), {view: "in_play"})), /No stock is in play today/)
assert.match(text(dt.dtStockBodyHtml(data, data.stocks[2], {width: 700})), /averaged 2\.6% a day over the last month/)
})
