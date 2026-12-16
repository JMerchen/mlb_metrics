"""The scheduled jobs save what they build.

Four times a file the NFL page reads was rebuilt by the weekly job and
then thrown away, because the job's commit step named its files one by one
and the new one was not on the list. The step now takes them by pattern;
this checks that every data file the page loads is matched by it."""

import fnmatch
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _read(*parts):
    with open(os.path.join(ROOT, *parts)) as f:
        return f.read()


def _commit_patterns(workflow_text):
    """The paths (some with *) the job's commit step adds."""
    step = workflow_text[workflow_text.index("git add"):]
    return set(re.findall(r"(?:docs/data|data)/[\w./*-]+", step))


def test_every_data_file_the_nfl_page_loads_is_saved_by_the_weekly_job():
    page = _read("docs", "nfl.js")
    loaded = set(re.findall(r'\./data/(nfl_[\w]+\.csv)', page))
    loaded |= {f"{name}.json" for name in re.findall(r'loadNflWhatIfFile\("([\w]+)"\)', page)}
    loaded |= {f"{name}.json" for name in re.findall(r'file: "([\w]+)"', page)}
    assert "nfl_matchup_history.csv" in loaded and "nfl_play_calling.json" in loaded          # the two that were lost
    patterns = _commit_patterns(_read(".github", "workflows", "nfl_weekly_update.yml"))
    # The draft board is another job's.
    missing = sorted(name for name in loaded - {"nfl_draft_board.csv"}
                     if not any(fnmatch.fnmatch(f"docs/data/{name}", pattern) for pattern in patterns))
    assert not missing, f"the weekly NFL job builds but never commits: {missing}"


def test_the_pattern_reader_understands_the_commit_step():
    patterns = _commit_patterns("run: |\n  git add docs/data/a.csv data/raw/nfl/\n  for f in docs/data/nfl_* docs/data/bet_evidence.json; do\n")
    assert patterns == {"docs/data/a.csv", "data/raw/nfl/", "docs/data/nfl_*", "docs/data/bet_evidence.json"}
    assert fnmatch.fnmatch("docs/data/nfl_matchup_history.csv", "docs/data/nfl_*")


def test_the_daily_stock_job_saves_every_file_its_build_writes():
    script = _read("scripts", "build_daytrading.py")
    written = set(re.findall(r"^  ((?:docs|data)/[\w./]+)", script[:script.index("Usage:")], flags=re.M))
    assert "docs/daytrading/todaysstocks.csv" in written and "data/predictions/daytrading_log.csv" in written and len(written) == 6
    step = _read(".github", "workflows", "daytrading_update.yml")
    step = step[step.index("git add"):]
    missing = sorted(path for path in written if path not in step.split())
    assert not missing, f"the daily stock job builds but never commits: {missing}"


def test_the_daily_stock_job_runs_after_the_close_and_before_the_open_in_winter_and_summer():
    workflow = _read(".github", "workflows", "daytrading_update.yml")
    runs = [(int(hour) * 60 + int(minute), days) for minute, hour, days in re.findall(r'cron: "(\d+) (\d+) \* \* ([\d-]+)"', workflow)]
    evening = [(at, days) for at, days in runs if at >= 18 * 60]
    morning = [(at, days) for at, days in runs if at < 12 * 60 + 30]
    # After 6 PM New York time even in winter (23:00 UTC), on the trading day itself.
    assert evening and all(at >= 23 * 60 and days == "1-5" for at, days in evening)
    # Before the open even in summer (9:30 is 13:30 UTC then), on the morning of each trading day.
    assert len(morning) >= 2 and all(at <= 13 * 60 + 30 - 60 and days == "1-5" for at, days in morning)


def test_the_morning_research_fetch_never_reaches_past_915():
    script = _read("scripts", "research_morning_context.py")
    ends = re.findall(r'f"\{day\} (\d\d:\d\d(?::\d\d)?)"', script)
    assert ends and all(end <= "09:15" for end in ends), ends                 # the open is 9:30; the refresh is built at 9:15
