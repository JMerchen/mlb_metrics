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


def test_the_daily_stock_job_runs_before_the_open_in_winter_and_summer():
    workflow = _read(".github", "workflows", "daytrading_update.yml")
    times = [(int(hour), int(minute)) for minute, hour in re.findall(r'cron: "(\d+) (\d+) \* \* 1-5"', workflow)]
    assert len(times) == 2
    # New York is 4 hours behind UTC in summer, when the open (9:30) comes earliest in UTC: 13:30.
    assert all(hour * 60 + minute <= 13 * 60 + 30 - 60 for hour, minute in times)
