import json
import re

import pandas as pd

from paper_bot.backtest import Result, metrics
from paper_bot.report import build_report


def report(names=("ai", "rules", "hold"), notes=()):
    idx = pd.date_range("2026-01-02", periods=3, freq="B")
    rs = [Result(n, pd.Series([100_000.0, 110_000.0, 99_000.0], index=idx)) for n in names]
    t = pd.DataFrame([metrics(r, 100_000) for r in rs]).set_index("strategy")
    meta = {"symbols": ["AAPL"], "start": "2026-01-02", "end": "2026-01-06", "days": 3,
            "starting_cash": 100_000, "every": 1, "notes": list(notes)}
    return build_report(t, rs, meta)


def embedded(html):
    return json.loads(re.search(r"const DATA = (.*);\n", html).group(1))


def test_report_embeds_curves_and_drawdown():
    data = embedded(report())
    assert data["dates"] == ["2026-01-02", "2026-01-05", "2026-01-06"]
    assert data["equity"]["ai"] == [100000.0, 110000.0, 99000.0]
    assert data["drawdown"]["ai"] == [0.0, 0.0, -10.0]
    assert "+10.00%" not in report() and "-1.00%" in report()


def test_color_follows_strategy_not_position():
    slots = {s["key"]: s["slot"] for s in embedded(report(("rules", "hold")))["series"]}
    assert slots == {"rules": 2, "hold": 3}


def test_notes_are_escaped_and_data_cannot_close_script():
    html = report(notes=["<script>alert(1)</script>"])
    assert "<script>alert(1)" not in html and "&lt;script&gt;" in html
    assert html.count("</script>") == 1
