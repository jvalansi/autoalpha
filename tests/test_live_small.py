import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_live_small as rls


def test_report_compares_account_with_sim_after_start(tmp_path, monkeypatch):
    state = tmp_path / "small_state.json"
    state.write_text(json.dumps({"start_date": "2026-11-02", "start_equity": 10_000.0, "signal": "sig",
                                 "last_run": "2026-11-04", "last_targets": 130, "last_orders": 134, "last_rejected": 1}))
    monkeypatch.setattr(rls, "STATE_PATH", state)
    monkeypatch.setattr(rls, "PAPER_PNL", tmp_path / "missing.json")

    class _Ex:
        def account_equity(self):
            return 10_150.0

    monkeypatch.setattr(rls, "executor_from_env", lambda dry_run=False: _Ex())
    # dated 11-02 is open(10-30) -> open(11-02): before the account traded, so excluded
    sim = [{"name": "sig", "daily_returns": {"2026-11-02": 0.50, "2026-11-03": 0.01, "2026-11-04": 0.01}}]
    line = rls.report_line(sim)
    assert "$10,150 (+1.50%)" in line
    assert "simulated +2.01%" in line
    assert "130 names, 134 orders, 1 rejected legs" in line
    assert "Go-live: review 2026-11-30 · tracking gap 0.51% over 2 days (target <0.5%/mo) · ladder unavailable" in line


def test_no_report_before_first_run(tmp_path, monkeypatch):
    monkeypatch.setattr(rls, "STATE_PATH", tmp_path / "missing.json")
    assert rls.report_line([]) is None


def test_ladder_steps_up_after_20_days_and_down_immediately():
    assert rls.ladder_walk([0.6] * 19) == (0, 19)
    assert rls.ladder_walk([0.6] * 20) == (1, 0)                  # $10k after 20 days at t>=0.5
    assert rls.ladder_walk([3.0] * 40) == (2, 0)                  # one rung per 20 days, not a jump
    assert rls.ladder_walk([1.2] * 40 + [0.7]) == (1, 0)          # 1.2 earns $25k; 0.7 drops to $10k at once
    assert rls.ladder_walk([0.6] * 20 + [1.1] * 5 + [0.9] + [1.1] * 3) == (1, 3)  # a dip resets the streak


def test_ladder_text(tmp_path, monkeypatch):
    for name, body in (("PAPER_PNL", {"signals": [{"name": "sig"}]}), ("VAULT_RESULTS", {"signals": {}})):
        (tmp_path / name).write_text(json.dumps(body))
        monkeypatch.setattr(rls, name, tmp_path / name)
    today = {"available": True, "alpha_t": 0.65, "information_ratio": 0.42, "n_overlap": 618}
    monkeypatch.setattr(rls, "pooled_t_history", lambda *a: (pd.Series([0.6] * 25), today))
    assert rls.ladder_text("sig") == ("pooled t=0.65 → eligible $10k · next $25k at t≥1.0: 0/20 days, "
                                      "~810 more paper days at IR 0.42")
    monkeypatch.setattr(rls, "pooled_t_history", lambda *a: (pd.Series([2.5] * 80), {**today, "alpha_t": 2.5}))
    monkeypatch.setattr(rls, "gate_verdict", lambda *a: (False, ["holdout DD=35%"]))
    assert rls.ladder_text("sig").endswith("eligible $50k · next $100k at t≥2.0: 0/20 days, gate blocks: holdout DD=35%")


def test_vix_flat_waits_for_reentry_level():
    # 2026-11-17..20 closes: 25.46, 24.56, 28.44, 35.89 — the buffer stays flat through the 24.56 dip
    flat, seen = False, []
    for vix in (19.3, 25.46, 24.56, 28.44, 35.89, 23.0, 21.9, 24.0):
        flat = rls.vix_flat(vix, flat)
        seen.append(flat)
    assert seen == [False, True, True, True, True, True, False, False]
    assert rls.vix_flat(float("nan"), True) and not rls.vix_flat(float("nan"), False)
