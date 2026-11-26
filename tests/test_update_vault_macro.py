import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import update_vault as uv


def test_macro_carries_last_published_value_to_unposted_days(monkeypatch):
    # FRED has posted through 11-24 only; the run appending 11-25 must not store NaN
    posted = pd.Series([4.90, 4.91], index=pd.to_datetime(["2026-11-21", "2026-11-24"]))
    monkeypatch.setattr(uv, "fetch_fred_series", lambda sid, s, e: posted - (0.3 if sid == "DGS2" else 0))
    m = uv.fetch_macro(pd.Timestamp("2026-11-20"), pd.Timestamp("2026-11-26"))
    assert m.at[pd.Timestamp("2026-11-25"), "yield_10y"] == 4.91
    assert m.at[pd.Timestamp("2026-11-23"), "yield_10y"] == 4.90
    assert abs(m.at[pd.Timestamp("2026-11-25"), "yield_curve"] - 0.3) < 1e-9
