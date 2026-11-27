"""Trade one paper-book signal on the $10k "autoalpha - small" Alpaca account.

Rehearsal for real money at small size: the same targets the $100k simulated paper
book trades (scripts/run_paper.py), sized off this account's equity, with
fractional shares (one `day` market order per name, queued pre-market for the open;
unfractionable names round down to whole shares) so ~140 names fit in $10k. Until
2026-11-27 whole shares went market-on-open, but the paper account expired ~90% of those. The
nightly report compares this account with the simulated book for the same signal.

  - Runs pre-market (08:00-09:25 ET) on trading days, once per day, after the
    nightly job has appended the previous session's bar to the vault. The signal
    on bar N fills at bar N+1's open, the same timing as the simulation.
  - Refuses to trade on a stale vault (last bar is not the previous session).
  - Account: ALPACA_10K_API_KEY / ALPACA_10K_SECRET_KEY (ALPACA_10K_BASE_URL,
    default paper). Refuses the real-money endpoint unless LIVE_TRADING_CONFIRMED=yes.
  - The account is dedicated: names it holds that are not in the targets are sold.

Usage:
    python scripts/run_live_small.py [--dry-run] [--ignore-clock]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from autoalpha.core.runner import _normalize_targets
from autoalpha.execution.alpaca import AlpacaExecutor
from autoalpha.research.memory import HypothesisMemory
from promotion_status import PAPER as PAPER_PNL, VAULT as VAULT_RESULTS, gate_verdict, pooled_alpha
from run_paper import load_strategy

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
SIGNAL = "revision quality value drift"  # the only signal with positive holdout and paper alpha (2026-11-01)
LIVE_DIR = Path("data/live")
STATE_PATH = LIVE_DIR / "small_state.json"
ORDERS_LOG = LIVE_DIR / "small_orders.jsonl"
VAULT = Path("data/vault_data.parquet")
WINDOW = (8 * 60, 9 * 60 + 25)  # ET minutes; orders queue for the open
REVIEW_AFTER_DAYS = 28    # calendar days of rehearsal before the real-money review
MAX_TRACKING_GAP = 0.005  # |account - simulated| per month
# Evidence ladder (PLAN.md Phase 6): real-money capital by the signal's pooled holdout+paper
# alpha t. Up one rung after LADDER_DAYS consecutive days at or above the next threshold,
# down immediately. The top rung also needs promotion_status.gate_verdict to pass.
LADDER = [(0.5, 10_000), (1.0, 25_000), (1.5, 50_000), (2.0, 100_000)]
LADDER_DAYS = 20
# The signal goes flat when the prior close of VIX is above 25. Hovering around 25 sold and
# rebought the whole ~140-name book on alternate days (2026-11-18..20), so once flat,
# stay flat until VIX closes below VIX_REENTRY.
VIX_EXIT, VIX_REENTRY = 25.0, 22.0


def load_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def save_state(state: dict) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.rename(STATE_PATH)


def executor_from_env(dry_run: bool = False) -> AlpacaExecutor:
    return AlpacaExecutor(api_key=os.environ.get("ALPACA_10K_API_KEY", ""),
                          secret_key=os.environ.get("ALPACA_10K_SECRET_KEY", ""),
                          base_url=os.environ.get("ALPACA_10K_BASE_URL") or None,
                          fractional_remainder=True, time_in_force="day", dry_run=dry_run)


def signal_strategy(name: str):
    memory = HypothesisMemory()
    rows = memory._conn.execute("SELECT hypothesis_json FROM hypotheses WHERE status='active'").fetchall()
    memory.close()
    for (hj,) in rows:
        h = json.loads(hj)
        if h.get("concise_reason") == name:
            return load_strategy(h["predict_body"])
    raise SystemExit(f"signal {name!r} is not active in the hypothesis book")


def latest_bar() -> tuple[pd.Timestamp, pd.DataFrame]:
    dates = ds.dataset(VAULT).to_table(columns=["date"]).column("date").to_pandas()
    last = pd.Timestamp(dates.max())
    t = ds.dataset(VAULT).to_table(filter=ds.field("date") == last.to_pydatetime()).to_pandas()
    df = t.reset_index() if "ticker" not in t.columns else t
    return last, df.drop_duplicates("ticker", keep="last").set_index("ticker")


def report_line(signal_results: list[dict]) -> str | None:
    """Nightly-report line: this account vs the simulated book for the same signal.

    Simulated returns are dated d for open(d-1) -> open(d) (SimExecutor marks at the
    open); the account trades from start_date's open, so the comparison compounds
    simulated returns dated after start_date. Account equity is as of the last close."""
    state = load_state()
    if "start_date" not in state:
        return None
    try:
        equity = executor_from_env().account_equity()
    except Exception as exc:  # the report must not fail because the broker is down
        return f"*Small account:* unavailable — {type(exc).__name__}"
    acct = equity / state["start_equity"] - 1
    sim = next((s for s in signal_results if s["name"] == state["signal"]), None)
    sim_txt = "n/a"
    if sim:
        rets = pd.Series(sim["daily_returns"], dtype=float)
        rets = rets[pd.to_datetime(rets.index) > pd.Timestamp(state["start_date"])]
        sim_txt = f"{(1 + rets).prod() - 1:+.2%}"
    kind = "paper" if state.get("paper", True) else "REAL MONEY"
    line = (f"*Small account ($10k {kind}, {state['signal']}):* equity ${equity:,.0f} ({acct:+.2%}) "
            f"vs simulated {sim_txt} since {state['start_date']} · last run {state.get('last_run')}: "
            f"{state.get('last_targets', 0)} names, {state.get('last_orders', 0)} orders, {state.get('last_rejected', 0)} rejected legs")
    review = pd.Timestamp(state["start_date"]) + pd.Timedelta(days=REVIEW_AFTER_DAYS)
    go = [f"review {review.date()}"]
    if sim and len(rets):
        gap = abs(acct - ((1 + rets).prod() - 1))
        if len(rets) < 21:  # day-one costs would dominate a per-month extrapolation
            go.append(f"tracking gap {gap:.2%} over {len(rets)} days (target <{MAX_TRACKING_GAP:.1%}/mo)")
        else:
            gap = gap / len(rets) * 21
            go.append(f"tracking gap {gap:.2%}/mo ({'ok' if gap < MAX_TRACKING_GAP else 'target'} <{MAX_TRACKING_GAP:.1%})")
    try:  # the ladder must not cost the account line
        go.append(ladder_text(state["signal"]))
    except Exception as exc:
        log.warning("ladder failed: %s", exc)
        go.append(f"ladder unavailable — {type(exc).__name__}")
    return line + "\n  Go-live: " + " · ".join(go)


def vix_flat(vix: float, was_flat: bool) -> bool:
    if pd.isna(vix):  # a missing print must not clear the latch
        return was_flat
    return vix > VIX_EXIT or (was_flat and vix >= VIX_REENTRY)


def ladder_walk(ts: list[float]) -> tuple[int, int]:
    """Replay the ladder over a daily pooled-t series, oldest first.

    Returns (rung, streak): rung 0 is paper only, rung k is LADDER[k-1]; streak is the
    consecutive days so far at or above the next rung's threshold."""
    rung = streak = 0
    for t in ts:
        eligible = sum(t >= thr for thr, _ in LADDER)
        rung = min(rung, eligible)  # down immediately
        streak = streak + 1 if eligible > rung else 0
        if streak >= LADDER_DAYS:
            rung, streak = rung + 1, 0
    return rung, streak


def pooled_t_history(signal: str, vault: dict, paper: dict) -> tuple[pd.Series, dict]:
    """Pooled holdout+paper alpha t as it stood after each paper day, and today's full stats.

    The ladder replays this whole series: it rates the evidence, so days before any real
    money count."""
    sig = next((s for s in paper.get("signals", []) if s["name"] == signal), None)
    if sig is None:
        return pd.Series(dtype=float), {"available": False}
    bm = paper.get("benchmark", {}).get("daily_returns", {})
    out, last = {}, {"available": False}
    for d in sorted(sig["daily_returns"]):
        cut = {"signals": [{"name": signal, "daily_returns": {k: v for k, v in sig["daily_returns"].items() if k <= d}}],
               "benchmark": {"daily_returns": {k: v for k, v in bm.items() if k <= d}}}
        last = pooled_alpha(signal, vault, cut)
        if last.get("available"):
            out[d] = last["alpha_t"]
    return pd.Series(out, dtype=float), last


def ladder_text(signal: str) -> str:
    vault, paper = json.loads(VAULT_RESULTS.read_text()), json.loads(PAPER_PNL.read_text())
    ts, today = pooled_t_history(signal, vault, paper)
    if not today.get("available"):
        return "ladder: no pooled result"
    rung, streak = ladder_walk(ts.tolist())
    forward = next(s for s in paper["signals"] if s["name"] == signal)
    blocked = []
    if rung == len(LADDER):
        passed, blocked = gate_verdict(vault.get("signals", {}).get(signal, {}), forward, today)
        if not passed:
            rung, streak = rung - 1, 0
    t, ir, n = today["alpha_t"], today["information_ratio"], today["n_overlap"]
    txt = f"pooled t={t:.2f} → eligible " + (f"${LADDER[rung - 1][1] // 1000}k" if rung else "paper only")
    if rung < len(LADDER):
        thr, cap = LADDER[rung]
        txt += f" · next ${cap // 1000}k at t≥{thr}: {streak}/{LADDER_DAYS} days"
        if blocked:
            txt += f", gate blocks: {', '.join(blocked)}"
        elif t < thr:
            txt += (f", ~{max(int((thr / ir) ** 2 * 252) - n, 1)} more paper days at IR {ir:.2f}"
                    if ir > 0 else ", IR ≤ 0")
    return txt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="compute and log orders without placing them")
    parser.add_argument("--ignore-clock", action="store_true", help="skip the pre-market/once-a-day guard")
    args = parser.parse_args()

    now = datetime.now(ET)
    today = pd.Timestamp(now.date())
    executor = executor_from_env(args.dry_run)
    if not executor.is_paper and os.getenv("LIVE_TRADING_CONFIRMED", "").lower() != "yes":
        raise SystemExit("Refusing the real-money endpoint without LIVE_TRADING_CONFIRMED=yes")

    state = load_state()
    if not args.ignore_clock:
        if not WINDOW[0] <= now.hour * 60 + now.minute < WINDOW[1]:
            log.info("Outside the 08:00-09:25 ET window — nothing to do")
            return
        if state.get("last_run") == str(today.date()):
            log.info("Already ran today")
            return

    cal = executor._request("GET", "/v2/calendar", params={
        "start": (today - pd.Timedelta(days=12)).strftime("%Y-%m-%d"), "end": today.strftime("%Y-%m-%d")})
    sessions = pd.DatetimeIndex(sorted(pd.to_datetime([d["date"] for d in cal])))
    if not args.ignore_clock and sessions[-1] != today:
        log.info("%s is not a trading day", today.date())
        return
    prev_session = sessions[sessions < today][-1]

    if not args.dry_run and executor.market_is_open():
        # day market orders would fill intraday, not at the open the simulation assumes
        raise SystemExit("market is open — orders must queue pre-market for the open")

    bar_date, bar = latest_bar()
    if bar_date != prev_session:
        raise SystemExit(f"vault ends {bar_date.date()}, expected {prev_session.date()} — not trading on stale data")

    targets = _normalize_targets(signal_strategy(SIGNAL).predict(bar, bar_date=bar_date))
    vix = float(bar["vix"].iloc[0])
    flat = vix_flat(vix, state.get("vix_flat", False))
    if flat and targets:
        log.info("VIX %.2f: flat until a close below %.0f — holding cash", vix, VIX_REENTRY)
        targets = {}
    prices = {t: float(p) for t, p in bar["Close"].items() if pd.notna(p) and p > 0}
    equity = executor.account_equity()
    log.info("%s: %d names, gross %.2f, equity $%.2f", SIGNAL, len(targets), sum(targets.values()), equity)

    if not args.dry_run:
        # Mark the attempt before the first order: a run that dies partway must not be
        # repeated by the second cron fire, which could stack orders on top of ones
        # whose cancellation hasn't settled. A partial book is fixed by the next day's run.
        # Counts reset with it, so a dead run can't report the previous day's as its own.
        state.update(last_run=str(today.date()), last_targets=0, last_orders=0, last_rejected=0, vix_flat=flat)
        save_state(state)
    executor.execute(targets, today.date(), prices)
    # orders whose split dropped every leg (sub-share delta on an unfractionable name) never reached the broker
    orders = [o for o in executor.orders() if o.get("dry_run") or o.get("response")]
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    with (Path("/tmp/small_orders_dry_run.jsonl") if args.dry_run else ORDERS_LOG).open("a") as f:
        for o in orders:
            f.write(json.dumps({"date": str(today.date()), "signal_bar": str(bar_date.date()), **o}, default=str) + "\n")
    rejected = sum(1 for o in orders for leg in (o.get("response") or {}).values()
                   if isinstance(leg, dict) and "error" in leg)
    log.info("%d orders, %d rejected legs", len(orders), rejected)

    if not args.dry_run:
        state.setdefault("start_date", str(today.date()))
        state.setdefault("start_equity", equity)
        state["signal"] = SIGNAL
        state["paper"] = executor.is_paper
        state["last_targets"] = len(targets)
        state["last_orders"] = len(orders)
        state["last_rejected"] = rejected
        save_state(state)
        # Routine runs are covered by the nightly report; rejected legs or an empty book alert now.
        msg = (f"**autoalpha $10k small account ({'paper' if executor.is_paper else 'REAL MONEY'}) — {today.date()}**\n"
               f"{SIGNAL}: {len(targets)} names, equity ${equity:,.0f} · {len(orders)} orders, {rejected} rejected legs")
        if (rejected or not targets) and os.environ.get("DISCORD_BOT_TOKEN"):
            subprocess.run([sys.executable, str(Path(__file__).with_name("post_to_discord.py"))], input=msg, text=True, check=False)


if __name__ == "__main__":
    main()
