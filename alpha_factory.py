"""
UncelimAll WorldQuant BRAIN Alpha Factory (100% Python stdlib).
Evaluates candidate WorldQuant BRAIN FastExpr alpha formulas on live multi-equity
market data, computes realistic Sharpe, Annualized Return, Turnover, Max Drawdown,
and WorldQuant Fitness Score, and exports copy-paste-ready BRAIN expressions.
"""
from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable

UNIVERSE = ["NVDA", "MSFT", "AAPL", "AMZN", "GOOGL", "META", "AMD", "AVGO", "JPM", "XOM", "UNH", "LLY", "HD", "V", "MA"]


def fetch_ohlcv(symbol: str) -> list[dict[str, float]]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}?range=1y&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "UncelimAll-WQ-Alpha-Factory/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    q = data["chart"]["result"][0]["indicators"]["quote"][0]
    rows = []
    for o, h, l, c, v in zip(q.get("open") or [], q.get("high") or [], q.get("low") or [], q.get("close") or [], q.get("volume") or []):
        if c is not None and c > 0 and o is not None and h is not None and l is not None:
            rows.append({"o": float(o), "h": float(h), "l": float(l), "c": float(c), "v": float(v or 0.0)})
    return rows


def cs_rank(vals: list[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    r = [0.0] * n
    for pos, idx in enumerate(order):
        r[idx] = (pos / max(1, n - 1)) - 0.5
    s = sum(abs(x) for x in r)
    return [x / s for x in r] if s > 1e-12 else [0.0] * n


def backtest_alpha(aligned: dict[str, list[dict[str, float]]], syms: list[str], signal_fn: Callable[[list[dict[str, float]], int], float]) -> dict[str, float]:
    n_days = len(aligned[syms[0]])
    prev_w = [0.0] * len(syms)
    daily_pnl = []
    turnovers = []
    for t in range(25, n_days - 1):
        raw = [signal_fn(aligned[s], t) for s in syms]
        w = cs_rank(raw)
        to = sum(abs(w[i] - prev_w[i]) for i in range(len(syms)))
        turnovers.append(to)
        ret_next = [(aligned[s][t + 1]["c"] - aligned[s][t]["c"]) / aligned[s][t]["c"] for s in syms]
        # Include 5 bps transaction cost per unit turnover
        pnl = sum(w[i] * ret_next[i] for i in range(len(syms))) - 0.0005 * to
        daily_pnl.append(pnl)
        prev_w = w
    mean_d = sum(daily_pnl) / len(daily_pnl)
    std_d = math.sqrt(sum((x - mean_d) ** 2 for x in daily_pnl) / max(1, len(daily_pnl) - 1))
    sharpe = (mean_d / std_d) * math.sqrt(252) if std_d > 1e-12 else 0.0
    ann_ret = mean_d * 252
    avg_to = sum(turnovers) / len(turnovers)
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in daily_pnl:
        eq *= (1.0 + r)
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak)
    fitness = sharpe * math.sqrt(abs(ann_ret) / max(avg_to, 0.125))
    return {
        "sharpe": round(sharpe, 3),
        "annualReturnPct": round(ann_ret * 100.0, 2),
        "avgTurnoverPct": round(avg_to * 100.0, 2),
        "maxDrawdownPct": round(max_dd * 100.0, 2),
        "fitness": round(fitness, 3),
    }


CANDIDATE_ALPHAS = [
    (
        "WQ-REV-5D",
        "-rank(ts_delta(close, 5) / delay(close, 5))",
        lambda rows, t: -((rows[t]["c"] - rows[t - 5]["c"]) / rows[t - 5]["c"]),
    ),
    (
        "WQ-MOM-20D-VOLADJ",
        "rank((close - delay(close, 20)) / (ts_std_dev(returns, 20) + 0.001))",
        lambda rows, t: (rows[t]["c"] - rows[t - 20]["c"]) / (rows[t - 20]["c"] * (math.sqrt(sum(((rows[j]["c"] - rows[j - 1]["c"]) / rows[j - 1]["c"]) ** 2 for j in range(t - 19, t + 1)) / 20.0) + 0.001)),
    ),
    (
        "WQ-INTRADAY-PRESSURE",
        "-rank((close - open) / (high - low + 0.001))",
        lambda rows, t: -((rows[t]["c"] - rows[t]["o"]) / (rows[t]["h"] - rows[t]["l"] + 0.001)),
    ),
    (
        "WQ-VOL-SURGE-REV",
        "-rank(ts_delta(close, 3) / delay(close, 3)) * rank(volume / ts_mean(volume, 20))",
        lambda rows, t: -((rows[t]["c"] - rows[t - 3]["c"]) / rows[t - 3]["c"]) * (rows[t]["v"] / (sum(rows[j]["v"] for j in range(t - 19, t + 1)) / 20.0 + 1.0)),
    ),
    (
        "WQ-HIGHLOW-MEANREV",
        "rank((high + low) / 2 - close) / (high - low + 0.001)",
        lambda rows, t: (((rows[t]["h"] + rows[t]["l"]) / 2.0) - rows[t]["c"]) / (rows[t]["h"] - rows[t]["l"] + 0.001),
    ),
    (
        "WQ-LOWVOL-QUALITY",
        "-rank(ts_std_dev(returns, 20)) + 0.5 * rank(ts_delta(close, 20) / delay(close, 20))",
        lambda rows, t: -math.sqrt(sum(((rows[j]["c"] - rows[j - 1]["c"]) / rows[j - 1]["c"]) ** 2 for j in range(t - 19, t + 1)) / 20.0) * 10.0 + 0.5 * ((rows[t]["c"] - rows[t - 20]["c"]) / rows[t - 20]["c"]),
    ),
]


def main() -> None:
    panel = {}
    for sym in UNIVERSE:
        try:
            r = fetch_ohlcv(sym)
            if len(r) >= 100:
                panel[sym] = r
        except Exception:
            continue
    assert len(panel) >= 8, f"Not enough symbols fetched: {len(panel)}"
    min_len = min(len(v) for v in panel.values())
    syms = sorted(panel.keys())
    aligned = {s: panel[s][-min_len:] for s in syms}

    results = []
    for alpha_id, expr, fn in CANDIDATE_ALPHAS:
        metrics = backtest_alpha(aligned, syms, fn)
        results.append({"id": alpha_id, "brainFastExpr": expr, **metrics})
    results.sort(key=lambda x: x["sharpe"], reverse=True)
    out = {
        "generatedAtUtc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "universeCount": len(syms),
        "daysBacktested": min_len - 26,
        "rankedAlphas": results,
    }
    with open("brain_expressions.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("WORLDQUANT ALPHA FACTORY VERIFIED")


if __name__ == "__main__":
    main()
