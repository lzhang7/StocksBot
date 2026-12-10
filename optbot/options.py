"""Lightweight Black-Scholes for shadow-mode option valuation and
contract suggestion (strike/DTE selection)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from scipy.stats import norm


def bs_price(spot: float, strike: float, t_years: float, r: float, sigma: float,
             opt_type: str) -> float:
    """European BS price. opt_type: 'call' | 'put'."""
    if t_years <= 0 or sigma <= 0 or spot <= 0:
        intrinsic = max(spot - strike, 0.0) if opt_type == "call" else max(strike - spot, 0.0)
        return intrinsic
    sqt = sigma * math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma**2) * t_years) / sqt
    d2 = d1 - sqt
    if opt_type == "call":
        return spot * norm.cdf(d1) - strike * math.exp(-r * t_years) * norm.cdf(d2)
    return strike * math.exp(-r * t_years) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def implied_vol(price: float, spot: float, strike: float, t_years: float, r: float,
                opt_type: str) -> float | None:
    """Bisection IV solver (used to back out vol from observed shadow prices)."""
    if price <= 0:
        return None
    lo, hi = 1e-4, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2
        p = bs_price(spot, strike, t_years, r, mid, opt_type)
        if p > price:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


@dataclass
class ContractSpec:
    ticker: str
    opt_type: str          # 'call' | 'put'
    strike: float
    expiration: str         # ISO date
    dte: int
    spot: float
    iv: float              # assumed IV for valuation (real chains need a broker)
    premium: float          # BS-estimated premium per share


def suggest_contract(ticker: str, spot: float, opt_type: str, iv: float,
                     moneyness: float, target_dte: int, r: float = 0.045) -> ContractSpec:
    strike = round(spot * moneyness, 2 if spot < 200 else 0)
    exp = date.fromordinal(date.today().toordinal() + target_dte)
    # Snap expiry to a Friday (approximate monthly cadence).
    exp_d = date.fromordinal(exp.toordinal() + (4 - exp.weekday()) % 7)
    t = max((exp_d - date.today()).days, 1) / 365.0
    premium = bs_price(spot, strike, t, r, max(iv, 1e-4), opt_type)
    return ContractSpec(
        ticker=ticker, opt_type=opt_type, strike=strike,
        expiration=exp_d.isoformat(), dte=(exp_d - date.today()).days,
        spot=round(spot, 4), iv=round(iv, 4), premium=round(max(premium, 0.01), 4),
    )


def estimate_iv_from_history(close, horizon_days: int = 21) -> float:
    """Realized vol (annualized) from recent returns as an IV proxy."""
    import numpy as np

    if close is None or len(close) < horizon_days + 1:
        return 0.3
    rets = np.asarray(close, dtype=float)[-horizon_days:]
    r = np.diff(np.log(rets))
    if len(r) < 5:
        return 0.3
    return float(np.std(r, ddof=1) * math.sqrt(252))