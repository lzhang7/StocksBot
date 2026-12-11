"""Broker abstraction.

ShadowBroker simulates fills with realistic friction (slippage + commission)
and marks positions to market — this is the default and always safe.

LiveBroker is an integration seam for a real broker (e.g. Alpaca). It is
deliberately inert until you supply credentials AND pass --live on the CLI.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from .options import bs_price

log = logging.getLogger(__name__)


@dataclass
class Fill:
    ticker: str
    action: str          # buy | sell | call | put | flat (see actions.py)
    contracts: int       # share count for equity fills; contract count for options
    strike: float
    expiration: str
    fill_price: float    # per share
    cost: float           # total cash cost incl. friction


class ShadowBroker:
    mode = "shadow"

    def __init__(self, cfg):
        self.cfg = cfg

    def execute_equity(self, ticker: str, action: str, shares: int,
                       spot: float) -> Fill:
        """Shadow fill for an equity trade: spot +/- slippage (bps, one-way).

        Returns a Fill whose ``contracts`` field carries the SHARE count and
        whose strike/expiration are None (equity has neither).
        """
        from .actions import sign_of

        slip_bps = float(self.cfg.get("execution.equity_slippage_bps", 5.0))
        comm_ps = float(self.cfg.get("execution.commission_per_share", 0.0))
        # Buying pays up, selling receives less: friction always works against us.
        fill = spot * (1.0 + sign_of(action) * slip_bps / 10_000.0)
        cost = fill * shares + comm_ps * shares
        log.info("[SHADOW] equity fill %s %s x%d @ $%.4f (cost $%.2f)",
                 ticker, action, shares, fill, cost)
        return Fill(ticker, action, shares, None, None,
                    round(fill, 4), round(cost, 2))

    def execute(self, ticker: str, action: str, contracts: int, strike: float,
                expiration: str, spot: float, iv: float, r: float = 0.045) -> Fill:
        slip = float(self.cfg.get("execution.slippage_per_contract", 0.02))
        comm = float(self.cfg.get("execution.commission_per_contract", 0.65))

        t_years = max((self._dte(expiration)), 1) / 365.0
        mid = bs_price(spot, strike, t_years, r, max(iv, 1e-4), action)
        # Long both calls and puts here, so friction always adds to cost.
        fill = mid + slip
        cost = fill * 100 * contracts + comm * contracts
        log.info("[SHADOW] fill %s %s x%d @ $%.2f (cost $%.2f)",
                 contracts, action, contracts, fill, cost)
        return Fill(ticker, action, contracts, strike, expiration,
                    round(fill, 4), round(cost, 2))

    @staticmethod
    def _dte(expiration_iso: str) -> int:
        from datetime import date

        exp = date.fromisoformat(expiration_iso)
        return (exp - date.today()).days

    def valuation(self, spot: float, strike: float, expiration: str, iv: float,
                  action: str, r: float = 0.045) -> float:
        return bs_price(spot, strike, max(self._dte(expiration), 0) / 365.0,
                       r, max(iv, 1e-4), action)


class LiveBroker:
    """Seam for real order execution. NOT wired to any API by default —
    intentionally fails closed until explicitly configured."""

    mode = "live"

    def __init__(self, cfg):
        self.cfg = cfg
        self._check_credentials()

    def _check_credentials(self):
        needed = ["ALPACA_API_KEY", "ALPACA_SECRET_KEY"]
        missing = [k for k in needed if not os.environ.get(k)]
        if missing:
            raise RuntimeError(
                "Live trading requested but broker credentials are missing: "
                + ", ".join(missing)
                + ". Set them as environment variables and implement the "
                  "execute() method for your broker before going live."
            )

    def execute_equity(self, ticker, action, shares, spot) -> Fill:
        raise NotImplementedError(
            "LiveBroker.execute_equity is an integration seam. Implement it "
            "against your broker's API — the pipeline already produces every "
            "field needed for the order (ticker, action, shares, spot)."
        )

    def execute(self, ticker, action, contracts, strike, expiration, spot, iv,
                r=0.045) -> Fill:
        raise NotImplementedError(
            "LiveBroker.execute is an integration seam. Implement it against "
            "your broker's API (e.g. Alpaca options trading) — the pipeline "
            "already produces every field needed for the order."
        )


def make_broker(cfg, live: bool = False):
    if live:
        log.warning("LIVE MODE requested — orders will attempt real execution.")
        return LiveBroker(cfg)
    return ShadowBroker(cfg)