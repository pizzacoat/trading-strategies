"""Transaction cost model.

Per-trade cost (as a fraction of traded notional) =
    commission + half_spread + impact

impact uses the empirical "square-root law" of market impact:
    impact = k * sigma_daily * sqrt(trade_notional / ADV_notional)
which is the standard functional form used in institutional pre-trade cost
models (Almgren et al. 2005; Toth et al. 2011). k ~ 0.5–1.0 for liquid equities.

Holding costs:
    short borrow fee (annual, on short notional)
    financing on leverage above 1x (annual spread over cash rate)
    cash earns the risk-free rate (if supplied)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class CostModel:
    commission_bps: float = 0.5       # per side, institutional-ish; retail IBKR ~0.5–1 bp on ETFs
    half_spread_bps: float = 1.0      # half the bid/ask; ~0.2 bp for SPY, 2–10 bp for small caps
    impact_k: float = 0.7             # square-root impact coefficient
    borrow_bps_annual: float = 50.0   # general-collateral short borrow; hard-to-borrow is much higher
    financing_spread_bps_annual: float = 50.0  # spread over cash rate on leverage > 1x

    def scaled(self, mult: float) -> "CostModel":
        """Return a copy with all trading costs multiplied (for cost stress tests)."""
        return CostModel(
            commission_bps=self.commission_bps * mult,
            half_spread_bps=self.half_spread_bps * mult,
            impact_k=self.impact_k * mult,
            borrow_bps_annual=self.borrow_bps_annual * mult,
            financing_spread_bps_annual=self.financing_spread_bps_annual * mult,
        )

    def trading_cost(
        self,
        trades: pd.DataFrame,          # change in weight per asset (fraction of capital)
        capital: float,
        daily_vol: pd.DataFrame,       # per-asset daily return vol
        adv_notional: pd.DataFrame | None,  # per-asset average daily $ volume
    ) -> pd.DataFrame:
        """Return cost per asset per day as a fraction of capital."""
        abs_tr = trades.abs()
        fixed = (self.commission_bps + self.half_spread_bps) / 1e4
        cost = abs_tr * fixed
        if adv_notional is not None and self.impact_k > 0:
            participation = (abs_tr * capital) / adv_notional.replace(0, np.nan)
            impact = self.impact_k * daily_vol * np.sqrt(participation.clip(lower=0))
            cost = cost + abs_tr * impact.fillna(0.0)
        return cost

    def holding_cost(self, weights: pd.DataFrame, rf_daily: pd.Series) -> pd.Series:
        """Daily borrow + financing cost minus interest on idle cash, as fraction of capital."""
        short = weights.clip(upper=0).abs().sum(axis=1)
        gross_long = weights.clip(lower=0).sum(axis=1)
        borrow = short * self.borrow_bps_annual / 1e4 / TRADING_DAYS
        lev = (gross_long - 1).clip(lower=0)
        financing = lev * (rf_daily + self.financing_spread_bps_annual / 1e4 / TRADING_DAYS)
        idle_cash = (1 - gross_long).clip(lower=0)
        cash_interest = idle_cash * rf_daily
        return borrow + financing - cash_interest
