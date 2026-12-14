from __future__ import annotations

import math

import pandas as pd

from live.broker import Order
from live.config import LiveConfig


def assert_demo_safety(config: LiveConfig) -> None:
    config.validate()
    if not config.PAPER_TRADING and not config.ENABLE_REAL_TRADING:
        raise RuntimeError("Neither paper trading nor explicit real trading is enabled")


def _signed(order: Order) -> int:
    return order.quantity if order.side.upper() == "BUY" else -order.quantity


def _reduces_position(order: Order, current_qty: float) -> bool:
    # Moves the position toward zero without flipping its sign.
    signed = _signed(order)
    return current_qty != 0 and signed * current_qty < 0 and abs(signed) <= abs(current_qty)


def _reference_price(ticker: str, prices: pd.Series | None) -> float:
    if prices is None:
        return math.nan
    try:
        return float(prices.get(ticker, math.nan))
    except (TypeError, ValueError):
        return math.nan


def _exposures(positions: dict[str, float], prices: dict[str, float], equity: float) -> tuple[float, float]:
    values = [qty * prices.get(ticker, math.nan) for ticker, qty in positions.items()]
    values = [v for v in values if math.isfinite(v)]
    return sum(abs(v) for v in values) / equity, sum(values) / equity


def rejected_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if not row["ok"]]


def apply_risk_checks(
    orders: list[Order],
    config: LiveConfig,
    equity: float,
    prices: pd.Series,
    current_positions: pd.Series | None = None,
    traded_notional_today: float = 0.0,
) -> tuple[list[Order], list[dict]]:
    """Pre-trade risk checks. Returns accepted orders and one row per order.

    Orders that only reduce an existing position (needs ``current_positions``)
    bypass the size, exposure and daily notional limits; every order must still
    have a positive quantity/price and a limit within LIMIT_PRICE_BAND of the
    reference price in ``prices``. Rejected rows have ok=False and a reason.
    """
    current = {} if current_positions is None else {str(k): float(v) for k, v in current_positions.items()}
    rows: list[dict] = []
    for order in orders:
        notional = abs(order.quantity * order.limit_price)
        reference = _reference_price(order.ticker, prices)
        reducing = _reduces_position(order, current.get(order.ticker, 0.0))
        reason = ""
        if order.quantity <= 0 or not order.limit_price > 0:
            reason = "invalid_quantity_or_price"
        elif not (math.isfinite(reference) and reference > 0):
            if not reducing:
                reason = "missing_reference_price"
        elif abs(order.limit_price / reference - 1.0) > config.LIMIT_PRICE_BAND:
            reason = "limit_price_band"
        if not reason and not reducing and notional > equity * config.MAX_POSITION_WEIGHT * 1.10:
            reason = "max_order_notional"
        rows.append({
            "ticker": order.ticker,
            "side": order.side,
            "quantity": order.quantity,
            "limit_price": order.limit_price,
            "reference_price": reference,
            "notional": notional,
            "reduces_position": reducing,
            "ok": not reason,
            "reason": reason,
        })

    # Daily notional cap: applied in order sequence; reducing orders always pass
    # but still consume the budget.
    if config.MAX_DAILY_NOTIONAL_FRACTION is not None:
        budget = equity * config.MAX_DAILY_NOTIONAL_FRACTION - traded_notional_today
        for row in rows:
            if not row["ok"]:
                continue
            if not row["reduces_position"] and row["notional"] > budget + 1e-9:
                row.update(ok=False, reason="daily_notional_cap")
                continue
            budget -= row["notional"]

    # Post-trade gross/net exposure, assuming every accepted order fills. Drop
    # the largest risk-increasing orders that worsen a breached limit.
    marks = {str(k): float(v) for k, v in prices.items()} if prices is not None else {}
    for row in rows:
        if not math.isfinite(marks.get(row["ticker"], math.nan)):
            marks[row["ticker"]] = row["limit_price"]

    def post_trade() -> tuple[float, float]:
        positions = dict(current)
        for order, row in zip(orders, rows):
            if row["ok"]:
                positions[order.ticker] = positions.get(order.ticker, 0.0) + _signed(order)
        return _exposures(positions, marks, equity)

    candidates = sorted(
        (i for i, row in enumerate(rows) if row["ok"] and not row["reduces_position"]),
        key=lambda i: -rows[i]["notional"],
    )
    for i in candidates:
        gross, net = post_trade()
        signed = _signed(orders[i])
        if gross > config.RISK_MAX_GROSS_EXPOSURE + 1e-9:
            rows[i].update(ok=False, reason="gross_exposure_limit")
        elif net > config.RISK_MAX_NET_EXPOSURE + 1e-9 and signed > 0:
            rows[i].update(ok=False, reason="net_exposure_limit")
        elif net < -config.RISK_MAX_NET_EXPOSURE - 1e-9 and signed < 0:
            rows[i].update(ok=False, reason="net_exposure_limit")

    checked = [order for order, row in zip(orders, rows) if row["ok"]]
    return checked, rows
