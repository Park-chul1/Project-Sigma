from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from live.broker import Order
from live.config import LiveConfig
from live.risk import apply_risk_checks, rejected_rows

EQUITY = 100_000.0


def cfg(**kwargs) -> LiveConfig:
    return LiveConfig(**kwargs)


def reasons(rows):
    return {(r["ticker"], r["side"]): r["reason"] for r in rows}


def test_valid_small_order_passes_and_rows_have_reasons():
    orders = [Order("AAA", "BUY", 10, 100.0)]
    checked, rows = apply_risk_checks(orders, cfg(), EQUITY, pd.Series({"AAA": 100.0}))
    assert checked == orders
    assert rows[0]["ok"] and rows[0]["reason"] == ""
    assert rejected_rows(rows) == []


def test_oversized_order_is_rejected_but_risk_reducing_order_is_allowed():
    prices = pd.Series({"AAA": 100.0})
    big_sell = Order("AAA", "SELL", 100, 100.0)  # 10% of equity, above 2% * 1.1
    checked, rows = apply_risk_checks([big_sell], cfg(), EQUITY, prices)
    assert checked == [] and rows[0]["reason"] == "max_order_notional"
    checked, rows = apply_risk_checks([big_sell], cfg(), EQUITY, prices, current_positions=pd.Series({"AAA": 150}))
    assert checked == [big_sell] and rows[0]["reduces_position"]
    # Flipping through zero is risk-increasing.
    checked, rows = apply_risk_checks([big_sell], cfg(), EQUITY, prices, current_positions=pd.Series({"AAA": 50}))
    assert checked == [] and not rows[0]["reduces_position"]


def test_limit_price_band_vs_reference_price():
    prices = pd.Series({"AAA": 100.0, "BBB": 100.0})
    orders = [Order("AAA", "BUY", 5, 106.0), Order("BBB", "BUY", 5, 104.0)]
    checked, rows = apply_risk_checks(orders, cfg(), EQUITY, prices)
    assert [o.ticker for o in checked] == ["BBB"]
    assert reasons(rows)[("AAA", "BUY")] == "limit_price_band"
    checked, _ = apply_risk_checks(orders, cfg(LIMIT_PRICE_BAND=0.10), EQUITY, prices)
    assert len(checked) == 2
    # The band applies to exits too; a missing reference only blocks new risk.
    sell = Order("AAA", "SELL", 5, 50.0)
    checked, rows = apply_risk_checks([sell], cfg(), EQUITY, prices, current_positions=pd.Series({"AAA": 5}))
    assert checked == [] and rows[0]["reason"] == "limit_price_band"
    checked, rows = apply_risk_checks([Order("CCC", "BUY", 5, 10.0)], cfg(), EQUITY, prices)
    assert checked == [] and rows[0]["reason"] == "missing_reference_price"


def test_post_trade_gross_exposure_limit():
    prices = pd.Series({"AAA": 100.0, "BBB": 100.0, "CCC": 100.0})
    current = pd.Series({"AAA": 900.0, "BBB": -900.0})  # gross 1.8
    orders = [Order("CCC", "BUY", 15, 100.0), Order("AAA", "SELL", 15, 100.0)]
    checked, rows = apply_risk_checks(orders, cfg(), EQUITY, prices, current_positions=current)
    assert [o.ticker for o in checked] == ["CCC", "AAA"]  # post-trade gross 1.8
    current = pd.Series({"AAA": 1000.0, "BBB": -995.0})  # gross 1.995
    checked, rows = apply_risk_checks(orders[:1], cfg(), EQUITY, prices, current_positions=current)
    assert checked == [] and rows[0]["reason"] == "gross_exposure_limit"


def test_post_trade_net_exposure_limit_rejects_only_orders_that_worsen_it():
    prices = pd.Series({f"T{i}": 100.0 for i in range(10)})
    current = pd.Series({"T0": 140.0})  # net 0.14
    # All fills would give net 0.14 + 0.015 - 0.005 + 0.005 = 0.155 > 0.15.
    orders = [Order("T1", "BUY", 15, 100.0), Order("T2", "SELL", 5, 100.0), Order("T3", "BUY", 5, 100.0)]
    checked, rows = apply_risk_checks(orders, cfg(), EQUITY, prices, current_positions=current)
    by = reasons(rows)
    assert by[("T1", "BUY")] == "net_exposure_limit"  # largest order that worsens net
    assert by[("T2", "SELL")] == ""
    assert by[("T3", "BUY")] == ""  # net 0.14 after dropping T1
    assert [o.ticker for o in checked] == ["T2", "T3"]


def test_optional_daily_notional_cap():
    prices = pd.Series({"AAA": 100.0, "BBB": 100.0, "CCC": 100.0})
    orders = [Order("AAA", "BUY", 15, 100.0), Order("BBB", "SELL", 15, 100.0), Order("CCC", "SELL", 10, 100.0)]
    checked, _ = apply_risk_checks(orders, cfg(), EQUITY, prices, current_positions=pd.Series({"CCC": 10}))
    assert len(checked) == 3  # no cap by default
    capped = cfg(MAX_DAILY_NOTIONAL_FRACTION=0.02)
    checked, rows = apply_risk_checks(orders, capped, EQUITY, prices, current_positions=pd.Series({"CCC": 10}))
    by = reasons(rows)
    assert by[("AAA", "BUY")] == ""
    assert by[("BBB", "SELL")] == "daily_notional_cap"
    assert by[("CCC", "SELL")] == ""  # exits are never blocked by the cap
    checked, rows = apply_risk_checks(orders[:1], capped, EQUITY, prices, traded_notional_today=1_000.0)
    assert checked == [] and rows[0]["reason"] == "daily_notional_cap"


def test_risk_config_validation():
    with pytest.raises(ValueError):
        cfg(MAX_DAILY_NOTIONAL_FRACTION=0.0).validate()
    with pytest.raises(ValueError):
        cfg(LIMIT_PRICE_BAND=0.0).validate()


def _write_report(tmp_path, tickers, weights, prices):
    ids = [f"00000{i}_01" for i in range(len(tickers))]
    pd.DataFrame({"ticker": ids, "target_weight": weights, "source": "compustat_wrds"}).to_csv(tmp_path / "target_positions.csv", index=False)
    pd.DataFrame({"ticker": ids, "symbol": tickers, "raw_signal_price": prices, "source": "compustat_wrds"}).to_csv(tmp_path / "alpha_rankings.csv", index=False)


def test_submitter_persists_risk_rejections_and_flags_risk_ok(tmp_path, monkeypatch):
    import live.paper_order_submitter as submitter

    # AAA target is 10% of equity (oversized); BBB is a normal 1% order.
    _write_report(tmp_path, ["AAA", "BBB"], [0.10, 0.01], [100.0, 100.0])

    class Broker:
        def __init__(self, config):
            pass

        def get_account_summary(self):
            return {"equity": EQUITY}

        def get_positions(self):
            return pd.Series(dtype=float)

    monkeypatch.setattr(submitter, "IBKRPaperBroker", Broker)
    result = submitter.submit_report_to_ibkr_paper(tmp_path, submitter.PaperSubmitConfig(dry_run=True))
    rejections = pd.read_csv(tmp_path / "risk_rejections.csv")
    assert rejections["ticker"].tolist() == ["AAA"]
    assert rejections["reason"].tolist() == ["max_order_notional"]
    by_ticker = result.set_index("ticker")
    assert not by_ticker.loc["AAA", "risk_ok"] and by_ticker.loc["AAA", "order_status"] == "risk_rejected"
    assert by_ticker.loc["BBB", "risk_ok"] and by_ticker.loc["BBB", "order_status"] == "dry_run"
    saved = pd.read_csv(tmp_path / "paper_order_results.csv")
    assert set(saved["risk_ok"]) == {True, False}


def test_submitter_records_fills_and_realized_slippage(tmp_path, monkeypatch):
    import live.paper_order_submitter as submitter

    _write_report(tmp_path, ["AAA", "BBB"], [0.01, -0.01], [100.0, 50.0])

    class Broker:
        def __init__(self, config):
            pass

        def get_account_summary(self):
            return {"equity": EQUITY}

        def get_positions(self):
            return pd.Series(dtype=float)

        def place_orders_burst(self, orders, pause_seconds=0.0, wait_seconds=0.0):
            fills = {"AAA": (10.0, 100.05), "BBB": (10.0, 49.99)}
            out = []
            for o in orders:
                qty, px = fills[o.ticker]
                out.append({"ticker": o.ticker, "side": o.side, "quantity": o.quantity, "limit_price": o.limit_price,
                            "order_status": "Filled", "order_id": o.ticker, "error": "",
                            "filled_quantity": qty, "average_fill_price": px})
            return out

    monkeypatch.setattr(submitter, "IBKRPaperBroker", Broker)
    result = submitter.submit_report_to_ibkr_paper(tmp_path, submitter.PaperSubmitConfig()).set_index("ticker")
    assert result.loc["AAA", "fill_rate"] == pytest.approx(1.0)
    assert result.loc["AAA", "realized_slippage_bps"] == pytest.approx(5.0)
    assert result.loc["BBB", "fill_rate"] == pytest.approx(0.5)  # 10 of 20 shares
    assert result.loc["BBB", "realized_slippage_bps"] == pytest.approx(2.0)  # sold 1 cent below 50
    saved = pd.read_csv(tmp_path / "paper_order_results.csv")
    assert np.isfinite(saved["average_fill_price"]).all()
