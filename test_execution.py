"""Unit tests for the isolated Alpaca Paper Trading execution package."""

import unittest
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pandas as pd

from execution import (
    RiskEngine,
    is_us_equity_ticker,
    normalize_alpaca_symbol,
    run_paper_trading_step,
    run_weekly_heartbeat,
)
from execution.models import HeartbeatReport
from execution.runner import format_heartbeat_message


def _make_setup(
    ticker: str = "AAPL",
    sector: str = "Technology",
    close: float = 100.0,
    sl_price: float = 95.0,
    sl_pct: float = 5.0,
    tp1_price: float = 108.0,
    rr_tp1: float = 1.6,
    verdict: str = "PASS",
    confidence: int = 8,
    score: int = 0,
    veto_rule: str = "NONE",
):
    return {
        "ticker": ticker,
        "name": f"{ticker} Inc.",
        "sector": sector,
        "close": close,
        "sl_price": sl_price,
        "sl_pct": sl_pct,
        "tp1_price": tp1_price,
        "rr_tp1": rr_tp1,
        "score": score,
        "last_bar_date": "2026-12-21",
        "ai_review": {
            "verdict": verdict,
            "veto_rule": veto_rule,
            "confidence_score": confidence,
        },
    }


class _FakeBroker:
    def __init__(
        self,
        equity: float = 100000.0,
        open_positions=None,
        open_orders=None,
        market_open: bool = True,
        entry_dates=None,
        sessions_held: int = 5,
        tradable: bool = True,
    ):
        self.equity = equity
        self.open_positions = list(open_positions or [])
        self.open_orders = list(open_orders or [])
        self.market_open = market_open
        self.entry_dates = dict(entry_dates or {})
        self.sessions_held = sessions_held
        self.tradable = tradable
        self.submitted = []
        self.closed_positions = []
        self.cancelled_zombies = []

    def is_market_session_date(self, target_date: date) -> bool:
        return self.market_open

    def cancel_unfilled_buy_orders(self, dry_run: bool = False):
        cancelled = []
        zombie_statuses = {"new", "accepted", "pending_new"}
        remaining = []
        for o in self.open_orders:
            side = str(getattr(o, "side", "")).lower().rsplit(".", 1)[-1]
            status = str(getattr(o, "status", "")).lower().rsplit(".", 1)[-1]
            if side == "buy" and status in zombie_statuses:
                cancelled.append(f"{o.symbol}:{o.id}")
                if not dry_run:
                    self.cancelled_zombies.append(f"{o.symbol}:{o.id}")
                    continue
            remaining.append(o)
        if not dry_run:
            self.open_orders = remaining
        return cancelled

    def get_open_positions(self):
        return list(self.open_positions)

    def get_open_orders(self):
        return list(self.open_orders)

    def get_account_equity_and_cash(self):
        return {"equity": self.equity, "cash": self.equity, "buying_power": self.equity}

    def get_entry_date_for_symbol(self, symbol: str):
        return self.entry_dates.get(symbol.upper())

    def count_trading_sessions(self, start_date: date, end_date: date) -> int:
        return self.sessions_held

    def close_expired_position(self, symbol: str):
        self.closed_positions.append(symbol.upper())
        self.open_positions = [p for p in self.open_positions if p.symbol.upper() != symbol.upper()]

    def is_tradable(self, symbol: str) -> bool:
        return self.tradable

    def submit_bracket_order(self, candidate):
        info = {
            "order_id": f"ord-{candidate.broker_symbol}",
            "symbol": candidate.broker_symbol,
            "ticker": candidate.ticker,
            "qty": candidate.qty,
            "entry_ref": candidate.entry_price,
            "limit_price": candidate.limit_price,
            "sl_price": candidate.sl_price,
            "tp1_price": candidate.tp1_price,
            "rr_tp1": candidate.rr_tp1,
            "status": "new",
        }
        self.submitted.append(info)
        return info

    def build_weekly_heartbeat(self) -> HeartbeatReport:
        return HeartbeatReport(
            equity=self.equity,
            cash=50000.0,
            open_positions_count=len(self.open_positions),
            open_orders_count=len(self.open_orders),
            closed_orders_7d=3,
            realized_pnl_7d=420.50,
            unrealized_pnl=115.25,
            pnl_7d_pct=0.42,
            open_symbols=[p.symbol for p in self.open_positions],
        )


class _FakeBrokenBroker:
    def is_market_session_date(self, target_date: date) -> bool:
        raise RuntimeError("Alpaca 503 Service Unavailable")

    def build_weekly_heartbeat(self):
        raise RuntimeError("Alpaca Timeout")


class _FakeNotifier:
    def __init__(self):
        self.messages = []

    def send_message(self, text: str) -> bool:
        self.messages.append(text)
        return True


class TestTickerHelpers(unittest.TestCase):
    def test_us_whitelist_blocks_all_non_us_suffixes(self):
        for non_us in ("SXR8.DE", "MC.PA", "VUAA.L", "CDR.WA", "ASML.AS", "NOVN.SW"):
            self.assertFalse(is_us_equity_ticker(non_us), f"{non_us} should be blocked")
        for us in ("AAPL", "BF-B", "MOG-A", "SPY", "SPCX"):
            self.assertTrue(is_us_equity_ticker(us), f"{us} should be allowed")

    def test_normalize_alpaca_symbol(self):
        self.assertEqual(normalize_alpaca_symbol("BF-B"), "BF.B")
        self.assertEqual(normalize_alpaca_symbol("UHAL-B"), "UHAL.B")
        self.assertEqual(normalize_alpaca_symbol("aapl"), "AAPL")


class TestRiskEngine(unittest.TestCase):
    def setUp(self):
        self.engine = RiskEngine(
            {
                "min_ai_confidence": 8,
                "min_rr_tp1": 1.0,
                "max_sl_pct": 6.5,
                "risk_per_trade_pct": 1.0,
                "max_position_pct": 20.0,
                "max_open_positions": 5,
                "max_daily_entries": 2,
                "max_per_sector": 1,
                "enforce_sector_for_placeholders": False,
            }
        )

    def test_position_sizing_risk_vs_cap_vs_qty_lt_1(self):
        # 5% SL on $100 stock, $100k equity -> risk budget $1000 / $5 = 200 shares ($20k = 20%)
        qty, notional, risk = self.engine.calculate_position_qty(100000.0, 100.0, 95.0)
        self.assertEqual(qty, 200)
        self.assertEqual(notional, 20000.0)
        self.assertEqual(risk, 1000.0)

        # Tight 2% SL -> risk would allow 500 shares ($50k), capped at 20% = 200 shares ($20k)
        qty_cap, notional_cap, risk_cap = self.engine.calculate_position_qty(100000.0, 100.0, 98.0)
        self.assertEqual(qty_cap, 200)
        self.assertEqual(notional_cap, 20000.0)
        self.assertEqual(risk_cap, 400.0)

        # Very expensive share -> cap $20k < price $25k -> qty 0
        qty_zero, _, _ = self.engine.calculate_position_qty(100000.0, 25000.0, 24000.0)
        self.assertEqual(qty_zero, 0)

    def test_hard_filters_ai_rr_sl_non_us(self):
        setups = [
            _make_setup("PASS7", confidence=7),
            _make_setup("WATCH", verdict="WATCHLIST", confidence=6),
            _make_setup("BYP", verdict="BYPASS", confidence=9),
            _make_setup("ERR", verdict="ERROR", confidence=9),
            _make_setup("LOWRR", rr_tp1=0.99),
            _make_setup("HIGHSL", sl_pct=6.51),
            _make_setup("SAP.DE", sector="Technology"),
            _make_setup("NOVN.SW", sector="Health"),
            _make_setup("GOOD", rr_tp1=1.0, sl_pct=6.5, confidence=8),
        ]
        decision = self.engine.select_candidates(
            setups=setups,
            equity=100000.0,
            open_position_symbols=[],
            open_order_symbols=[],
        )
        self.assertEqual([c.ticker for c in decision.accepted], ["GOOD"])

    def test_idempotency_blocks_open_and_pending(self):
        setups = [
            _make_setup("MSFT", sector="Technology"),
            _make_setup("BF-B", sector="Consumer"),
            _make_setup("JNJ", sector="Healthcare"),
        ]
        decision = self.engine.select_candidates(
            setups=setups,
            equity=100000.0,
            open_position_symbols=["MSFT"],
            open_order_symbols=["BF.B"],
        )
        self.assertEqual([c.ticker for c in decision.accepted], ["JNJ"])
        reasons = {r["ticker"]: r["reason"] for r in decision.rejected}
        self.assertEqual(reasons["MSFT"], "ALREADY_OPEN_OR_PENDING")
        self.assertEqual(reasons["BF-B"], "ALREADY_OPEN_OR_PENDING")

    def test_sorts_by_confidence_score_low_rr_and_enforces_caps(self):
        setups = [
            _make_setup("LOWRR", sector="Tech", rr_tp1=1.2, confidence=8, score=3),
            _make_setup("HIGHRR", sector="Tech", rr_tp1=2.1, confidence=8, score=3),
            _make_setup("HIGHSCORE", sector="Finance", rr_tp1=1.9, confidence=8, score=4),
            _make_setup("BESTAI", sector="Health", rr_tp1=2.0, confidence=9, score=3),
        ]
        decision = self.engine.select_candidates(
            setups=setups,
            equity=100000.0,
            open_position_symbols=[],
            open_order_symbols=[],
        )
        # Order: BESTAI (AI=9), HIGHSCORE (AI=8, score=4), LOWRR (AI=8, score=3, rr=1.2), HIGHRR (AI=8, score=3, rr=2.1)
        # max_daily_entries=2 selects BESTAI and HIGHSCORE
        self.assertEqual([c.ticker for c in decision.accepted], ["BESTAI", "HIGHSCORE"])
        self.assertEqual([c.score for c in decision.accepted], [3, 4])

    def test_tie_break_prefers_lower_rr_tp1_over_higher_rr_tp1(self):
        engine = RiskEngine(
            {
                "min_ai_confidence": 8,
                "min_rr_tp1": 1.0,
                "max_sl_pct": 6.5,
                "max_open_positions": 5,
                "max_daily_entries": 2,
                "max_per_sector": 1,
            }
        )
        # Same AI confidence (8) and missing score (defaults to 0) -> lower rr_tp1 must win
        s_low = _make_setup("LOWRR", sector="Tech", rr_tp1=1.2, confidence=8)
        s_low.pop("score")
        s_high = _make_setup("HIGHRR", sector="Tech", rr_tp1=2.1, confidence=8)
        s_high.pop("score")
        s_mid = _make_setup("MIDRR", sector="Energy", rr_tp1=1.5, confidence=8)
        s_mid.pop("score")

        decision = engine.select_candidates(
            setups=[s_high, s_mid, s_low],
            equity=100000.0,
            open_position_symbols=[],
            open_order_symbols=[],
        )
        self.assertEqual([c.ticker for c in decision.accepted], ["LOWRR", "MIDRR"])
        self.assertEqual([c.score for c in decision.accepted], [0, 0])

    def test_placeholder_usa_sector_does_not_collapse_portfolio(self):
        setups = [
            _make_setup("AAPL", sector="USA", rr_tp1=2.0),
            _make_setup("NVDA", sector="USA", rr_tp1=1.8),
        ]
        decision = self.engine.select_candidates(
            setups=setups,
            equity=100000.0,
            open_position_symbols=[],
            open_order_symbols=[],
        )
        # Lower rr_tp1 ranks first under (-ai_confidence, -score, +rr_tp1, ticker)
        self.assertEqual([c.ticker for c in decision.accepted], ["NVDA", "AAPL"])

    def test_news_shock_only_mode_allows_watchlist_and_non_shock_vetos(self):
        engine = RiskEngine(
            {
                "ai_gate_mode": "news_shock_only",
                "blocked_veto_rules": ["NEWS_SHOCK"],
                "allow_on_ai_error": False,
                "min_ai_confidence": 8,
                "min_rr_tp1": 1.0,
                "max_sl_pct": 6.5,
                "max_open_positions": 5,
                "max_daily_entries": 5,
                "max_per_sector": 1,
            }
        )
        setups = [
            _make_setup("SHOCK", sector="Tech", verdict="REJECT", veto_rule="NEWS_SHOCK", confidence=2),
            _make_setup("OVHD", sector="Finance", verdict="REJECT", veto_rule="OVERHEAD_SUPPLY", confidence=3),
            _make_setup("MACRO", sector="Energy", verdict="REJECT", veto_rule="BROKEN_MACRO", confidence=3),
            _make_setup("WATCH", sector="Health", verdict="WATCHLIST", veto_rule="NONE", confidence=6),
            _make_setup("PASS7", sector="Utilities", verdict="PASS", veto_rule="NONE", confidence=7),
            _make_setup("ERR", sector="Materials", verdict="ERROR", veto_rule="NONE", confidence=0),
            _make_setup("BYP", sector="Industrials", verdict="BYPASS", veto_rule="NONE", confidence=0),
            _make_setup("BADRR", sector="Consumer", verdict="PASS", veto_rule="NONE", confidence=9, rr_tp1=0.95),
            _make_setup("BADSL", sector="Real Estate", verdict="PASS", veto_rule="NONE", confidence=9, sl_pct=7.0),
            _make_setup("SAP.DE", sector="Comm", verdict="PASS", veto_rule="NONE", confidence=9),
        ]
        decision = engine.select_candidates(setups, 100000.0, [], [])
        accepted = [c.ticker for c in decision.accepted]
        self.assertEqual(accepted, ["PASS7", "WATCH", "MACRO", "OVHD"])
        reasons = {r["ticker"]: r["reason"] for r in decision.rejected}
        self.assertEqual(reasons["SHOCK"], "AI_VETO_NEWS_SHOCK")
        self.assertEqual(reasons["ERR"], "AI_VERDICT_ERROR")
        self.assertEqual(reasons["BYP"], "AI_VERDICT_BYPASS")
        self.assertEqual(reasons["SAP.DE"], "NON_US_TICKER")
        self.assertTrue(reasons["BADRR"].startswith("RR_TP1_"))
        self.assertTrue(reasons["BADSL"].startswith("SL_PCT_"))

    def test_allow_on_ai_error_and_off_and_invalid_mode(self):
        engine_allow = RiskEngine(
            {
                "ai_gate_mode": "news_shock_only",
                "blocked_veto_rules": ["NEWS_SHOCK"],
                "allow_on_ai_error": True,
                "max_daily_entries": 5,
            }
        )
        d1 = engine_allow.select_candidates(
            [
                _make_setup("BYP", sector="Tech", verdict="BYPASS", confidence=0),
                _make_setup("SHOCK", sector="Finance", verdict="REJECT", veto_rule="NEWS_SHOCK", confidence=2),
            ],
            100000.0, [], [],
        )
        self.assertEqual([c.ticker for c in d1.accepted], ["BYP"])

        engine_off = RiskEngine({"ai_gate_mode": "off", "allow_on_ai_error": True, "max_daily_entries": 5})
        d2 = engine_off.select_candidates(
            [_make_setup("SHOCK", sector="Tech", verdict="REJECT", veto_rule="NEWS_SHOCK", confidence=2)],
            100000.0, [], [],
        )
        self.assertEqual([c.ticker for c in d2.accepted], ["SHOCK"])

        with self.assertRaises(ValueError):
            RiskEngine({"ai_gate_mode": "bogus_mode"})


class TestExecutionRunner(unittest.TestCase):
    def _base_config(self, enabled=True, dry_run=False):
        return {
            "paper_trading": {
                "enabled": enabled,
                "dry_run": dry_run,
                "min_ai_confidence": 8,
                "min_rr_tp1": 1.0,
                "max_sl_pct": 6.5,
                "risk_per_trade_pct": 1.0,
                "max_position_pct": 20.0,
                "max_open_positions": 5,
                "max_daily_entries": 2,
                "max_per_sector": 1,
                "time_stop_sessions": 20,
            }
        }

    def test_disabled_flag_skips_broker(self):
        res = run_paper_trading_step(self._base_config(enabled=False), [], broker=_FakeBrokenBroker())
        self.assertFalse(res.enabled)
        self.assertIsNone(res.error)

    def test_holiday_skips_execution_and_timestop(self):
        broker = _FakeBroker(market_open=False)
        res = run_paper_trading_step(
            self._base_config(),
            [_make_setup("AAPL")],
            broker=broker,
            today_ny=date(2026, 12, 25),
        )
        self.assertFalse(res.market_session_open)
        self.assertEqual(broker.submitted, [])

    def test_timestop_runs_even_without_new_setups(self):
        pos = SimpleNamespace(symbol="OLD", unrealized_pl=0.0)
        broker = _FakeBroker(
            open_positions=[pos],
            entry_dates={"OLD": date(2026, 11, 15)},
            sessions_held=20,
        )
        res = run_paper_trading_step(
            self._base_config(),
            qualified_setups=[],
            broker=broker,
            today_ny=date(2026, 12, 21),
        )
        self.assertEqual(res.time_stop_closed, ["OLD"])
        self.assertEqual(broker.closed_positions, ["OLD"])

    def test_broker_error_is_isolated_and_never_raises(self):
        res = run_paper_trading_step(
            self._base_config(),
            [_make_setup("AAPL")],
            broker=_FakeBrokenBroker(),
            today_ny=date(2026, 12, 21),
        )
        self.assertIn("503", res.error)

    def test_weekly_heartbeat_formats_and_sends(self):
        notifier = _FakeNotifier()
        broker = _FakeBroker(open_positions=[SimpleNamespace(symbol="AAPL")])
        ok = run_weekly_heartbeat(notifier=notifier, broker=broker)
        self.assertTrue(ok)
        self.assertEqual(len(notifier.messages), 1)
        self.assertIn("Equity Demo:", notifier.messages[0])
        self.assertIn("+0.42%", notifier.messages[0])
        self.assertIn("AAPL", notifier.messages[0])

    def test_cancels_zombie_buy_orders_and_keeps_sell_legs(self):
        orders = [
            SimpleNamespace(id="b1", symbol="OLD1", side="OrderSide.BUY", status="OrderStatus.NEW"),
            SimpleNamespace(id="b2", symbol="OLD2", side="buy", status="accepted"),
            SimpleNamespace(id="b3", symbol="OLD3", side="buy", status="pending_new"),
            SimpleNamespace(id="s1", symbol="HOLD", side="OrderSide.SELL", status="OrderStatus.NEW"),
        ]
        broker = _FakeBroker(open_orders=orders)
        res = run_paper_trading_step(
            self._base_config(),
            qualified_setups=[],
            broker=broker,
            today_ny=date(2026, 12, 21),
        )
        self.assertEqual(res.cancelled_zombie_orders, ["OLD1:b1", "OLD2:b2", "OLD3:b3"])
        self.assertEqual([o.id for o in broker.open_orders], ["s1"])

    def test_limit_price_cap_and_tp_below_limit_rejected(self):
        engine = RiskEngine(
            {
                "min_ai_confidence": 8,
                "min_rr_tp1": 1.0,
                "max_sl_pct": 6.5,
                "max_entry_slippage_pct": 1.5,
            }
        )
        setups = [
            # close=100 -> limit_price=101.50; tp1=101.40 < limit+0.01 -> rejected
            _make_setup("TIGHTTP", close=100.0, sl_price=99.0, sl_pct=1.0, tp1_price=101.40, rr_tp1=1.40),
            # close=100 -> limit_price=101.50; tp1=108.00, sl=95.00 -> accepted
            _make_setup("VALID", close=100.0, sl_price=95.0, sl_pct=5.0, tp1_price=108.00, rr_tp1=1.60),
        ]
        decision = engine.select_candidates(setups, 100000.0, [], [])
        self.assertEqual([c.ticker for c in decision.accepted], ["VALID"])
        self.assertEqual(decision.accepted[0].limit_price, 101.5)
        reasons = {r["ticker"]: r["reason"] for r in decision.rejected}
        self.assertEqual(reasons["TIGHTTP"], "INVALID_LIMIT_BRACKET_GEOMETRY")

    def test_heartbeat_error_format(self):
        msg = format_heartbeat_message(
            HeartbeatReport(0, 0, 0, 0, 0, 0, 0, error="timeout")
        )
        self.assertIn("timeout", msg)

    def test_dry_run_does_not_submit_orders(self):
        broker = _FakeBroker()
        tickers_df = pd.DataFrame([{"ticker": "AAPL", "name": "Apple", "sector": "Technology"}])
        res = run_paper_trading_step(
            self._base_config(dry_run=True),
            [_make_setup("AAPL", sector="Technology")],
            tickers_df=tickers_df,
            broker=broker,
            today_ny=date(2026, 12, 21),
        )
        self.assertEqual(broker.submitted, [])
        self.assertEqual(len(res.submitted_orders), 1)
        self.assertEqual(res.submitted_orders[0]["status"], "dry_run")
        self.assertEqual(res.submitted_orders[0]["limit_price"], 101.5)


if __name__ == "__main__":
    unittest.main()
