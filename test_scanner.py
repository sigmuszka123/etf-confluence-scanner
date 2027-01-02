"""
ETF Confluence Scanner - test_scanner.py
Zestaw testów jednostkowych weryfikujących poprawność matematyczną,
detekcję formacji świecowych, filtry ryzyka, formatowanie alertów oraz logikę AIAuditor.
"""

import json
import os
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from google.genai import types

import ai_auditor
import indicators
from notifier import TelegramNotifier
from scanner import ETFScanner


class TestIndicators(unittest.TestCase):

    def setUp(self):
        # 100 dni syntetycznych danych
        np.random.seed(42)
        dates = pd.date_range("2026-01-01", periods=100, freq="D")
        closes = np.linspace(100, 80, 100)  # trend spadkowy
        self.df = pd.DataFrame({
            "Open": closes + 0.2,
            "High": closes + 1.0,
            "Low": closes - 1.0,
            "Close": closes,
            "Volume": [10000] * 99 + [20000],
        }, index=dates)

    def test_bollinger_bands(self):
        mid, upper, lower = indicators.calculate_bollinger_bands(self.df["Close"], window=20, num_std=2.0)
        self.assertEqual(len(mid), 100)
        self.assertGreater(upper.iloc[-1], mid.iloc[-1])
        self.assertGreater(mid.iloc[-1], lower.iloc[-1])
        self.assertAlmostEqual(upper.iloc[-1] - mid.iloc[-1], mid.iloc[-1] - lower.iloc[-1], places=4)

    def test_rsi(self):
        rsi = indicators.calculate_rsi(self.df["Close"], window=14)
        self.assertEqual(len(rsi), 100)
        last_rsi = rsi.iloc[-1]
        self.assertLess(last_rsi, 30.0)
        self.assertGreaterEqual(last_rsi, 0.0)

    def test_rsi_flat_series_is_neutral(self):
        flat = pd.Series([100.0] * 40)
        rsi = indicators.calculate_rsi(flat, window=14)
        self.assertAlmostEqual(float(rsi.iloc[-1]), 50.0, places=4)

    def test_macd(self):
        macd, sig, hist = indicators.calculate_macd(self.df["Close"], fast=12, slow=26, signal=9)
        self.assertEqual(len(hist), 100)
        self.assertAlmostEqual(hist.iloc[-1], macd.iloc[-1] - sig.iloc[-1], places=5)

    def test_rvol(self):
        rvol, sma_vol = indicators.calculate_rvol(self.df["Volume"], window=20)
        expected_sma = (19 * 10000 + 20000) / 20.0
        expected_rvol = 20000 / expected_sma
        self.assertAlmostEqual(sma_vol.iloc[-1], expected_sma, places=2)
        self.assertAlmostEqual(rvol.iloc[-1], expected_rvol, places=2)
        self.assertGreaterEqual(rvol.iloc[-1], 1.4)

    def test_hammer_detection(self):
        is_hammer = indicators.detect_hammer(open_price=100.0, high_price=101.2, low_price=96.0, close_price=101.0)
        self.assertTrue(is_hammer)

        not_hammer = indicators.detect_hammer(open_price=100.0, high_price=105.0, low_price=99.5, close_price=104.0)
        self.assertFalse(not_hammer)

    def test_bullish_engulfing_detection(self):
        is_engulfing = indicators.detect_bullish_engulfing(
            prev_open=100.0, prev_close=95.0, curr_open=94.0, curr_close=102.0
        )
        self.assertTrue(is_engulfing)

        not_engulfing = indicators.detect_bullish_engulfing(
            prev_open=95.0, prev_close=100.0, curr_open=94.0, curr_close=102.0
        )
        self.assertFalse(not_engulfing)

    def test_fibonacci_levels_and_custom_key_levels(self):
        fibo = indicators.calculate_fibo_levels(self.df, window=60)
        self.assertEqual(fibo["0.0"], fibo["swing_high"])
        self.assertEqual(fibo["1.0"], fibo["swing_low"])
        diff = fibo["swing_high"] - fibo["swing_low"]
        self.assertAlmostEqual(fibo["0.500"], fibo["swing_high"] - (0.5 * diff), places=4)
        self.assertAlmostEqual(fibo["0.618"], fibo["swing_high"] - (0.618 * diff), places=4)

        price_near_500 = fibo["0.500"] * 1.005
        in_zone, level_key, _ = indicators.is_in_fibo_support_zone(
            low_price=price_near_500, close_price=price_near_500, fibo_levels=fibo, margin_pct=0.01
        )
        self.assertTrue(in_zone)
        self.assertEqual(level_key, "0.500")

        price_near_382 = fibo["0.382"] * 1.002
        in_zone_default, _, _ = indicators.is_in_fibo_support_zone(
            low_price=price_near_382, close_price=price_near_382, fibo_levels=fibo, margin_pct=0.01
        )
        self.assertFalse(in_zone_default)

        in_zone_custom, custom_key, _ = indicators.is_in_fibo_support_zone(
            low_price=price_near_382,
            close_price=price_near_382,
            fibo_levels=fibo,
            margin_pct=0.01,
            key_levels=("0.382", "0.500", "0.618"),
        )
        self.assertTrue(in_zone_custom)
        self.assertEqual(custom_key, "0.382")


class TestScannerAndRisk(unittest.TestCase):

    def setUp(self):
        self.scanner = ETFScanner("config.yaml")

    def test_liquidity_filter_rejection(self):
        dates = pd.date_range("2026-01-01", periods=30, freq="D")
        low_vol_df = pd.DataFrame({
            "Open": [100.0] * 30,
            "High": [101.0] * 30,
            "Low": [99.0] * 30,
            "Close": [100.0] * 30,
            "Volume": [1000] * 30,
        }, index=dates)

        setup = self.scanner.evaluate_ticker("TEST.DE", "Low Liquidity ETF", "Test", low_vol_df)
        self.assertIsNone(setup)

    def test_rejects_missing_sma200_when_uptrend_required(self):
        dates = pd.date_range("2026-01-01", periods=80, freq="B")
        prices = np.linspace(100, 75, 80)
        prices[-1] = 76.0
        df = pd.DataFrame({
            "Open": prices,
            "High": prices + 0.5,
            "Low": prices - 0.5,
            "Close": prices,
            "Volume": [10000] * 79 + [30000],
        }, index=dates)
        df.loc[dates[-1], "Open"] = 75.5
        df.loc[dates[-1], "Low"] = 72.0
        df.loc[dates[-1], "High"] = 76.1
        df.loc[dates[-1], "Close"] = 76.0

        setup = self.scanner.evaluate_ticker("SXR8.DE", "iShares Core S&P 500", "Broad Index", df)
        self.assertIsNone(setup)

    def test_expected_session_date_us_dst(self):
        warsaw = ZoneInfo("Europe/Warsaw")
        # 2026-03-16 (po zmianie czasu w USA, przed zmianą w UE): 21:15 CET = 16:15 ET (sesja USA już zamknięta!)
        now_cet = datetime(2026, 3, 16, 21, 15, tzinfo=warsaw)
        expected_us = ETFScanner._expected_session_date("AAPL", now_cet=now_cet)
        self.assertEqual(expected_us.isoformat(), "2026-03-16")

        # 2026-03-16 20:15 CET = 15:15 ET (sesja USA jeszcze trwa -> oczekujemy poprzedniego dnia roboczego piątku 2026-03-13)
        now_cet_open = datetime(2026, 3, 16, 20, 15, tzinfo=warsaw)
        expected_us_prev = ETFScanner._expected_session_date("AAPL", now_cet=now_cet_open)
        self.assertEqual(expected_us_prev.isoformat(), "2026-03-13")

    def test_config_hard_cutoffs(self):
        rm = self.scanner.config.get("risk_management", {})
        self.assertEqual(float(rm.get("max_sl_distance_pct")), 6.5)
        self.assertEqual(float(rm.get("min_rr_to_tp1")), 1.0)

    def test_append_ai_shadow_log_writes_all_verdicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = os.path.join(tmp, "ai_audit_log.jsonl")
            for ticker, verdict, veto, conf in [
                ("AAPL", "PASS", "NONE", 8),
                ("MSFT", "WATCHLIST", "NONE", 6),
                ("NVDA", "REJECT", "OVERHEAD_SUPPLY", 3),
            ]:
                setup = {
                    "ticker": ticker,
                    "name": f"{ticker} Inc.",
                    "sector": "Technology",
                    "asset_type": "Equity",
                    "currency": "USD",
                    "last_bar_date": "2026-12-28",
                    "close": 100.0,
                    "change_pct": -0.5,
                    "sl_price": 95.0,
                    "sl_pct": 5.0,
                    "tp1_price": 106.0,
                    "tp1_pct": 6.0,
                    "tp2_price": 112.0,
                    "rr_tp1": 1.2,
                    "rr_ratio": 2.4,
                    "score": 3,
                    "rsi_val": 32.1,
                    "rvol": 1.45,
                    "candle_pattern": "Hammer",
                    "is_uptrend": True,
                    "ai_review": {
                        "verdict": verdict,
                        "veto_rule": veto,
                        "confidence_score": conf,
                        "model": "gemini-4-hydrogen",
                        "thinking_level": "HIGH",
                        "market_structure": "Test structure",
                        "immediate_barrier": "105.00",
                        "approval_reasons": ["ok"] if verdict != "REJECT" else [],
                        "devil_advocate_reasons": ["risk"],
                    },
                }
                self.assertTrue(self.scanner.append_ai_shadow_log(setup, log_path=log_path))

            with open(log_path, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(rows), 3)
            self.assertEqual([r["verdict"] for r in rows], ["PASS", "WATCHLIST", "REJECT"])
            self.assertEqual(rows[2]["veto_rule"], "OVERHEAD_SUPPLY")
            self.assertEqual(rows[2]["confidence_score"], 3)
            self.assertEqual(rows[0]["rr_tp1"], 1.2)


class TestAIAuditorHelpers(unittest.TestCase):

    def test_default_model_and_thinking_level(self):
        with patch.dict(os.environ, {"GEMINI_MODEL": "   ", "GEMINI_THINKING_LEVEL": ""}, clear=False):
            self.assertEqual(ai_auditor.resolve_model_name(), "gemini-4-hydrogen")
            self.assertEqual(ai_auditor.resolve_thinking_level_name(), "HIGH")

    def test_invalid_thinking_level_falls_back_to_default(self):
        self.assertEqual(ai_auditor.resolve_thinking_level_name("BOGUS"), "HIGH")

    def test_build_thinking_config_uses_enum(self):
        cfg = ai_auditor.build_thinking_config("HIGH")
        self.assertIsInstance(cfg, types.ThinkingConfig)
        self.assertEqual(cfg.thinking_level, types.ThinkingLevel.HIGH)

    def test_normalize_verdict_enforces_consistency_and_caps(self):
        r1 = ai_auditor.AIAuditor.normalize_verdict(
            {"veto_rule": "BROKEN_MACRO", "verdict": "PASS", "confidence_score": 9, "approval_reasons": ["x"]}
        )
        self.assertEqual(r1["verdict"], "REJECT")
        self.assertEqual(r1["approval_reasons"], [])
        self.assertLessEqual(r1["confidence_score"], 4)

        r2 = ai_auditor.AIAuditor.normalize_verdict(
            {"veto_rule": "NONE", "verdict": "REJECT", "confidence_score": 8}
        )
        self.assertEqual(r2["verdict"], "WATCHLIST")
        self.assertEqual(r2["confidence_score"], 6)

        # Kompatybilność wsteczna z wycofaną regułą REJECTION_WICK ze starych logów JSONL
        r3 = ai_auditor.AIAuditor.normalize_verdict(
            {"veto_rule": "REJECTION_WICK", "verdict": "REJECT", "confidence_score": 3}
        )
        self.assertEqual(r3["veto_rule"], "NONE")
        self.assertEqual(r3["verdict"], "WATCHLIST")
        self.assertLessEqual(r3["confidence_score"], 6)


class TestTelegramNotifier(unittest.TestCase):

    def test_detect_currency_includes_swiss(self):
        self.assertEqual(TelegramNotifier.detect_currency("NESN.SW"), "CHF")
        self.assertEqual(TelegramNotifier.detect_currency("SXR8.DE"), "EUR")
        self.assertEqual(TelegramNotifier.detect_currency("CDR.WA"), "PLN")
        self.assertEqual(TelegramNotifier.detect_currency("AAPL"), "USD")
        self.assertEqual(TelegramNotifier.detect_currency("VUAG.L"), "GBp")

    def test_format_alert_message(self):
        dummy_setup = {
            "ticker": "SXR8.DE",
            "name": "iShares Core S&P 500 UCITS ETF (Acc)",
            "sector": "Broad Index (US)",
            "close": 540.0,
            "change_pct": 0.5,
            "trend_status": "✅ HOSSA (>SMA200)",
            "rsi_val": 29.5,
            "rsi_status": "Odbicie w górę ponad 30",
            "fibo_status": "Strefa 0.618 (~538.00 EUR)",
            "bb_status": "Dotknięcie dolnej wstęgi (Wsparcie)",
            "candle_pattern": "Młot (Pinbar)",
            "rvol": 1.75,
            "macd_status": "Wygaszanie pędu podaży (histogram rośnie)",
            "sl_price": 535.0,
            "sl_pct": 0.93,
            "tp1_price": 555.0,
            "tp1_pct": 2.78,
            "tp2_price": 570.0,
            "tp2_pct": 5.56,
            "rr_ratio": 6.0,
            "rr_tp1": 3.0,
            "score": 5,
            "ai_review": {
                "verdict": "PASS",
                "confidence_score": 8,
                "model": "gemini-4-hydrogen",
                "thinking_level": "HIGH",
                "veto_rule": "NONE",
                "market_structure": "Hossa nad SMA200",
                "immediate_barrier": "555.00",
                "approval_reasons": ["Obrona wsparcia"],
                "devil_advocate_reasons": ["Możliwa zmienność"],
                "actionable_plan": "Wejście na T+1",
            },
        }
        msg = TelegramNotifier.format_alert_message(dummy_setup)
        self.assertIn("🚨 **SETUP KONFLUENCJI: SXR8.DE", msg)
        self.assertIn("📈 **Cena:** 540.00 EUR", msg)
        self.assertIn("RSI: 29.5", msg)
        self.assertIn("R:R 1:3.00", msg)
        self.assertIn("R:R 1:6.00", msg)
        self.assertIn("gemini-4-hydrogen | HIGH", msg)


if __name__ == "__main__":
    unittest.main()
