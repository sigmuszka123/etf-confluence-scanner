"""Pure, broker-agnostic risk & portfolio filter engine for Paper Trading."""

import logging
import math
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .models import OrderCandidate, RiskDecision

logger = logging.getLogger(__name__)

# Common country/region placeholders that appear in unenriched tickers.csv rows
DEFAULT_PLACEHOLDER_SECTORS = frozenset(
    {
        "",
        "UNKNOWN",
        "N/A",
        "NONE",
        "USA",
        "US",
        "UNITED STATES",
        "CANADA",
        "GERMANY",
        "FRANCE",
        "IRELAND",
        "CHINA",
        "BRAZIL",
        "NETHERLANDS",
        "SWITZERLAND",
        "UK",
        "UNITED KINGDOM",
        "JAPAN",
        "POLAND",
    }
)


def is_us_equity_ticker(ticker: str) -> bool:
    """
    Whitelist check for US-listed tickers from tickers.csv.
    Non-US listings carry exchange suffixes such as .DE, .PA, .L, .WA, .AS, .SW.
    """
    t = str(ticker).strip().upper()
    if not t:
        return False
    return "." not in t


def normalize_alpaca_symbol(ticker: str) -> str:
    """Convert yfinance US share-class notation (BF-B) to Alpaca format (BF.B)."""
    t = str(ticker).strip().upper()
    if "." in t:
        return t
    return t.replace("-", ".")


SUPPORTED_AI_GATE_MODES = frozenset({"strict_pass_conf", "news_shock_only", "off"})


def _is_placeholder_sector(sector: str, placeholders: Set[str]) -> bool:
    return str(sector).strip().upper() in placeholders


class RiskEngine:
    """
    Applies hard entry filters, idempotency, sector/portfolio caps,
    and integer-share position sizing without calling any external API.
    """

    def __init__(self, paper_cfg: Optional[Dict[str, Any]] = None):
        cfg = paper_cfg or {}
        raw_gate_mode = str(cfg.get("ai_gate_mode", "strict_pass_conf")).strip().lower()
        if raw_gate_mode not in SUPPORTED_AI_GATE_MODES:
            raise ValueError(
                f"Nieznany paper_trading.ai_gate_mode={raw_gate_mode!r} "
                f"(dozwolone: {sorted(SUPPORTED_AI_GATE_MODES)})."
            )
        self.ai_gate_mode = raw_gate_mode
        raw_blocked_vetos = cfg.get("blocked_veto_rules", ["NEWS_SHOCK"])
        self.blocked_veto_rules = {
            str(v).strip().upper() for v in (raw_blocked_vetos or []) if str(v).strip()
        }
        self.allow_on_ai_error = bool(cfg.get("allow_on_ai_error", False))
        self.min_ai_confidence = int(cfg.get("min_ai_confidence", 8))
        self.min_rr_tp1 = float(cfg.get("min_rr_tp1", 1.0))
        self.max_sl_pct = float(cfg.get("max_sl_pct", 6.5))
        self.risk_per_trade_pct = float(cfg.get("risk_per_trade_pct", 1.0))
        self.max_position_pct = float(cfg.get("max_position_pct", 20.0))
        self.max_open_positions = int(cfg.get("max_open_positions", 5))
        self.max_daily_entries = int(cfg.get("max_daily_entries", 2))
        self.max_per_sector = int(cfg.get("max_per_sector", 1))
        self.max_entry_slippage_pct = float(cfg.get("max_entry_slippage_pct", 1.5))
        self.enforce_sector_for_placeholders = bool(
            cfg.get("enforce_sector_for_placeholders", False)
        )
        custom_placeholders = cfg.get("placeholder_sectors")
        if custom_placeholders is not None:
            self.placeholder_sectors = {str(s).strip().upper() for s in custom_placeholders}
        else:
            self.placeholder_sectors = set(DEFAULT_PLACEHOLDER_SECTORS)

    def calculate_position_qty(
        self,
        equity: float,
        entry_price: float,
        sl_price: float,
    ) -> Tuple[int, float, float]:
        """
        Compute integer share quantity (`int qty` required by Alpaca Bracket Orders):
        - risk budget: `risk_per_trade_pct`% of equity on SL distance
        - hard notional cap: `max_position_pct`% of equity per single symbol
        Returns (qty, notional_value, risk_amount).
        """
        if equity <= 0 or entry_price <= 0 or sl_price <= 0:
            return 0, 0.0, 0.0

        risk_per_share = entry_price - sl_price
        if risk_per_share <= 0:
            return 0, 0.0, 0.0

        risk_budget = equity * (self.risk_per_trade_pct / 100.0)
        max_notional = equity * (self.max_position_pct / 100.0)

        qty_by_risk = math.floor(risk_budget / risk_per_share)
        qty_by_cap = math.floor(max_notional / entry_price)
        qty = int(max(0, min(qty_by_risk, qty_by_cap)))

        notional_value = round(qty * entry_price, 2)
        risk_amount = round(qty * risk_per_share, 2)
        return qty, notional_value, risk_amount

    def select_candidates(
        self,
        setups: Iterable[Dict[str, Any]],
        equity: float,
        open_position_symbols: Iterable[str],
        open_order_symbols: Iterable[str],
        sector_counts: Optional[Dict[str, int]] = None,
        entries_today: int = 0,
    ) -> RiskDecision:
        """
        Filter, sort by (-ai_confidence, -score, +rr_tp1, ticker), enforce
        portfolio/sector/idempotency limits, and size eligible US setups.
        """
        decision = RiskDecision()
        blocked_symbols = {
            normalize_alpaca_symbol(s) for s in open_position_symbols if str(s).strip()
        } | {
            normalize_alpaca_symbol(s) for s in open_order_symbols if str(s).strip()
        }

        open_count = len({normalize_alpaca_symbol(s) for s in open_position_symbols if str(s).strip()})
        pending_count = len(
            {normalize_alpaca_symbol(s) for s in open_order_symbols if str(s).strip()}
            - {normalize_alpaca_symbol(s) for s in open_position_symbols if str(s).strip()}
        )
        effective_open_slots_used = open_count + pending_count

        current_sector_counts: Dict[str, int] = {}
        for sec, cnt in (sector_counts or {}).items():
            sec_key = str(sec).strip().upper()
            if sec_key:
                current_sector_counts[sec_key] = current_sector_counts.get(sec_key, 0) + int(cnt)

        eligible_raw: List[Dict[str, Any]] = []

        for setup in setups:
            ticker = str(setup.get("ticker", "")).strip().upper()
            if not ticker:
                continue

            if not is_us_equity_ticker(ticker):
                decision.rejected.append({"ticker": ticker, "reason": "NON_US_TICKER"})
                continue

            broker_symbol = normalize_alpaca_symbol(ticker)
            if broker_symbol in blocked_symbols:
                decision.rejected.append({"ticker": ticker, "reason": "ALREADY_OPEN_OR_PENDING"})
                continue

            ai = setup.get("ai_review") or {}
            verdict = str(ai.get("verdict", "")).strip().upper()
            veto_rule = str(ai.get("veto_rule", "NONE") or "NONE").strip().upper()
            try:
                confidence = int(ai.get("confidence_score") or 0)
            except (TypeError, ValueError):
                confidence = 0

            if self.ai_gate_mode != "off":
                if verdict in ("BYPASS", "ERROR", ""):
                    if not self.allow_on_ai_error:
                        decision.rejected.append(
                            {"ticker": ticker, "reason": f"AI_VERDICT_{verdict or 'MISSING'}"}
                        )
                        continue
                elif self.ai_gate_mode == "news_shock_only":
                    if veto_rule in self.blocked_veto_rules:
                        decision.rejected.append(
                            {"ticker": ticker, "reason": f"AI_VETO_{veto_rule}"}
                        )
                        continue
                else:
                    # strict_pass_conf (dotychczasowe zachowanie)
                    if verdict != "PASS":
                        decision.rejected.append(
                            {"ticker": ticker, "reason": f"AI_VERDICT_{verdict or 'MISSING'}"}
                        )
                        continue
                    if confidence < self.min_ai_confidence:
                        decision.rejected.append(
                            {"ticker": ticker, "reason": f"AI_CONFIDENCE_{confidence}_LT_{self.min_ai_confidence}"}
                        )
                        continue

            try:
                entry_price = float(setup["close"])
                sl_price = float(setup["sl_price"])
                tp1_price = float(setup["tp1_price"])
                sl_pct = abs(float(setup["sl_pct"]))
                rr_tp1 = float(setup["rr_tp1"])
            except (KeyError, TypeError, ValueError):
                decision.rejected.append({"ticker": ticker, "reason": "INVALID_PRICE_LEVELS"})
                continue

            entry_price_r = round(entry_price, 2)
            sl_price_r = round(sl_price, 2)
            tp1_price_r = round(tp1_price, 2)
            limit_price_r = round(entry_price_r * (1.0 + self.max_entry_slippage_pct / 100.0), 2)

            if sl_price_r <= 0 or entry_price_r <= 0 or tp1_price_r <= entry_price_r or sl_price_r >= entry_price_r:
                decision.rejected.append({"ticker": ticker, "reason": "INVALID_BRACKET_GEOMETRY"})
                continue

            # Alpaca Bracket Order validation: SL <= limit_price - $0.01 and TP1 >= limit_price + $0.01
            if sl_price_r > round(limit_price_r - 0.01, 2) or tp1_price_r < round(limit_price_r + 0.01, 2):
                decision.rejected.append({"ticker": ticker, "reason": "INVALID_LIMIT_BRACKET_GEOMETRY"})
                continue

            if rr_tp1 < self.min_rr_tp1:
                decision.rejected.append({"ticker": ticker, "reason": f"RR_TP1_{rr_tp1:.2f}_LT_{self.min_rr_tp1:.2f}"})
                continue

            if sl_pct > self.max_sl_pct:
                decision.rejected.append({"ticker": ticker, "reason": f"SL_PCT_{sl_pct:.2f}_GT_{self.max_sl_pct:.2f}"})
                continue

            try:
                score = int(setup.get("score") or 0)
            except (TypeError, ValueError):
                score = 0

            eligible_raw.append(
                {
                    "setup": setup,
                    "ticker": ticker,
                    "broker_symbol": broker_symbol,
                    "entry_price": entry_price_r,
                    "limit_price": limit_price_r,
                    "sl_price": sl_price_r,
                    "sl_pct": round(sl_pct, 2),
                    "tp1_price": tp1_price_r,
                    "rr_tp1": round(rr_tp1, 2),
                    "confidence": confidence,
                    "score": score,
                    "sector": str(setup.get("sector", "")).strip() or "UNKNOWN",
                    "last_bar_date": str(setup.get("last_bar_date", "")),
                }
            )

        # Deterministic tie-breaking: highest AI confidence, then highest confluence score,
        # then LOWER rr_tp1 (1.0-1.5 beats >1.5 in 8Y US Mean Reversion backtest), then ticker
        eligible_raw.sort(
            key=lambda x: (-x["confidence"], -x["score"], x["rr_tp1"], x["ticker"])
        )

        daily_remaining = max(0, self.max_daily_entries - int(entries_today))
        open_remaining = max(0, self.max_open_positions - effective_open_slots_used)

        for item in eligible_raw:
            ticker = item["ticker"]
            broker_symbol = item["broker_symbol"]
            sector = item["sector"]
            sector_key = sector.upper()

            if daily_remaining <= 0:
                decision.rejected.append({"ticker": ticker, "reason": "MAX_DAILY_ENTRIES_REACHED"})
                continue

            if open_remaining <= 0:
                decision.rejected.append({"ticker": ticker, "reason": "MAX_OPEN_POSITIONS_REACHED"})
                continue

            if broker_symbol in blocked_symbols:
                decision.rejected.append({"ticker": ticker, "reason": "DUPLICATE_IN_BATCH"})
                continue

            is_placeholder = _is_placeholder_sector(sector_key, self.placeholder_sectors)
            if not is_placeholder or self.enforce_sector_for_placeholders:
                if current_sector_counts.get(sector_key, 0) >= self.max_per_sector:
                    decision.rejected.append({"ticker": ticker, "reason": f"SECTOR_LIMIT_{sector}"})
                    continue
            else:
                logger.warning(
                    "[%s] Sektor %r jest placeholderem (nieuzupełniony GICS) — pomijam blokadę max_per_sector.",
                    ticker,
                    sector,
                )

            qty, notional, risk_amount = self.calculate_position_qty(
                equity=equity,
                entry_price=item["entry_price"],
                sl_price=item["sl_price"],
            )
            if qty < 1:
                decision.rejected.append({"ticker": ticker, "reason": "QTY_LT_1"})
                continue

            candidate = OrderCandidate(
                ticker=ticker,
                broker_symbol=broker_symbol,
                sector=sector,
                entry_price=item["entry_price"],
                limit_price=item["limit_price"],
                sl_price=item["sl_price"],
                sl_pct=item["sl_pct"],
                tp1_price=item["tp1_price"],
                rr_tp1=item["rr_tp1"],
                ai_confidence=item["confidence"],
                qty=qty,
                notional_value=notional,
                risk_amount=risk_amount,
                last_bar_date=item["last_bar_date"],
                score=item["score"],
            )
            decision.accepted.append(candidate)
            blocked_symbols.add(broker_symbol)
            if not is_placeholder or self.enforce_sector_for_placeholders:
                current_sector_counts[sector_key] = current_sector_counts.get(sector_key, 0) + 1
            daily_remaining -= 1
            open_remaining -= 1

        return decision
