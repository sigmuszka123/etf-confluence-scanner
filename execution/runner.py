"""Orchestrator for isolated Alpaca Paper Trading and weekly heartbeat reporting."""

import json
import logging
import os
from datetime import date, datetime
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from .alpaca_broker import AlpacaPaperBroker
from .models import ExecutionResult, HeartbeatReport
from .risk_engine import RiskEngine, normalize_alpaca_symbol

logger = logging.getLogger(__name__)
NY_TZ = ZoneInfo("America/New_York")


def _load_sectors_cache(cache_path: str = "sectors_cache.json") -> Dict[str, str]:
    """Load optional ticker->GICS sector mapping from sectors_cache.json."""
    if not cache_path or not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        return {
            normalize_alpaca_symbol(str(k)): str(v).strip()
            for k, v in data.items()
            if str(k).strip() and str(v).strip()
        }
    except Exception as exc:
        logger.warning("Nie udało się wczytać %s: %s", cache_path, exc)
        return {}


def _extract_sector_counts(
    open_positions: List[Any],
    open_orders: List[Any],
    ticker_sector_map: Dict[str, str],
) -> Dict[str, int]:
    """Count open positions + unique pending symbols by sector."""
    counts: Dict[str, int] = {}
    seen_symbols = set()

    for obj in list(open_positions) + list(open_orders):
        sym = normalize_alpaca_symbol(str(getattr(obj, "symbol", "")))
        if not sym or sym in seen_symbols:
            continue
        seen_symbols.add(sym)
        sector = ticker_sector_map.get(sym, "")
        if sector:
            key = sector.strip().upper()
            counts[key] = counts.get(key, 0) + 1
    return counts


def _count_entries_today(broker: Any, today_ny: date) -> int:
    """Count BUY orders created/filled today (New York date) to enforce max_daily_entries."""
    open_orders = broker.get_open_orders()
    count = 0
    for order in open_orders:
        side_str = str(getattr(order, "side", "")).upper()
        created_at = getattr(order, "created_at", None)
        if "BUY" in side_str and isinstance(created_at, datetime):
            if created_at.astimezone(NY_TZ).date() == today_ny:
                count += 1
    return count


def format_heartbeat_message(report: HeartbeatReport) -> str:
    """Format a quiet weekly Telegram heartbeat report."""
    if report.error:
        return (
            "💔 **HEARTBEAT — ALPACA PAPER TRADING**\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            f"⚠️ Błąd odczytu konta demo: `{report.error}`"
        )

    symbols_line = ", ".join(report.open_symbols) if report.open_symbols else "brak"
    return (
        "💓 **WEEKLY HEARTBEAT — ALPACA PAPER TRADING**\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        f"• **Equity Demo:** ${report.equity:,.2f}\n"
        f"• **Cash:** ${report.cash:,.2f}\n"
        f"• **Otwarte pozycje:** {report.open_positions_count} ({symbols_line})\n"
        f"• **Oczekujące zlecenia:** {report.open_orders_count}\n"
        f"• **Zlecenia zamknięte ({report.period_label}):** {report.closed_orders_7d}\n"
        f"• **Wynik 1W (total P&L):** ${report.realized_pnl_7d:+,.2f} ({report.pnl_7d_pct:+.2f}%)\n"
        f"• **Niezrealizowany P&L:** ${report.unrealized_pnl:+,.2f}"
    )


def run_paper_trading_step(
    config: Dict[str, Any],
    qualified_setups: List[Dict[str, Any]],
    tickers_df: Optional[Any] = None,
    dry_run_override: bool = False,
    broker: Optional[Any] = None,
    today_ny: Optional[date] = None,
) -> ExecutionResult:
    """
    Isolated execution entry point:
    1. Checks feature flag (`paper_trading.enabled`).
    2. Checks US market session calendar (safe around holidays like Dec 24-26, Jan 1, Jan 18).
    3. Step 0: Cancels unfilled 'zombie' GTC BUY entry orders from the completed session.
    4. Runs TimeStop=20 sessions pass (cancels active/held OCO legs -> verifies release -> closes).
    5. Runs RiskEngine + submits up to `max_daily_entries` Limit Bracket GTC orders (+1.5% cap, pure Stop Market SL).
    Never raises — errors are captured inside ExecutionResult so scanner/Telegram stay safe.
    """
    paper_cfg = config.get("paper_trading", {}) or {}
    enabled = bool(paper_cfg.get("enabled", False))
    dry_run = bool(dry_run_override or paper_cfg.get("dry_run", False))
    time_stop_sessions = int(paper_cfg.get("time_stop_sessions", 20))
    sectors_cache_path = str(paper_cfg.get("sectors_cache_file", "sectors_cache.json"))

    result = ExecutionResult(enabled=enabled or dry_run_override, dry_run=dry_run)
    if not result.enabled:
        result.notes.append("paper_trading.enabled=false — pomijam egzekucję Alpaca.")
        return result

    try:
        active_broker = broker if broker is not None else AlpacaPaperBroker(paper=True)
        ref_date = today_ny or datetime.now(NY_TZ).date()

        if not active_broker.is_market_session_date(ref_date):
            result.market_session_open = False
            msg = f"Brak sesji giełdowej USA w dniu {ref_date} (weekend/święto) — pomijam egzekucję i TimeStop."
            logger.info(msg)
            result.notes.append(msg)
            return result

        # 0. CRITICAL: Cancel unfilled 'zombie' GTC BUY entry orders from the ended session
        try:
            cancelled = active_broker.cancel_unfilled_buy_orders(dry_run=dry_run)
            result.cancelled_zombie_orders.extend(cancelled)
        except Exception as exc:
            logger.error("Błąd anulowania niewypełnionych zleceń BUY (zombie): %s", exc)
            result.cancel_zombie_errors.append(str(exc))

        # 1. TimeStop pass (runs even when there are no new signals today)
        open_positions = active_broker.get_open_positions()
        for pos in open_positions:
            sym = str(getattr(pos, "symbol", "")).upper()
            if not sym:
                continue
            try:
                entry_date = active_broker.get_entry_date_for_symbol(sym)
                if entry_date is None:
                    logger.debug("[%s] Brak daty wejścia BUY w historii zleceń — pomijam TimeStop.", sym)
                    continue
                sessions_held = active_broker.count_trading_sessions(entry_date, ref_date)
                if sessions_held >= time_stop_sessions:
                    if dry_run:
                        logger.info(
                            "[DRY-RUN][%s] TimeStop osiągnięty (%d >= %d sesji) — nie zamykam pozycji.",
                            sym,
                            sessions_held,
                            time_stop_sessions,
                        )
                        result.time_stop_closed.append(f"{sym} (dry-run, {sessions_held}d)")
                    else:
                        active_broker.close_expired_position(sym)
                        result.time_stop_closed.append(sym)
            except Exception as exc:
                err_msg = f"{sym}: {exc}"
                logger.error("Błąd obsługi TimeStop dla %s: %s", sym, exc)
                result.time_stop_errors.append(err_msg)

        # Refresh state after zombie cleanup & TimeStop pass
        open_positions = active_broker.get_open_positions()
        open_orders = active_broker.get_open_orders()
        acct = active_broker.get_account_equity_and_cash()

        sectors_cache = _load_sectors_cache(sectors_cache_path)
        ticker_sector_map: Dict[str, str] = {}
        if tickers_df is not None:
            for _, row in tickers_df.iterrows():
                sym = normalize_alpaca_symbol(str(row.get("ticker", "")))
                sec = str(row.get("sector", "")).strip()
                if sym and sec:
                    ticker_sector_map[sym] = sec
        # Optional sectors_cache.json overrides placeholder country labels
        ticker_sector_map.update(sectors_cache)

        enriched_setups: List[Dict[str, Any]] = []
        for s in qualified_setups:
            s_copy = dict(s)
            sym = normalize_alpaca_symbol(str(s_copy.get("ticker", "")))
            if sym in sectors_cache:
                s_copy["sector"] = sectors_cache[sym]
            enriched_setups.append(s_copy)

        sector_counts = _extract_sector_counts(open_positions, open_orders, ticker_sector_map)
        open_pos_symbols = [str(getattr(p, "symbol", "")) for p in open_positions]
        open_ord_symbols = [str(getattr(o, "symbol", "")) for o in open_orders]
        entries_today = _count_entries_today(active_broker, ref_date)

        engine = RiskEngine(paper_cfg)
        decision = engine.select_candidates(
            setups=enriched_setups,
            equity=acct["equity"],
            open_position_symbols=open_pos_symbols,
            open_order_symbols=open_ord_symbols,
            sector_counts=sector_counts,
            entries_today=entries_today,
        )
        result.rejected_candidates = decision.rejected

        for cand in decision.accepted:
            if not active_broker.is_tradable(cand.broker_symbol):
                result.rejected_candidates.append(
                    {"ticker": cand.ticker, "reason": "NOT_TRADABLE_ON_ALPACA"}
                )
                continue

            if dry_run:
                logger.info(
                    "[DRY-RUN][%s] LIMIT BRACKET GTC BUY qty=%d | close=%.2f | limit_price=%.2f | "
                    "SL=%.2f (Stop Market) | TP1=%.2f | R:R=%.2f | notional=$%.2f | risk=$%.2f | "
                    "sector=%s | AI=%d/10",
                    cand.broker_symbol,
                    cand.qty,
                    cand.entry_price,
                    cand.limit_price,
                    cand.sl_price,
                    cand.tp1_price,
                    cand.rr_tp1,
                    cand.notional_value,
                    cand.risk_amount,
                    cand.sector,
                    cand.ai_confidence,
                )
                result.submitted_orders.append(
                    {
                        "symbol": cand.broker_symbol,
                        "ticker": cand.ticker,
                        "qty": cand.qty,
                        "entry_ref": cand.entry_price,
                        "limit_price": cand.limit_price,
                        "sl_price": cand.sl_price,
                        "tp1_price": cand.tp1_price,
                        "rr_tp1": cand.rr_tp1,
                        "status": "dry_run",
                    }
                )
                continue

            try:
                order_info = active_broker.submit_bracket_order(cand)
                result.submitted_orders.append(order_info)
                logger.info(
                    "🚀 [ALPACA PAPER] Złożono Limit Bracket Order GTC: %s qty=%d | limit=%.2f | SL=%.2f | TP1=%.2f | id=%s",
                    cand.broker_symbol,
                    cand.qty,
                    cand.limit_price,
                    cand.sl_price,
                    cand.tp1_price,
                    order_info.get("order_id"),
                )
            except Exception as exc:
                err_msg = f"{cand.broker_symbol}: {exc}"
                logger.error("Błąd składania zlecenia Alpaca dla %s: %s", cand.broker_symbol, exc)
                result.order_errors.append(err_msg)

    except Exception as exc:
        logger.error("Izolowany błąd warstwy Alpaca Paper Trading: %s", exc)
        result.error = str(exc)

    return result


def run_weekly_heartbeat(notifier: Any, broker: Optional[Any] = None) -> bool:
    """Fetch weekly Alpaca Paper stats and send a single quiet Telegram heartbeat."""
    try:
        active_broker = broker if broker is not None else AlpacaPaperBroker(paper=True)
        report = active_broker.build_weekly_heartbeat()
    except Exception as exc:
        logger.error("Błąd generowania Weekly Heartbeat: %s", exc)
        report = HeartbeatReport(
            equity=0.0,
            cash=0.0,
            open_positions_count=0,
            open_orders_count=0,
            closed_orders_7d=0,
            realized_pnl_7d=0.0,
            unrealized_pnl=0.0,
            error=str(exc),
        )

    msg = format_heartbeat_message(report)
    return bool(notifier.send_message(msg))
