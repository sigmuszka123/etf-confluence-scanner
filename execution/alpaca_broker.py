"""Thin Alpaca Paper Trading wrapper around alpaca-py."""

import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from .models import HeartbeatReport, OrderCandidate

logger = logging.getLogger(__name__)


class AlpacaBrokerError(RuntimeError):
    """Raised when Alpaca Paper API interaction fails."""


class AlpacaPaperBroker:
    """
    Safe paper-only wrapper around `alpaca.trading.client.TradingClient`.
    Never uses live trading URL when `paper=True` (enforced by default).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        paper: bool = True,
    ):
        if not paper:
            raise AlpacaBrokerError("Bezpiecznik: ten moduł dopuszcza wyłącznie tryb Paper Trading (paper=True).")

        env_paper = str(os.getenv("ALPACA_PAPER", "true")).strip().lower()
        if env_paper not in ("true", "1", "yes"):
            raise AlpacaBrokerError(f"Bezpiecznik: ALPACA_PAPER={env_paper!r} blokuje start (oczekiwano 'true').")

        self.api_key = api_key or os.getenv("ALPACA_API_KEY")
        self.secret_key = secret_key or os.getenv("ALPACA_SECRET_KEY")
        if not self.api_key or not self.secret_key:
            raise AlpacaBrokerError("Brak kluczy ALPACA_API_KEY / ALPACA_SECRET_KEY.")

        try:
            from alpaca.trading.client import TradingClient  # type: ignore
        except ImportError as exc:
            raise AlpacaBrokerError("Biblioteka alpaca-py nie jest zainstalowana.") from exc

        self.client = TradingClient(self.api_key, self.secret_key, paper=True)

    def get_account_equity_and_cash(self) -> Dict[str, float]:
        account = self.client.get_account()
        return {
            "equity": float(account.equity),
            "cash": float(account.cash),
            "buying_power": float(account.buying_power),
        }

    def get_open_positions(self) -> List[Any]:
        return list(self.client.get_all_positions())

    def get_open_orders(self) -> List[Any]:
        from alpaca.trading.enums import QueryOrderStatus  # type: ignore
        from alpaca.trading.requests import GetOrdersRequest  # type: ignore

        req = GetOrdersRequest(status=QueryOrderStatus.OPEN, nested=True)
        return list(self.client.get_orders(filter=req))

    def get_closed_orders_since(
        self,
        after_dt: datetime,
        symbols: Optional[List[str]] = None,
    ) -> List[Any]:
        from alpaca.common.enums import Sort  # type: ignore
        from alpaca.trading.enums import QueryOrderStatus  # type: ignore
        from alpaca.trading.requests import GetOrdersRequest  # type: ignore

        kwargs: Dict[str, Any] = {
            "status": QueryOrderStatus.CLOSED,
            "after": after_dt,
            "direction": Sort.DESC,
            "limit": 500,
        }
        if symbols:
            kwargs["symbols"] = symbols
        req = GetOrdersRequest(**kwargs)
        return list(self.client.get_orders(filter=req))

    def is_market_session_date(self, target_date: date) -> bool:
        """Return True iff NYSE/NASDAQ had a scheduled trading session on `target_date`."""
        from alpaca.trading.requests import GetCalendarRequest  # type: ignore

        req = GetCalendarRequest(start=target_date, end=target_date)
        cal = self.client.get_calendar(filters=req)
        return len(cal) > 0

    def count_trading_sessions(self, start_date: date, end_date: date) -> int:
        """Count actual US trading sessions between `start_date` and `end_date` inclusive."""
        if end_date < start_date:
            return 0
        from alpaca.trading.requests import GetCalendarRequest  # type: ignore

        req = GetCalendarRequest(start=start_date, end=end_date)
        cal = self.client.get_calendar(filters=req)
        return len(cal)

    def get_entry_date_for_symbol(self, symbol: str) -> Optional[date]:
        """Find the most recent (DESC) filled BUY order date for `symbol` as stateless source of truth."""
        from alpaca.trading.enums import OrderSide  # type: ignore

        lookback = datetime.now(timezone.utc) - timedelta(days=90)
        orders = self.get_closed_orders_since(lookback, symbols=[symbol])
        buy_fills: List[datetime] = []
        for order in orders:
            side = getattr(order, "side", None)
            filled_at = getattr(order, "filled_at", None)
            if side == OrderSide.BUY and filled_at is not None and isinstance(filled_at, datetime):
                buy_fills.append(filled_at)
        if not buy_fills:
            return None
        return max(buy_fills).date()

    def is_tradable(self, symbol: str) -> bool:
        try:
            asset = self.client.get_asset(symbol)
            return bool(getattr(asset, "tradable", False))
        except Exception as exc:
            logger.warning("[%s] Nie można zweryfikować assetu w Alpaca: %s", symbol, exc)
            return False

    def cancel_unfilled_buy_orders(self, dry_run: bool = False) -> List[str]:
        """
        Cancel all unfilled BUY entry orders ('zombie' GTC limits) with status in
        ('new', 'accepted', 'pending_new') that did not fill during the completed session.
        Never cancels SELL TP1/SL legs belonging to open positions.
        """
        zombie_statuses = {"new", "accepted", "pending_new"}
        open_orders = self.get_open_orders()
        cancelled: List[str] = []

        for order in open_orders:
            side_raw = str(getattr(order, "side", "")).lower()
            status_raw = str(getattr(order, "status", "")).lower()
            # Normalize enum string representations like 'OrderSide.BUY' / 'OrderStatus.NEW'
            side_val = side_raw.rsplit(".", 1)[-1]
            status_val = status_raw.rsplit(".", 1)[-1]

            if side_val != "buy" or status_val not in zombie_statuses:
                continue

            order_id = getattr(order, "id", None)
            symbol = str(getattr(order, "symbol", "?")).upper()
            if order_id is None:
                continue

            if dry_run:
                logger.info(
                    "[DRY-RUN][%s] Anulowałbym niewypełnione zlecenie BUY (status=%s, id=%s).",
                    symbol,
                    status_val,
                    order_id,
                )
                cancelled.append(f"{symbol}:{order_id} (dry-run)")
            else:
                self.client.cancel_order_by_id(order_id)
                logger.info(
                    "[%s] Anulowano niewypełnione zlecenie BUY 'zombie' (status=%s, id=%s).",
                    symbol,
                    status_val,
                    order_id,
                )
                cancelled.append(f"{symbol}:{order_id}")

        return cancelled

    def submit_bracket_order(self, candidate: OrderCandidate) -> Dict[str, Any]:
        """
        Submit a Limit Bracket Order (OrderClass.BRACKET, TimeInForce.GTC)
        protecting against T+1 open gaps (+1.5% max slippage) with:
        - TP1 limit leg (`take_profit.limit_price`)
        - pure Stop Market SL leg (`stop_loss.stop_price` ONLY — never `limit_price`!)
        """
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce  # type: ignore
        from alpaca.trading.requests import (  # type: ignore
            LimitOrderRequest,
            StopLossRequest,
            TakeProfitRequest,
        )

        limit_price = round(float(candidate.limit_price), 2)
        tp_price = round(float(candidate.tp1_price), 2)
        sl_price = round(float(candidate.sl_price), 2)

        # Strict Alpaca validation against entry limit_price
        if sl_price > round(limit_price - 0.01, 2):
            raise AlpacaBrokerError(
                f"[{candidate.broker_symbol}] Niepoprawny SL ({sl_price:.2f}) względem limit_price ({limit_price:.2f})."
            )
        if tp_price < round(limit_price + 0.01, 2):
            raise AlpacaBrokerError(
                f"[{candidate.broker_symbol}] Niepoprawny TP1 ({tp_price:.2f}) względem limit_price ({limit_price:.2f})."
            )

        req = LimitOrderRequest(
            symbol=candidate.broker_symbol,
            qty=candidate.qty,
            side=OrderSide.BUY,
            limit_price=limit_price,
            time_in_force=TimeInForce.GTC,
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfitRequest(limit_price=tp_price),
            stop_loss=StopLossRequest(stop_price=sl_price),  # Pure Stop Market (no limit_price!)
        )
        order = self.client.submit_order(order_data=req)
        return {
            "order_id": str(getattr(order, "id", "")),
            "symbol": candidate.broker_symbol,
            "ticker": candidate.ticker,
            "qty": candidate.qty,
            "entry_ref": round(float(candidate.entry_price), 2),
            "limit_price": limit_price,
            "sl_price": sl_price,
            "tp1_price": tp_price,
            "rr_tp1": candidate.rr_tp1,
            "status": str(getattr(order, "status", "submitted")),
        }

    def close_expired_position(
        self,
        symbol: str,
        wait_seconds: float = 1.0,
        max_retries: int = 5,
    ) -> None:
        """
        Safely close a TimeStop-expired position that has active/held OCO bracket legs:
        1. Cancel all open/pending/held orders (and nested legs) for `symbol`.
        2. Poll until shares are released (`qty_available >= qty`) with short retry/sleep.
        3. Call `close_position(symbol)`.
        """
        sym_upper = symbol.upper()
        open_orders = self.get_open_orders()

        order_ids_to_cancel: List[Any] = []
        for order in open_orders:
            order_sym = str(getattr(order, "symbol", "")).upper()
            if order_sym == sym_upper:
                oid = getattr(order, "id", None)
                if oid is not None:
                    order_ids_to_cancel.append(oid)
            legs = getattr(order, "legs", None) or []
            for leg in legs:
                leg_sym = str(getattr(leg, "symbol", "")).upper()
                if leg_sym == sym_upper:
                    lid = getattr(leg, "id", None)
                    if lid is not None:
                        order_ids_to_cancel.append(lid)

        seen_ids = set()
        for oid in order_ids_to_cancel:
            if oid in seen_ids:
                continue
            seen_ids.add(oid)
            try:
                self.client.cancel_order_by_id(oid)
                logger.info("[%s] Anulowano aktywne/held zlecenie przed TimeStop: %s", sym_upper, oid)
            except Exception as exc:
                logger.warning("[%s] Nie udało się anulować zlecenia %s: %s", sym_upper, oid, exc)

        # Verify shares are released before calling close_position
        for attempt in range(1, max_retries + 1):
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            try:
                pos = self.client.get_open_position(sym_upper)
                qty = abs(float(getattr(pos, "qty", 0.0) or 0.0))
                qty_avail = abs(float(getattr(pos, "qty_available", qty) or 0.0))
                if qty_avail >= qty:
                    break
                logger.debug(
                    "[%s] Oczekiwanie na zwolnienie akcji przed TimeStop (%d/%d): available=%.2f / qty=%.2f",
                    sym_upper,
                    attempt,
                    max_retries,
                    qty_avail,
                    qty,
                )
            except Exception:
                # Position may already be closed externally
                return

        self.client.close_position(sym_upper)
        logger.info("[%s] Zamknięto przeterminowaną pozycję (TimeStop).", sym_upper)

    def build_weekly_heartbeat(self) -> HeartbeatReport:
        acct = self.get_account_equity_and_cash()
        positions = self.get_open_positions()
        open_orders = self.get_open_orders()

        since = datetime.now(timezone.utc) - timedelta(days=7)
        closed_orders = self.get_closed_orders_since(since)
        filled_closed = [
            o for o in closed_orders if getattr(o, "filled_at", None) is not None
        ]

        unrealized_pnl = sum(float(getattr(p, "unrealized_pl", 0.0) or 0.0) for p in positions)
        open_symbols = [str(getattr(p, "symbol", "")) for p in positions]

        realized_pnl_7d = 0.0
        pnl_7d_pct = 0.0
        try:
            from alpaca.trading.requests import GetPortfolioHistoryRequest  # type: ignore

            hist = self.client.get_portfolio_history(
                GetPortfolioHistoryRequest(period="1W", timeframe="1D")
            )
            pl = getattr(hist, "profit_loss", None) or []
            eq_series = getattr(hist, "equity", None) or []
            if pl:
                realized_pnl_7d = round(sum(float(x or 0.0) for x in pl), 2)
            if eq_series and float(eq_series[0] or 0.0) > 0:
                base_eq = float(eq_series[0])
                pnl_7d_pct = round(((acct["equity"] - base_eq) / base_eq) * 100.0, 2)
            elif acct["equity"] > 0 and realized_pnl_7d != 0.0:
                base_eq = acct["equity"] - realized_pnl_7d
                if base_eq > 0:
                    pnl_7d_pct = round((realized_pnl_7d / base_eq) * 100.0, 2)
        except Exception as exc:
            logger.debug("Nie udało się pobrać historii PnL 1W: %s", exc)

        return HeartbeatReport(
            equity=acct["equity"],
            cash=acct["cash"],
            open_positions_count=len(positions),
            open_orders_count=len(open_orders),
            closed_orders_7d=len(filled_closed),
            realized_pnl_7d=realized_pnl_7d,
            unrealized_pnl=round(unrealized_pnl, 2),
            pnl_7d_pct=pnl_7d_pct,
            open_symbols=open_symbols,
            period_label="ostatnie 7 dni",
        )
