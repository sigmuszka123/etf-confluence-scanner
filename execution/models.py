"""Data structures for the isolated Alpaca Paper Trading execution layer."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class OrderCandidate:
    """Validated US equity/ETF entry candidate ready for bracket order submission."""

    ticker: str            # Original ticker from scanner (e.g. BF-B)
    broker_symbol: str     # Alpaca-normalized symbol (e.g. BF.B)
    sector: str
    entry_price: float     # Reference close(T) price
    limit_price: float     # Max entry limit price: round(close * (1 + max_entry_slippage_pct), 2)
    sl_price: float        # Pure Stop Market stop_price (rounded to 2 decimals)
    sl_pct: float
    tp1_price: float       # Take Profit limit_price (rounded to 2 decimals)
    rr_tp1: float
    ai_confidence: int
    qty: int
    notional_value: float
    risk_amount: float
    last_bar_date: str = ""
    score: int = 0


@dataclass(frozen=True)
class RiskDecision:
    """Output of RiskEngine evaluation for a batch of scanner setups."""

    accepted: List[OrderCandidate] = field(default_factory=list)
    rejected: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class ExecutionResult:
    """Summary of a single daily paper-trading execution run."""

    enabled: bool = False
    dry_run: bool = False
    market_session_open: bool = True
    error: Optional[str] = None
    cancelled_zombie_orders: List[str] = field(default_factory=list)
    cancel_zombie_errors: List[str] = field(default_factory=list)
    time_stop_closed: List[str] = field(default_factory=list)
    time_stop_errors: List[str] = field(default_factory=list)
    submitted_orders: List[Dict[str, Any]] = field(default_factory=list)
    order_errors: List[str] = field(default_factory=list)
    rejected_candidates: List[Dict[str, str]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class HeartbeatReport:
    """Weekly quiet Telegram heartbeat summary for Alpaca Paper account."""

    equity: float
    cash: float
    open_positions_count: int
    open_orders_count: int
    closed_orders_7d: int
    realized_pnl_7d: float
    unrealized_pnl: float
    pnl_7d_pct: float = 0.0
    open_symbols: List[str] = field(default_factory=list)
    period_label: str = "ostatnie 7 dni"
    error: Optional[str] = None
