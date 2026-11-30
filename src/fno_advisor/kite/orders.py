"""Safety-gated Zerodha Kite NFO order stager and executor."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from typing import Any, Literal

from fno_advisor.kite.instruments import InstrumentDirectory
from fno_advisor.models import OptionStrategy, StockMeta, TradePlan

KITE_PUBLISHER_BASKET_URL = "https://kite.zerodha.com/connect/basket"


class OrderSafetyError(RuntimeError):
    """Raised when live order placement is attempted without explicit dual confirmation."""


@dataclass(frozen=True)
class StagedOrder:
    """Single staged NFO order leg ready for review, margin check, or execution."""

    tradingsymbol: str
    exchange: str
    transaction_type: Literal["BUY", "SELL"]
    quantity: int
    order_type: Literal["LIMIT", "MARKET"]
    price: float
    product: Literal["NRML", "MIS", "CNC"]
    tag: str = "fno_advisor"


@dataclass(frozen=True)
class OrderReceipt:
    """Execution or dry-run receipt for a staged order."""

    tradingsymbol: str
    transaction_type: str
    quantity: int
    price: float
    status: Literal["DRY_RUN", "PLACED"]
    order_id: str


def _tick_round(price: float, tick: float = 0.05) -> float:
    return round(round(max(price, tick) / tick) * tick, 2)


class KiteOrderStager:
    """Maps recommendations to NFO contracts, orders BUY legs first, and gates live execution."""

    def __init__(self, kite_client: Any, directory: InstrumentDirectory) -> None:
        self._kite = kite_client
        self._directory = directory

    def stage_option_strategy(
        self,
        symbol: str,
        strategy: OptionStrategy,
        product: Literal["NRML", "MIS"] = "NRML",
        order_type: Literal["LIMIT", "MARKET"] = "LIMIT",
    ) -> list[StagedOrder]:
        """Map an `OptionStrategy` to NFO orders with BUY legs strictly before SELL legs."""
        # Sort BUY before SELL so NSE/Zerodha grants hedge margin benefit before short leg
        sorted_legs = sorted(strategy.legs, key=lambda leg: 0 if leg.action == "BUY" else 1)
        staged: list[StagedOrder] = []
        for leg in sorted_legs:
            if leg.option_type == "EQ":
                staged.append(
                    StagedOrder(
                        tradingsymbol=symbol.upper(),
                        exchange="NSE",
                        transaction_type=leg.action,
                        quantity=leg.lots * leg.lot_size,
                        order_type=order_type,
                        price=_tick_round(leg.premium) if order_type == "LIMIT" else 0.0,
                        product="CNC",
                    )
                )
                continue

            if leg.option_type == "FUT":
                fut = self._directory.active_future(symbol, leg.expiry)
                if fut is None:
                    raise ValueError(f"No NFO futures contract found for {symbol} ({leg.expiry})")
                staged.append(
                    StagedOrder(
                        tradingsymbol=fut.tradingsymbol,
                        exchange="NFO",
                        transaction_type=leg.action,
                        quantity=leg.lots * fut.lot_size,
                        order_type=order_type,
                        price=_tick_round(leg.premium) if order_type == "LIMIT" else 0.0,
                        product=product,
                    )
                )
                continue

            spec = self._directory.find_option_contract(
                symbol=symbol,
                expiry=leg.expiry,
                strike=leg.strike,
                option_type=leg.option_type,
            )
            if spec is None:
                raise ValueError(
                    f"No NFO contract found for {symbol} {leg.expiry} {leg.strike:g} {leg.option_type}"
                )
            staged.append(
                StagedOrder(
                    tradingsymbol=spec.tradingsymbol,
                    exchange="NFO",
                    transaction_type=leg.action,
                    quantity=leg.lots * spec.lot_size,
                    order_type=order_type,
                    price=_tick_round(leg.premium) if order_type == "LIMIT" else 0.0,
                    product=product,
                )
            )
        return staged

    def stage_futures_plan(
        self,
        meta: StockMeta,
        plan: TradePlan,
        product: Literal["NRML", "MIS"] = "NRML",
        order_type: Literal["LIMIT", "MARKET"] = "LIMIT",
    ) -> list[StagedOrder]:
        """Map a directional `TradePlan` to the active positional NFO monthly future."""
        expiry = self._directory.positional_expiry(meta.symbol, min_dte=7)
        if expiry is None:
            raise ValueError(f"No positional NFO expiry found for {meta.symbol}")
        fut = self._directory.active_future(meta.symbol, expiry)
        if fut is None:
            raise ValueError(f"No NFO futures contract found for {meta.symbol} ({expiry})")

        tx: Literal["BUY", "SELL"] = "SELL" if plan.direction == "SHORT" else "BUY"
        limit_px = (
            _tick_round(plan.entry_low)
            if tx == "SELL"
            else _tick_round(plan.entry_high)
        )
        return [
            StagedOrder(
                tradingsymbol=fut.tradingsymbol,
                exchange="NFO",
                transaction_type=tx,
                quantity=plan.suggested_lots * fut.lot_size,
                order_type=order_type,
                price=limit_px if order_type == "LIMIT" else 0.0,
                product=product,
            )
        ]

    def estimate_basket_margin(self, orders: list[StagedOrder]) -> float | None:
        """Query Kite basket_order_margins for exact combined margin requirement."""
        if not orders:
            return 0.0
        params = [
            {
                "exchange": o.exchange,
                "tradingsymbol": o.tradingsymbol,
                "transaction_type": o.transaction_type,
                "variety": "regular",
                "product": o.product,
                "order_type": o.order_type,
                "quantity": o.quantity,
                "price": o.price,
            }
            for o in orders
        ]
        try:
            resp = self._kite.basket_order_margins(params) or {}
            final = resp.get("final") or {}
            total = float(final.get("total") or 0.0)
            return round(total, 2) if total > 0 else None
        except Exception:
            return None

    def execute_staged_orders(
        self,
        orders: list[StagedOrder],
        *,
        dry_run: bool = True,
        confirmed: bool = False,
        live_armed: bool = False,
    ) -> list[OrderReceipt]:
        """Execute staged orders in BUY-first sequence, strictly enforcing dry-run & dual safety gates."""
        if not orders:
            return []

        ordered = sorted(orders, key=lambda o: 0 if o.transaction_type == "BUY" else 1)

        if dry_run:
            return [
                OrderReceipt(
                    tradingsymbol=o.tradingsymbol,
                    transaction_type=o.transaction_type,
                    quantity=o.quantity,
                    price=o.price,
                    status="DRY_RUN",
                    order_id=f"SIM_{idx + 1}",
                )
                for idx, o in enumerate(ordered)
            ]

        if not live_armed or not confirmed:
            raise OrderSafetyError(
                "Refusing live Kite order placement: both `live_armed` and `confirmed` must be True."
            )

        receipts: list[OrderReceipt] = []
        for o in ordered:
            kwargs: dict[str, Any] = {
                "variety": "regular",
                "exchange": o.exchange,
                "tradingsymbol": o.tradingsymbol,
                "transaction_type": o.transaction_type,
                "quantity": o.quantity,
                "product": o.product,
                "order_type": o.order_type,
                "tag": o.tag,
            }
            if o.order_type == "LIMIT":
                kwargs["price"] = o.price
            order_id = str(self._kite.place_order(**kwargs))
            receipts.append(
                OrderReceipt(
                    tradingsymbol=o.tradingsymbol,
                    transaction_type=o.transaction_type,
                    quantity=o.quantity,
                    price=o.price,
                    status="PLACED",
                    order_id=order_id,
                )
            )
        return receipts


def stage_orders_fallback(
    symbol: str,
    strategy: OptionStrategy | None,
    meta: StockMeta | None = None,
    plan: TradePlan | None = None,
    product: Literal["NRML", "MIS"] = "NRML",
    order_type: Literal["LIMIT", "MARKET"] = "LIMIT",
) -> list[StagedOrder]:
    """Build standard NSE monthly NFO StagedOrders when Kite InstrumentDirectory is unavailable."""
    sym = symbol.strip().upper()
    staged: list[StagedOrder] = []

    if strategy is not None:
        sorted_legs = sorted(strategy.legs, key=lambda leg: 0 if leg.action == "BUY" else 1)
        for leg in sorted_legs:
            ym = leg.expiry.strftime("%y%b").upper()
            if leg.option_type == "EQ":
                staged.append(
                    StagedOrder(
                        tradingsymbol=sym,
                        exchange="NSE",
                        transaction_type=leg.action,
                        quantity=leg.lots * leg.lot_size,
                        order_type=order_type,
                        price=_tick_round(leg.premium) if order_type == "LIMIT" else 0.0,
                        product="CNC",
                    )
                )
            elif leg.option_type == "FUT":
                staged.append(
                    StagedOrder(
                        tradingsymbol=f"{sym}{ym}FUT",
                        exchange="NFO",
                        transaction_type=leg.action,
                        quantity=leg.lots * leg.lot_size,
                        order_type=order_type,
                        price=_tick_round(leg.premium) if order_type == "LIMIT" else 0.0,
                        product=product,
                    )
                )
            else:
                strike_str = (
                    f"{int(leg.strike)}"
                    if float(leg.strike).is_integer()
                    else f"{leg.strike:g}"
                )
                staged.append(
                    StagedOrder(
                        tradingsymbol=f"{sym}{ym}{strike_str}{leg.option_type}",
                        exchange="NFO",
                        transaction_type=leg.action,
                        quantity=leg.lots * leg.lot_size,
                        order_type=order_type,
                        price=_tick_round(leg.premium) if order_type == "LIMIT" else 0.0,
                        product=product,
                    )
                )
        return staged

    if meta is not None and plan is not None:
        from fno_advisor.analytics.black_scholes import next_positional_expiry

        expiry = next_positional_expiry(min_dte=7)
        ym = expiry.strftime("%y%b").upper()
        tx: Literal["BUY", "SELL"] = "SELL" if plan.direction == "SHORT" else "BUY"
        limit_px = _tick_round(plan.entry_low) if tx == "SELL" else _tick_round(plan.entry_high)
        staged.append(
            StagedOrder(
                tradingsymbol=f"{sym}{ym}FUT",
                exchange="NFO",
                transaction_type=tx,
                quantity=plan.suggested_lots * plan.lot_size,
                order_type=order_type,
                price=limit_px if order_type == "LIMIT" else 0.0,
                product=product,
            )
        )
    return staged


def build_kite_publisher_payload(orders: list[StagedOrder]) -> list[dict[str, Any]]:
    """Convert StagedOrders into Zerodha Kite Publisher v3 JSON basket entries (BUY legs first)."""
    ordered = sorted(orders, key=lambda o: 0 if o.transaction_type == "BUY" else 1)[:10]
    payload: list[dict[str, Any]] = []
    for o in ordered:
        entry: dict[str, Any] = {
            "variety": "regular",
            "tradingsymbol": o.tradingsymbol,
            "exchange": o.exchange,
            "transaction_type": o.transaction_type,
            "order_type": o.order_type,
            "quantity": int(o.quantity),
            "product": o.product,
            "readonly": False,
        }
        if o.order_type == "LIMIT" and o.price > 0:
            entry["price"] = float(o.price)
        payload.append(entry)
    return payload


def build_kite_publisher_form_html(
    api_key: str,
    orders: list[StagedOrder],
    button_label: str = "Open in Kite ↗",
) -> str:
    """Render a zero-JS HTML POST form that opens Zerodha Kite Publisher basket in a new tab."""
    escaped_key = html.escape(api_key.strip(), quote=True)
    escaped_data = html.escape(json.dumps(build_kite_publisher_payload(orders)), quote=True)
    escaped_label = html.escape(button_label)
    return (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "html,body{margin:0;padding:0;background:transparent;overflow:hidden;"
        "font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;}"
        "form{margin:0;width:100%;}"
        "button{width:100%;height:38px;border:none;border-radius:6px;"
        "background:#FF5722;color:#FFFFFF;font-size:14px;font-weight:600;"
        "cursor:pointer;display:flex;align-items:center;justify-content:center;"
        "letter-spacing:0.01em;transition:background 0.15s ease;}"
        "button:hover{background:#E64A19;}"
        "button:active{background:#D84315;}"
        "</style></head><body>"
        f"<form method='post' action='{KITE_PUBLISHER_BASKET_URL}' target='_blank'>"
        f"<input type='hidden' name='api_key' value='{escaped_key}' />"
        f"<input type='hidden' name='data' value='{escaped_data}' />"
        f"<button type='submit'>{escaped_label}</button>"
        "</form></body></html>"
    )
