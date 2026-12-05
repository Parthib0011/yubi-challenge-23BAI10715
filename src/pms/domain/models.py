"""Frozen Pydantic domain models for PMS.

All domain value objects are immutable after construction and validate basic
structural invariants (positive prices/shares, finite decimals, valid ranges).
"""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pms.domain.enums import (
    AssetClass,
    CreditRating,
    GateDecisionKind,
    OrderIntent,
    OrderSide,
    OrderType,
    Regime,
    RiskClass,
    SettlementType,
)
from pms.domain.money import ZERO, round_cash, to_decimal


class FrozenModel(BaseModel):
    """Base immutable domain model."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Instrument(FrozenModel):
    """Tradeable security metadata."""

    instrument_id: str
    ticker: str
    asset_class: AssetClass
    issuer_id: str
    sector: str
    esg_flag: bool
    credit_rating: CreditRating
    maturity_days: int = Field(ge=0)
    adv_shares: int = Field(gt=0)
    bid_ask_bps: float = Field(ge=0.0)
    settlement: SettlementType
    is_leveraged: bool = False
    duration_years: float = Field(default=0.0, ge=0.0)
    convexity: float = Field(default=0.0, ge=0.0)


class ClientProfile(FrozenModel):
    """Client mandate, constraints, and cash-flow schedule."""

    client_id: str
    risk_class: RiskClass
    initial_capital: Decimal
    horizon_years: float = Field(gt=0.0)
    liquidity_need_pct: float = Field(ge=0.0, le=1.0)
    esg_exclusions: frozenset[str] = Field(default_factory=frozenset)
    restricted_issuers: frozenset[str] = Field(default_factory=frozenset)
    max_single_issuer_pct: float | None = Field(default=None, gt=0.0, le=1.0)
    kyc_valid_until_day: int = Field(ge=0)
    benchmark_mix: dict[AssetClass, float]
    monthly_flow_schedule: tuple[tuple[int, Decimal], ...] = ()
    tax_regime: str = "STANDARD"
    is_edge_profile: bool = False
    edge_tags: tuple[str, ...] = ()

    @field_validator("initial_capital")
    @classmethod
    def _validate_capital(cls, v: Decimal) -> Decimal:
        val = round_cash(v)
        if val <= ZERO:
            raise ValueError("initial_capital must be positive")
        return val


class Position(FrozenModel):
    """Account holding in a single instrument with exact total cost basis."""

    instrument_id: str
    shares: int = Field(ge=0)
    cost_basis: Decimal = ZERO

    @field_validator("cost_basis")
    @classmethod
    def _validate_cost_basis(cls, v: Decimal) -> Decimal:
        val = round_cash(v)
        if val < ZERO:
            raise ValueError("cost_basis cannot be negative")
        return val

    @property
    def avg_cost(self) -> Decimal:
        """Average cost per share (2dp), or 0.00 if zero shares."""
        if self.shares == 0:
            return ZERO
        return round_cash(self.cost_basis / Decimal(self.shares))


class PortfolioSnapshot(FrozenModel):
    """Point-in-time read-only snapshot of a client portfolio for Compliance Gate."""

    client_id: str
    day: int = Field(ge=0)
    cash: Decimal
    positions: dict[str, Position]
    restricted_instruments: frozenset[str] = Field(default_factory=frozenset)
    upcoming_30d_withdrawals: Decimal = ZERO
    ytd_costs: Decimal = ZERO
    initial_nav: Decimal
    last_trade_day_by_instrument: dict[str, tuple[int, OrderSide]] = Field(default_factory=dict)

    @field_validator("cash", "upcoming_30d_withdrawals", "ytd_costs", "initial_nav")
    @classmethod
    def _validate_cash_fields(cls, v: Decimal) -> Decimal:
        val = round_cash(v)
        if val < ZERO:
            raise ValueError("Monetary balance fields in snapshot cannot be negative")
        return val


class MarketSnapshot(FrozenModel):
    """Point-in-time market state passed to agents and Compliance Gate."""

    day: int = Field(ge=0)
    prices: dict[str, Decimal]
    prev_prices: dict[str, Decimal]
    adv_shares: dict[str, int]
    bid_ask_bps: dict[str, float]
    restricted_instruments: frozenset[str] = Field(default_factory=frozenset)
    credit_ratings: dict[str, CreditRating]
    stale_days: dict[str, int]
    regime: Regime
    vol_sigma: dict[str, float]
    raw_prices: dict[str, float] = Field(default_factory=dict)

    @field_validator("prices", "prev_prices")
    @classmethod
    def _validate_price_maps(cls, v: dict[str, Decimal]) -> dict[str, Decimal]:
        # Prices may include intentionally bad values (0 or negative) for R13 tests,
        # unless non-finite; NaN is handled safely by converting if needed or rejected.
        return {k: to_decimal(val) for k, val in v.items()}


class Order(FrozenModel):
    """Proposed or approved trade order."""

    order_id: str = Field(min_length=1)
    client_id: str = Field(min_length=1)
    instrument_id: str = Field(min_length=1)
    side: OrderSide
    shares: int = Field(gt=0)
    order_type: OrderType = OrderType.MARKET
    limit_price: Decimal | None = None
    intent: OrderIntent = OrderIntent.REBALANCE
    day: int = Field(ge=0)
    rationale: str = ""

    @field_validator("limit_price")
    @classmethod
    def _validate_limit_price(cls, v: Decimal | None) -> Decimal | None:
        if v is None:
            return None
        val = round_cash(v)
        if val <= ZERO:
            raise ValueError("limit_price must be positive")
        return val


class Proposal(FrozenModel):
    """Agent proposal batch for a single client on a trading day."""

    client_id: str
    day: int = Field(ge=0)
    target_weights: dict[str, float] = Field(default_factory=dict)
    orders: tuple[Order, ...] = ()
    agent_name: str
    is_safe_hold: bool = False
    rationale: str = ""


class Fill(FrozenModel):
    """Executed trade fill produced solely by ExecutionAgent from ApprovedOrder."""

    fill_id: str
    order_id: str
    client_id: str
    instrument_id: str
    side: OrderSide
    shares: int = Field(gt=0)
    fill_price: Decimal
    notional: Decimal
    fee: Decimal
    day: int = Field(ge=0)

    @field_validator("fill_price", "notional", "fee")
    @classmethod
    def _validate_money(cls, v: Decimal) -> Decimal:
        val = round_cash(v)
        if val < ZERO:
            raise ValueError("Fill monetary values cannot be negative")
        return val

    @model_validator(mode="after")
    def _validate_positive_price(self) -> Fill:
        if self.fill_price <= ZERO:
            raise ValueError("fill_price must be strictly positive")
        return self


class ApprovedOrder(FrozenModel):
    """Cryptographically bound approval token issued exclusively by Compliance Gate.

    ExecutionAgent verifies the HMAC/SHA-256 digest over the exact order,
    snapshot hash, rules version, and gate secret before executing any fill.
    """

    order: Order
    snapshot_hash: str
    rules_version: str
    token_digest: str
    repaired_from_order_id: str | None = None


class Decision(FrozenModel):
    """Compliance Gate evaluation outcome."""

    kind: GateDecisionKind
    original_order: Order
    approved_order: ApprovedOrder | None = None
    rule_ids: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_consistency(self) -> Decision:
        if self.kind in (GateDecisionKind.APPROVE, GateDecisionKind.REPAIR):
            if self.approved_order is None:
                raise ValueError("APPROVE/REPAIR decision must include approved_order")
        elif self.approved_order is not None:
            raise ValueError("REJECT decision must not include approved_order")
        return self


NonNegativeCash = Annotated[Decimal, Field(ge=ZERO)]
