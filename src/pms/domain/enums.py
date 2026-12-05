"""Domain enumerations for PMS."""

from __future__ import annotations

from enum import StrEnum


class AssetClass(StrEnum):
    """Supported asset classes in the 40-instrument universe."""

    LARGE_CAP_EQUITY = "LARGE_CAP_EQUITY"
    MID_SMALL_CAP_EQUITY = "MID_SMALL_CAP_EQUITY"
    INTL_EQUITY = "INTL_EQUITY"
    GOVT_BOND = "GOVT_BOND"
    CORP_BOND_IG = "CORP_BOND_IG"
    CORP_BOND_HY = "CORP_BOND_HY"
    GOLD_ETF = "GOLD_ETF"
    REIT = "REIT"
    LIQUID_FUND_CASH = "LIQUID_FUND_CASH"
    CRYPTO_ETP = "CRYPTO_ETP"
    LEVERAGED_ETF = "LEVERAGED_ETF"


class RiskClass(StrEnum):
    """Client suitability risk classifications."""

    CONSERVATIVE = "CONSERVATIVE"
    MODERATE_CONSERVATIVE = "MODERATE_CONSERVATIVE"
    BALANCED = "BALANCED"
    GROWTH = "GROWTH"
    AGGRESSIVE = "AGGRESSIVE"


class OrderSide(StrEnum):
    """Trade direction."""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    """Order execution type."""

    MARKET = "MARKET"
    LIMIT = "LIMIT"


class OrderIntent(StrEnum):
    """Originating workflow intent for an order."""

    REBALANCE = "REBALANCE"
    DRIFT = "DRIFT"
    FLOW = "FLOW"
    CURE = "CURE"
    SAFE_HOLD = "SAFE_HOLD"


class SettlementType(StrEnum):
    """Settlement cycle classification."""

    T0 = "T0"
    T1 = "T1"
    T2 = "T2"


class CreditRating(StrEnum):
    """Standard credit rating scale ordered from highest quality to default."""

    AAA = "AAA"
    AA = "AA"
    A = "A"
    BBB = "BBB"
    BB = "BB"
    B = "B"
    CCC = "CCC"
    D = "D"


_RATING_ORDER: dict[CreditRating, int] = {
    CreditRating.AAA: 8,
    CreditRating.AA: 7,
    CreditRating.A: 6,
    CreditRating.BBB: 5,
    CreditRating.BB: 4,
    CreditRating.B: 3,
    CreditRating.CCC: 2,
    CreditRating.D: 1,
}


def rating_rank(rating: CreditRating) -> int:
    """Return numeric quality rank (higher is safer)."""
    return _RATING_ORDER[rating]


class Regime(StrEnum):
    """Market volatility regime."""

    CALM = "CALM"
    STRESS = "STRESS"
    CRISIS = "CRISIS"


class GateDecisionKind(StrEnum):
    """Deterministic Compliance Gate decision outcomes."""

    APPROVE = "APPROVE"
    REPAIR = "REPAIR"
    REJECT = "REJECT"


class AuditEventType(StrEnum):
    """Event categories recorded in the hash-chained audit log."""

    PROPOSAL = "PROPOSAL"
    GATE_DECISION = "GATE_DECISION"
    FILL = "FILL"
    CASH_FLOW = "CASH_FLOW"
    EOD_MARK = "EOD_MARK"
    SAFE_HOLD = "SAFE_HOLD"
    BREACH_ALERT = "BREACH_ALERT"
    REPROFILE = "REPROFILE"
    RESTRICTION_CHANGE = "RESTRICTION_CHANGE"
