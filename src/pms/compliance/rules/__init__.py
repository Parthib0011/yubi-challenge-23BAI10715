"""Pure compliance rule functions R01-R16."""

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.compliance.rules.r01_eligibility import check_r01
from pms.compliance.rules.r02_issuer_cap import check_r02
from pms.compliance.rules.r03_asset_bands import check_r03
from pms.compliance.rules.r04_volatility import check_r04
from pms.compliance.rules.r05_liquidity import check_r05
from pms.compliance.rules.r06_restricted_esg import check_r06
from pms.compliance.rules.r07_no_leverage_no_short import check_r07
from pms.compliance.rules.r08_credit_quality import check_r08
from pms.compliance.rules.r09_anti_churning import check_r09
from pms.compliance.rules.r10_horizon import check_r10
from pms.compliance.rules.r11_kyc_freshness import check_r11
from pms.compliance.rules.r12_market_impact import check_r12
from pms.compliance.rules.r13_data_quality import check_r13
from pms.compliance.rules.r14_price_band import check_r14
from pms.compliance.rules.r15_fair_allocation import check_r15
from pms.compliance.rules.r16_idempotency import check_r16

ALL_RULES = (
    check_r15,
    check_r16,
    check_r13,
    check_r14,
    check_r01,
    check_r06,
    check_r08,
    check_r10,
    check_r11,
    check_r07,
    check_r12,
    check_r02,
    check_r03,
    check_r04,
    check_r05,
    check_r09,
)

__all__ = [
    "ALL_RULES",
    "GateEvaluationContext",
    "RuleViolation",
    "check_r01",
    "check_r02",
    "check_r03",
    "check_r04",
    "check_r05",
    "check_r06",
    "check_r07",
    "check_r08",
    "check_r09",
    "check_r10",
    "check_r11",
    "check_r12",
    "check_r13",
    "check_r14",
    "check_r15",
    "check_r16",
]
