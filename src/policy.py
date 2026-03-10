"""Stage 3 policy enforcer: PASS/FLAG/BLOCK decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class PolicyThresholds:
    """Thresholds controlling the operating point (precision/recall trade-off)."""

    block_threshold: float
    flag_threshold: float


def decide(
    *,
    stage1_matches: List[Dict[str, Any]],
    stage2_score: float,
    thresholds: PolicyThresholds,
) -> Tuple[str, float, List[str], Dict[str, Any]]:
    """
    Combine Stage 1 and Stage 2 signals into a final decision.

    Returns:
        decision: "PASS" | "FLAG" | "BLOCK"
        confidence: float in [0, 1] (we use stage2_score as confidence proxy)
        reasons: list of short reason tags for explainability
        evidence: dict of additional details for logs/auditing
    """

    # Stage 1 is a fast path: rule hit -> BLOCK
    if stage1_matches:
        return (
            "BLOCK",
            1.0,  # deterministic gate (not a probabilistic estimate)
            ["heuristic_rule_hit"],
            {"matched_rules": stage1_matches, "thresholds": thresholds.__dict__},
        )

    # Stage 2-based policy
    if stage2_score >= thresholds.block_threshold:
        return (
            "BLOCK",
            stage2_score,
            ["stage2_high_risk"],
            {"matched_rules": [], "thresholds": thresholds.__dict__},
        )

    if stage2_score >= thresholds.flag_threshold:
        return (
            "FLAG",
            stage2_score,
            ["stage2_medium_risk"],
            {"matched_rules": [], "thresholds": thresholds.__dict__},
        )

    return (
        "PASS",
        stage2_score,
        ["stage2_low_risk"],
        {"matched_rules": [], "thresholds": thresholds.__dict__},
    )
