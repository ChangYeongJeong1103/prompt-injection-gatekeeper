"""
Interfaces for pluggable detectors.

We keep the interface small and explicit so that:
- The current sklearn-based detector can be used today
- A future Stage 2 detector can be dropped in later without changing the pipeline
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Protocol


@dataclass(frozen=True)
class DetectionResult:
    """Standard output for all detectors/pipelines."""

    decision: str  # "PASS" | "FLAG" | "BLOCK"
    confidence: float  # [0, 1] (typically stage2 probability)
    reasons: List[str]  # short, explainable tags
    stage1_triggered: bool
    stage2_score: float  # probability [0, 1]
    evidence: Dict[str, Any]  # matched_rules, thresholds, source, etc.
    metadata: Dict[str, Any]  # latency, timestamps, versioning, etc.


class Stage2Detector(Protocol):
    """
    Stage 2 detector contract.

    IMPORTANT: This is the "plug-in" boundary.
    Any future Stage 2 detector must implement this same method signature.
    """

    def predict_proba(self, text: str, source: str) -> float:
        """
        Return injection probability in [0, 1].

        Args:
            text: agent-relevant text (user prompt, retrieved doc, tool output, etc.)
            source: "user" | "retrieval" | "tool" (helps capture RAG threat model)
        """

        raise NotImplementedError
