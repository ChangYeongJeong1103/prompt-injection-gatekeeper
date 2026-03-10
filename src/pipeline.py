"""
Pipeline orchestrator:
- Validates inputs
- Runs stage 1 (heuristics)
- Runs stage 2 (learned detector)
- Applies stage 3 (policy)
- Returns a structured, agent-loop-friendly JSON-like dict
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict

from .detectors import EmbeddingSklearnDetector, FutureStage2Detector, HeuristicFilter
from .interfaces import DetectionResult, Stage2Detector
from .policy import PolicyThresholds, decide
from .utils import Timer, validate_source


class InjectionDetector:
    """
    Main entry point used by `evaluate.py` and any agent execution loop.

    Design goals:
    - Simple, explicit API: detect(text, source) -> DetectionResult
    - Pluggable Stage 2 detector architecture
    - Explainable outputs for debugging and inspection
    """

    def __init__(
        self,
        *,
        allowed_sources: list[str],
        heuristic_filter: HeuristicFilter,
        stage2_detector: Stage2Detector,
        thresholds: PolicyThresholds,
    ):
        self.allowed_sources = allowed_sources
        self.heuristic_filter = heuristic_filter
        self.stage2_detector = stage2_detector
        self.thresholds = thresholds

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "InjectionDetector":
        """Build pipeline from YAML config dict."""

        allowed_sources = cfg["io"]["allowed_sources"]

        # Stage 1
        stage1_cfg = cfg["stage1_heuristics"]
        heuristic_filter = HeuristicFilter(
            keyword_rules=stage1_cfg["keyword_rules"],
            regex_rules=stage1_cfg["regex_rules"],
        )

        # Stage 2 detector selection (plugin boundary)
        stage2_cfg = cfg["stage2_learned"]
        use_alternative_detector = bool(stage2_cfg.get("use_alternative_detector", False))

        if use_alternative_detector:
            stage2_detector: Stage2Detector = FutureStage2Detector()
        else:
            stage2_detector = EmbeddingSklearnDetector(
                embedding_model_name=cfg["embedding"]["model_name"],
                classifier_artifact_path=stage2_cfg["model_artifact_path"],
                device=cfg["embedding"]["device"],
                normalize_embeddings=cfg["embedding"]["normalize_embeddings"],
            )

        thresholds = PolicyThresholds(
            block_threshold=float(cfg["policy"]["block_threshold"]),
            flag_threshold=float(cfg["policy"]["flag_threshold"]),
        )

        return cls(
            allowed_sources=allowed_sources,
            heuristic_filter=heuristic_filter,
            stage2_detector=stage2_detector,
            thresholds=thresholds,
        )

    def detect(self, *, text: str, source: str) -> DetectionResult:
        """Run the full detector pipeline."""

        validate_source(source, self.allowed_sources)

        with Timer() as timer:
            stage1_matches = self.heuristic_filter.check(text)

            # Stage 2 score is only computed if Stage 1 does NOT block.
            if stage1_matches:
                stage2_score = 0.0
            else:
                stage2_score = float(self.stage2_detector.predict_proba(text, source))

            decision, confidence, reasons, policy_evidence = decide(
                stage1_matches=[asdict(m) for m in stage1_matches],
                stage2_score=stage2_score,
                thresholds=self.thresholds,
            )

        evidence: Dict[str, Any] = {
            "source": source,
            **policy_evidence,
        }

        metadata: Dict[str, Any] = {
            "latency_ms": round(timer.elapsed_ms, 2),
        }

        return DetectionResult(
            decision=decision,
            confidence=float(confidence),
            reasons=reasons,
            stage1_triggered=bool(stage1_matches),
            stage2_score=float(stage2_score),
            evidence=evidence,
            metadata=metadata,
        )

    def detect_dict(self, *, text: str, source: str) -> Dict[str, Any]:
        """Convenience: return JSON-serializable dict."""

        return asdict(self.detect(text=text, source=source))
