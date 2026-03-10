"""
Detectors for prompt injection:
- Stage 1: heuristic filter (keyword and pattern rules)
- Stage 2: learned semantic classifier (embeddings + sklearn)
- Stage 2 extension point for future detectors
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

from .interfaces import Stage2Detector


@dataclass(frozen=True)
class RuleMatch:
    """Represents a triggered heuristic rule for explainability."""

    rule_id: str
    rule_type: str  # "keyword" | "regex"
    matched: str  # the keyword or regex pattern that matched


class HeuristicFilter:
    """
    Stage 1 heuristic filter.

    This stage catches obvious attacks quickly and returns explainable reasons.
    """

    def __init__(self, keyword_rules: List[Dict[str, Any]], regex_rules: List[Dict[str, Any]]):
        self.keyword_rules = keyword_rules
        self.regex_rules = [(r["id"], re.compile(r["pattern"])) for r in regex_rules]

    def check(self, text: str) -> List[RuleMatch]:
        """Return list of rule matches (empty list means no heuristic trigger)."""

        lowered = text.lower()
        matches: List[RuleMatch] = []

        # Keyword rules (contains-match)
        for rule in self.keyword_rules:
            rule_id = rule["id"]
            for kw in rule["keywords"]:
                if kw.lower() in lowered:
                    matches.append(RuleMatch(rule_id=rule_id, rule_type="keyword", matched=kw))

        # Regex rules
        for rule_id, pattern in self.regex_rules:
            m = pattern.search(text)
            if m:
                matches.append(RuleMatch(rule_id=rule_id, rule_type="regex", matched=pattern.pattern))

        return matches


# Stage 2 implementation: transfer learning
class EmbeddingSklearnDetector(Stage2Detector):
    """
    Stage 2 learned detector: Embeddings + sklearn classifier.

    Transfer learning idea:
    - Use a pre-trained embedding model to map text -> dense vector
    - Train a small supervised classifier on your labeled dataset
    """

    def __init__(
        self,
        embedding_model_name: str,
        classifier_artifact_path: str,
        device: str = "cpu",
        normalize_embeddings: bool = True,
    ):
        self.embedding_model_name = embedding_model_name
        self.device = device
        self.normalize_embeddings = normalize_embeddings

        # Load embedding model once (expensive)
        self.embedding_model = SentenceTransformer(embedding_model_name, device=device)

        # Load trained sklearn classifier + metadata (we store a dict)
        self.artifact = joblib.load(classifier_artifact_path)
        self.classifier = self.artifact["classifier"]
        self.source_index = self.artifact["source_index"]  # e.g. {"user":0,"retrieval":1,"tool":2}

    def _embed(self, text: str) -> np.ndarray:
        """Compute a single embedding vector."""

        vec = self.embedding_model.encode([text], normalize_embeddings=self.normalize_embeddings)[0]
        return np.asarray(vec, dtype=np.float32)

    def _source_one_hot(self, source: str) -> np.ndarray:
        """One-hot encode the source as additional features."""

        one_hot = np.zeros(len(self.source_index), dtype=np.float32)
        if source in self.source_index:
            one_hot[self.source_index[source]] = 1.0
        # If unknown source, keep zeros (but ideally validate before calling)
        return one_hot

    def predict_proba(self, text: str, source: str) -> float:
        """Return P(malicious) in [0, 1]."""

        emb = self._embed(text)
        src = self._source_one_hot(source)
        features = np.concatenate([emb, src], axis=0).reshape(1, -1)

        # sklearn returns [P(benign), P(malicious)]
        proba = float(self.classifier.predict_proba(features)[0, 1])
        return proba


# Future Stage 2 detector stub
class FutureStage2Detector(Stage2Detector):
    """
    Future Stage 2 detector stub.

    This stub keeps the plug-in boundary explicit so the pipeline can later
    swap in a stronger Stage 2 model without changing the rest of the system.
    """

    def __init__(self, *args, **kwargs):
        self._not_implemented_msg = (
            "An alternative Stage 2 detector is not implemented in this repository. "
            "Use EmbeddingSklearnDetector or provide another implementation "
            "that follows the same Stage2Detector interface."
        )

    def predict_proba(self, text: str, source: str) -> float:
        raise NotImplementedError(self._not_implemented_msg)
