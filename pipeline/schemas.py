from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Any


DIMENSIONS = ["input_ux", "onboarding", "reward"]
NEGATIVE_SENTIMENTS = {"negative", "mixed"}


@dataclass
class DimensionResult:
    related: bool
    confidence: float
    sentiment: str
    evidence: str


@dataclass
class ClassificationResult:
    input_ux: DimensionResult
    onboarding: DimensionResult
    reward: DimensionResult

    def to_flat_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for dim in DIMENSIONS:
            obj = getattr(self, dim)
            out[f"is_{dim}"] = bool(obj.related)
            out[f"conf_{dim}"] = float(obj.confidence)
            out[f"sentiment_{dim}"] = str(obj.sentiment)
            out[f"evidence_{dim}"] = str(obj.evidence)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_DIMENSION_RESULT = DimensionResult(
    related=False,
    confidence=0.0,
    sentiment="neutral",
    evidence="",
)
