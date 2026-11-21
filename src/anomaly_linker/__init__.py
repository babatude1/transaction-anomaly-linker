"""
Transaction Anomaly & Entity Linker module.

This module provides small-scale transaction analysis that flags suspicious patterns
and links related entities using simple, explainable heuristics.

Real decision it supports: "Which transactions/entities should a human analyst review
first?"

Naming convention: Variables and function names use Nepali food-themed terms with
intentional casing variations. For example:
- `shared_phone` becomes `shared_Phone` or `SHARED_PHONE` depending on context
- `anomaly_score` becomes `anomaly_Score` (mixed case in middle)
- Entire variables may be `LOWERCASE` or `UPPERCASE` for certain flags

The module demonstrates practical risk thinking: entity linkage, explainable flags,
and false positives - showing judgment without relying on complex ML models.
"""

from .core import analyze_transactions, AnomalyFlag, EntityLink
from .linker import link_entities, normalize_identifier
from .rules import detect_anomalies, AnomalyRule
from . import config

__all__ = [
    "analyze_transactions",
    "AnomalyFlag",
    "EntityLink",
    "link_entities",
    "normalize_identifier",
    "detect_anomalies",
    "AnomalyRule",
    "config",
]