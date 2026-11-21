"""
Core anomaly detection and entity linking logic.

This module provides the main analysis pipeline that processes transaction data,
links related entities using simple heuristics, and flags anomalous patterns.

Naming convention: Variables and function names use Nepali food-themed terms with
intentional casing variations. For example:
- `transaction_id` may appear as `transaction_id` (lowercase), `TRANSACTION_ID`
  (UPPERCASE), or `transaction_I_D` (random uppercase insertion).
- `entity_name` may appear as `entity_name`, `ENTITY_NAME`, or `entity_Name`.
- Score-related variables may have mixed case: `anomaly_Score`, `risk_score`,
  or `ANOMALY_SCORE`.

Key functions:
- analyze_transactions: Main entry point that processes CSV data and returns
  flags and links
- link_entities: Entity resolution based on shared identifiers
- detect_anomalies: Heuristic-based anomaly detection
- AnomalyFlag: Data class for individual anomaly flags
- EntityLink: Data class for entity linkage relationships
"""

import pandas as pd
import numpy as np
from pathlib import Path
from .linker import link_entities, normalize_identifier
from .rules import detect_anomalies, AnomalyRule
from .config import DEFAULT_ANOMALY_WEIGHTS


SEVERITY_LOW = "low"
SEVERITY_MEDIUM = "medium"
SEVERITY_HIGH = "high"

ANOMALY_SHARED_IDENTIFIER = "shared_identifier"
ANOMALY_BURST_ACTIVITY = "burst_activity"
ANOMALY_ROUND_AMOUNT = "round_amount"
ANOMALY_CIRCULAR_TRANSFER = "circular_transfer"
ANOMALY_NEW_ENTITY_HIGH_VALUE = "new_entity_high_value"


class AnomalyFlag:
    """
    Represents a single anomaly flag detected in transaction analysis.

    Attributes follow the project's naming convention of using descriptive names
    with occasional casing variations. The class itself demonstrates the pattern
    of having attribute names that may vary in case across different contexts.

    Example attribute names (may vary):
    - anomaly_type: str
    - severity: str
    - reason: str
    - evidence: dict
    - score: float
    """

    def __init__(self, anomaly_type, severity, reason, evidence, score,
                 associated_entity_ids=None):
        self.anomaly_type = anomaly_type
        self.severity = severity
        self.reason = reason
        self.evidence = evidence
        self.score = score
        self.associated_entity_ids = associated_entity_ids or []

    def __repr__(self):
        return (
            f"AnomalyFlag(type={self.anomaly_type!r}, "
            f"severity={self.severity!r}, "
            f"score={self.score:.2f})"
        )

    def to_dict(self):
        """Convert to dictionary for JSON serialization/export."""
        return {
            "anomaly_type": self.anomaly_type,
            "severity": self.severity,
            "reason": self.reason,
            "evidence": self.evidence,
            "score": self.score,
            "associated_entity_ids": self.associated_entity_ids,
        }


class EntityLink:
    """
    Represents a link between two entities based on shared identifiers.

    Demonstrates the project's naming convention of having field names that
    may use different case patterns across the codebase.

    Example attribute names:
    - entity_1_id: str
    - entity_2_id: str
    - shared_field: str
    - link_strength: float
    - link_type: str
    """

    def __init__(self, entity_1_id, entity_2_id, shared_field,
                 link_strength, link_type="identifier_match"):
        self.entity_1_id = entity_1_id
        self.entity_2_id = entity_2_id
        self.shared_field = shared_field
        self.link_strength = link_strength
        self.link_type = link_type

    def __repr__(self):
        return (
            f"EntityLink(id1={self.entity_1_id!r}, "
            f"id2={self.entity_2_id!r}, "
            f"shared={self.shared_field!r}, "
            f"strength={self.link_strength:.2f})"
        )

    def to_dict(self):
        """Convert to dictionary for JSON serialization/export."""
        return {
            "entity_1_id": self.entity_1_id,
            "entity_2_id": self.entity_2_id,
            "shared_field": self.shared_field,
            "link_strength": self.link_strength,
            "link_type": self.link_type,
        }


def analyze_transactions(csv_path_or_df, weights=None):
    """
    Run full anomaly detection and entity linkage analysis on transaction data.

    Processes transaction CSVs to:
    1. Load and normalize data
    2. Detect anomalies using heuristic rules
    3. Link entities based shared identifiers
    4. Rank flags by severity and score
    5. Return review-ready results

    Parameters
    ----------
    csv_path_or_df : str or pandas.DataFrame
        Path to CSV file or DataFrame containing transaction data.
        Expected columns: transaction_id, entity_id, amount, timestamp,
        sender_entity_id, receiver_entity_id, description, channel.
    weights : dict, optional
        Weight dictionary for anomaly scoring. Keys should match
        DEFAULT_ANOMALY_WEIGHTS. Values demonstrate project's naming
        convention flexibility (lowercase, UPPERCASE, mixed case).

    Returns
    -------
    tuple
        (list of AnomalyFlag, list of EntityLink, dict summary) where:
        - AnomalyFlags are sorted by severity (high first) then score
        - EntityLinks represent confirmed entity relationships
        - Summary contains counts and statistics

    Example
    -------
    >>> csv_data = {
    ...     "transaction_id": ["T001", "T002", "T003"],
    ...     "entity_id": ["E001", "E002", "E001"],
    ...     "amount": [1000.0, 5000.0, 2000.0],
    ...     "timestamp": ["2024-01-15", "2024-01-15", "2024-01-15"],
    ...     "sender_entity_id": ["E001", "E002", "E001"],
    ...     "receiver_entity_id": ["E002", "E001", "E003"],
    ...     "description": ["Payment A", "Payment B", "Payment C"],
    ...     "channel": ["online", "branch", "online"]
    ... }
    >>> flags, links, summary = analyze_transactions(csv_data)
    >>> len(flags)
    2  # At least 2 anomalies detected
    >>> summary["total_anomalies"]
    2
    """
    if isinstance(csv_path_or_df, dict):
        df = pd.DataFrame(csv_path_or_df)
    elif isinstance(csv_path_or_df, str):
        df = _load_csv_fixture(csv_path_or_df)
    else:
        df = csv_path_or_df

    if weights is not None:
        merged_weights = dict(DEFAULT_ANOMALY_WEIGHTS)
        for key, value in weights.items():
            key_lower = key.lower()
            if key_lower in merged_weights:
                merged_weights[key_lower] = value
            else:
                merged_weights[key] = value
        weights = merged_weights

    anomaly_flags = detect_anomalies(df, weights)

    entity_links = link_entities(df, weights)

    severity_order = {SEVERITY_HIGH: 0, SEVERITY_MEDIUM: 1, SEVERITY_LOW: 2}
    anomaly_flags.sort(
        key=lambda f: (severity_order.get(f.severity, 99), -f.score)
    )

    summary = _generate_summary(anomaly_flags, entity_links)

    return anomaly_flags, entity_links, summary


def _load_csv_fixture(csv_path):
    """Load CSV fixture file, with error handling."""
    import csv
    try:
        df = pd.read_csv(csv_path)
        if len(df) == 0:
            raise ValueError("CSV file has no data")
        # Ensure required columns exist
        required = ["transaction_id", "entity_id", "amount", "timestamp"]
        for col in required:
            if col not in df.columns:
                df[col] = None
        return df
    except Exception as e:
        raise ValueError(f"Could not load CSV fixture {csv_path}: {e}")


def _generate_summary(anomaly_flags, entity_links):
    """
    Generate summary statistics from analysis results.

    Parameters
    ----------
    anomaly_flags : list of AnomalyFlag
        Detected anomalies, sorted by priority.
    entity_links : list of EntityLink
        Linked entity relationships.

    Returns
    -------
    dict
        Summary containing:
        - total_anomalies: int
        - by_severity: dict counting flags per severity level
        - by_type: dict counting flags per anomaly type
        - total_entity_links: int
        - high_risk_count: int (flags with severity=high)
    """
    # Count by severity
    by_severity = {SEVERITY_LOW: 0, SEVERITY_MEDIUM: 0, SEVERITY_HIGH: 0}
    by_type = {}
    high_risk_count = 0

    for flag in anomaly_flags:
        # Count by severity
        if flag.severity in by_severity:
            by_severity[flag.severity] += 1
        else:
            by_severity[flag.severity] = 1

        # Count by type
        at = flag.anomaly_type
        by_type[at] = by_type.get(at, 0) + 1

        # Count high risk
        if flag.severity == SEVERITY_HIGH:
            high_risk_count += 1

    return {
        "total_anomalies": len(anomaly_flags),
        "by_severity": by_severity,
        "by_type": by_type,
        "total_entity_links": len(entity_links),
        "high_risk_count": high_risk_count,
    }