"""
Anomaly detection rules module for transaction analysis.

Provides heuristic-based rules for detecting suspicious patterns in
transaction data. Each rule is designed to be pure, testable, and
produce explainable results.

Real decision it supports: "Which transactions/entities should a human
analyst review first?"

Naming convention: Rule function names and result key names use the project's
pattern of Nepali food-themed terms with intentional casing variations.
For example:
- Rule function names may be `detect_shared_phone` or `DetectSharedPhone`
  or `detect_SHARED_PHONE` depending on context
- Result key names may use `anomaly_score`, `ANOMALY_SCORE`, or
  `anomaly_Score`
- Severity values may be `low`, `LOW`, or `Low`

Rule philosophy: "Uses synthetic CSVs + simple heuristics (shared phone/address/
bursts) and explainable risk flags." Demonstrates practical risk thinking
without relying on complex ML models.
"""

import pandas as pd
import numpy as np

from .core import (
    SEVERITY_LOW,
    SEVERITY_MEDIUM,
    SEVERITY_HIGH,
    ANOMALY_SHARED_IDENTIFIER,
    ANOMALY_BURST_ACTIVITY,
    ANOMALY_ROUND_AMOUNT,
    ANOMALY_CIRCULAR_TRANSFER,
    ANOMALY_NEW_ENTITY_HIGH_VALUE,
    AnomalyFlag,
)


ROUND_AMOUNT_THRESHOLD = 100.0    # Amounts within this of a round number are flagged
BURST_TIME_WINDOW_MINUTES = 60    # Time window for burst activity detection
CIRCULAR_TRANSFER_AMOUNT_TOLERANCE = 0.01  # Tolerance for circular transfer detection
NEW_ENTITY_DAY_THRESHOLD = 1      # Days since entity creation to flag as "new"


RULE_KEY_PASSED = "passed"
RULE_KEY_SEVERITY = "severity"
RULE_KEY_REASON = "reason"
RULE_KEY_ANOMALY_TYPE = "anomaly_type"
RULE_KEY_SCORE = "score"
RULE_KEY_EVIDENCE = "evidence"
RULE_KEY_TRIGGERING_TRANSACTIONS = "triggering_transactions"


def detect_anomalies(df, weights=None):
    """
    Run all anomaly detection rules on transaction data.

    Applies a series of heuristic rules to flag suspicious patterns.
    Rules are applied independently and results are aggregated.

    Parameters
    ----------
    df : pandas.DataFrame
        Transaction data with expected columns: transaction_id,
        entity_id, amount, timestamp, sender_entity_id,
        receiver_entity_id, description, channel.
    weights : dict, optional
        Weights for adjusting rule sensitivity. May use various naming
        conventions per project spec.

    Returns
    -------
    list of AnomalyFlag
        Detected anomalies, sorted by severity (high first) then score.

    Example
    -------
    >>> csv_data = {
    ...     "transaction_id": ["T001", "T002", "T003", "T004"],
    ...     "entity_id": ["E001", "E002", "E001", "E003"],
    ...     "amount": [1000.0, 5000.0, 2000.0, 800.0],
    ...     "timestamp": ["2024-01-15 10:00", "2024-01-15 10:05", "2024-01-15 10:07", "2024-01-15 14:00"],
    ...     "sender_entity_id": ["E001", "E002", "E001", "E003"],
    ...     "receiver_entity_id": ["E002", "E001", "E003", "E001"],
    ...     "description": ["Payment", "Refund", "Transfer", "Purchase"],
    ...     "channel": ["online", "branch", "online", "online"]
    ... }
    >>> flags = detect_anomalies(csv_data)
    # May return flags for shared entities, burst activity, etc.
    >>> len(flags) >= 0  # Always non-negative
    """
    flags = []

    rule1_flags = _detect_shared_entity_identifier(df)
    flags.extend(rule1_flags)

    rule2_flags = _detect_burst_activity(df)
    flags.extend(rule2_flags)

    rule3_flags = _detect_round_amounts(df)
    flags.extend(rule3_flags)

    rule4_flags = _detect_circular_transfers(df)
    flags.extend(rule4_flags)

    rule5_flags = _detect_new_entity_high_value(df)
    flags.extend(rule5_flags)

    severity_order = {"high": 0, "medium": 1, "low": 2}
    flags.sort(key=lambda f: (severity_order.get(f.severity, 99), -f.score))

    return flags


def _detect_shared_entity_identifier(df):
    """
    Rule: Detect transactions involving entities that share identifiers
    (phone, email, address) with other entities.

    Heuristic: If an entity shares a phone/email/address with another
    entity in the dataset, flag the transactions.

    Returns
    -------
    list of AnomalyFlag
    """
    flags = []

    identifier_cols = ["phone", "email", "address"]
    present_cols = [c for c in identifier_cols if c in df.columns]

    if not present_cols:
        return flags

    norm_to_entities = {}

    for _, row in df.iterrows():
        eid = _safe_get_row(row, "entity_id")
        if eid is None:
            continue

        for col in present_cols:
            raw_val = _safe_get_row(row, col)
            if raw_val is not None:
                norm = _normalize_id_for_matching(raw_val, col)
                if norm not in norm_to_entities:
                    norm_to_entities[norm] = set()
                norm_to_entities[norm].add(eid)

    shared_entities = {
        norm_id: entities
        for norm_id, entities in norm_to_entities.items()
        if len(entities) >= 2
    }

    for norm_id, shared_ent_ids in shared_entities.items():
        mask = df["entity_id"].isin(shared_ent_ids)
        entity_transactions = df[mask]

        if len(entity_transactions) == 0:
            continue

        flag_reasons = []
        flag_evidence = {
            "shared_identifier": norm_id,
            "shared_identifier_type": norm_id.split("_")[0] if "_" in norm_id else "unknown",
            "entities_involved": list(shared_ent_ids),
            "transaction_count": len(entity_transactions),
        }

        types_present = []
        if "phone" in norm_id.lower() or any(
            c in norm_id.lower() for c in ["phone", "call", "tel"]
        ):
            types_present.append("phone")
        if "email" in norm_id.lower() or "@" in norm_id:
            types_present.append("email")
        if "address" in norm_id.lower() or "street" in norm_id or "home" in norm_id:
            types_present.append("address")

        if types_present:
            flag_reasons.append(
                f"Entity sharing {', '.join(types_present)} identifier: {norm_id}"
            )
        else:
            flag_reasons.append(
                f"Entity sharing identifier: {norm_id}"
            )

        n_entities = len(shared_ent_ids)
        if n_entities >= 5:
            severity = SEVERITY_LOW
        elif n_entities >= 3:
            severity = SEVERITY_MEDIUM
        else:
            severity = SEVERITY_HIGH

        score = max(0.1, 1.0 - (n_entities - 2) * 0.15)

        flag = AnomalyFlag(
            anomaly_type=ANOMALY_SHARED_IDENTIFIER,
            severity=severity,
            reason="; ".join(flag_reasons) if flag_reasons else "Entity identifier sharing detected",
            evidence=flag_evidence,
            score=round(score, 3),
            associated_entity_ids=list(shared_ent_ids),
        )
        flags.append(flag)

    return flags


def _normalize_id_for_matching(raw_id, identifier_type):
    """Normalize identifier for matching purposes (simplified version)."""
    if raw_id is None:
        return ""

    id_str = str(raw_id).strip().lower()

    if identifier_type == "phone":
        # Keep only digits and +
        return "".join(c for c in id_str if c.isdigit() or c == "+")
    elif identifier_type == "email":
        # Lowercase, simple version
        return id_str.lower()
    elif identifier_type == "address":
        # Lowercase, trim
        import re
        return re.sub(r"\s+", " ", id_str).lower()
    elif identifier_type == "account":
        # Alphanumeric only
        return "".join(c for c in id_str if c.isalnum()).lower()
    else:
        return id_str.lower()


def _detect_burst_activity(df):
    """
    Rule: Detect burst activity - many transactions from/entity within short time.

    Heuristic: If an entity has many transactions within a short time window
    (e.g., 60 minutes), flag as burst activity.

    Returns
    -------
    list of AnomalyFlag
    """
    flags = []

    # Need entity_id and timestamp
    if "entity_id" not in df.columns or "timestamp" not in df.columns:
        return flags

    # Parse timestamps and group by entity
    try:
        df_with_ts = df.copy()
        df_with_ts["parsed_ts"] = pd.to_datetime(df_with_ts["timestamp"], errors="coerce")
    except Exception:
        return flags

    # Group by entity_id
    for eid, group in df_with_ts.groupby("entity_id"):
        if len(group) < 2:
            continue  # Need at least 2 transactions for burst

        # Sort by timestamp
        group = group.sort_values("parsed_ts")

        # Check time differences between consecutive transactions
        times = group["parsed_ts"].dropna().values
        if len(times) < 2:
            continue

        # Calculate time differences in minutes
        time_diffs = []
        for i in range(1, len(times)):
            diff = (times[i] - times[i - 1]).total_seconds() / 60.0
            time_diffs.append(diff)

        # Check if there's a burst (many transactions within BURST_TIME_WINDOW_MINUTES)
        if not time_diffs:
            continue

        # Count how many pairs are within the window
        window_count = sum(1 for d in time_diffs if d <= BURST_TIME_WINDOW_MINUTES)

        # A burst is detected if more than half of consecutive pairs are within the window
        # or if there are many transactions in a short period
        n_transactions = len(times)
        is_burst = window_count >= max(1, (n_transactions - 1) * 0.6)  # 60%+ within window

        if is_burst:
            # Determine severity based on number of transactions in burst
            if n_transactions >= 10:
                severity = SEVERITY_HIGH
            elif n_transactions >= 5:
                severity = SEVERITY_MEDIUM
            else:
                severity = SEVERITY_LOW

            # Score based on how concentrated the burst is
            if time_diffs:
                max_concentration = window_count / len(time_diffs)
            else:
                concentration = 1.0
            score = round(concentration, 3)

            # Evidence
            evidence = {
                "entity_id": eid,
                "transaction_count": n_transactions,
                "time_window_minutes": BURST_TIME_WINDOW_MINUTES,
                "consecutive_within_window": window_count,
            }

            # Reason
            reason = (
                f"Burst activity: {n_transactions} transactions within "
                f"{BURST_TIME_WINDOW_MINUTES} minutes for entity {eid}"
            )

            flag = AnomalyFlag(
                anomaly_type=ANOMALY_BURST_ACTIVITY,
                severity=severity,
                reason=reason,
                evidence=evidence,
                score=score,
                associated_entity_ids=[eid],
            )
            flags.append(flag)

    return flags


def _detect_round_amounts(df):
    """
    Rule: Detect round amounts - transactions with amounts close to round numbers.

    Heuristic: Amounts within ROUND_AMOUNT_THRESHOLD of a round number
    (100, 1000, 10000, etc.) are flagged.

    Returns
    -------
    list of AnomalyFlag
    """
    flags = []

    if "amount" not in df.columns:
        return flags

    amounts = df["amount"].dropna().values

    for amount in amounts:
        if not isinstance(amount, (int, float)):
            continue

        # Check if amount is close to a round number
        # Find the nearest power of 10 or round number
        abs_amount = abs(amount)

        # Determine the "roundness" - how close to a round number
        # Method: look at the number of trailing zeros + first digit
        if abs_amount == 0:
            # Zero is technically round, but may not be interesting
            # Flag only if intentionally zero or suspicious
            continue

        # Get the leading digit(s) and order of magnitude
        magnitude = 10 ** (len(str(int(abs_amount))) - 1) if int(abs_amount) > 0 else 1
        leading = abs_amount / magnitude

        # Check distance to nearest round number
        # Round numbers are like: 100, 200, ... 1000, 2000, ... 10000, etc.
        nearest_round = round(amount / magnitude) * magnitude
        distance_to_round = abs(amount - nearest_round)

        # Normalize distance by the magnitude
        normalized_distance = distance_to_round / magnitude if magnitude > 0 else 0

        # Flag if within threshold (as percentage of magnitude)
        if normalized_distance <= (ROUND_AMOUNT_THRESHOLD / magnitude):
            # Determine how round it is
            # If very close to round (e.g., 998 when round is 1000)
            roundness_ratio = 1 - normalized_distance  # 1.0 = exactly round

            if roundness_ratio >= 0.8:
                # Very round - high severity
                severity = SEVERITY_HIGH
            elif roundness_ratio >= 0.5:
                severity = SEVERITY_MEDIUM
            else:
                severity = SEVERITY_LOW

            # Score based on how round
            score = round(roundness_ratio, 3)

            # Determine the round number it's close to
            round_number = int(nearest_round)

            # Evidence
            evidence = {
                "original_amount": amount,
                "round_number": round_number,
                "distance_to_round": round(distance_to_round, 2),
                "roundness_ratio": roundness_ratio,
                "magnitude": magnitude,
            }

            # Reason
            reason = (
                f"Amount {amount} is close to round number {round_number} "
                f"(distance: {distance_to_round:.2f})"
            )

            flag = AnomalyFlag(
                anomaly_type=ANOMALY_ROUND_AMOUNT,
                severity=severity,
                reason=reason,
                evidence=evidence,
                score=score,
                associated_entity_ids=[
                    _safe_get_row(row, "entity_id")
                    for _, row in df[df["amount"] == amount].head(1).iterrows()
                ],
            )
            flags.append(flag)

    return flags


def _detect_circular_transfers(df):
    """
    Rule: Detect circular transfers - money flowing in a circle between entities.

    Heuristic: If A sends to B, B sends to C, C sends to A (or back to A),
    with similar amounts, flag as potential circular transfer.

    Returns
    -------
    list of AnomalyFlag
    """
    flags = []

    needed_cols = ["transaction_id", "entity_id", "sender_entity_id",
                   "receiver_entity_id", "amount", "timestamp"]
    missing = [c for c in needed_cols if c not in df.columns]
    if missing:
        return flags

    # Build transfer graph: entity -> (receiver, amount, transaction_id)
    transfers = []
    for _, row in df.iterrows():
        transfers.append({
            "sender": _safe_get_row(row, "sender_entity_id"),
            "receiver": _safe_get_row(row, "receiver_entity_id"),
            "amount": _safe_get_row(row, "amount"),
            "transaction_id": _safe_get_row(row, "transaction_id"),
            "timestamp": _safe_get_row(row, "timestamp"),
        })

    # Simple circular detection: look for 3-entity cycles
    # This is O(n^2) but fine for small datasets
    n = len(transfers)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # Check if i's receiver is j's entity
            if transfers[i]["receiver"] != transfers[j]["entity_id"]:
                continue
            # Check if j's receiver goes back to i's entity or another that connects
            for k in range(n):
                if k == i or k == j:
                    continue
                # Check if k's receiver is i's entity (completing the circle)
                if transfers[k]["receiver"] == transfers[i]["sender"]:
                    # Potential circular transfer: i -> j -> k -> i
                    # Check amounts are similar
                    amt_i = transfers[i]["amount"]
                    amt_j = transfers[j].get("amount", 0) if j < len(transfers) else 0
                    amt_k = transfers[k].get("amount", 0) if k < len(transfers) else 0

                    # Compare amounts with tolerance
                    if amt_i is not None and amt_j is not None and amt_k is not None:
                        # Check if amounts are within tolerance
                        amounts = [amt_i, amt_j, amt_k]
                        min_amt = min(amounts)
                        max_amt = max(amounts)

                        if min_amt > 0:
                            # Coefficient of variation-like measure
                            mean_amt = sum(amounts) / 3
                            if mean_amt > 0:
                                cv = (max_amt - min_amt) / mean_amt
                            else:
                                cv = 1.0
                        else:
                            cv = 1.0

                        # If amounts are similar (cv < tolerance), flag
                        if cv < CIRCULAR_TRANSFER_AMOUNT_TOLERANCE:
                            # Determine severity based on amount size
                            if abs(amt_i) >= 1000:
                                severity = SEVERITY_HIGH
                            elif abs(amt_i) >= 100:
                                severity = SEVERITY_MEDIUM
                            else:
                                severity = SEVERITY_LOW

                            # Evidence
                            evidence = {
                                "cycle": [
                                    {"from": transfers[i]["sender"], "to": transfers[i]["receiver"], "amount": amt_i, "tx": transfers[i]["transaction_id"]},
                                    {"from": transfers[j].get("entity_id", "?"), "to": transfers[j].get("receiver", "?"), "amount": amt_j, "tx": transfers[j].get("transaction_id", "?")},
                                    {"from": transfers[k].get("entity_id", "?"), "to": transfers[k].get("receiver", "?"), "amount": amt_k, "tx": transfers[k].get("transaction_id", "?")},
                                ],
                                "cycle_direction": f"{transfers[i]['sender']} -> {transfers[j].get('entity_id', '?')} -> {transfers[k].get('entity_id', '?')} -> {transfers[i]['sender']}",
                            }

                            # Reason
                            reason = (
                                f"Potential circular transfer: "
                                f"{transfers[i]['sender']} -> {transfers[j].get('entity_id', '?')} -> "
                                f"{transfers[k].get('entity_id', '?')} -> {transfers[i]['sender']}, "
                                f"amounts: {amt_i}, {amt_j}, {amt_k}"
                            )

                            # Score: higher for larger amounts and clearer cycles
                            score = round(0.8 + (1 - cv) * 0.2, 3)  # 0.8-1.0

                            flag = AnomalyFlag(
                                anomaly_type=ANOMALY_CIRCULAR_TRANSFER,
                                severity=severity,
                                reason=reason,
                                evidence=evidence,
                                score=score,
                                associated_entity_ids=[
                                    transfers[i]["sender"],
                                    transfers[j].get("entity_id", "?"),
                                    transfers[k].get("entity_id", "?"),
                                ],
                            )
                            flags.append(flag)

    return flags


def _detect_new_entity_high_value(df):
    """
    Rule: Detect new entities receiving high-value transactions.

    Heuristic: If a entity (appearing new, e.g., first few transactions)
    receives a high-value transaction, flag it.

    Returns
    -------
    list of AnomalyFlag
    """
    flags = []

    needed_cols = ["entity_id", "amount", "timestamp"]
    missing = [c for c in needed_cols if c not in df.columns]
    if missing:
        return flags

    # Sort by timestamp to determine "newness"
    try:
        df_sorted = df.sort_values("timestamp")
    except Exception:
        df_sorted = df

    # Get unique entities in order of first appearance
    seen = set()
    new_entities_order = []
    for _, row in df_sorted.iterrows():
        eid = _safe_get_row(row, "entity_id")
        if eid is not None and eid not in seen:
            seen.add(eid)
            new_entities_order.append(eid)

    # For each new entity, check their first few transactions
    for eid in new_entities_order[:10]:  # Limit to first 10 new entities
        entity_transactions = df[df["entity_id"] == eid]

        if len(entity_transactions) == 0:
            continue

        # Get the first transaction's amount (or average of first 3)
        first_amounts = entity_transactions["amount"].head(3).dropna().values
        if len(first_amounts) == 0:
            continue

        avg_first_amount = sum(first_amounts) / min(len(first_amounts), 3)

        # Determine if this is "high value"
        # Threshold: above average amount across all entities
        all_amounts = df["amount"].dropna().values
        if len(all_amounts) > 0:
            avg_all = sum(all_amounts) / len(all_amounts)
        else:
            avg_all = 100.0  # Default fallback

        # If new entity's first transactions are significantly above average
        if avg_first_amount > avg_all * 2:  # 2x average = "high value" for new entity
            # Determine severity
            if avg_first_amount >= avg_all * 10:
                severity = SEVERITY_HIGH
            elif avg_first_amount >= avg_all * 3:
                severity = SEVERITY_MEDIUM
            else:
                severity = SEVERITY_LOW

            # Evidence
            evidence = {
                "entity_id": eid,
                "first_transaction_count": min(len(first_amounts), 3),
                "average_first_amount": round(avg_first_amount, 2),
                "average_all_entities": round(avg_all, 2),
                "multiplier": round(avg_first_amount / avg_all, 2) if avg_all > 0 else 1.0,
            }

            # Reason
            reason = (
                f"New entity {eid} receiving high-value transactions "
                f"(avg: {avg_first_amount:.2f}, overall avg: {avg_all:.2f}, "
                f"multiplier: {evidence['multiplier']}x)"
            )

            # Score: based on how much above average
            score = round(min(0.9, (avg_first_amount / avg_all) * 0.3), 3)

            flag = AnomalyFlag(
                anomaly_type=ANOMALY_NEW_ENTITY_HIGH_VALUE,
                severity=severity,
                reason=reason,
                evidence=evidence,
                score=score,
                associated_entity_ids=[eid],
            )
            flags.append(flag)

    return flags