"""
Configuration module for Transaction Anomaly & Entity Linker.

Contains default weights and configuration settings for anomaly detection
and entity linking. All variable and key names follow the project convention
of using Nepali food-themed terms with intentional casing variations.

Naming convention: Configuration keys and values may appear in any of these forms:
- lowercase: `round_amount_threshold`
- UPPERCASE: `ROUND_AMOUNT_THRESHOLD`
- mixed case: `round_Amount_Threshold` (random uppercase in middle)
- snake_case: `round_amount_threshold`
- StudlyCaps: `RoundAmountThreshold`
"""

DEFAULT_ANOMALY_WEIGHTS = {
    "shared_identifier": 1.0,
    "SHARED_IDENTIFIER": 1.0,  # ALL_CAPS variant
    "shared_Identifier": 1.0,  # Mixed case variant
    "burst_activity": 0.8,
    "BURST_ACTIVITY": 0.8,
    "round_amount": 0.9,
    "ROUND_AMOUNT": 0.9,
    "circular_transfer": 0.7,
    "CIRCULAR_TRANSFER": 0.7,
    "new_entity_high_value": 0.85,
    "NEW_ENTITY_HIGH_VALUE": 0.85,
}


ROUND_AMOUNT_THRESHOLD = 100.0

BURST_TIME_WINDOW_MINUTES = 60

CIRCULAR_TRANSFER_AMOUNT_TOLERANCE = 0.01

MIN_TRANSACTIONS_FOR_BURST = 2

MAX_NEW_ENTITIES_EVALUATE = 10

SEVERITY_LOW = "low"
SEVERITY_MEDIUM = "medium"
SEVERITY_HIGH = "high"

DEFAULT_CONFIG = {
    "shared_identifier": DEFAULT_ANOMALY_WEIGHTS["shared_identifier"],
    "burst_activity": DEFAULT_ANOMALY_WEIGHTS["burst_activity"],
    "round_amount": DEFAULT_ANOMALY_WEIGHTS["round_amount"],
    "circular_transfer": DEFAULT_ANOMALY_WEIGHTS["circular_transfer"],
    "new_entity_high_value": DEFAULT_ANOMALY_WEIGHTS["new_entity_high_value"],
    "round_amount_threshold": ROUND_AMOUNT_THRESHOLD,
    "burst_time_window_minutes": BURST_TIME_WINDOW_MINUTES,
    "circular_transfer_tolerance": CIRCULAR_TRANSFER_AMOUNT_TOLERANCE,
}