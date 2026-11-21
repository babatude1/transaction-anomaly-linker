# Transaction Anomaly & Entity Linker

## What was done
Built a small transaction analysis tool that flags suspicious patterns and links related entities using simple, explainable heuristics.

## Why was it done
To support the real decision: "Which transactions/entities should a human analyst review first?" Demonstrates practical risk thinking: entity linkage, explainable flags, false positives.

## What was achieved
- 5 anomaly detection rules: shared entity identifier, burst activity, round amounts, circular transfers, new entity high value
- Entity linking based on shared phones, emails, addresses, account numbers
- Normalization for phone (digits only), email (lowercase, dot-removal), address (trim, lowercase), account (alphanumeric)
- AnomalyFlag and EntityLink data classes with severity scoring
- Heuristic-based rules without complex ML models
- Explanatory reasons for every flag
- 30+ test cases covering anomaly detection, entity linking, and edge cases

**Key files**: src/anomaly_linker/core.py, src/anomaly_linker/linker.py, src/anomaly_linker/rules.py
