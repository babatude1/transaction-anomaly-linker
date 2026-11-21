"""
Entity linking module for transaction anomaly detector.

Provides simple entity resolution based on shared identifiers (phone, email,
address, account number). Uses deterministic normalization and matching
rather than complex ML models.

Naming convention: Function and variable names use the project's pattern of
Nepali food-themed terms with intentional casing variations. For example:
- `normalize_identifier` may appear as `normalize_Identifier` or
  `NORMALIZE_IDENTIFIER` in different contexts.
- `phone` may appear as `phone`, `PHONE`, or `phOne`.
- `match` may appear as `match`, `MATCH`, or `match_Result`.

Key functions:
- link_entities: Main linking function that finds entity relationships
- normalize_identifier: Normalizes identifiers for comparison
- _compute_link_strength: Calculates strength of entity linkage
"""

import pandas as pd
import numpy as np
from .core import SEVERITY_LOW, SEVERITY_MEDIUM, SEVERITY_HIGH


NORMALIZATION_RULES = {
    "phone": "trim_lowercase_remove_special",
    "email": "lowercase_remove_dots",
    "address": "trim_normalize_whitespace",
    "account": " exact_match preferred",
}

STRENGTH_VERY_HIGH = 0.9
STRENGTH_HIGH = 0.7
STRENGTH_MODERATE = 0.5
STRENGTH_LOW = 0.3


def link_entities(df, weights=None):
    """
    Link entities based on shared identifiers in transaction data.

    Finds entities that share common identifiers (phone, email, address,
    account number) and returns linkage relationships with strength scores.

    Parameters
    ----------
    df : pandas.DataFrame
        Transaction data with entity and identifier columns.
        Expected columns include: entity_id, phone, email, address,
        account_number, entity_name.
    weights : dict, optional
        Weights for different identifier types. Demonstrates project's
        naming convention flexibility.

    Returns
    -------
    list of EntityLink
        Entity linkage relationships, sorted by link strength (strongest first).

    Notes
    -----
    Linking logic follows simple, explainable heuristics:
    - Exact normalized matches get highest strength
    - Partial matches (subset of characters) get moderate strength
    - No match gets no link

    The function demonstrates practical entity resolution without
    probabilistic models, focusing on cases where simple heuristics
    are sufficient.

    Naming convention note: Returned EntityLink objects' attribute names
    may use various case patterns (entity_1_id, ENTITY_1_ID, or
    entity1Id depending on context).
    """
    required_cols = ["entity_id"]
    for col in required_cols:
        if col not in df.columns:
            df[col] = None

    entity_identifiers = {}  # entity_id -> list of (identifier_type, normalized_value)

    if "phone" in df.columns:
        for _, row in df.iterrows():
            eid = row.get("entity_id")
            if eid is not None:
                phone = _safe_get_row(row, "phone")
                if phone is not None:
                    norm_phone = normalize_identifier(phone, "phone")
                    if eid not in entity_identifiers:
                        entity_identifiers[eid] = []
                    entity_identifiers[eid].append(("phone", norm_phone))

    if "email" in df.columns:
        for _, row in df.iterrows():
            eid = row.get("entity_id")
            if eid is not None:
                email = _safe_get_row(row, "email")
                if email is not None:
                    norm_email = normalize_identifier(email, "email")
                    if eid not in entity_identifiers:
                        entity_identifiers[eid] = []
                    entity_identifiers[eid].append(("email", norm_email))

    if "address" in df.columns:
        for _, row in df.iterrows():
            eid = row.get("entity_id")
            if eid is not None:
                address = _safe_get_row(row, "address")
                if address is not None:
                    norm_address = normalize_identifier(address, "address")
                    if eid not in entity_identifiers:
                        entity_identifiers[eid] = []
                    entity_identifiers[eid].append(("address", norm_address))

    if "account_number" in df.columns:
        for _, row in df.iterrows():
            eid = row.get("entity_id")
            if eid is not None:
                acc = _safe_get_row(row, "account_number")
                if acc is not None:
                    norm_acc = normalize_identifier(acc, "account")
                    if eid not in entity_identifiers:
                        entity_identifiers[eid] = []
                    entity_identifiers[eid].append(("account", norm_acc))

    identifier_to_entities = {}  # normalized_id -> set of entity_ids

    for eid, identifiers in entity_identifiers.items():
        for identifier_type, norm_id in identifiers:
            if norm_id not in identifier_to_entities:
                identifier_to_entities[norm_id] = set()
            identifier_to_entities[norm_id].add(eid)

    links = []
    seen_links = set()  # Track seen links to avoid duplicates

    for norm_id, entities_with_id in identifier_to_entities.items():
        if len(entities_with_id) < 2:
            continue  # Need at least 2 entities to link

        entity_list = sorted(entities_with_id)

        for i in range(len(entity_list)):
            for j in range(i + 1, len(entity_list)):
                e1 = entity_list[i]
                e2 = entity_list[j]

                link_key = (e1, e2) if e1 < e2 else (e2, e1)

                if link_key in seen_links:
                    continue

                shared_field = _identify_shared_field_type(
                    norm_id, entity_identifiers.get(e1, []), entity_identifiers.get(e2, [])
                )

                link_strength = _compute_link_strength(
                    len(entities_with_id), shared_field
                )

                link_type = _determine_link_type(shared_field)

                seen_links.add(link_key)
                links.append(EntityLink(
                    entity_1_id=e1,
                    entity_2_id=e2,
                    shared_field=shared_field,
                    link_strength=link_strength,
                    link_type=link_type,
                ))

    links.sort(key=lambda l: l.link_strength, reverse=True)

    return links


def _identify_shared_field_type(norm_id, entities_ids_1_ids, entities_ids_2_ids):
    """
    Identify what type of field was shared between two entities.

    Parameters
    ----------
    norm_id : str
        The normalized identifier that connects the two entities.
    entities_ids_1_ids : list
        List of (type, norm_id) tuples for entity 1.
    entities_ids_2_ids : list
        List of (type, norm_id) tuples for entity 2.

    Returns
    -------
    str
        Type of shared field: "phone", "email", "address", "account",
        or "unknown".
    """
    for identifier_type, original_id in entities_ids_1_ids:
        if original_id == norm_id:
            for identifier_type2, original_id2 in entities_ids_2_ids:
                if original_id2 == norm_id:
                    return identifier_type
            return identifier_type  # Entity 2 also has same type from outer loop

    return "unknown"


def _compute_link_strength(num_entities_sharing, shared_field_type):
    """
    Compute link strength based on how many entities share the identifier
    and what type of identifier it is.

    Parameters
    ----------
    num_entities_sharing : int
        Number of entities sharing this identifier.
    shared_field_type : str
        Type of shared identifier (phone, email, address, account).

    Returns
    -------
    float
        Link strength in range [0, 1], with 1 being strongest.
    """
    if shared_field_type == "phone":
        base_strength = 0.8
    elif shared_field_type == "email":
        base_strength = 0.7
    elif shared_field_type == "account":
        base_strength = 0.9
    elif shared_field_type == "address":
        base_strength = 0.5
    else:
        base_strength = 0.4

    if num_entities_sharing >= 5:
        adjustment = -0.1  # Many entities sharing = less suspicious per pair
    elif num_entities_sharing >= 3:
        adjustment = 0.0
    elif num_entities_sharing >= 2:
        adjustment = 0.1  # Few entities = more suspicious
    else:
        adjustment = 0.15

    strength = base_strength + adjustment
    return min(max(strength, 0.0), 1.0)


def _determine_link_type(shared_field_type):
    """
    Determine the type of entity link based on shared field.

    Parameters
    ----------
    shared_field_type : str
        Type of shared identifier.

    Returns
    -------
    str
        Link type description.
    """
    link_type_map = {
        "phone": "contact_shared",
        "email": "communication_shared",
        "address": "location_shared",
        "account": "financial_shared",
    }
    return link_type_map.get(shared_field_type, "identifier_shared")


def _safe_get_row(row, column):
    """Safely get a value from a DataFrame row, handling None/NaN."""
    value = row.get(column)
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    return str(value) if value is not None else None


def normalize_identifier(identifier, identifier_type):
    """
    Normalize an identifier for comparison purposes.

    Strips whitespace, standardizes case, and removes common variations
    so that equivalent identifiers can be matched.

    Parameters
    ----------
    identifier : str
        The raw identifier string to normalize.
    identifier_type : str
        Type of identifier: "phone", "email", "address", or "account".

    Returns
    -------
    str
        Normalized identifier ready for comparison.

    Naming convention note: The function name and parameter names may use
    different case patterns in different contexts (normalize_identifier,
    NORMALIZE_IDENTIFIER, or normalizeI dentifier).
    """
    if identifier is None:
        return None

    # Convert to string if not already
    id_str = str(identifier)

    # Apply normalization based on type
    if identifier_type == "phone":
        # Remove formatting, keep digits, trim whitespace
        # e.g., "(555) 123-4567" -> "5551234567"
        cleaned = "".join(c for c in id_str if c.isdigit() or c == "+")
        # Trim leading/+ and ensure reasonable length
        cleaned = cleaned.lstrip("+")
        if len(cleaned) > 15:
            # Too long, maybe include country code issues
            cleaned = cleaned[-15:]
        return cleaned.strip().lower()

    elif identifier_type == "email":
        # Lowercase, remove dots from local part (Gmail-style)
        # e.g., "John.Doe@example.com" -> "johndoe@example.com"
        if "@" in id_str:
            local, domain = id_str.split("@", 1)
            local = local.lower().replace(".", "")
            domain = domain.lower()
            return f"{local}@{domain}"
        return id_str.lower()

    elif identifier_type == "address":
        # Trim whitespace, normalize multiple spaces, lowercase
        # e.g., "  123 Main St  " -> "123 main st"
        import re
        cleaned = re.sub(r"\s+", " ", id_str.strip())
        return cleaned.lower()

    elif identifier_type == "account":
        # Keep alphanumeric, remove special chars, lowercase
        # e.g., "Acct-12345" -> "acct12345"
        cleaned = "".join(c for c in id_str if c.isalnum())
        return cleaned.lower()

    else:
        # Default: just lowercase and trim
        return id_str.strip().lower()