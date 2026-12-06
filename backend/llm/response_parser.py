"""
Credential-safe error sanitization and strict JSON response extraction
for the Phase 9 LLM routing and evidence evaluation layers.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from backend.llm.exceptions import LLMMalformedResponseError, sanitize_error_text

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_EMBEDDED_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_payload(raw_text: str) -> Dict[str, Any]:
    """
    Strictly parses a JSON object from an LLM response string, stripping optional
    Markdown code fences and locating a single complete outermost JSON object cleanly.
    Rejects truncated or malformed JSON objects.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMMalformedResponseError(
            "Provider returned an empty response where JSON was expected.",
            code="EMPTY_RESPONSE",
        )

    candidate = raw_text.strip()
    fence_match = _FENCE_RE.match(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()
    else:
        embedded_fence = _EMBEDDED_FENCE_RE.search(candidate)
        if embedded_fence:
            candidate = embedded_fence.group(1).strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as direct_exc:
        start = candidate.find("{")
        if start == -1:
            raise LLMMalformedResponseError(
                "Provider response does not contain a valid JSON object.",
                code="INVALID_JSON",
            ) from direct_exc
        decoder = json.JSONDecoder()
        try:
            parsed, _ = decoder.raw_decode(candidate, idx=start)
        except json.JSONDecodeError as exc:
            raise LLMMalformedResponseError(
                f"Provider returned malformed JSON: {exc.msg}",
                code="INVALID_JSON",
            ) from exc

    if not isinstance(parsed, dict):
        raise LLMMalformedResponseError(
            f"Expected JSON object from LLM provider, got {type(parsed).__name__}.",
            code="NON_OBJECT_JSON",
        )
    return parsed


_JSON_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
}


def validate_json_schema(payload: Dict[str, Any], schema: Optional[Dict[str, Any]]) -> None:
    """Validates lightweight JSON-Schema required keys and property types without extra dependencies."""
    if not schema:
        return
    if not isinstance(payload, dict):
        raise LLMMalformedResponseError(
            "Parsed JSON payload must be a JSON object.",
            code="SCHEMA_VALIDATION_FAILED",
        )

    for req_key in schema.get("required") or ():
        if req_key not in payload or payload[req_key] is None:
            raise LLMMalformedResponseError(
                f"Structured JSON output missing required field '{req_key}'.",
                code="SCHEMA_VALIDATION_FAILED",
            )

    props = schema.get("properties") or {}
    if not isinstance(props, dict):
        return

    for key, spec in props.items():
        if key not in payload or payload[key] is None or not isinstance(spec, dict):
            continue
        val = payload[key]
        expected_type = spec.get("type")
        if isinstance(expected_type, str) and expected_type in _JSON_TYPE_CHECKS:
            if not _JSON_TYPE_CHECKS[expected_type](val):
                raise LLMMalformedResponseError(
                    f"Field '{key}' expected type '{expected_type}', got '{type(val).__name__}'.",
                    code="SCHEMA_VALIDATION_FAILED",
                )
        if expected_type == "string" and isinstance(val, str):
            min_len = spec.get("minLength")
            if isinstance(min_len, int) and len(val.strip()) < min_len:
                raise LLMMalformedResponseError(
                    f"Field '{key}' must be a non-empty string.",
                    code="SCHEMA_VALIDATION_FAILED",
                )
        if expected_type == "array" and isinstance(val, list):
            items_spec = spec.get("items")
            if isinstance(items_spec, dict):
                item_type = items_spec.get("type")
                if isinstance(item_type, str) and item_type in _JSON_TYPE_CHECKS:
                    checker = _JSON_TYPE_CHECKS[item_type]
                    for elem in val:
                        if not checker(elem):
                            raise LLMMalformedResponseError(
                                f"Array '{key}' elements must have type '{item_type}'.",
                                code="SCHEMA_VALIDATION_FAILED",
                            )
