"""Validate data/eval_dataset.jsonl format, schema, enums, and completeness."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

EXPECTED_ROW_COUNT = 20
REQUIRED_FIELDS = (
    "id",
    "difficulty",
    "input_report",
    "expected_severity",
    "expected_component",
    "key_facts_must_include",
    "reference_fix_criteria",
)
VALID_DIFFICULTIES = frozenset({"easy", "medium", "hard"})
VALID_SEVERITIES = frozenset({"low", "medium", "high", "critical"})

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_dataset.jsonl"


def validate_dataset(path: Path) -> list[str]:
    errors: list[str] = []

    if not path.exists():
        return [f"Dataset file not found: {path}"]

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    if not raw_lines:
        return ["Dataset file is empty."]

    seen_ids: set[str] = set()
    rows: list[dict] = []

    for line_no, line in enumerate(raw_lines, start=1):
        if not line.strip():
            errors.append(f"Line {line_no}: blank line in JSONL file.")
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_no}: invalid JSON ({exc.msg}).")
            continue

        if not isinstance(record, dict):
            errors.append(f"Line {line_no}: expected JSON object, got {type(record).__name__}.")
            continue

        rows.append(record)

        missing = [field for field in REQUIRED_FIELDS if field not in record]
        if missing:
            errors.append(f"Line {line_no}: missing required fields {missing}.")

        extra = [key for key in record if key not in REQUIRED_FIELDS]
        if extra:
            errors.append(f"Line {line_no}: unexpected extra fields {extra}.")

        row_id = record.get("id")
        if not isinstance(row_id, str) or not row_id.strip():
            errors.append(f"Line {line_no}: 'id' must be a non-empty string.")
        elif row_id in seen_ids:
            errors.append(f"Line {line_no}: duplicate id '{row_id}'.")
        else:
            seen_ids.add(row_id)

        difficulty = record.get("difficulty")
        if not isinstance(difficulty, str) or difficulty not in VALID_DIFFICULTIES:
            errors.append(
                f"Line {line_no} ({row_id}): invalid difficulty {difficulty!r}; "
                f"expected one of {sorted(VALID_DIFFICULTIES)}."
            )

        severity = record.get("expected_severity")
        if not isinstance(severity, str) or severity not in VALID_SEVERITIES:
            errors.append(
                f"Line {line_no} ({row_id}): invalid expected_severity {severity!r}; "
                f"expected one of {sorted(VALID_SEVERITIES)}."
            )

        for str_field in ("input_report", "expected_component", "reference_fix_criteria"):
            val = record.get(str_field)
            if not isinstance(val, str) or not val.strip():
                errors.append(
                    f"Line {line_no} ({row_id}): '{str_field}' must be a non-empty string."
                )

        facts = record.get("key_facts_must_include")
        if not isinstance(facts, list) or len(facts) == 0:
            errors.append(
                f"Line {line_no} ({row_id}): 'key_facts_must_include' must be a non-empty list."
            )
        else:
            for idx, item in enumerate(facts):
                if not isinstance(item, str) or not item.strip():
                    errors.append(
                        f"Line {line_no} ({row_id}): key_facts_must_include[{idx}] "
                        "must be a non-empty string."
                    )

    if len(rows) != EXPECTED_ROW_COUNT:
        errors.append(f"Expected {EXPECTED_ROW_COUNT} rows, found {len(rows)}.")

    return errors


def main() -> int:
    dataset_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATASET_PATH
    errors = validate_dataset(dataset_path)

    if errors:
        print(f"VALIDATION FAILED ({len(errors)} issue(s)):")
        for err in errors:
            print(f"  - {err}")
        return 1

    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    diff_counts = Counter(row["difficulty"] for row in rows)
    sev_counts = Counter(row["expected_severity"] for row in rows)

    print(f"OK: {dataset_path.name} passed all checks ({len(rows)} rows, unique IDs).")
    print(
        "Difficulty breakdown: "
        f"easy={diff_counts['easy']}, medium={diff_counts['medium']}, hard={diff_counts['hard']}"
    )
    print(
        "Severity breakdown: "
        f"low={sev_counts['low']}, medium={sev_counts['medium']}, "
        f"high={sev_counts['high']}, critical={sev_counts['critical']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
