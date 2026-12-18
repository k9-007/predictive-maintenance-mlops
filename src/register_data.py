"""Stage 1 - Data registration.

Validates the raw CSV in data/ against the expected schema, prints a summary
and records the dataset in data/dataset_registry.json. The script exits with a
non-zero status when validation fails, which stops the workflow before any
downstream job can train on a broken file.

Registering a file that is already in the registry with the same fingerprint
leaves the record untouched, so the registry only changes when the data does.

Usage:  python src/register_data.py
"""

import hashlib
import json
import sys
from datetime import datetime, timezone

import pandas as pd

import config


def file_sha256(path):
    """Fingerprint of the file, so later jobs can tell which data they used."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(df):
    """Return (errors, warnings) found when checking df against the contract."""
    errors, warnings = [], []
    expected = list(config.EXPECTED_COLUMNS)

    missing = [col for col in expected if col not in df.columns]
    if missing:
        errors.append(f"Missing expected columns: {missing}")

    unexpected = [col for col in df.columns if col not in expected]
    if unexpected:
        warnings.append(f"Unexpected columns (dropped during preparation): {unexpected}")

    if df.empty:
        errors.append("Dataset has no rows")

    for col in expected:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"Column '{col}' is not numeric (dtype {df[col].dtype})")

    if config.RAW_TARGET in df.columns:
        found = set(df[config.RAW_TARGET].dropna().unique().tolist())
        if not found <= config.VALID_TARGET_VALUES:
            errors.append(
                f"Target has values outside {sorted(config.VALID_TARGET_VALUES)}: {sorted(found)}"
            )
        elif len(found) < 2:
            errors.append(f"Target contains a single class only: {sorted(found)}")

    n_missing = int(df.isna().sum().sum())
    if n_missing:
        warnings.append(f"{n_missing} missing values (handled during preparation)")
    n_duplicates = int(df.duplicated().sum())
    if n_duplicates:
        warnings.append(f"{n_duplicates} duplicate rows (handled during preparation)")

    return errors, warnings


def print_summary(df):
    print(f"Rows: {len(df):,}    Columns: {df.shape[1]}")

    overview = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "unique": df.nunique(),
        }
    )
    print("\nColumn overview")
    print(overview.to_string())

    print("\nDescriptive statistics")
    print(df.describe().T.round(2).to_string())

    if config.RAW_TARGET in df.columns:
        counts = df[config.RAW_TARGET].value_counts().sort_index()
        balance = pd.DataFrame(
            {"rows": counts, "share_%": (counts / len(df) * 100).round(2)}
        )
        print(f"\nClass balance of '{config.RAW_TARGET}' (0 = normal, 1 = needs maintenance)")
        print(balance.to_string())


def main():
    path = config.RAW_DATA_PATH
    print("=" * 70)
    print(f"DATA REGISTRATION: {path.relative_to(config.PROJECT_ROOT)}")
    print("=" * 70)

    if not path.exists():
        print(f"VALIDATION FAILED: file not found at {path}")
        return 1

    df = pd.read_csv(path)
    errors, warnings = validate(df)

    expected = list(config.EXPECTED_COLUMNS)
    print("\nExpected-column check")
    for col in expected:
        status = "OK" if col in df.columns else "MISSING"
        dtype = str(df[col].dtype) if col in df.columns else "-"
        print(f"  [{status:^7}] {col:<18} {dtype}")

    print()
    print_summary(df)

    for message in warnings:
        print(f"\nWARNING: {message}")

    if errors:
        print("\nVALIDATION FAILED")
        for message in errors:
            print(f"  - {message}")
        return 1

    record = {
        "name": config.DATASET_NAME,
        "source": config.DATASET_SOURCE,
        "path": str(path.relative_to(config.PROJECT_ROOT)),
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
        "rows": int(len(df)),
        "columns": {col: str(df[col].dtype) for col in df.columns},
        "target": config.RAW_TARGET,
        "class_counts": {
            str(key): int(value)
            for key, value in df[config.RAW_TARGET].value_counts().sort_index().items()
        },
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "validation": "passed",
        "warnings": warnings,
    }

    # A file that is already registered with the same content keeps its record.
    previous = json.loads(config.REGISTRY_PATH.read_text()) if config.REGISTRY_PATH.exists() else {}
    unchanged = {key: value for key, value in previous.items() if key != "registered_at_utc"} == record
    record["registered_at_utc"] = (
        previous["registered_at_utc"] if unchanged else datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    config.REGISTRY_PATH.write_text(json.dumps(record, indent=2) + "\n")

    registry_file = config.REGISTRY_PATH.relative_to(config.PROJECT_ROOT)
    print("\nVALIDATION PASSED: all expected columns present with numeric types")
    if unchanged:
        print(f"'{record['name']}' is already registered in {registry_file} with this fingerprint; record unchanged")
    else:
        print(f"Registered '{record['name']}' in {registry_file}")
    print(f"SHA-256: {record['sha256']}")

    config.job_summary(
        "### Data registration\n"
        f"- File: `{record['path']}` ({record['rows']:,} rows, {len(record['columns'])} columns)\n"
        f"- Validation: **passed** (all {len(expected)} expected columns present and numeric)\n"
        f"- Registry: {'unchanged, same fingerprint' if unchanged else 'new record written'}\n"
        f"- SHA-256: `{record['sha256']}`"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
