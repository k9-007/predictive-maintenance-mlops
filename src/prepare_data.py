"""Stage 2 - Data preparation.

Loads the registered CSV straight from data/, cleans it, removes columns that
are not part of the modelling schema, and writes stratified train and test
splits to artifacts/data_splits/. In the GitHub Actions workflow that folder
is uploaded as an artifact and downloaded by the model building job.

Usage:  python src/prepare_data.py
"""

import json
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

import config
from register_data import file_sha256


def clean(raw):
    """Return (clean dataframe, log of what each cleaning step removed)."""
    log = []

    def record(step, before_rows, after_rows, detail=""):
        log.append(
            {
                "step": step,
                "rows_before": int(before_rows),
                "rows_removed": int(before_rows - after_rows),
                "rows_after": int(after_rows),
                "detail": detail,
            }
        )

    df = raw.copy()

    # 1. Remove unnecessary columns: anything outside the registered schema
    #    (for example an exported index column) carries no sensor information.
    extra = [col for col in df.columns if col not in config.EXPECTED_COLUMNS]
    df = df[list(config.EXPECTED_COLUMNS)]
    record("Keep schema columns only", len(df), len(df), f"columns dropped: {extra or 'none'}")

    # 2. Consistent snake_case names so downstream code never depends on the
    #    mixed capitalisation and spaces of the raw header.
    df = df.rename(columns={raw_name: clean for raw_name, (clean, _) in config.EXPECTED_COLUMNS.items()})
    record("Standardise column names", len(df), len(df), "renamed to snake_case")

    # 3. Force numeric types; unparseable entries become missing and are removed.
    before = len(df)
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    record("Drop rows with missing or non-numeric values", before, len(df))

    # 4. Exact duplicates add no information and would leak between train and test.
    before = len(df)
    df = df.drop_duplicates()
    record("Drop exact duplicate rows", before, len(df))

    # 5. Rows whose target is not a valid class label cannot be used.
    before = len(df)
    df = df[df[config.TARGET].isin(config.VALID_TARGET_VALUES)]
    record("Drop rows with an invalid target", before, len(df))

    # 6. Readings outside the physically plausible range are sensor errors.
    before = len(df)
    details = []
    keep = pd.Series(True, index=df.index)
    for col, (low, high) in config.PLAUSIBLE_RANGES.items():
        bad = pd.Series(False, index=df.index)
        if low is not None:
            bad |= df[col] < low
        if high is not None:
            bad |= df[col] > high
        if bad.any():
            details.append(f"{col}: {int(bad.sum())}")
        keep &= ~bad
    df = df[keep]
    record("Drop physically implausible readings", before, len(df), "; ".join(details) or "none found")

    # 7. Constant columns cannot help a model, so they would be unnecessary.
    constant = [col for col in config.FEATURES if df[col].nunique() <= 1]
    df = df.drop(columns=constant)
    record("Drop constant feature columns", len(df), len(df), f"columns dropped: {constant or 'none'}")

    df[config.TARGET] = df[config.TARGET].astype(int)
    return df.reset_index(drop=True), log


def main():
    print("=" * 70)
    print("DATA PREPARATION")
    print("=" * 70)

    raw = pd.read_csv(config.RAW_DATA_PATH)
    print(f"Loaded {config.RAW_DATA_PATH.relative_to(config.PROJECT_ROOT)}: {raw.shape[0]:,} rows x {raw.shape[1]} columns")

    df, log = clean(raw)
    print("\nCleaning log")
    print(pd.DataFrame(log).to_string(index=False))
    print(f"\nClean dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")

    # Stratify so both splits keep the same share of engines needing maintenance.
    train, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET],
        random_state=config.RANDOM_STATE,
    )

    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(config.SPLITS_DIR / "train.csv", index=False)
    test.to_csv(config.SPLITS_DIR / "test.csv", index=False)

    summary = {
        # Fingerprint of the file the splits were made from, so the model
        # trained on them can be traced back to the exact data.
        "source_file": str(config.RAW_DATA_PATH.relative_to(config.PROJECT_ROOT)),
        "source_sha256": file_sha256(config.RAW_DATA_PATH),
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(df)),
        "features": [col for col in df.columns if col != config.TARGET],
        "target": config.TARGET,
        "test_size": config.TEST_SIZE,
        "random_state": config.RANDOM_STATE,
        "cleaning_log": log,
        "splits": {
            name: {
                "rows": int(len(part)),
                "maintenance_share": round(float(part[config.TARGET].mean()), 4),
            }
            for name, part in (("train", train), ("test", test))
        },
    }
    (config.SPLITS_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\nSplit summary (stratified on the target)")
    for name, info in summary["splits"].items():
        print(f"  {name:<5} {info['rows']:>6,} rows   needs-maintenance share = {info['maintenance_share']:.2%}")
    print(f"\nSaved train.csv, test.csv and split_summary.json to {config.SPLITS_DIR.relative_to(config.PROJECT_ROOT)}/")

    removed = summary["raw_rows"] - summary["clean_rows"]
    config.job_summary(
        "### Data preparation\n"
        f"- Rows loaded from `{summary['source_file']}`: {summary['raw_rows']:,}; removed by cleaning: {removed}\n"
        f"- Train: {summary['splits']['train']['rows']:,} rows; test: {summary['splits']['test']['rows']:,} rows "
        f"(stratified, {summary['splits']['train']['maintenance_share']:.1%} need maintenance in both)\n"
        "- Splits published as the workflow artifact `data-splits`"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
