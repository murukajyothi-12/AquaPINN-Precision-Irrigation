AquaPINN - Stage 1: Data Collection and Validation
Project: Precision Irrigation & Evapotranspiration Forecaster
Using Physics-Informed Neural Networks

This script implements the Stage 1 scope described in the project presentation:
- Load weather, soil, crop and field input records from CSV
- Validate required columns, dates, numeric types, missing values and ranges
- Preserve data provenance labels: MEASURED, FORECASTED, ESTIMATED, SIMULATED
- Save validated records and a text validation report

IMPORTANT:
This is a complete Stage 1 implementation, NOT the complete end-to-end AquaPINN
platform. ET0/ETc calculations, the soil-water ODE, PINN training, forecasting,
irrigation recommendations, API, database and frontend are later modules.
No real sensor values are invented or silently filled.
"""

from pathlib import Path
from datetime import datetime
import argparse
import sys
import pandas as pd


PROJECT_NAME = "AquaPINN"
REQUIRED_COLUMNS = [
    "date",
    "temperature_c",
    "relative_humidity_pct",
    "rainfall_mm",
    "wind_speed_m_s",
    "solar_radiation_mj_m2_day",
    "soil_moisture_m3_m3",
    "crop_type",
    "soil_type",
    "root_depth_mm",
    "irrigation_mm",
    "data_source",
]

NUMERIC_RULES = {
    "temperature_c": (-10.0, 60.0),
    "relative_humidity_pct": (0.0, 100.0),
    "rainfall_mm": (0.0, 1000.0),
    "wind_speed_m_s": (0.0, 75.0),
    "solar_radiation_mj_m2_day": (0.0, 45.0),
    "soil_moisture_m3_m3": (0.0, 1.0),
    "root_depth_mm": (1.0, 3000.0),
    "irrigation_mm": (0.0, 500.0),
}

ALLOWED_DATA_SOURCES = {
    "MEASURED",
    "FORECASTED",
    "ESTIMATED",
    "SIMULATED",
}

ALLOWED_SOIL_TYPES = {
    "sand", "loamy_sand", "sandy_loam", "loam",
    "silt_loam", "silt", "silty_clay_loam",
    "clay_loam", "sandy_clay", "silty_clay", "clay",
}


def create_demo_csv(path: Path) -> None:
    """
    Create a small, clearly labelled demonstration CSV.
    These are illustrative demo records, not real weather or sensor readings.
    """
    demo = pd.DataFrame([
        {
            "date": "2026-01-01",
            "temperature_c": 28.0,
            "relative_humidity_pct": 65.0,
            "rainfall_mm": 2.0,
            "wind_speed_m_s": 2.1,
            "solar_radiation_mj_m2_day": 18.0,
            "soil_moisture_m3_m3": 0.24,
            "crop_type": "maize",
            "soil_type": "loam",
            "root_depth_mm": 600,
            "irrigation_mm": 0.0,
            "data_source": "SIMULATED",
        },
        {
            "date": "2026-01-02",
            "temperature_c": 29.0,
            "relative_humidity_pct": 62.0,
            "rainfall_mm": 0.0,
            "wind_speed_m_s": 2.4,
            "solar_radiation_mj_m2_day": 19.0,
            "soil_moisture_m3_m3": 0.23,
            "crop_type": "maize",
            "soil_type": "loam",
            "root_depth_mm": 600,
            "irrigation_mm": 3.0,
            "data_source": "SIMULATED",
        },
        {
            "date": "2026-01-03",
            "temperature_c": 30.0,
            "relative_humidity_pct": 60.0,
            "rainfall_mm": 1.0,
            "wind_speed_m_s": 2.0,
            "solar_radiation_mj_m2_day": 20.0,
            "soil_moisture_m3_m3": 0.25,
            "crop_type": "maize",
            "soil_type": "loam",
            "root_depth_mm": 600,
            "irrigation_mm": 0.0,
            "data_source": "SIMULATED",
        },
    ])
    demo.to_csv(path, index=False)
    print(f"Demo CSV created: {path}")
    print("NOTICE: All rows are labelled SIMULATED; they are not real measurements.")


def validate_dataset(input_path: Path, output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"Input CSV not found: {input_path}")
        print("Creating a clearly labelled demo CSV so you can test the program.")
        create_demo_csv(input_path)

    try:
        df = pd.read_csv(input_path)
    except Exception as exc:
        print(f"Could not read CSV: {exc}")
        return 2

    issues = []
    warnings = []

    # 1. Required column validation
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    extra_columns = [c for c in df.columns if c not in REQUIRED_COLUMNS]

    if missing_columns:
        issues.append("MISSING COLUMNS: " + ", ".join(missing_columns))
    if extra_columns:
        warnings.append("EXTRA COLUMNS (not used in Stage 1): " + ", ".join(extra_columns))

    if missing_columns:
        report = build_report(
            input_path, df, issues, warnings, valid_rows=0,
            invalid_rows=len(df), status="FAILED"
        )
        report_path = output_dir / "validation_report.txt"
        report_path.write_text(report, encoding="utf-8")
        print(report)
        print(f"Report saved to: {report_path}")
        return 1

    # Work on a copy; preserve original input file.
    checked = df.copy()

    # 2. Date validation
    parsed_dates = pd.to_datetime(checked["date"], errors="coerce")
    bad_dates = parsed_dates.isna()
    if bad_dates.any():
        issues.append(
            f"INVALID DATE: {int(bad_dates.sum())} row(s) have an unreadable date. "
            "Use YYYY-MM-DD format."
        )
    checked["date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    # 3. Numeric type, missing value and physical-range checks
    for column, (minimum, maximum) in NUMERIC_RULES.items():
        original_nonempty = checked[column].notna()
        converted = pd.to_numeric(checked[column], errors="coerce")

        invalid_type = original_nonempty & converted.isna()
        if invalid_type.any():
            issues.append(
                f"INVALID DATA TYPE: {column} contains "
                f"{int(invalid_type.sum())} non-numeric value(s)."
            )

        missing = converted.isna()
        if missing.any():
            warnings.append(
                f"MISSING VALUES: {column} has {int(missing.sum())} missing/invalid value(s). "
                "They were not filled automatically."
            )

        out_of_range = converted.notna() & (
            (converted < minimum) | (converted > maximum)
        )
        if out_of_range.any():
            issues.append(
                f"OUT-OF-RANGE VALUES: {column} has {int(out_of_range.sum())} "
                f"value(s) outside the configured check range [{minimum}, {maximum}]. "
                "Review the values and confirm units."
            )

        checked[column] = converted

    # 4. Text field checks
    for column in ["crop_type", "soil_type", "data_source"]:
        blank = checked[column].isna() | checked[column].astype(str).str.strip().eq("")
        if blank.any():
            issues.append(f"MISSING TEXT: {column} has {int(blank.sum())} blank value(s).")

    checked["crop_type"] = checked["crop_type"].astype(str).str.strip().str.lower()
    checked["soil_type"] = checked["soil_type"].astype(str).str.strip().str.lower()
    checked["data_source"] = checked["data_source"].astype(str).str.strip().str.upper()

    unknown_sources = sorted(set(checked["data_source"]) - ALLOWED_DATA_SOURCES)
    if unknown_sources:
        issues.append(
            "INVALID DATA SOURCE LABEL(S): " + ", ".join(unknown_sources) +
            ". Allowed labels: " + ", ".join(sorted(ALLOWED_DATA_SOURCES))
        )

    unknown_soils = sorted(set(checked["soil_type"]) - ALLOWED_SOIL_TYPES)
    if unknown_soils:
        warnings.append(
            "SOIL TYPE REVIEW: Unrecognised soil label(s): " +
            ", ".join(unknown_soils) +
            ". Check spelling and use a recognised soil profile name."
        )

    # 5. Duplicate date check
    duplicate_dates = checked["date"].notna() & checked["date"].duplicated(keep=False)
    if duplicate_dates.any():
        warnings.append(
            f"DUPLICATE DATES: {int(duplicate_dates.sum())} row(s) share a date. "
            "Check whether multiple fields or records are intended."
        )

    # 6. Row-level validity: rows with missing required values or invalid dates
    required_values_present = checked[REQUIRED_COLUMNS].notna().all(axis=1)
    date_valid = parsed_dates.notna()
    row_valid = required_values_present & date_valid

    # Mark rows with numeric values outside configured ranges as invalid.
    for column, (minimum, maximum) in NUMERIC_RULES.items():
        row_valid &= checked[column].between(minimum, maximum, inclusive="both")

    row_valid &= checked["data_source"].isin(ALLOWED_DATA_SOURCES)

    valid_data = checked.loc[row_valid].copy()
    invalid_data = checked.loc[~row_valid].copy()

    valid_path = output_dir / "validated_data.csv"
    invalid_path = output_dir / "rows_requiring_review.csv"
    report_path = output_dir / "validation_report.txt"

    valid_data.to_csv(valid_path, index=False)
    invalid_data.to_csv(invalid_path, index=False)

    status = "PASSED" if len(issues) == 0 and len(invalid_data) == 0 else "REVIEW REQUIRED"
    report = build_report(
        input_path=input_path,
        df=df,
        issues=issues,
        warnings=warnings,
        valid_rows=len(valid_data),
        invalid_rows=len(invalid_data),
        status=status,
    )
    report_path.write_text(report, encoding="utf-8")

    print("\n" + report)
    print(f"Validated data saved to: {valid_path}")
    print(f"Rows requiring review saved to: {invalid_path}")
    print(f"Validation report saved to: {report_path}")

    return 0 if len(issues) == 0 and len(invalid_data) == 0 else 1


def build_report(input_path, df, issues, warnings, valid_rows, invalid_rows, status):
    lines = [
        "=" * 64,
        "AquaPINN - STAGE 1 DATA VALIDATION REPORT",
        "Precision Irrigation & Evapotranspiration Forecaster",
        "=" * 64,
        f"Input file       : {input_path}",
        f"Validation time  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total rows       : {len(df)}",
        f"Valid rows       : {valid_rows}",
        f"Rows to review   : {invalid_rows}",
        f"Overall status   : {status}",
        "",
        "ERRORS / ISSUES",
        "-" * 64,
    ]

    if issues:
        lines.extend(f"- {item}" for item in issues)
    else:
        lines.append("- No blocking validation issues found.")

    lines.extend(["", "WARNINGS", "-" * 64])
    if warnings:
        lines.extend(f"- {item}" for item in warnings)
    else:
        lines.append("- No warnings.")

    lines.extend([
        "",
        "DATA PROVENANCE",
        "-" * 64,
        "Every row must identify its origin as one of:",
        "MEASURED, FORECASTED, ESTIMATED, or SIMULATED.",
        "Missing real-world sensor values are not automatically replaced.",
        "",
        "UNIT CHECKS USED",
        "-" * 64,
        "temperature_c                 : degrees Celsius",
        "relative_humidity_pct         : percent (0-100)",
        "rainfall_mm                   : millimetres per day",
        "wind_speed_m_s                : metres per second",
        "solar_radiation_mj_m2_day     : megajoules per square metre per day",
        "soil_moisture_m3_m3           : volumetric fraction (0-1)",
        "root_depth_mm                 : millimetres",
        "irrigation_mm                 : millimetres per day",
        "",
        "NOTE",
        "-" * 64,
        "Configured ranges are screening checks, not universal agronomic limits.",
        "Confirm local crop, soil, sensor and weather units before scientific use.",
        "This report covers Stage 1 validation only; it does not claim that the",
        "ET model, PINN, forecast or irrigation recommendation has been completed.",
        "=" * 64,
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="AquaPINN Stage 1 - CSV input data validation"
    )
    parser.add_argument(
        "--input",
        default="aquapinn_input.csv",
        help="Path to input CSV (default: aquapinn_input.csv)",
    )
    parser.add_argument(
        "--output-dir",
        default="aquapinn_output",
        help="Folder for validated CSV files and report",
    )
    args = parser.parse_args()

    exit_code = validate_dataset(Path(args.input), Path(args.output_dir))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
