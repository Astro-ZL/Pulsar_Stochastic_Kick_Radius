"""Recalculate the R2 Table 1 and prior-sensitivity tables from saved draws."""
import argparse
from pathlib import Path

from archive_paths import run_dir
from r2_results import likelihood_rows, percentile_rows, posterior_records, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or run_dir("summaries")

    null_rows = []
    zeta_rows = []
    for record in posterior_records():
        rows = percentile_rows(record)
        if record["family"] == "null":
            null_rows.extend(rows)
        else:
            zeta_rows.extend(rows)
    radius_rows = [
        row for row in zeta_rows
        if row["parameter"] == "R_eff"
    ]

    write_csv(output / "null_model_parameter_summary.csv", null_rows)
    write_csv(output / "zeta_prior_parameter_summary.csv", zeta_rows)
    write_csv(output / "zeta_prior_radius_summary.csv", radius_rows)
    write_csv(output / "full_null_likelihood_bic_summary.csv", likelihood_rows())
    print(f"R2 numerical summaries written to {output}")


if __name__ == "__main__":
    main()
