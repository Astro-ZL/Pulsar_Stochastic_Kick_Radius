"""Verify complete R2 posterior files and the sampled likelihood comparison."""
from collections import Counter
import gzip
import hashlib
import json

import numpy as np

from archive_paths import ROOT
from r2_results import LIKELIHOODS, likelihood_rows, load_posterior, posterior_records


def digest(stream):
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        value.update(block)
    return value.hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify():
    records = posterior_records()
    counts = Counter(record["family"] for record in records)
    require(counts == {"null": 12, "zeta": 24}, f"Unexpected case counts: {counts}")
    require(len({record["posterior"] for record in records}) == 36, "Duplicate posterior path")
    null_cases = {
        (record["sample"], record["case"]) for record in records if record["family"] == "null"
    }
    cases = {f"{law}_{kind}" for law in ("lognormal", "gamma", "maxwell")
             for kind in ("fixed", "marginalized")}
    require(null_cases == {(sample, case) for sample in (47, 77) for case in cases},
            "Incomplete null model grid")
    maxwell_cases = {
        (record["upper"], record["case"]) for record in records
        if record["family"] == "zeta" and record["case"].startswith("maxwell_")
    }
    require(maxwell_cases == {
        (upper, case) for upper in (1, 2, 4, 10, 50, 100, 200, 500, 800, 1000)
        for case in ("maxwell_fixed", "maxwell_marginalized")
    }, "Incomplete Figure 4 grid")

    for record in records:
        path = ROOT / record["posterior"]
        label = record["posterior"]
        if path.suffix == ".gz":
            with path.open("rb") as stream:
                require(digest(stream) == record["compressed_sha256"], label + " compressed hash")
            with gzip.open(path, "rb") as stream:
                require(digest(stream) == record["uncompressed_sha256"], label + " raw hash")
        else:
            with path.open("rb") as stream:
                require(digest(stream) == record["uncompressed_sha256"], label + " raw hash")

        columns, samples = load_posterior(record)
        require(np.isfinite(samples).all(), label + " non-finite sample")
        observed = np.percentile(samples, [16, 50, 84], axis=0)
        expected = np.array([record["q16"], record["median"], record["q84"]])
        require(np.allclose(observed, expected, rtol=2e-12, atol=1e-12),
                label + " percentile mismatch")
        if "recorded_chains" in record:
            draws = record["steps"] - int(record["steps"] * record["burn_fraction"])
            require(samples.shape[0] == record["recorded_chains"] * draws,
                    label + " retained chain length")
        if record["family"] == "zeta":
            r = samples[:, columns.index("R_eff")]
            zeta = samples[:, columns.index("zeta")]
            require(r.min() >= .1 and r.max() <= 50, label + " radius prior")
            require(zeta.min() >= 0 and zeta.max() <= record["upper"], label + " zeta prior")
        else:
            require("zeta" not in columns and "R_eff" not in columns,
                    label + " contains kick-only parameters")
        if "script_path" in record:
            require((ROOT / record["script_path"]).is_file(), label + " missing producing script")
        for name, checksum in record.get("input_files", {}).items():
            with (ROOT / name).open("rb") as stream:
                require(digest(stream) == checksum, label + " input identity " + name)

    expected = {
        (row["sample"], row["case"]): row
        for row in json.loads(LIKELIHOODS.read_text())
    }
    rows = likelihood_rows()
    require(len(rows) == len(expected) == 12, "Incomplete likelihood comparison")
    for row in rows:
        ref = expected[(row["sample"], row["case"])]
        for key in ("logL_max_full", "logL_max_null", "delta_logL", "delta_BIC"):
            require(abs(row[key] - ref[key]) < 1e-10, f"Mismatch in {key}: {row['case']}")
        require(row["k_full"] - row["k_null"] == 4, "Unexpected parameter count")

    report = {
        "status": "PASS",
        "null_posteriors": counts["null"],
        "additional_zeta_posteriors": counts["zeta"] - 2,
        "baseline_zeta_posteriors": 2,
        "figure4_points": len(maxwell_cases),
        "likelihood_comparisons": len(rows),
        "interpretation": "File identity, sample counts and reproduction of numerical summaries; no new fits.",
    }
    return report


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
