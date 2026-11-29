"""Read the R2 posterior archive and reproduce its reported statistics."""
from pathlib import Path
import csv
import gzip
import json
import pickle

import numpy as np

from archive_paths import ROOT


POSTERIORS = ROOT / "provenance/r2_posterior_manifest.json"
LIKELIHOODS = ROOT / "provenance/r2_likelihood_manifest.json"


def posterior_records(include_baseline=True):
    manifest = json.loads(POSTERIORS.read_text())
    records = manifest["new_posteriors"]
    if include_baseline:
        return records + manifest["figure4_baselines"]
    return records


def load_posterior(record):
    path = ROOT / record["posterior"]
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        payload = pickle.load(stream)
    columns = list(payload["columns"])
    samples = np.asarray(payload["samples"])
    if columns != record["columns"] or list(samples.shape) != record["shape"]:
        raise ValueError(f"Posterior metadata mismatch: {path}")
    return columns, samples


def percentile_rows(record):
    columns, samples = load_posterior(record)
    percentiles = np.percentile(samples, [16, 50, 84], axis=0)
    base = {
        "sample": record["sample"],
        "case": record["case"],
        "zeta_upper": record.get("upper", ""),
        "n_samples": samples.shape[0],
        "posterior": record["posterior"],
    }
    return [
        dict(base, parameter=parameter,
             q16=float(q16), median=float(median), q84=float(q84),
             err_minus=float(median - q16), err_plus=float(q84 - median))
        for parameter, (q16, median, q84) in zip(columns, percentiles.T)
    ]


def maxwellian_radius_rows():
    records = [
        record for record in posterior_records()
        if record["family"] == "zeta" and record["case"].startswith("maxwell_")
    ]
    rows = []
    for record in sorted(records, key=lambda item: (item["upper"], item["case"])):
        columns, samples = load_posterior(record)
        q16, median, q84 = np.percentile(samples[:, columns.index("R_eff")], [16, 50, 84])
        rows.append({
            "sample": record["sample"], "case": record["case"],
            "zeta_upper": record["upper"], "n_samples": samples.shape[0],
            "q16": float(q16), "median": float(median), "q84": float(q84),
            "err_minus": float(median - q16), "err_plus": float(q84 - median),
            "posterior": record["posterior"],
        })
    return rows


def likelihood_rows():
    rows = []
    for record in json.loads(LIKELIHOODS.read_text()):
        maxima = {}
        dimensions = {}
        for model in ("full", "zero"):
            path = ROOT / record["results"] / f"dynesty_results_{model}.pkl"
            with path.open("rb") as stream:
                result = pickle.load(stream)
            maxima[model] = float(np.max(result.logl))
            dimensions[model] = int(np.asarray(result.samples).shape[1])
        delta = maxima["full"] - maxima["zero"]
        difference = dimensions["full"] - dimensions["zero"]
        rows.append({
            "sample": record["sample"], "case": record["case"],
            "results": record["results"],
            "k_full": dimensions["full"], "k_null": dimensions["zero"],
            "logL_max_full": maxima["full"], "logL_max_null": maxima["zero"],
            "delta_logL": delta,
            "delta_BIC": float(difference * np.log(record["sample"]) - 2 * delta),
        })
    return rows


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
