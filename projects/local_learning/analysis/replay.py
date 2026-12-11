"""Recover the two MNIST accuracies and the paired terminal-probe comparisons."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from dendritic_modeling.training.node_perturbation import group_basis

PROJECT = Path(__file__).resolve().parents[1]
IMAGE_ARMS = ("neuron_shared", "exact_path")
PROBE_RULES = ("subtree", "cross_subtree")
DRAWS = (0, 4, 16)


def probe_basis(rule):
    """Pair terminals of the same neuron, with or without a shared parent."""
    if rule not in PROBE_RULES:
        raise ValueError(f"Unknown terminal-probe rule: {rule}")
    offset = int(rule == "cross_subtree")
    pairs = []
    for neuron in range(16):
        for first in range(offset, 8, 2):
            pairs.append([8 * neuron + first, 8 * neuron + (first + 1) % 8])
    return group_basis(pairs, 128, dtype=torch.float64)


def read_tables(path):
    manifest = json.loads((PROJECT / "reproducibility/sources.json").read_text())
    expected = manifest["members"]
    tables = {}
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError("Unexpected or missing files in the example data")
        for name, digest in expected.items():
            content = archive.read(name)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Source data checksum mismatch: {name}")
            tables[name] = list(csv.DictReader(io.StringIO(content.decode("utf-8"))))
    return tables


def mnist_means(rows):
    values = {arm: {} for arm in IMAGE_ARMS}
    for row in rows:
        seed, arm = int(row["seed"]), row["arm"]
        accuracy = float(row["accuracy_percent"])
        if arm not in values or seed in values[arm] or not 0 <= accuracy <= 100:
            raise ValueError("Invalid or duplicate MNIST measurement")
        values[arm][seed] = accuracy
    if any(set(by_seed) != set(range(50300, 50310)) for by_seed in values.values()):
        raise ValueError("MNIST requires the same ten evaluation seeds for both arms")
    return {
        arm: math.fsum(by_seed.values()) / len(by_seed)
        for arm, by_seed in values.items()
    }


def probe_contrasts(rows):
    values = {(draws, rule): {} for draws in DRAWS for rule in PROBE_RULES}
    for row in rows:
        if row["policy"] != "selected":
            continue
        group = (int(row["draws"]), row["rule"])
        seed, error = int(row["seed"]), float(row["test_nmse"])
        if (
            group not in values
            or seed in values[group]
            or not (math.isfinite(error) and error > 0)
        ):
            raise ValueError("Invalid or duplicate terminal-probe measurement")
        values[group][seed] = error
    seeds = sorted(values[(0, "subtree")])
    if len(seeds) != 20 or any(set(group) != set(seeds) for group in values.values()):
        raise ValueError("All terminal-probe conditions require the same twenty seeds")
    resamples = np.random.default_rng(20261118).integers(20, size=(10000, 20))
    summaries = {}
    for draws in DRAWS:
        sibling, cross = (
            np.log10([values[draws, rule][seed] for seed in seeds])
            for rule in PROBE_RULES
        )
        difference = cross - sibling
        lo, hi = 10 ** np.quantile(difference[resamples].mean(axis=1), [0.025, 0.975])
        summaries[draws] = {
            "n": len(seeds),
            "sibling": 10 ** sibling.mean(),
            "cross": 10 ** cross.mean(),
            "cross_over_sibling": 10 ** difference.mean(),
            "ci_low": lo,
            "ci_high": hi,
            "lower_sibling": int((difference > 0).sum()),
        }
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data",
        type=Path,
        nargs="?",
        default=PROJECT / "local-learning-example-data.zip",
    )
    tables = read_tables(parser.parse_args().data)
    means = mnist_means(tables["mnist_accuracy.csv"])
    for row in tables["mnist_reference.csv"]:
        arm = row["arm"]
        np.testing.assert_allclose(
            means[arm], float(row["mean_accuracy_percent"]), rtol=1e-12, atol=0
        )
        print(f"MNIST {arm:14s} {means[arm]:.3f}% mean test accuracy (10 paired seeds)")

    for rule in PROBE_RULES:
        basis = probe_basis(rule)
        torch.testing.assert_close(
            basis.T @ basis, torch.eye(basis.shape[1], dtype=basis.dtype)
        )
        print(
            f"{rule}: {basis.shape[1]} orthonormal two-terminal directions over {basis.shape[0]} terminals"
        )
    summaries = probe_contrasts(tables["paired_endpoints.csv"])
    for row in tables["paired_contrasts.csv"]:
        if row["policy"] != "selected":
            continue
        draws = int(row["draws"])
        result = summaries[draws]
        for key, value in result.items():
            np.testing.assert_allclose(value, float(row[key]), rtol=1e-12, atol=0)
        label = f"{draws} draws" if draws else "exact projection"
        print(
            f"{label}: cross-parent / sibling geometric-mean NMSE {result['cross_over_sibling']:.3f} "
            f"(95% paired interval {result['ci_low']:.3f} to {result['ci_high']:.3f}); "
            f"lower sibling error in {result['lower_sibling']}/{result['n']} seeds"
        )


if __name__ == "__main__":
    main()
