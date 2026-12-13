"""Verify the published primary AUROC contrast independently of model fitting."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from nested import auc_statistic


def main():
    folder = Path(__file__).resolve().parent
    rows = pd.read_csv(folder / "pathvqa_predictions.csv", float_precision="round_trip")
    test = rows.loc[rows.split == "test"]
    groups = test.img_name.astype("category").cat.codes.to_numpy()
    count = test.img_name.nunique()
    labels = test.correct.to_numpy()
    scores = [test[name].to_numpy() for name in ("M1", "M2_mean")]
    assert len(test) == 6109 and count == 858
    assert set(test.img_name).isdisjoint(rows.loc[rows.split == "validation", "img_name"])
    baseline, extended = [roc_auc_score(labels, score) for score in scores]
    stat_base, stat_extended = [auc_statistic(labels, score) for score in scores]
    rng = np.random.default_rng(2026)
    draws = []
    for _ in range(5000):
        weights = np.bincount(rng.integers(count, size=count), minlength=count)[groups]
        draws.append(stat_extended(weights) - stat_base(weights))
    lower, upper = np.percentile(draws, [2.5, 97.5])
    expected = pd.read_csv(folder / "pathvqa_results.csv").set_index("model")
    observed = [baseline, extended, extended - baseline, lower, upper]
    reference = [expected.loc["M1", "AUROC"], *expected.loc[
        "M2_mean", ["AUROC", "difference_vs_M1", "lower", "upper"]].tolist()]
    np.testing.assert_allclose(observed, reference, rtol=0, atol=1e-7)
    print(f"{len(test)} QA, {count} images: M1={baseline:.6f}, M2={extended:.6f}, "
          f"delta={extended-baseline:+.6f}, 95% CI [{lower:+.6f}, {upper:+.6f}]")


if __name__ == "__main__":
    main()
