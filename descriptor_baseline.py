"""Compare fixed image descriptors with the saved CNN. All output is aggregate."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import benchmark
import cohort
import model
import verify


def descriptors(pixels, rows):
    images = pixels[[row["index"] for row in rows], 0].astype(np.float64)
    patches = images.reshape(len(images), 4, 16, 4, 16)
    return np.concatenate([stat(patches, axis=(2, 4)).reshape(len(images), 16)
                           for stat in (np.mean, np.std)], axis=1)


def fit(pixels, rows):
    if {r["partition"] for r in rows} != {"train"}:
        raise ValueError("fit requires only training slices")
    counts = Counter(r["pid"] for r in rows)
    w = torch.tensor([1 / counts[r["pid"]] / len(counts) for r in rows], dtype=torch.float64)
    x = torch.from_numpy(descriptors(pixels, rows))
    mean = w @ x
    scale = (w @ (x - mean).square()).sqrt()
    scale[scale < 1e-12] = 1.0
    z = (x - mean) / scale
    y = torch.tensor([r["label"] for r in rows])
    weights = torch.zeros((32, 3), dtype=torch.float64, requires_grad=True)
    intercept = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, intercept], max_iter=100, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        value = w @ F.cross_entropy(z @ weights + intercept, y, reduction="none") + 0.005 * weights.square().sum()
        value.backward()
        return value

    optimizer.step(loss)
    return mean, scale, weights.detach(), intercept.detach()


def compare(root, kind):
    torch.set_num_threads(cohort.CONFIG["threads"])
    rows = benchmark.frozen(root, kind)
    pixels = np.load(root / "prepared/pixels.npy", mmap_mode="r", allow_pickle=False)
    mean, scale, weights, intercept = fit(pixels, [r for r in rows if r["partition"] == "train"])
    verify.verify_run(root)
    test = [r for r in rows if r["partition"] == "test"]
    z = (torch.from_numpy(descriptors(pixels, test)) - mean) / scale
    by_pid = {r["pid"]: r for r in model.aggregate(test, (z @ weights + intercept).softmax(1).numpy())}
    saved = cohort.read(root / "tested/predictions.json")
    if {r["pid"] for r in saved} != set(by_pid):
        raise ValueError("test patient sets differ")
    paired = []
    for cnn in saved:
        linear = by_pid[cnn["pid"]]
        if (cnn["truth"], cnn["n_slices"]) != (linear["truth"], linear["n_slices"]):
            raise ValueError("paired labels or slice counts differ")
        paired.append(dict(truth=cnn["truth"], cnn=cnn["cnn"], baseline=linear["cnn"]))
    audit = cohort.read(root / "prepared/audit.json")
    archived = cohort.read(root / "tested/results.json")
    result = model.report(paired, archived["excluded_known_patients"])
    interval = result["balanced_accuracy_ci95"]
    return {"cohort": kind, "patients_scored": len(paired), "eligible_patients": audit["included_patients"],
            "classes": cohort.CONFIG["classes"], "descriptor": result["baseline"], "cnn": result["cnn"],
            "cnn_minus_descriptor": result["cnn"]["balanced_accuracy"] - result["baseline"]["balanced_accuracy"],
            "paired_difference_ci95": interval["cnn_minus_baseline"] if interval else None,
            "descriptor_ci95": interval["baseline"] if interval else None,
            "cnn_ci95": interval["cnn"] if interval else None,
            "bootstrap_replicates": cohort.CONFIG["bootstrap_replicates"], "bootstrap_seed": cohort.CONFIG["bootstrap_seed"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort_dir", type=Path)
    parser.add_argument("--cohort", choices=["mri", "synthetic"], required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.cohort_dir, args.cohort), indent=2))
