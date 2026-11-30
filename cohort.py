"""Audit original pixels before transforming them. All row-level files are local."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn.functional import interpolate

CONFIG = json.loads(Path(__file__).with_name("protocol.json").read_text())
SPLITS = ("train", "tune", "test")

def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def decode_id(raw):
    a = np.asarray(raw)
    if a.dtype.kind not in "iu" or a.ndim not in (1, 2) or (a.ndim == 2 and min(a.shape) != 1):
        raise ValueError("invalid_id")
    if a.size == 0 or np.any(a < 0) or np.any(a > 65535):
        raise ValueError("invalid_id")
    try:
        value = a.astype("<u2").tobytes().decode("utf-16-le").rstrip("\x00 ").lstrip(" ")
    except UnicodeError as exc:
        raise ValueError("invalid_id") from exc
    if not value or not value.isprintable():
        raise ValueError("invalid_id")
    return value

def parse(source):
    """Recover the ID independently so invalid image/label quarantines its whole group."""
    pid, label, image, errors = None, None, None, []
    try:
        with h5py.File(source, "r") as handle:
            g = handle["cjdata"]
            try:
                pid = decode_id(g["PID"][()])
            except (ValueError, KeyError):
                errors.append("invalid_id")
            try:
                value = np.asarray(g["label"][()])
                if value.size != 1 or value.dtype.kind not in "iuf" or value.item() not in (1, 2, 3):
                    raise ValueError
                label = int(value.item()) - 1
            except (ValueError, KeyError):
                errors.append("invalid_label")
            try:
                a = np.asarray(g["image"][()]).T
                if a.ndim != 2 or min(a.shape) < 2 or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
                    raise ValueError
                image = a
            except (ValueError, KeyError):
                errors.append("invalid_image")
    except (OSError, KeyError, TypeError):
        errors.append("unreadable_record")
    return pid, label, image, errors

def image_key(image):
    # Shape + canonical float64 values make integer/float storage and endian order irrelevant.
    a = image.astype("<f8", order="C")
    a[a == 0] = 0
    return hashlib.sha256(np.asarray(a.shape, dtype="<u8").tobytes() + a.tobytes()).hexdigest()

def preprocess(image):
    # No fitted parameters. Each image's own extrema are its only normalization inputs.
    a = np.asarray(image, dtype=np.float64)
    span = float(a.max() - a.min())
    a = (a - a.min()) / span if span else np.zeros_like(a)
    tensor = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    return interpolate(tensor, (CONFIG["size"],) * 2, mode="bilinear",
                       align_corners=False, antialias=True)[0].numpy()

def split_for(patients):
    result = {}
    for label in range(3):
        ids = [p for p in patients if patients[p] == label]
        ids.sort(key=lambda p: hashlib.sha256(f"{CONFIG['split_seed']}|{p}".encode()).digest())
        n = max(1, round(CONFIG["holdout_fraction_each"] * len(ids)))
        if len(ids) <= 2 * n:
            raise ValueError(f"Too few eligible patients for class {label + 1}")
        for i, p in enumerate(ids):
            result[p] = "test" if i < n else "tune" if i < 2*n else "train"
    return result

def audit(sources, destination):
    labels, owners, problems = defaultdict(set), defaultdict(set), defaultdict(set)
    images, rows, issues = {}, [], []
    unknown, shapes = 0, Counter()
    for name, source in sources:
        pid, label, image, errors = parse(source)
        key = None
        if image is not None:
            key = image_key(image)
            shapes[str(tuple(image.shape))] += 1
            owners[key].add(pid)
            if pid and label is not None and key not in images:
                images[key] = preprocess(image)
        if pid is None:
            unknown += 1
        else:
            labels[pid]
            if label is not None:
                labels[pid].add(label)
            problems[pid].update(errors)
        if errors:
            issues.append(dict(file=name, pid=pid, reasons=errors))
        rows.append(dict(file=name, pid=pid, label=label, key=key))
    for p, values in labels.items():
        if len(values) != 1:
            problems[p].add("unresolved_label")
    for people in owners.values():
        if len(people) > 1:
            for p in people - {None}:
                problems[p].add("shared_image")
    eligible = {p: next(iter(values)) for p, values in labels.items() if not problems[p]}
    # Write audit counts even when no three-way stratification can be formed.
    try:
        assignments = split_for(eligible)
    except ValueError as exc:
        raise ValueError(f"{exc}; records={len(rows)}, recorded IDs={len(labels)}, "
                         f"unidentified records={unknown}, excluded known IDs={len(labels)-len(eligible)}, "
                         f"eligible per class={[sum(y==k for y in eligible.values()) for k in range(3)]}") from exc
    seen, manifest, pixels = set(), [], []
    for row in rows:
        p, k = row["pid"], row["key"]
        if p in eligible and k not in seen:
            seen.add(k)
            manifest.append({**row, "partition": assignments[p], "index": len(pixels)})
            pixels.append(images[k])
    keys = Counter(r["key"] for r in rows if r["key"] is not None)
    summary = dict(records=len(rows), recorded_patients=len(labels), unidentified_records=unknown,
                   invalid_records=len(issues), inconsistent_patients=sum(len(x)>1 for x in labels.values()),
                   duplicate_image_keys=sum(v>1 for v in keys.values()),
                   cross_id_image_keys=sum(len(v)>1 for v in owners.values()),
                   excluded_known_patients=len(labels)-len(eligible), included_patients=len(eligible),
                   included_slices=len(pixels), excluded_or_collapsed_slices=len(rows)-len(pixels),
                   original_shapes=dict(shapes), partitions={})
    for split in SPLITS:
        subset = [p for p in eligible if assignments[p] == split]
        summary["partitions"][split] = dict(patients=len(subset),
            slices=sum(r["partition"]==split for r in manifest),
            class_patients=[sum(eligible[p]==k for p in subset) for k in range(3)])
    write(destination / "manifest.json", manifest)
    write(destination / "audit.json", summary)
    write(destination / "issues.json", {"records":issues,"patients":{p:sorted(v) for p,v in problems.items() if v}})
    np.save(destination / "pixels.npy", np.stack(pixels), allow_pickle=False)
    return summary
