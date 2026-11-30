"""Recompute from saved evidence. No imports from the CNN or its metrics implementation."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import numpy as np
from cohort import read, CONFIG, SPLITS
from release import digest

def require(condition, message):
    if not condition:
        raise ValueError(message)

def verify_manifest(rows):
    people, hashes, files = {}, {}, set()
    for i,r in enumerate(rows):
        p, k, split, label = r["pid"],r["key"],r["partition"],r["label"]
        require(bool(p) and label in (0,1,2) and split in SPLITS and r["index"]==i, "Invalid manifest row")
        require(people.setdefault(p,(split,label))==(split,label),"Patient crosses partitions or labels")
        require(k not in hashes,"Duplicate image in frozen manifest")
        require(r["file"] not in files,"Repeated source file")
        hashes[k]=split
        files.add(r["file"])
    # Replay stratification independently; compare every patient assignment.
    for k in range(3):
        ids = sorted((p for p in people if people[p][1]==k),
                     key=lambda p:sha256((str(CONFIG["split_seed"])+"|"+p).encode()).digest())
        n=max(1,round(CONFIG["holdout_fraction_each"]*len(ids)))
        require(len(ids)>2*n,"Missing partition support")
        for p, s in zip(ids, ["test"]*n+["tune"]*n+["train"]*(len(ids)-2*n),strict=True):
            require(people[p][0]==s,"Split replay mismatch")
    return people

def check_files(directory, hashes):
    for name, expected in hashes.items():
        require(digest(directory / name)==expected, f"Fingerprint mismatch: {name}")

def compare(actual,expected):
    if isinstance(expected,dict):
        require(actual.keys()==expected.keys(),"Report field mismatch")
        for k in expected:
            compare(actual[k],expected[k])
    elif isinstance(expected,list):
        require(len(actual)==len(expected),"Report length mismatch")
        for a,b in zip(actual,expected):
            compare(a,b)
    elif isinstance(expected,float):
        require(isclose(actual,expected,abs_tol=1e-12),"Report metric mismatch")
    else:
        require(actual==expected,"Report value mismatch")

def verify_run(root):
    prep, trained, tested = [root / s for s in ("prepared","trained","tested")]
    freeze, selection, seal = [read(p / "lock.json") for p in (prep,trained,tested)]
    check_files(prep,freeze["files"])
    check_files(trained,selection["files"])
    check_files(tested,seal["files"])
    require(selection["freeze"]==digest(prep/"lock.json") and seal["training"]==digest(trained/"lock.json"),
            "Run lineage mismatch")
    check_files(Path(__file__).parent,freeze["code"])
    rows = read(prep/"manifest.json")
    people = verify_manifest(rows)
    history = read(trained/"selection.json")
    require(history["selected_epoch"]==max(history["history"],key=lambda h:h["tune_balanced_accuracy"])["epoch"],
            "Selected epoch mismatch")
    counts = Counter(y for s,y in people.values() if s=="train")
    baseline = max(range(3),key=lambda k:counts[k])
    require(history["baseline"]==baseline,"Baseline selection mismatch")
    pred = read(tested/"predictions.json")
    expected = {p for p in people if people[p][0]=="test"}
    require(len(pred)==len(expected) and {r["pid"] for r in pred}==expected,"Scored cohort mismatch")
    n_slices = Counter(r["pid"] for r in rows)
    for r in pred:
        probs=r["mean"]
        require(len(probs)==3 and all(isfinite(x) and 0<=x<=1 for x in probs) and isclose(sum(probs),1,abs_tol=1e-6),
                "Invalid saved probabilities")
        require(r["cnn"]==probs.index(max(probs)) and r["baseline"]==baseline and
                r["truth"]==people[r["pid"]][1] and r["n_slices"]==n_slices[r["pid"]],"Prediction mismatch")
    actual = read(tested/"results.json")
    for method in ("baseline","cnn"):
        table=[[sum(r["truth"]==i and r[method]==j for r in pred) for j in range(3)] for i in range(3)]
        support=[sum(row) for row in table]
        recall=[table[i][i]/support[i] for i in range(3)]
        f1=[2*table[i][i]/(support[i]+sum(row[i] for row in table)) for i in range(3)]
        compare(actual[method],dict(confusion=table,support=support,recall=recall,balanced_accuracy=mean(recall),macro_f1=mean(f1)))
    audit=read(prep/"audit.json")
    require(len(people)==audit["included_patients"] and len(rows)==audit["included_slices"],
            "Manifest and inclusion totals disagree")
    for split in SPLITS:
        counts=[sum(value==(split,i) for value in people.values()) for i in range(3)]
        compare(audit["partitions"][split],dict(patients=sum(counts),class_patients=counts,
                slices=sum(r["partition"]==split for r in rows)))
    require(actual["scored"]==len(expected) and actual["unscored_test_patients"]==0 and
            actual["excluded_known_patients"]==audit["excluded_known_patients"],"Patient count mismatch")
    recall=actual["cnn"]["recall"]
    compare(actual["lower_recall_classes"],[CONFIG["classes"][i] for i in range(3)
            if max(recall)-recall[i]>=CONFIG["material_recall_gap"]-1e-12])
    strata=[[r for r in pred if r["truth"]==i] for i in range(3)]
    intervals=None
    if min(map(len,strata))>=CONFIG["min_per_class_for_ci"]:
        rng=np.random.default_rng(CONFIG["bootstrap_seed"])
        pairs=[]
        for _ in range(CONFIG["bootstrap_replicates"]):
            indices=[rng.integers(len(s),size=len(s)) for s in strata]
            pairs.append([mean(mean(int(s[j][method]==s[j]["truth"]) for j in ix)
                               for s,ix in zip(strata,indices)) for method in ("baseline","cnn")])
        b,c=np.asarray(pairs).T
        intervals={k:np.percentile(v,[2.5,97.5]).tolist() for k,v in
                   (("baseline",b),("cnn",c),("cnn_minus_baseline",c-b))}
    compare(actual["balanced_accuracy_ci95"],intervals)
    return actual
