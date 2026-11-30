"""Local retrospective benchmark. Run from this source directory."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np
import torch

import cohort
import model
import release
import synthetic
import verify

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CODE = ("benchmark.py","release.py","cohort.py","model.py","verify.py","synthetic.py","protocol.json")

def hashes(root, names):
    return {name:release.digest(root/name) for name in names}

@contextmanager
def stage(path):
    """Rename a complete directory into place; never overwrite frozen evidence."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        candidate=Path(temp)/"stage"
        candidate.mkdir()
        yield candidate
        candidate.rename(path)

def environment():
    return dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,
                torch=str(torch.__version__),h5py=h5py.__version__,hdf5=h5py.version.hdf5_version,
                threads=cohort.CONFIG["threads"],device="cpu",deterministic=True)

def prepare(root, kind, sources):
    path=root/"prepared"
    if path.exists():
        frozen(root,kind)
        return
    with stage(path) as out:
        summary=cohort.audit(sources,out)
        verify.verify_manifest(cohort.read(out/"manifest.json"))
        cohort.write(out/"protocol.json",cohort.CONFIG)
        cohort.write(out/"lock.json",dict(cohort=kind,source=release.DOI if kind=="mri" else "seeded geometric patterns",
             code=hashes(HERE,CODE),files=hashes(out,("manifest.json","protocol.json","pixels.npy","audit.json","issues.json"))))
    print(f"Prepared {kind}: {summary['included_patients']} groups, {summary['included_slices']} slices.")

def frozen(root,kind):
    path=root/"prepared"
    lock=cohort.read(path/"lock.json")
    verify.require(lock["cohort"]==kind,"Cohort mismatch")
    verify.check_files(HERE,lock["code"])
    verify.check_files(path,lock["files"])
    rows=cohort.read(path/"manifest.json")
    verify.verify_manifest(rows)
    return rows

def train(root,kind):
    rows=frozen(root,kind)
    path=root/"trained"
    seal=release.digest(root/"prepared"/"lock.json")
    if path.exists():
        existing=cohort.read(path/"lock.json")
        verify.require(existing["freeze"]==seal,"Stale training stage")
        verify.check_files(path,existing["files"])
        return
    train_rows=[r for r in rows if r["partition"]=="train"]
    tune_rows=[r for r in rows if r["partition"]=="tune"]
    pixels=np.load(root/"prepared"/"pixels.npy",mmap_mode="r",allow_pickle=False)
    with stage(path) as out:
        info=model.train(pixels,train_rows,tune_rows,cohort.CONFIG[kind+"_epochs"],out/"checkpoint.pt")
        cohort.write(out/"selection.json",info)
        cohort.write(out/"environment.json",environment())
        cohort.write(out/"lock.json",dict(freeze=seal,files=hashes(out,("checkpoint.pt","selection.json","environment.json"))))

def test(root,kind):
    rows=frozen(root,kind)
    prep, trained, path=root/"prepared",root/"trained",root/"tested"
    lock=cohort.read(trained/"lock.json")
    verify.require(lock["freeze"]==release.digest(prep/"lock.json"),"Stale checkpoint")
    verify.check_files(trained,lock["files"])
    if path.exists():
        verify.verify_run(root)
        return
    net=model.cnn()
    net.load_state_dict(torch.load(trained/"checkpoint.pt",map_location="cpu",weights_only=True))
    test_rows=[r for r in rows if r["partition"]=="test"]
    pixels=np.load(prep/"pixels.npy",mmap_mode="r",allow_pickle=False)
    pred=model.predict(net,pixels,test_rows)
    verify.require({r["pid"] for r in pred}=={r["pid"] for r in test_rows},"Missing scored patient")
    baseline=cohort.read(trained/"selection.json")["baseline"]
    for r in pred:
        r["baseline"]=baseline
    summary=model.report(pred,cohort.read(prep/"audit.json")["excluded_known_patients"])
    with stage(path) as out:
        cohort.write(out/"predictions.json",pred)
        cohort.write(out/"results.json",summary)
        cohort.write(out/"lock.json",dict(training=release.digest(trained/"lock.json"),
                                     files=hashes(out,("predictions.json","results.json"))))

def run(action,kind,base=DATA):
    torch.set_num_threads(cohort.CONFIG["threads"])
    torch.use_deterministic_algorithms(True)
    root=base/kind
    if action=="fetch":
        release.obtain(base/"raw",download=True)
        print("All six version 8 files verified.")
        return
    if action in ("prepare","run","demo"):
        if kind=="mri":
            release.obtain(base/"raw")
            sources=release.records(base/"raw")
        else:
            sources=synthetic.records()
        prepare(root,kind,sources)
    if action in ("train","run","demo"):
        train(root,kind)
    if action in ("test","run","demo"):
        test(root,kind)
    if action in ("verify","test","run","demo"):
        result=verify.verify_run(root)
        print(json.dumps({"cohort":kind,"verified":True,**result},indent=2))
        return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("demo","fetch","prepare","train","test","verify","run"))
    parser.add_argument("--cohort",choices=("synthetic","mri"))
    args=parser.parse_args()
    kind=args.cohort or ("synthetic" if args.action=="demo" else "mri")
    if (args.action=="demo" and kind!="synthetic") or (args.action=="fetch" and kind!="mri"):
        parser.error("demo requires synthetic; fetch requires mri")
    start=perf_counter()
    try:
        run(args.action,kind)
    except (ValueError,OSError,KeyError) as exc:
        parser.exit(1,f"{args.action} blocked: {exc}\n")
    print(f"{args.action} elapsed (excluding imports): {perf_counter()-start:.3f} s")

if __name__=="__main__":
    main()
