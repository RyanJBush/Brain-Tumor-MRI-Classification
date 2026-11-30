import contextlib
import copy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import benchmark
import cohort
import model
import release
import synthetic
import verify


def local_temp():
    directory = benchmark.DATA / "test-temp"
    directory.mkdir(parents=True, exist_ok=True)
    return TemporaryDirectory(dir=directory)


class Ingestion(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(15,dtype=np.int16).reshape(3,5)

    def test_matlab_char_and_orientation(self):
        p,y,image,errors = cohort.parse(synthetic.fixture("00é7 ",2,self.image))
        self.assertEqual((p,y,errors),("00é7",1,[]))
        np.testing.assert_array_equal(image,self.image)

    def test_invalid_ids(self):
        for invalid in (np.array([1.3]),np.array([[65,66],[67,68]]),np.array([0]),
                        np.array([-1]),np.array([0xd800]),np.array([65,0,66])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                cohort.decode_id(invalid)

    def test_missing_id_and_fractional_or_unknown_label(self):
        for label in (0,4,1.5,np.nan):
            p,y,_,errors=cohort.parse(synthetic.fixture(None,label,self.image))
            self.assertIsNone(p)
            self.assertIsNone(y)
            self.assertEqual(set(errors),{"invalid_id","invalid_label"})

    def test_invalid_images_preserve_identifiable_group(self):
        for image in ([1,2],np.full((3,5),np.inf),np.ones((1,3)),np.ones((2,3,4))):
            p,_,a,errors=cohort.parse(synthetic.fixture("p",1,image))
            self.assertEqual((p,a,errors),("p",None,["invalid_image"]))
        self.assertIn("unreadable_record",cohort.parse(io.BytesIO(b"invalid"))[-1])

    def test_features_independent_of_mask_and_id(self):
        a=cohort.parse(synthetic.fixture("p1",1,self.image,mask=0))[2]
        b=cohort.parse(synthetic.fixture("p2",2,self.image,mask=5))[2]
        np.testing.assert_array_equal(cohort.preprocess(a),cohort.preprocess(b))

    def test_preprocessing_has_no_fit_boundary_leak(self):
        before=cohort.preprocess(self.image)
        cohort.preprocess(self.image*1000)
        np.testing.assert_array_equal(before,cohort.preprocess(self.image))
        self.assertEqual(before.shape,(1,64,64))
        self.assertTrue(0<=before.min()<=before.max()<=1)
        self.assertEqual(float(cohort.preprocess(np.ones((4,4))).sum()),0)

    def test_exact_duplicates_are_storage_independent(self):
        self.assertEqual(cohort.image_key(self.image),cohort.image_key(self.image.astype(">f8")))
        self.assertNotEqual(cohort.image_key(self.image),cohort.image_key(self.image.T))

    def test_exclusions_and_duplicate_groups(self):
        sources=list(synthetic.records())
        def add(pid,label,n):
            sources.append((f"extra{len(sources)}",synthetic.fixture(pid,label,self.image+n)))
        add("a",1,1000)
        add("b",2,1000)
        add("a",1,2000)
        add("conflict",1,3000)
        add("conflict",2,4000)
        add("bad",4,5000)
        add("bad",1,6000)
        add(None,2,7000)
        add("linked",2,7000)
        add("kept",2,8000)
        add("kept",2,8000)
        with local_temp() as tmp:
            stats=cohort.audit(sources,Path(tmp))
            rows=cohort.read(Path(tmp)/"manifest.json")
        self.assertEqual(stats["excluded_known_patients"],5)
        self.assertEqual(stats["unidentified_records"],1)
        self.assertEqual(stats["inconsistent_patients"],1)
        self.assertEqual(stats["duplicate_image_keys"],3)
        self.assertEqual(stats["cross_id_image_keys"],2)
        self.assertEqual(stats["included_slices"],100)
        self.assertEqual(sum(r["pid"]=="kept" for r in rows),1)
        self.assertFalse({r["pid"] for r in rows}&{"a","b","conflict","bad","linked"})
        verify.verify_manifest(rows)

    def test_unresolved_cohort_fails_with_counts(self):
        with local_temp() as tmp, self.assertRaisesRegex(ValueError,"unidentified records=1"):
            cohort.audit([("x",synthetic.fixture(None,1,self.image))],Path(tmp))

    def test_checksum_and_inventory_gate(self):
        with local_temp() as tmp:
            f=Path(tmp)/"raw.zip"
            with ZipFile(f,"w") as z:
                z.writestr("1.mat",b"x")
                z.writestr("__MACOSX/._1.mat",b"ignore")
            size=f.stat().st_size
            release.check(f,size,release.digest(f,"md5"))
            with self.assertRaises(ValueError):
                release.check(f,size,"0"*32)
            with patch.object(release,"FILES",[(),(),(f.name,)]):
                it=release.records(Path(tmp))
                self.assertEqual(next(it)[0],"1.mat")
                with self.assertRaisesRegex(ValueError,"inventory"):
                    next(it)

class Scoring(unittest.TestCase):
    def test_patient_mean_probabilities_not_slice_votes(self):
        rows=[dict(pid="p",label=1)]*3
        pred=model.aggregate(rows,[[.51,.49,0],[.51,.49,0],[.01,.99,0]])[0]
        self.assertEqual((pred["cnn"],pred["n_slices"]),(1,3))
        self.assertEqual(model.aggregate(rows[:1],[[.5,.5,0]])[0]["cnn"],0)

    def test_majority_counts_patients(self):
        rows=[dict(pid="many",index=0,label=0)]*9
        rows.extend(dict(pid=p,index=i+1,label=1) for i,p in enumerate(("one","two")))
        self.assertEqual(model.majority(rows),1)

    def test_hand_checked_predictions(self):
        result=model.scores([0,0,1,2,2,2],[0,1,1,1,2,2])
        self.assertEqual(result["confusion"],[[1,1,0],[0,1,0],[0,1,2]])
        self.assertEqual(result["support"],[2,1,3])
        self.assertAlmostEqual(result["balanced_accuracy"],13/18)
        self.assertAlmostEqual(result["macro_f1"],(2/3+1/2+4/5)/3)

    def test_bootstrap_paired_and_min_support(self):
        rows=[dict(truth=i,cnn=i,baseline=1) for i in range(3) for _ in range(5)]
        result=model.report(rows,0)
        np.testing.assert_allclose(result["balanced_accuracy_ci95"]["cnn_minus_baseline"],[2/3,2/3])
        self.assertIsNone(model.report(rows[:-1],0)["balanced_accuracy_ci95"])

    def test_training_rejects_test_rows(self):
        with self.assertRaisesRegex(ValueError,"designated partitions"):
            model.train(None,[{"partition":"test"}],[{"partition":"tune"}],1,None)

class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=local_temp()
        cls.base=Path(cls.folder.name)
        cls.root=cls.base/"synthetic"
        with contextlib.redirect_stdout(io.StringIO()):
            cls.result=benchmark.run("demo","synthetic",cls.base)
        cls.rows=cohort.read(cls.root/"prepared"/"manifest.json")

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_offline_demo_and_reentry(self):
        self.assertEqual(self.result["scored"],7)
        before=release.digest(self.root/"trained"/"checkpoint.pt")
        with contextlib.redirect_stdout(io.StringIO()):
            replay=benchmark.run("demo","synthetic",self.base)
        self.assertEqual(before,release.digest(self.root/"trained"/"checkpoint.pt"))
        self.assertEqual(replay,self.result)

    def test_seeded_partition_independent_of_input_order(self):
        people={r["pid"]:r["label"] for r in self.rows}
        self.assertEqual(cohort.split_for(people),cohort.split_for(dict(reversed(people.items()))))

    def test_patient_overlap_detected(self):
        rows=copy.deepcopy(self.rows)
        rows[1]["partition"]="tune" if rows[0]["partition"]!="tune" else "train"
        with self.assertRaisesRegex(ValueError,"Patient crosses"):
            verify.verify_manifest(rows)

    def test_cross_partition_duplicate_detected(self):
        rows=copy.deepcopy(self.rows)
        next(r for r in rows if r["partition"]!=rows[0]["partition"])["key"]=rows[0]["key"]
        with self.assertRaisesRegex(ValueError,"Duplicate image"):
            verify.verify_manifest(rows)

    def test_patient_cohort_and_metric_tampering(self):
        tested=self.root/"tested"
        for filename,action,message in (
            ("predictions.json",lambda x:x.pop(),"Scored cohort"),
            ("predictions.json",lambda x:x[0].update(baseline=2),"Prediction mismatch"),
            ("results.json",lambda x:x["cnn"].update(macro_f1=-1),"metric mismatch")):
            path=tested/filename
            lockpath=tested/"lock.json"
            original,lock_original=path.read_bytes(),lockpath.read_bytes()
            try:
                value=cohort.read(path)
                action(value)
                cohort.write(path,value)
                with self.assertRaisesRegex(ValueError,"Fingerprint"):
                    verify.verify_run(self.root)
                lock=cohort.read(lockpath)
                lock["files"][filename]=release.digest(path)
                cohort.write(lockpath,lock)
                with self.assertRaisesRegex(ValueError,message):
                    verify.verify_run(self.root)
            finally:
                path.write_bytes(original)
                lockpath.write_bytes(lock_original)

    def test_mri_path_requires_six_official_files(self):
        with self.assertRaisesRegex(ValueError,"official file"):
            benchmark.run("run","mri",self.base)
        self.assertFalse((self.base/"mri"/"trained").exists())

    def test_independent_interval_replay_on_larger_fixture(self):
        # Random pixels and 25 groups per class exercise nontrivial uncertainty.
        rng = np.random.default_rng(22100)
        sources = (
            (f"{p}.mat", synthetic.fixture(f"interval-{p}", p % 3 + 1,
                                          rng.integers(0, 256, (24, 29), dtype=np.uint16)))
            for p in range(75)
        )
        with local_temp() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp) / "synthetic"
            benchmark.prepare(root, "synthetic", sources)
            benchmark.train(root, "synthetic")
            benchmark.test(root, "synthetic")
            result = verify.verify_run(root)
        self.assertEqual(result["scored"], 15)
        self.assertEqual(set(result["balanced_accuracy_ci95"]), {"baseline", "cnn", "cnn_minus_baseline"})
