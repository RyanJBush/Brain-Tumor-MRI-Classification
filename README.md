# Brain Tumor MRI Classification: Retrospective Benchmark

**Retrospective benchmark complete.** On the frozen internal test split of 46 recorded patients, the compact CNN achieved **68.98% patient-level balanced accuracy** versus **33.33%** for the training-majority baseline. The paired difference was **35.65 percentage points** (95% patient-bootstrap interval 22.22 to 48.38). This comparison applies to the recorded split of Jun Cheng’s Figshare v8 dataset.

| Held-out patient metric | Majority baseline | CNN |
|---|---:|---:|
| Balanced accuracy | 33.33% | 68.98% |
| Macro F1 | 0.1875 | 0.6781 |
| Correct patients | 18 / 46 | 31 / 46 |

All six release files passed checksum verification. The audit retained 3,064 slices from 233 recorded patients. It found zero missing IDs, conflicting patient labels, exact duplicate images or excluded patients. The grouped split contained 141 training, 46 tuning and 46 test patients. Both methods scored every test patient. Recall was lowest for glioma (11/18) and highest for pituitary tumor (10/12). External and prospective evaluation remain outside scope.

The offline demo uses 34 generated groups to exercise the same pipeline. See the [aggregate report](RESULTS.md) for both cohorts, confusion matrices, uncertainty, and verification evidence.

## Fixed image-descriptor comparison

A second baseline uses the mean and standard deviation of each of 16 patches per image. A three-class logistic regression was fit on the training patients, weighting each patient equally. It uses the same patient-level probability averaging and grouped test split as the CNN. The fitting and comparison rules were frozen before scoring this baseline. The original CNN result was already public. [Comparison protocol](descriptor-protocol.json)

| Held-out measure | Descriptors | CNN |
|---|---:|---:|
| Patient balanced accuracy | 81.71% | 68.98% |
| Meningioma recall | 13/16 | 10/16 |
| Glioma recall | 13/18 | 11/18 |
| Pituitary tumor recall | 11/12 | 10/12 |

On these 46 patients, descriptors led the CNN by 12.73 percentage points. The paired 95% patient-bootstrap interval for that advantage was 3.94 to 24.07 points. A separate scikit-learn refit reproduced both confusion matrices and the interval endpoints. The comparison is specific to this retrospective dataset and split. [Aggregate results](descriptor-results.json)

After running the retrospective experiment below, run `python descriptor_baseline.py data/mri --cohort mri`. After the synthetic demo, `python descriptor_baseline.py data/synthetic --cohort synthetic` exercises the comparison with generated inputs.

## Run the synthetic demo

From this project directory in PowerShell, use the existing project interpreter:

```powershell
.\.venv\Scripts\python.exe benchmark.py demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe benchmark.py verify --cohort synthetic
```

For a fresh copy, create an environment with CPython 3.13 and install the CPU build. Setup needs package access or a pre-populated wheel cache. Once installed, the demo and tests run offline.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe benchmark.py demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On Linux use `python3.13 -m venv .venv` and `.venv/bin/python` for the remaining commands. The workflow in `.github/workflows/synthetic.yml` exercises these entry points with generated data. [Synthetic benchmark workflow](https://github.com/RyanJBush/Brain-Tumor-MRI-Classification/actions/workflows/synthetic.yml).

## Run the retrospective experiment

Run these from the project directory with the same interpreter. The first step downloads roughly 839 MiB. Alternatively, place the six original files, with their Figshare filenames, directly in `data/raw/` and start with `prepare`.

```powershell
.\.venv\Scripts\python.exe benchmark.py fetch
.\.venv\Scripts\python.exe benchmark.py prepare --cohort mri
.\.venv\Scripts\python.exe benchmark.py train --cohort mri
.\.venv\Scripts\python.exe benchmark.py test --cohort mri
.\.venv\Scripts\python.exe benchmark.py verify --cohort mri
```

After acquisition, `benchmark.py run --cohort mri` runs preparation through verification. Both `fetch` and `prepare` verify all six files against the pinned publisher size and MD5. The reader checks the README's schema and the exact inventory of numbered .mat members, then reads each original from its ZIP. The publisher's cross-validation file is checksum-verified and unused in this newly defined split. The command stops on incomplete or mismatched inputs.

## Dataset card

Jun Cheng's **brain tumor dataset**, Figshare version 8, is licensed CC BY 4.0. The publisher's 2024 README describes contrast-enhanced T1 MRI from two hospitals in China, acquired September 2005 through October 2010. It describes a 512 × 512 acquisition matrix, 6 mm slices and 1 mm gaps. The audit measures the shape of each available array independently. The release defines these three reference labels:

| MATLAB label | Category | Publisher-reported slices |
|---:|---|---:|
| 1 | Meningioma | 708 |
| 2 | Glioma | 1,426 |
| 3 | Pituitary tumor | 930 |

The reference for scoring is the recorded dataset label. Its clinical correctness is not independently adjudicated here. `cjdata.PID` is the publisher's patient ID. Grouping assumes it is stable within the release. Demographics, recruitment representativeness, site-specific performance, and identity linkage outside the release have not been established in this project.

Credit: Cheng, Jun. *brain tumor dataset*. Figshare, version 8. Pixel transformations in this project are described below. [Versioned DOI](https://doi.org/10.6084/m9.figshare.1512427.v8) · [Versioned metadata and checksums](https://api.figshare.com/v2/articles/1512427/versions/8) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Audit and partitions

1. Decode the MATLAB character vector as strict UTF-16. Preserve case and leading zeros. Remove surrounding space and trailing NUL padding. Accept one documented numeric label and a finite real 2D image with both dimensions at least two. Read the HDF5 image axes in MATLAB order.
2. Count missing/invalid IDs as unidentified **records**. Their distinct patient count cannot be determined. Quarantine the entire known patient group if any of its records has an invalid field or if its reference labels disagree.
3. Hash the original shape and a canonical numeric representation of the pixels before resizing. Drop all identified groups sharing an exact image across IDs, including collisions with an unidentified record. Keep one copy of repeated pixels within an eligible group. Near-duplicates are outside this audit.
4. Within each class, sort eligible IDs by SHA-256 of the fixed split seed and ID. Assign about 20% each to test and tuning and the remainder to training, with at least one patient per class in each partition. Freeze the sorted assignment and the per-image keys locally. Check patient disjointness and exact duplicates before training, then independently replay assignments during verification.

## Model card

**Inputs.** Only `cjdata.image` enters the classifier. Each slice uses its own min and max and is resized to 64 × 64 with bilinear antialiasing. Constant slices map to zeros. No population-level preprocessing is fitted. No crops, tumor masks, contours, filenames, identifiers, or acquisition fields enter the network. Direct resizing can distort non-square slices and discard small structures.

**Training and selection.** A three-convolution, 6,011-parameter PyTorch CNN receives single-channel tensors. Each epoch draws four slices with replacement from every training patient and shuffles the draws. This gives every training patient equal loss exposure. Adam uses learning rate 0.002 and batch size 32. The CPU protocol specifies 12 epochs for MRI and four for the demo. Select the earliest checkpoint attaining the highest tuning-patient balanced accuracy. The baseline always predicts the most frequent class among distinct training patients.

**Scoring.** Average the three-class softmax vectors over each patient's retained slices. Take the largest mean, choosing the smallest class index on ties. The saved table contains both methods' outputs for exactly the same held-out IDs. The primary metric is mean per-class recall (balanced accuracy). Secondary outputs include macro F1, per-class recall/support and a confusion matrix with reference classes in rows. Flag a class if its recall is at least 0.20 below the best class. All thresholds, seeds, and decision rules are in [protocol.json](protocol.json).

**Uncertainty.** When each test class contains at least five recorded patients, compute 2,000 stratified patient bootstrap replicates, seed 22043. Both methods use the same patient draws. Report percentile 95% intervals for each balanced accuracy and the paired difference. These intervals condition on this trained checkpoint, split, and class counts. They do not estimate variation across training seeds, sites, or future cohorts.

**Intended use and limits.** This is a closed-set retrospective comparison among patients already represented by one of the three labels. It has no healthy or other-tumor category. It has no external, clinical, or prospective validation, calibrated diagnostic confidence, patient-facing inference interface, or deployment. The reporting structure follows CLAIM's study-design, data, partitioning, evaluation, and limitations guidance. [CLAIM 2024](https://rsna.github.io/claim/checklist.html).

## Local evidence and reproducibility

| Location under `data/<cohort>/` | Stored evidence |
|---|---|
| `prepared/` | Audit totals, local exclusions, protocol, split manifest, preprocessed pixels, source and artifact hashes |
| `trained/` | CPU environment, training baseline, tuning history, selected epoch, model weights, preparation fingerprint |
| `tested/` | Local one-row-per-patient predictions, aggregate results, training fingerprint |

The entire `data/` tree and virtual environment are gitignored. Only aggregate results belong in portfolio material. Each completed stage is saved by directory rename. Retrying matching commands reuses frozen results, and changed inputs or code fail verification. Use a fresh project copy for a new experiment to preserve old evidence. A verifier implemented separately from the model reads the saved patient table, checks the manifest, recomputes the metrics and eligible intervals, and validates the result against the saved report.

[Aggregate evidence and outstanding criteria](RESULTS.md) · [Release file pins](release.py)
