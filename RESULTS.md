# Aggregate results and verification

## MRI cohort

**Internal retrospective test complete.** All six files matched the publisher’s pinned byte counts and MD5 checksums. The audit read all 3,064 original MAT images and retained all 233 recorded patients. There were zero unidentified or invalid records, inconsistent patient labels, exact duplicates, excluded slices or excluded patients. Actual array dimensions were 512 × 512 for 3,049 slices and 256 × 256 for 15. The independent verifier replayed patient assignments and confirmed exact-image and patient separation across partitions.

| MRI partition | Patients | Slices | Meningioma patients | Glioma patients | Pituitary tumor patients |
|---|---:|---:|---:|---:|---:|
| Training | 141 | 1,849 | 50 | 53 | 38 |
| Tuning | 46 | 566 | 16 | 18 | 12 |
| Internal test | 46 | 649 | 16 | 18 | 12 |
| Total | 233 | 3,064 | 82 | 89 | 62 |

Glioma was the training-patient majority (53/141). Epoch 11 of 12 had the highest tuning balanced accuracy (86.34%). The selected checkpoint and the baseline each scored the same 46 test patients. Zero test patients went unscored.

| Patient-level test metric | Majority baseline | CNN |
|---|---:|---:|
| Balanced accuracy | 33.33% | 68.98% |
| 95% bootstrap interval for balanced accuracy | 33.33–33.33% | 55.56–81.71% |
| Macro F1 | 0.1875 | 0.6781 |
| Correct patients | 18 / 46 | 31 / 46 |

**Paired balanced-accuracy difference:** +35.65 percentage points (95% interval +22.22 to +48.38). The analysis used 2,000 patient bootstrap samples with replacement within reference class, retaining class sizes and pairing both predictions on each draw (seed 22043). The constant glioma prediction yields class recalls of 0, 1, and 0 on every stratified resample. These intervals describe uncertainty conditional on this split and fitted model.

**Patient confusion matrices and recall.** Rows give the reference category. Each triple counts predictions in the order meningioma, glioma, pituitary tumor.

| Reference class | Support | Baseline row | CNN row | Baseline recall | CNN recall |
|---|---:|---|---|---:|---:|
| Meningioma | 16 | 0, 16, 0 | 10, 2, 4 | 0.0% | 62.5% |
| Glioma | 18 | 0, 18, 0 | 6, 11, 1 | 100.0% | 61.1% |
| Pituitary tumor | 12 | 0, 12, 0 | 1, 1, 10 | 0.0% | 83.3% |

The CNN identified 20 of the 28 meningioma and pituitary tumor patients whom the baseline missed, while missing seven glioma patients the baseline classified correctly. Six gliomas were classified as meningioma, the largest single error category. Meningioma and glioma recall were both at least 20 percentage points below pituitary tumor recall, meeting the predefined flag. The small class supports and single internal split limit generalization. External and clinical performance remain unmeasured.

**Reproducibility.** Frozen MRI manifest SHA-256: `324f9e73c7e342df1170d767c142c201514dbd87a5025fc70491bcf825faf359`. The independent verifier reproduced both methods’ metrics, confusion matrices, and paired intervals from local patient predictions. The recorded PowerShell run took 23.877 s for file acquisition and checksum verification, followed by 25.957 s for the benchmark including final verification (command timings exclude Python imports).

A fresh read of all four official archives reproduced the frozen manifest, preprocessed pixel cache, audit summary and exclusion log byte for byte. Verified slice totals were 708 meningioma, 1,426 glioma and 930 pituitary tumor.

## Synthetic CPU run

The generator places a bright rectangle at one of three locations in a noisy 35 × 43 array. These locations provide an intentionally simple class signal. The three output indices mirror the release's label order for testing only.

| Partition | Recorded fixture groups | Slices | Class supports 1 / 2 / 3 |
|---|---:|---:|---|
| Training | 20 | 59 | 6 / 8 / 6 |
| Tuning | 7 | 19 | 2 / 3 / 2 |
| Internal test | 7 | 21 | 2 / 3 / 2 |
| Total | 34 | 99 | 10 / 14 / 10 |

The audit found zero unidentified records, invalid records, inconsistent groups, exact duplicates, or excluded groups. All seven test groups received one prediction from each method. Selected epoch 4 of 4. Tuning balanced accuracy was 1/3 for epochs 1–3 and 1 for epoch 4. The training majority was class 2.

| Measure | Majority baseline | CNN |
|---|---:|---:|
| Balanced accuracy | 0.3333 | 1.0000 |
| Macro F1 | 0.2000 | 1.0000 |
| Recall, class 1 (n = 2) | 0 / 2 | 2 / 2 |
| Recall, class 2 (n = 3) | 3 / 3 | 3 / 3 |
| Recall, class 3 (n = 2) | 0 / 2 | 2 / 2 |

**Confusion matrices.** Each cell is a count of fixture groups. Both matrices use predicted class order 1, 2, 3.

| Reference class | Baseline row | CNN row |
|---|---|---|
| 1 | 0, 2, 0 | 2, 0, 0 |
| 2 | 0, 3, 0 | 0, 3, 0 |
| 3 | 0, 2, 0 | 0, 0, 2 |

The majority baseline missed all four minority-class groups. The CNN made no fixture errors. With only two or three test groups per class, intervals are suppressed by the frozen minimum-support rule. A separate generated cohort of 75 groups exercises interval calculation and independent replay.

## Verification and runtime

Local checks used Windows 11 x64, Python 3.13.7, PyTorch 2.14.1+cpu, NumPy 2.5.4, h5py 3.15.1 with HDF5 1.14.6, and two PyTorch CPU threads. The machine exposed 24 logical CPUs. Initial free disk space was about 344 GiB. No CUDA device was available to this build.

- 22 local tests passed. Fixtures cover MATLAB-style group layout, character decoding, original image orientation, invalid fields, quarantine and duplicate policy, partition integrity, stateless preprocessing, patient-balanced baseline, probability averaging, tie rules, known-answer metrics, and bootstrap intervals.
- Negative controls altered a saved prediction, omitted a scored ID, and changed macro F1. The verifier rejected each even after the deliberately modified file's local checksum was updated.
- The independent calculation from saved predictions matched both confusion matrices, all per-class values, both primary scores and macro F1 values. The verifier replayed class-stratified patient assignment and checked pixel hashes against duplicate membership in the manifest.
- Recorded synthetic split manifest SHA-256 on the tested Windows setup: `91c4bd66945bae0edd652a638ada304043d1703354c65101d14562ddbb3c4260`. The hash covers the serialized manifest, including its line endings.
- First fresh CPU smoke run: 2.271 s excluding Python imports. Fresh run with the final verifier: 1.667 s on this machine. Repeat verification from disk succeeded.
- **Sizing estimate only.** A train-and-tune timing rehearsal used random 64 × 64 arrays, 140 training groups, 46 tuning groups, and 13 slices per group. Two epochs took 0.227 s and 0.099 s. Scaling those measurements to 12 epochs suggests roughly 1.2–2.8 s for the model loop on that assumed mix. Download, archive decompression, audit, resizing, process startup and final verification are additional. Observed timings for the MRI run appear above.

The local tests and synthetic demo run without medical data. The GitHub Actions workflow is present. [Synthetic benchmark workflow](https://github.com/RyanJBush/Brain-Tumor-MRI-Classification/actions/workflows/synthetic.yml). External validation remains outside scope. The initial setup reused system PyTorch and NumPy and installed the official h5py wheel in a project virtual environment. Installation from empty internet-backed package indexes was not verified here.

## Budget and completion

| Milestone | Planned effort | Delivery |
|---|---:|---|
| Preflight and protocol | 2 h | Publisher documentation checked and protocol recorded |
| Ingestion and split audit | 2 h | Original MAT files audited and grouped split verified |
| Baseline and CNN | 3 h | CPU smoke run completed and MRI checkpoint selected on tuning patients |
| Evaluation and verification | 3 h | MRI patient scores and uncertainty independently reproduced; negative controls passed |
| Documentation and demo | 2 h | Reproduction commands, cards, aggregate report, synthetic CI workflow |

**Estimated MVP effort: 12 hours. Total cap: 30 hours.** Observed software runtimes are given above. The initial implementation session took approximately 26 minutes through synthetic packaging, including source-access waits. Active labor was not separately measured.

The local retrospective MVP acceptance criteria are complete. Images, patient identifiers, predictions, and weights are kept locally.
