# EviHGT

[中文指南](README.zh-CN.md) · [Held-out results](#held-out-results) · [Figures](docs/manuscript_figures.md) · [Installation](#installation) · [Run the full model](#run-the-full-model) · [Run the paper experiments](#run-the-paper-experiments) · [View the results](#view-the-results) · [Development results](#development-results) · [Cold-disease results](#cold-disease-results)

EviHGT is an evidence-aware heterogeneous graph Transformer for drug repurposing. For a given disease, it ranks drugs separately for therapeutic support (Support) and recorded contraindications (Contra). Support covers indications citing DrugCentral directly or reaching at least phase II, including investigational uses. Graph messages and path steps retrieve properties and provenance through the same fact identifier, so selected paths can be traced to their source records.

<a id="held-out-results"></a>

## Results on held-out pairs

Each R0 fold excludes its evaluation pairs from training and inner development. Pairs may recur across folds. The sealed final set remained unused. We average over eligible folds within disease, then over 1,905 Support or 215 Contra diseases. In Table 1, Δ is EviHGT minus the comparator in average precision (AP) percentage points. The 95% intervals use 10,000 paired disease bootstrap draws with models and candidates fixed.

| Method | Support AP | Δ Support [95% CI] | Contra AP | Δ Contra [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| EviHGT | 0.8395 | — | 0.8796 | — |
| HGT-D1 | 0.8074 | +3.21 [2.49, 3.94] | 0.8633 | +1.62 [−0.68, 3.99] |
| PairMLP-D1 | 0.7830 | +5.65 [4.87, 6.44] | 0.8511 | +2.85 [0.15, 5.49] |
| HGTDR (per task) | **0.8734** | −3.39 [−4.20, −2.61] | **0.9185** | −3.90 [−6.07, −1.72] |
| Popularity | 0.7526 | +8.69 [7.83, 9.52] | 0.8962 | −1.66 [−4.36, 1.09] |

EviHGT gained **3.21 and 5.65 Support AP points** over HGT-D1 and PairMLP-D1, respectively. All three models used the same endpoint features (SideInfo and frozen D1 vectors), sampling schedule, pairwise loss and number of updates. The Contra interval against HGT-D1 included zero. All methods used scheduled endpoints. Task-specific HGTDR models used a different objective and update budget and achieved the highest AP on both tasks.

<img src="docs/figures/paper/Figure3-en.svg" alt="Figure 3. Held-out AP differences and paired intervals across candidate restrictions" width="100%">

[Protocol and ablations](experiments/paper/) · [Metrics by panel](experiments/paper/rankings.csv) · [Paired intervals](experiments/paper/paired_AP.csv) · [Data and method references](experiments/paper/README.md#sources)

Run the commands below from the repository root. By default, `main.py` prepares the raw databases, trains FULL for three cycles on one fold (R0F1), evaluates both development outputs and exports rankings, path explanations and an HTML report.

## Installation

Install Git and Python 3.11 or later, then create a virtual environment:

```sh
git clone https://github.com/YiwenPang/EviHGT.git
cd EviHGT
python -m venv .venv
```

Activate it in Windows PowerShell 7:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux, use:

```sh
. .venv/bin/activate
```

For an NVIDIA GPU with a driver compatible with CUDA 12.8, install the CUDA build and workflow dependencies:

```sh
python -m pip install --upgrade pip
python -m pip install "torch>=2.7,<2.14" --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-preprocess.txt
python check_environment.py --device cuda
```

Use the [official PyTorch installer](https://pytorch.org/get-started/locally/) to select another build for your platform and driver. The default run uses CUDA with BF16; the environment check must report `READY`. The observed package versions are recorded in [requirements-observed.txt](requirements-observed.txt).

`requirements-preprocess.txt` includes XML parsing, RDKit and the frozen encoder libraries as well as training dependencies. An existing portable corpus needs `requirements.txt`. For a CPU-only installation, replace the PyTorch install command with:

```sh
python -m pip install "torch==2.13.0" --index-url https://download.pytorch.org/whl/cpu
```

Check that environment with `python check_environment.py --device cpu`.

## Download and place the four source files

| File | Download and preparation |
| --- | --- |
| `nodes.parquet` | Download the aggregate file from [OptimusKG release 2.0](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/IYNGEV&version=2.0). |
| `edges.parquet` | Download the aggregate file from the same release. Select the two aggregate files rather than the per-type files under `nodes/` and `edges/`. |
| `drugbank_all_full_database.xml` | Obtain **All drugs / full database XML** through your authorized [DrugBank account](https://go.drugbank.com/releases/latest). Extract the archive and rename the full XML to this filename. The parser requires root attribute `version="5.1"`. |
| `drugbank.xsd` | Save the linked **Schema Definition** from the same DrugBank release as this filename. |

Place the files at these paths:

```text
data/
├── drugbank_all_full_database.xml
├── drugbank.xsd
└── cache/optimuskg/doi_10_7910_DVN_IYNGEV/2.0/recovery/aggregate/
    ├── nodes.parquet
    └── edges.parquet
```

The study's local DrugBank XML records `version="5.1"` and `exported-on="2026-04-23"`; the header does not identify its patch release. Keep your export's release information and checksums. As checked on 26 November 2026, DrugBank's public page reports a pause in academic downloads. Use an existing authorized full export or obtain access through the provider; the repository does not distribute DrugBank records. [Download details and direct OptimusKG links](docs/data.md#download-and-place-the-source-databases)

Check the filenames, OptimusKG hashes and DrugBank XML/XSD headers:

```sh
python check_data.py
```

The check reads the source files without changing them. Keep raw and derived data in the Git-ignored `data/` directory. Missing pinned [Open Targets](https://doi.org/10.1093/nar/gkae1128) 25.06 and ChemBERTa/BioBERT files are downloaded into `data/cache/` during preparation. Database parsing and encoder inference run locally.

<a id="try-the-public-checks"></a>

## Optional CPU smoke test

```sh
python main.py --smoke
```

This runs the FULL model for three optimizer updates on a tiny synthetic corpus, then produces development metrics, rankings, path explanations and an HTML report under `outputs/smoke/`. It uses CPU and needs neither the four databases nor network access. Its output is marked `SYNTHETIC_TEST_ONLY`; it checks the software workflow, not reconstruction of the original databases or biomedical performance. You can run it before downloading data.

## Tests

The matched controls and tests use PyG 2.8.0.post1, which calls `torch.jit.script` during import. This API was absent in the PyTorch 2.16.0 test environment. CPU tests use PyTorch 2.13.0 and the research workstation used 2.13.0+cu132. For other CUDA builds, install a driver-compatible PyTorch build before installing the test or comparison dependencies.

The smoke command above checks the main workflow. For the complete software test suite, install the test dependencies and run:

```sh
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

The resource cache test creates a hard link. Use a temporary directory on a filesystem that supports hard links, such as NTFS on Windows. If the checkout is on exFAT, keep the default system temporary directory on NTFS.

[CI workflow](.github/workflows/tests.yml) · [Python API](docs/python_api.md) · [Model card](docs/model_card.md) · [Contributing](CONTRIBUTING.md) · [Citation](CITATION.md)

## Run the full model

```sh
python main.py
```

On the first run, `main.py` prepares `data/processed/corpus/manifest.json` from the four raw files, validates the corpus, and continues through three training cycles. It evaluates support and contra on the development panels after each cycle, then writes final rankings, explanations and the report. Later invocations validate the existing corpus and start a new training run.

The default configuration files are:

| Configuration | Controls |
| --- | --- |
| [configs/raw.yaml](configs/raw.yaml) | Source paths, preparation stages, caches, feature device and feature batch size. |
| [configs/default.yaml](configs/default.yaml) | Corpus path, output directory, CUDA/BF16 training and optimizer settings. |
| [configs/report.yaml](configs/report.yaml) | Output limits: `explanation_queries: 10`, `paths_per_query: 5`, `ranking_top_k: 10`. |

Use `--raw-config`, `--config` or `--report-config` to select another YAML file. Report limits control saved output and explanation work; they do not change training samples, optimizer updates or the development candidate panels.

The default command runs FULL on one fold, R0F1 (`R0` is repeat 0; `F1` is fold 1). All three training cycles belong to that same fold. The raw recipe reconstructs its original memberships and fixed sampling plan.

For CPU training, add `--config configs/cpu.yaml`. To prepare the data on CPU as well, copy `configs/raw.yaml` to `configs/raw.local.yaml`, set `feature_device: cpu` in the copy and pass `--raw-config configs/raw.local.yaml`. Git ignores `*.local.yaml` files so you can keep machine-specific paths in the copy. In PyCharm, select the same interpreter and run `main.py` from the repository root.

### Environment and measured resources

The reference workstation and its recorded software environment are:

| Component | Configuration |
| --- | --- |
| OS | Windows 11 Pro for Workstations, 64-bit |
| CPU | Intel Core Ultra 9 285K, 24 cores / 24 threads |
| Installed RAM | 64GiB |
| GPU | NVIDIA GeForce RTX 5080, 16GB |
| Python / PyTorch | Python 3.14.6 / PyTorch 2.13.0+cu132 |
| CUDA build / training precision | CUDA 13.2 / BF16 |

These software versions come from workstation snapshots; the original training run did not save its own package snapshot. The installation example above uses a CUDA 12.8 build; choose a build supported by your driver. [Recorded packages](requirements-observed.txt)

| Measurement | Recorded value and scope |
| --- | --- |
| Historical single-fold FULL run: R0F1 | **10h 35m 12s** wall time: three training cycles, 20,541 optimizer updates, two development evaluations and fixed diagnostics. Starts with an existing corpus. |
| Training updates within that run | 8h 24m 33s, including query assembly, forward passes, backpropagation and optimizer steps. |
| Raw-data preparation | 11m 52s in a separate completed preparation run, with auxiliary downloads already cached. |
| Process RAM | **7.21GiB**, maximum RSS recorded after a training update. |
| GPU memory | **3.02GiB**, maximum PyTorch CUDA reserved memory recorded after a training update. |
| Retained data and caches | **6.437GiB**: four raw files, auxiliary caches, retained intermediate files and the prepared corpus with frozen features. |
| Python environment | 3.369GiB for the measured `.venv`, bringing data plus this environment to **9.806GiB**. |
| Historical R0F1 training outputs | 1.379GiB, including 23 checkpoints; the final checkpoint is 58.92MiB. |

The current `main.py` evaluates after each of the three cycles and also exports rankings, explanations and an HTML report. Its complete wall time has not yet been measured. RAM and GPU figures are maxima among logged samples; full-workflow and instantaneous peaks were not recorded. Disk figures are retained logical file sizes, with system Python, drivers and download staging excluded. Allow additional space for temporary files and new outputs. The current workflow maintains one rolling `checkpoints/latest.pt`; its final output size has not yet been measured.

<img src="docs/assets/resource_profile_en.svg" alt="Measured time composition of the historical single-fold R0F1 run and retained disk usage" width="100%">

[Resource measurements, scope and source checksums](docs/resource_reference.json)

### Single-fold and multi-fold runtime

The **10h 35m 12s** reference covers one historical R0F1 FULL run. A multi-fold experiment trains a separate model for each fold, so its elapsed time accumulates across runs.

| Historical FULL scope | Recorded duration | Period (UTC+8) |
| --- | --- | --- |
| One fold: R0F1, three training cycles | **10h 35m 12s** | Original single-fold worker timing. |
| One repeat: all five R2 folds | **91.56h**, about **3d 19h 34m** | 4–8 November 2026. |
| Queue of 12 additional folds | **205.31h**, about **8d 13h 19m** | 30 October–8 November 2026. |

The R2 interval runs from the first fold's training-log creation to the final fold's completion receipt. The 12-fold interval runs from worker startup to the last completion receipt, including initialization and gaps between folds. Both include development evaluation and finalization. These 12 folds were newly trained; three other folds, including R0F1, reused earlier results and are outside this interval. These are historical FULL timings; the complete wall time of the current `--experiment comparisons` and `--experiment all` workflows has not yet been measured. [Timing definitions and source checksums](docs/resource_reference.json)

## Run the paper experiments

The public `comparisons` suite scores the inner development panels in Supplementary Table S1. The default `ablations` jobs use the earlier units in S7. The `cold` suite selects HGTDR on development data. See [paper results and checks](experiments/paper/) for the evaluation panels and additional training in Tables 1, 2 and 5. Run `python experiments/paper/verify.py` to check the aggregate records offline.

Use the same four source files from the download section. Each command prepares its graphs and evaluation candidates, runs the selected jobs, and writes an experiment report. The `requirements-preprocess.txt` installation includes `filelock` for experiment runs.

```sh
python main.py --experiment ablations
python main.py --experiment losses
python main.py --experiment comparisons
python main.py --experiment cold
python main.py --experiment all
```

`comparisons` runs FULL and six baselines across the five R0 folds. `all` runs the four suites in sequence. To check a smaller setup, use this CPU smoke test with synthetic data.

```sh
python main.py --experiment comparisons --smoke --methods FULL TRAIN_VISIBLE_POPULARITY
```

For a full comparison, install the matched controls and native adapters in their specified environments. The cold suite includes two HGTDR models on the disease holdout. Add `--skip-cold-hgtdr` to run the EviHGT cold cases on their own. [Native installation](experiments/workflow/native_sources/README.md)

Experiment reports go to `outputs/experiments/<timestamp>_<experiment>/report.html` by default. That directory also contains `summary.json`, `metrics.csv`, and `disease_metrics.csv`. Use `--run-dir outputs/NAME` to name a run and `--resume` with the same directory and selections to continue interrupted work. [Default folds, selection flags and recovery](experiments/#run-from-the-source-databases)

## View the results

Open `outputs/<run>/report.html` in a browser after the command finishes. The console prints the actual run path. The workflow is complete when it exits successfully and that run's `completion.json` records `status: COMPLETE` after report generation.

| Output under `outputs/<run>/` | Content |
| --- | --- |
| `report.html` | Local HTML overview of metrics, rankings and selected explanations. |
| `summary.json` | Machine-readable run and report summary. |
| `rankings/support.csv`, `rankings/contra.csv` | Drug rankings within each disease's development candidate pool. |
| `rankings/support_top10.csv`, `rankings/contra_top10.csv` | Top-K extracts for each disease; the filename follows `ranking_top_k`. |
| `explanations/index.json`, `explanations/queries/*.json` | Selected queries, bounded biological paths and their recorded model evidence. |
| `evaluation/step_N/metrics.json` | Support/contra metrics at logical update `N`. |
| `evaluation/step_N/*.parquet` | Scored development candidates with both head logits. |
| `checkpoints/latest.pt` | Latest saved model, optimizer and RNG state for training recovery. |
| `configuration.json`, `environment.json`, `model.json` | Run settings, software/hardware environment and model metadata. |
| `logs/events.jsonl`, `logs/errors.log` | Structured events and the full traceback if a stage fails. |

Support ranks the indication P and U candidates; contra ranks the contraindication P candidates with the same development U pool. U means unobserved, not a verified negative. The full CSV files retain every supplied candidate; `ranking_top_k` controls the separate Top-K extracts. Path explanations describe the model's bounded graph reasoning and source evidence; they do not establish a causal mechanism.

Preparation reports are separate, under `outputs/preparation/<attempt-id>/`. Derived corpus and stage files stay under `data/`. See [reproducibility and output details](docs/reproducibility.md).

## Resume, evaluate or prepare offline

Resume from a trusted local checkpoint using the same training configuration and corpus:

```sh
python main.py --checkpoint outputs/RUN_ID/checkpoints/latest.pt
```

To regenerate development metrics, rankings, explanations and the report from a checkpoint without optimizer updates:

```sh
python main.py --mode evaluate --checkpoint outputs/RUN_ID/checkpoints/latest.pt
```

Each invocation writes a new run directory. Replace `RUN_ID` with the actual previous directory. Add the original `--config` when it differs from the default, and use `--report-config` to change the output limits. An evaluation or already-complete resume records the source checkpoint instead of copying it into the new directory.

To prepare the corpus without training, or validate an existing corpus:

```sh
python main.py --mode prepare
python main.py --mode validate
```

To run with public auxiliary files already cached:

```sh
python main.py --offline
```

Offline preparation requires the exact pinned Open Targets and encoder files; it reports missing resources and stops. Rerun interrupted preparation with the same configurations to reuse verified completed stages. Changed raw files, build code, bound packages or feature settings require new stage and corpus destinations. [Preparation and recovery](docs/data.md#supported-preparation-routes) · [Troubleshooting](docs/troubleshooting.md)

## Architecture

<img src="docs/figures/paper/Figure1-en.svg" alt="Figure 1. Graph messages and the path branch feed a shared representation for both heads" width="100%">

<img src="docs/figures/paper/Figure2-en.svg" alt="Figure 2. Evidence attention, graph Transformer and path Transformer" width="100%">

For applicable anatomy–gene expression facts, each source-value transform receives weight 0.25. The learned components enter attention and messages through the shared edge context. Observation flags identify recorded evidence. No anatomy–gene pair had observations of both polarities. Both is the product of two learned strengths. Each task ranks by its own raw logit. [Model equations](docs/model.md) · [Figures 1–5 and S1–S7 with Visio sources](docs/manuscript_figures.md)

## Path and evidence ablations

Paired development runs with two initializations each on R0F2 and R0F3 showed lower Support AP after removing path fusion in all four comparisons. The overall difference was +0.78 points. The corresponding differences for retaining provenance and dynamic components were +0.54 and +0.34. Removing explicit evidence-token embeddings gave slightly higher AP. All four Contra intervals included zero.

<img src="docs/figures/paper/Figure4-en.svg" alt="Figure 4. Development query coverage and fixed-model path interventions" width="100%">

Holding models and candidates fixed on five development folds, bypassing path fusion at inference lowered Support AP from 0.8733 to 0.8692. Path weights help identify paths for inspection. Recomputing a score after deletion measures the impact on that prediction. [Path interventions and coverage](experiments/paper/README.md#components-and-paths)

<a id="cold-disease-results"></a>

## Disease and other entity holdouts

Holding out diseases removes their incident edges in training and inference while retaining static features. Against task-specific HGTDR at epoch 300, EviHGT achieved 0.5703 vs. 0.5129 Support AP across 196 diseases, a difference of +5.74 [2.05, 9.60] points. Contra AP was 0.6690 vs. 0.7255 across 45 diseases, a difference of −5.64 [−14.96, 3.61] points. The alternative development-selected rule in Supplementary Table S8 gives +4.70 and −3.88 points.

All four entity holdouts returned zero paths. PairMLP-D1 led both tasks on held-out drugs. The 2020–2023 first-approval cohort used one graph and feature snapshot for all 253 drugs. Of these, 12 accounted for the 95 Contra positives. Removing the drug with 56 positives left 32 of 79 diseases evaluable and shifted the Contra AP difference between EviHGT and PairMLP-D1 from +23.81 to −3.15 points. [Table 5 and leave-one-drug-out analysis](experiments/paper/README.md#entity-holdouts-and-first-approval-cohort)

<a id="development-results"></a>

## Inner development results (Supplementary Table S1)

The table summarizes five inner development folds of repeat R0 from the original research runs. Metrics are averaged over eligible folds within each disease, then over 1,697 support diseases or 314 contraindication diseases. HGTDR-adapted and HGTDR-adapted-contra are separate single-output models selected on their respective development panels. EviHGT reports both outputs from one model at the fixed three-cycle endpoint.

**Bold** marks the best value in each metric column. <ins><em>Italic underlining</em></ins> identifies EviHGT values.

| Method | Support AUC | Support AP | Support NDCG@10 | Contra AUC | Contra AP | Contra NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EviHGT | <ins><em>0.898440</em></ins> | <ins><em>0.873292</em></ins> | <ins><em>0.911893</em></ins> | <ins><em>0.922813</em></ins> | <ins><em>0.895974</em></ins> | <ins><em>0.927292</em></ins> |
| HGT-D1 | 0.864699 | 0.835220 | 0.883860 | 0.927014 | 0.897898 | 0.928273 |
| PairMLP-D1 | 0.858382 | 0.823047 | 0.885701 | 0.901586 | 0.878157 | 0.913876 |
| HGTDR-adapted | **0.922917** | **0.901453** | **0.930877** | — | — | — |
| HGTDR-adapted-contra | — | — | — | **0.964060** | **0.942237** | **0.959349** |
| TxGNN-adapted | 0.813216 | 0.778118 | 0.848928 | 0.876748 | 0.837941 | 0.884425 |
| Popularity | 0.828239 | 0.789221 | 0.864763 | 0.932036 | 0.893040 | 0.934880 |

On these inner panels, EviHGT exceeded HGT-D1 by 3.81 Support AP points and PairMLP-D1 by 5.02. The corresponding gains on within-fold holdouts were 3.21 and 5.65 points. [Experiment figures and evaluation protocol](docs/experiments.md)

<img src="docs/figures/paper/FigureS5-en.svg" alt="Supplementary Figure S5. Within-disease AP differences on the development panels" width="100%">

Against development-selected HGTDR-adapted-contra, EviHGT had higher AP for 50 of the 314 Contra diseases, tied for 99 and had lower AP for 165. [Visio for Supplementary Figure S5](docs/figures/paper/FigureS5-en.vsdx)
