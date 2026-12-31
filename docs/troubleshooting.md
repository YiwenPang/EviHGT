# Troubleshooting

Run the commands below from the repository root using the same Python interpreter selected in your IDE. Choose the check for the inputs you have.

For downloaded raw databases:

```text
python check_data.py
```

This read-only check uses the Python standard library. It verifies the required filenames, OptimusKG release 2.0 file sizes and SHA-256 values, and the DrugBank XML/XSD root elements. See the [download and placement guide](data.md#download-and-place-the-source-databases) for the paths and current access requirements.

For a prepared corpus, install the runtime dependencies and run:

```text
python main.py --mode validate
```

Corpus validation uses CPU memory for the input index and exits before model creation, training or CUDA/BF16 checks. Add `--config data/run.local.yaml` if your corpus uses a nondefault configuration.

A successful placement check does not create `data/processed/corpus/manifest.json`. Install `requirements-preprocess.txt` and run `python main.py` to prepare it and continue through training, development evaluation, rankings, explanations and the report. Use `--mode prepare` to stop after preparation, and `--raw-config data/raw.local.yaml` for custom source/cache paths. The raw recipe supports R0F1. To check the complete software workflow on CPU without databases or network access, run `python main.py --smoke`. Its three updates use synthetic data.

Failures print an explanation and the absolute traceback-log path. Inspect that file first. Training runs write `outputs/RUN_ID/logs/errors.log` and `events.jsonl`; early configuration/import failures use `outputs/logs/startup_errors.log`. Raw preparation reports Chinese phase messages and writes `output_dir/preparation/<attempt-id>/events.jsonl`, `errors.log` on failure and `completion.json` on success. Import and export utilities have their own logs. Preserve the original inputs and failed attempts while investigating.

## Missing inputs or preparation errors

| Symptom | Meaning and next step |
| --- | --- |
| `Missing file` from `check_data.py` | Check the extracted filename and its location relative to the repository root. For files in another checkout, use `python check_data.py --root ../EviHGT-research`. Follow the [raw-file layout](data.md#download-and-place-the-source-databases). |
| `Does not match OptimusKG release 2.0` | The file size or SHA-256 differs from the recorded aggregate input. Confirm the release and aggregate filename, and check for an incomplete download. Preserve the existing source file while investigating. |
| `Cannot read the expected XML header` | Confirm that the archive was extracted and that the inputs are the full DrugBank XML and XSD, rather than a CSV, SDF, archive or downloaded web page. |
| `UNVERIFIED DrugBank XML schema version` | The parser requires root attribute `version="5.1"`. Use the supported full XML and the schema from its release. The header check in `check_data.py` is narrower than the preparation schema checks. |
| DrugBank's XML download is unavailable | On 26 November 2026, the [official release page](https://go.drugbank.com/releases/latest) reported a pause in academic downloads. Use an existing authorized full export or obtain access through DrugBank. |
| `Prepared corpus not found` or `Prepared corpus is missing` | Run `python main.py --mode prepare` with preprocessing dependencies and the configured source files. `--mode validate`, evaluation and checkpoint resume require an existing corpus. The default manifest is `data/processed/corpus/manifest.json`. |
| `Unsupported corpus schema` | The trainer expects `EVIHGT_PORTABLE_CORPUS_V1`. Build a new corpus with `main.py --mode prepare`, import normalized inputs with `prepare_data.py`, or export a completed research corpus with `export_data.py`. Renaming a raw-data manifest does not convert its schema. |
| `Unbound corpus input path` or `Missing corpus input` | A referenced file is absent or missing from the hashed inventory. Restore the matching corpus as a unit, including its manifest. |
| `Output already exists` | Choose a new derived-data directory, such as `data/processed/corpus_v2`. Failed preparations can leave `.attempt_...` directories for inspection. |
| `No completed masked corpus exists` or a missing sampling seal | Supply a completed, masked research corpus and its sealed sampling plan. |
| `缺少原始文件` | Check the four source paths in the YAML passed with `--raw-config`. Relative paths resolve from the repository root. |
| `Missing resource in offline mode` | Populate the exact pinned Open Targets/model caches in an online preparation, or transfer those cache files locally. `--offline` never downloads missing resources. |
| `Preserving existing resource with unexpected identity` or an encoder checksum error | The cache file differs from the pinned bytes. Keep it for diagnosis and use a separate clean cache directory for the required version. Existing files are not silently replaced. |
| `Raw preparation identity changed`, `Existing corpus has a different preparation identity`, or `Completed stage output changed` | Preserve the previous artifacts. Use a new `stage_root` and final corpus destination after code, source, bound package or feature-setting changes; investigate altered completed outputs before reuse. Use `--mode validate` to inspect an existing corpus without its raw build inputs. |
| `Another preparation may be active` | Check the PID in `stage_root/.prepare.lock`. If that process has stopped and no preparation is active, remove that lock before retrying. |
| `Raw data do not reproduce original R0F1 membership`, a mask mismatch, or an original-cycle mismatch | Compare source and recipe identities with the specified releases. The raw path requires the original R0F1 memberships and sampling order; do not remove the check or substitute a new split. |
| A semantic-declaration, channel, target-mask or conditional-record error | Check affected rows against the source audit and the relevant schema in [data.md](data.md). Keep U labels and verified relation meanings intact while correcting the input. |

The [source-map template](../schemas/source.example.json) and [D1 metadata template](../schemas/d1_metadata.example.json) describe the required prepared artifacts. Replace their placeholders with verified paths, hashes and declarations. The templates do not generate entity mappings, labels, features or sampling plans.

## Python environment, CUDA and BF16

Confirm which interpreter is running the program:

```text
python -c "import sys; print(sys.executable); print(sys.version)"
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

If an import is missing, install dependencies into that interpreter with `python -m pip install -r requirements-preprocess.txt` for the raw workflow, or `-r requirements.txt` for an existing portable corpus. `requirements-dev.txt` includes preprocessing and test dependencies. In PyCharm, verify the project's configured interpreter and the run configuration use the same environment. See the [installation instructions](../README.md#installation) for PyTorch setup.

The default settings require `device: cuda` and `precision: bf16`. If you get `CUDA is unavailable`, check the PyTorch installation, GPU and driver used by that interpreter. `Configured BF16 is unsupported` requires an explicit FP32 configuration or a compatible environment.

For an intentional CPU/FP32 run:

```text
python main.py --config configs/cpu.yaml
```

For CUDA/FP32, create a separate configuration based on `configs/default.yaml` and set `precision: fp32` while keeping `device: cuda`. Start a new run when changing device or precision. Checkpoints bind to the device and precision used to create them.

The CPU command above changes the training device. If preparation is also needed, pass a raw YAML with `feature_device: cpu`; the default `configs/raw.yaml` uses CUDA for feature inference. Feature inference uses the pinned encoders locally and has a separate `feature_batch_size`. Changes to these settings require a new preparation identity. RDKit and Transformers are required for raw feature construction; an existing portable corpus already contains its SideInfo and D1 arrays.

## Paths, relocation and file hashes

Paths inside the corpus manifest must be relative POSIX paths within the corpus directory. Absolute paths, parent traversal, backslashes and escaping symlinks are rejected. Move the **complete** portable corpus together with its manifest; its content identity does not depend on the containing directory.

`manifest`, `output_dir` and paths inside the raw YAML resolve relative to the repository root. Explicit command-line paths such as `--config`, `--raw-config` and `--checkpoint` resolve from the process working directory, so run these commands from the repository root. The no-argument entry point locates its default configurations from the repository itself.

If an old research manifest records its former workspace root, pass that exact value to the migration utility. In PowerShell, read the value locally without saving it in the repository.

```powershell
$recordedRoot = Read-Host 'Former root in the research manifest'
python export_data.py --research-root ../EviHGT-research --recorded-root $recordedRoot --cell R0F1 --d1-root ../HGTDR/data/processed/competition_pilot_v1/features --output data/processed/corpus
```

Preserve the Windows path format if the manifest uses it. Ordinary training on a portable corpus needs no mapping.

A hash mismatch means a file differs from the recorded copy. Check for a partial copy, stale features, edits or files from another cell. Restore the matching file to resume a checkpoint, or audit and prepare a new corpus for a new run.

After an interrupted preparation, rerun the same command. Completed stage receipts are checked before reuse. Failed attempts remain on disk, and the feature stage can resume its completed output types. If the final manifest already exists, explicit preparation requires the raw files and matching source, recipe and build identities before reuse. To build changed inputs, set both a new `stage_root` in the raw YAML and a new final `manifest` path in the training YAML. Keep staging and final corpus directories separate. For an existing corpus without its raw sources, use `--mode validate`; normal training also loads that corpus without invoking preparation.

## Checkpoints and interrupted runs

Resume with a trusted local checkpoint produced by this release:

```text
python main.py --checkpoint outputs/RUN_ID/checkpoints/latest.pt
```

To regenerate development metrics, rankings, path explanations and the HTML report without additional optimizer updates:

```text
python main.py --mode evaluate --checkpoint outputs/RUN_ID/checkpoints/latest.pt
```

Use the appropriate `--config` argument if the run used a nondefault configuration. Evaluation requires a checkpoint. For an ablation checkpoint, select exactly its variant:

```text
python ablation.py --variants NO_PATH --checkpoint outputs/RUN_ID/checkpoints/latest.pt
```

`Checkpoint model, inputs or training settings differ` is a binding failure. Compare the original run's `configuration.json`, `model.json` and corpus identity with the current invocation. In particular, variant, model/catalog configuration, seed, optimizer settings, device and precision must agree. You can change output location, display refresh, checkpoint interval and evaluation cadence when resuming.

The saved checkpoint includes model parameters, AdamW state, the logical update cursor and Python/NumPy/PyTorch RNG states. Resume starts at the next update after that saved cursor. Work after the most recent saved checkpoint may be repeated. Each invocation writes a new run directory, so look there for subsequent checkpoints and results. For a checkpoint at the end of the plan, use `--mode evaluate` to score the saved model and regenerate its report. An evaluation or already-complete resume records the source checkpoint path instead of copying weights to the new directory.

Resume from a committed `latest.pt`. Leave any `latest.pt.partial` from an interrupted write out of recovery. If scoring was interrupted after saving a checkpoint, rerun evaluation with that checkpoint. Load only trusted checkpoints because deserialization can execute code.

## Reports, rankings and explanations

Open the `report.html` in the run directory printed by the console. The main workflow is complete when the command exits successfully and `completion.json` records `status: COMPLETE`. This record is written after report generation. If training finished but reporting failed, inspect the printed error log and rerun `--mode evaluate` with that run's latest checkpoint.

`summary.json` contains metrics and the artifact index. Rankings are in `rankings/support.csv` and `rankings/contra.csv`; the explanation index is `explanations/index.json`. `--report-config` selects a YAML with `explanation_queries`, `paths_per_query` and `ranking_top_k` (defaults 10, 5 and 10). Adjust these limits when changing report size; they do not change the trained model or development candidate membership.

Rankings cover each disease's development candidate pool. The full `support.csv` and `contra.csv` retain every candidate; `support_topK.csv` and `contra_topK.csv` contain up to K per disease, so a smaller pool produces fewer than K rows. Empty paths are valid and recorded explicitly; the model uses its graph-only fallback. A path explanation describes model evidence and does not establish a causal mechanism. See [output details](reproducibility.md#run-completion-and-outputs).

If a report is marked `SYNTHETIC_TEST_ONLY`, it came from the smoke workflow. Download the four source files and run `python main.py` to start the real-data workflow.

## Memory and slow initialization

Input loading hashes all declared files, builds a CPU evidence index and validates features and the complete fixed schedule. Large files can take substantial time before a file-count bar advances. Named stages without a known total display elapsed time rather than a percentage in a terminal. GPU training starts after these input checks.

The input index implements accounting limits of 8 GiB for retained static payloads and 2 GiB for build scratch. Total process memory can exceed those builder limits. A `static immutable input hard budget exceeded` or `startup scratch hard budget exceeded` error requires inspecting corpus size and schema, especially unexpectedly expanded property records. Confirm that the input is the intended masked corpus and preserve its evidence records when diagnosing the failure.

For CUDA out-of-memory failures, check other GPU workloads and inspect the failing group's graph/query counts. The runner assembles the original positive group and its declared extra U queries before backward, so group size also affects memory. The two-hop, 1000-node and 5000-message bounds apply per query. The console reports GPU memory allocated by PyTorch.

Keep the original group, graph bounds, precision and plan when attempting to reproduce a run. Arbitrarily reducing graphs, splitting groups or dropping paths changes the scientific computation. An explicit CPU/FP32 run is available for a new portability run, with different runtime and numerical behavior. See [the model card](model_card.md#known-limits-and-reproducibility).

## Path and numerical errors

An empty path set is valid. The model receives an explicit empty packed path batch and uses the exact graph-only fallback. If a path batch is missing, or a direction, forbidden fact or target mapping fails validation, check graph assembly and the prepared target map.

Nonfinite predictions, losses or gradients fail the run and retain the traceback. Check the recorded environment, finite feature values, availability masks and the preceding structured update events. The console displays very small finite losses in scientific notation.

## Metrics that are unavailable or look unexpectedly high

`N/A` is intentional when a metric has no evaluable disease. Inspect `metrics.json` for `NO_P`, `NO_U`, skipped disease details and candidate counts. Missing or nonfinite scores and duplicate pairs fail validation.

AP and trapezoid AUPR use different integration definitions and can differ when scores are tied. `Hits@5` or `Hits@10` can be guaranteed in a small candidate panel. Review `effective_k`, P/U counts and the recorded random-reference fields before attributing a high value to model quality. See [how to interpret development metrics](model_card.md#evaluation-interpretation).

## Terminal, PyCharm and redirected output

The display updates in place when the output stream is a terminal and keeps completed lines. In PyCharm, enable **Emulate terminal in output console** when available if an updating bar is desired. A redirected stream or ordinary non-TTY IDE console receives plain stage messages and periodic summaries for counted work, without terminal control codes. Unknown-duration stages may show only their start and completion in redirected output.

If redirected output pauses, check the active stage and `logs/events.jsonl`. The runner logs optimizer events after completed updates.

When reporting a reproducible software issue, include the command, exception/log excerpt, package/environment versions, variant and non-sensitive configuration or schema details. Remove local identifiers and restricted content from the excerpt. Use a small synthetic fixture in place of licensed inputs or real checkpoints.
