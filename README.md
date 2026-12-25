# how2sign_pipeline

A complete, step by step guide to converting the **How2Sign** dataset into the
exact layout that **ViPo-SLT** (serverViPo-SLT) expects, running the repository's
own CLIP and VideoMAE feature extractors, and validating the result before you
train.

This pipeline is **external**. It does not get copied into ViPo-SLT. The
repository only receives one reversible patch file plus a few small generated
artifacts. Everything else (features, manifests, reports) stays in your output
folder.

## Current evaluation status

The converter's offline integration contract is documented in [AUDIT.md](./AUDIT.md). The current real-data readiness, evidence requirements, and known dataset blocker are documented in [docs/EVALUATION_STATUS.md](./docs/EVALUATION_STATUS.md). Read both before starting extraction or training: an available local How2Sign snapshot may be incomplete, and no performance claim should be made from the offline tests alone.

It runs on Linux, macOS, Windows, and on a headless GPU server such as
JupyterHub.

> This guide replaces the older short README. Every command below is shown
> together with a short description of what it produces.

---

## Table of contents

1. [What this pipeline does](#1-what-this-pipeline-does)
2. [Requirements before you start](#2-requirements-before-you-start)
3. [The three environment variables](#3-the-three-environment-variables)
4. [Step 0: Get the files onto the server](#4-step-0-get-the-files-onto-the-server)
5. [Step 1: Set the environment variables](#5-step-1-set-the-environment-variables)
6. [Step 2: Sanity check Python and git](#6-step-2-sanity-check-python-and-git)
7. [Step 3: Inspect the dataset (read only)](#7-step-3-inspect-the-dataset-read-only)
8. [Step 4: Prepare configs and manifests](#8-step-4-prepare-configs-and-manifests)
9. [Step 5: Install the integration into the repo](#9-step-5-install-the-integration-into-the-repo)
10. [Step 6: Offline smoke test](#10-step-6-offline-smoke-test)
11. [Step 7: Extract features on the GPU](#11-step-7-extract-features-on-the-gpu)
12. [Step 8: Validate the artifacts](#12-step-8-validate-the-artifacts)
13. [Step 9: Train](#13-step-9-train)
14. [Optional: run everything at once](#14-optional-run-everything-at-once)
15. [Optional: one real GPU model step](#15-optional-one-real-gpu-model-step)
16. [Optional: offline static gate](#16-optional-offline-static-gate)
17. [Command reference](#17-command-reference)
18. [Understanding the output layout](#18-understanding-the-output-layout)
19. [Modalities](#19-modalities)
20. [Resume, force, and safety](#20-resume-force-and-safety)
21. [Troubleshooting](#21-troubleshooting)
22. [Running the test suite](#22-running-the-test-suite)
23. [Uninstalling and reverting](#23-uninstalling-and-reverting)
24. [Known limitations](#24-known-limitations)
25. [Licence and provenance](#25-licence-and-provenance)

---

## 1. What this pipeline does

The pipeline performs five jobs, in order:

1. **Inspect** the How2Sign folder and build a read only inventory. It matches
   each sentence to its frontal RGB video, checks the timestamps, and reports any
   problem instead of guessing.
2. **Prepare** the ViPo-SLT config files, the feature extractor manifests, the
   loader manifests, and a legitimate empty gloss dictionary.
3. **Install** the minimal, reversible ViPo-SLT integration. This applies one
   patch to five repository files and creates a few small artifacts that ViPo-SLT
   looks up by relative path.
4. **Extract** CLIP spatial features and VideoMAE motion features using the
   repository's existing extractor scripts. This is the GPU stage. It is offline
   and resumable.
5. **Validate** that every produced file satisfies the ViPo-SLT loader contract
   (ids match, shapes match, dtypes are finite, English targets are present, no
   glosses were invented).

Nothing in this pipeline downloads data. Model weights must already be in your
Hugging Face cache.

---

## 2. Requirements before you start

You need all of the following on the machine that will do the conversion.

| Requirement | Notes |
| --- | --- |
| Python 3.9 or newer | The pipeline core is standard library only. |
| `git` | Needed to apply and reverse the integration patch. |
| A ViPo-SLT checkout | Your existing serverViPo-SLT repo, without the changedFiles patch. |
| The How2Sign dataset | Extracted on disk, read only. |
| Free disk space | See the storage math below. |

For the **GPU extraction stage** you also need, inside the repository's Python
environment:

| Requirement | Notes |
| --- | --- |
| `numpy` | Already used by the repo. |
| `torch` with CUDA | Already used by the repo. |
| `transformers` | Already used by the repo. |
| `av` (PyAV) | Used to decode video clips. |
| `Pillow` | Used by the CLIP reader. |
| A CUDA GPU | Check with `nvidia-smi`. |
| Cached model weights | `openai/clip-vit-large-patch14` and `MCG-NJU/videomae-large`. |

Storage math, per sample, frontal camera only:

```
feature bytes = 4 bytes per float x (2048 + 1024) floats per frame x frames per clip
```

So a 100 frame clip costs roughly 1.2 MB across the two feature files. Add the
originals, which are never re-encoded. Run the small pilot in Step 7 to measure
your own numbers.

The pipeline itself is invoked with an explicit repository path and never
assumes the current directory is the repository.

---

## 3. The three environment variables

Set these once, and most commands become short. Each command also accepts an
explicit flag if you prefer.

| Variable | Meaning | Example (Linux or server) |
| --- | --- | --- |
| `VIPOSLT_REPO` | Absolute path to the ViPo-SLT checkout. | `/home/jovyan/serverViPo-SLT` |
| `HOW2SIGN_ROOT` | Read only path to the extracted How2Sign dataset. | `/home/jovyan/data/how2sign` |
| `VIPOSLT_FEATURE_ROOT` | Output folder for all generated files. Must be outside the repo. | `/home/jovyan/data/how2sign_features` |

Rules:

- All three must be absolute paths, and `VIPOSLT_FEATURE_ROOT` must sit outside
  `VIPOSLT_REPO`. The pipeline refuses overlapping paths on purpose.
- The pipeline expands environment variables itself, so passing `$HOW2SIGN_ROOT`
  in a shell also works.

---

## 4. Step 0: Get the files onto the server

You have a single archive, `how2sign_pipeline.zip`. It contains one top level
folder named `how2sign_pipeline`. Extract it **outside** the ViPo-SLT repo.

### Linux or macOS server (including JupyterHub terminal)

```bash
# Pick a place that is not inside the repo, for example a tools folder.
mkdir -p ~/tools

# Extract; the archive creates ~/tools/how2sign_pipeline
unzip /path/to/how2sign_pipeline.zip -d ~/tools

# Move into the extracted folder.
cd ~/tools/how2sign_pipeline
```

### Windows PowerShell

```powershell
# Pick a place that is not inside the repo.
New-Item -ItemType Directory -Force -Path C:\work\tools | Out-Null

# Extract; the archive creates C:\work\tools\how2sign_pipeline
Expand-Archive -Path C:\path\to\how2sign_pipeline.zip -DestinationPath C:\work\tools

# Move into the extracted folder.
Set-Location C:\work\tools\how2sign_pipeline
```

Expected tree (the important files):

```
how2sign_pipeline/
  how2sign_pipeline/        the importable package
  tests/                    standard library test suite
  scripts/install_into_repo.py
  scripts/how2sign_eval_static.py
  scripts/model_smoke.py
  patches/viposlt_integration.patch
  pyproject.toml
  README.md
  AUDIT.md
```

---

## 5. Step 1: Set the environment variables

Adjust the three values to your machine, then set them for the session.

### Linux or macOS (bash, zsh)

```bash
export VIPOSLT_REPO="$HOME/serverViPo-SLT"
export HOW2SIGN_ROOT="$HOME/data/how2sign"
export VIPOSLT_FEATURE_ROOT="$HOME/data/how2sign_features"
```

### JupyterHub notebook cell

```python
%env VIPOSLT_REPO=/home/jovyan/serverViPo-SLT
%env HOW2SIGN_ROOT=/home/jovyan/data/how2sign
%env VIPOSLT_FEATURE_ROOT=/home/jovyan/data/how2sign_features
```

### Windows PowerShell

```powershell
$env:VIPOSLT_REPO = "C:\work\serverViPo-SLT"
$env:HOW2SIGN_ROOT = "C:\data\how2sign"
$env:VIPOSLT_FEATURE_ROOT = "C:\data\how2sign_features"
```

### Windows Command Prompt

```bat
REM Set the three variables for this terminal session.
set VIPOSLT_REPO=C:\work\serverViPo-SLT
set HOW2SIGN_ROOT=C:\data\how2sign
set VIPOSLT_FEATURE_ROOT=C:\data\how2sign_features
```

Running commands in a notebook: prefix shell commands with `!`, for example
`!python -m how2sign_pipeline inspect`. Environment variables set with `%env`
are visible to those `!` commands.

---

## 6. Step 2: Sanity check Python and git

These commands only check versions. They do not change anything.

```bash
python3 --version
git --version
```

On Windows use `python` if `python3` is not on PATH.

Expected output is like:

```
Python 3.11.2
git version 2.39.2
```

Also confirm the three variables point where you think they do.

```bash
echo "$VIPOSLT_REPO"
echo "$HOW2SIGN_ROOT"
echo "$VIPOSLT_FEATURE_ROOT"
```

The ViPo-SLT repo must be a git checkout, because the installer uses `git apply`.

```bash
git -C "$VIPOSLT_REPO" rev-parse --show-toplevel
```

Expected: it prints the absolute path to `$VIPOSLT_REPO`. If this fails, the repo
was copied without its `.git` folder. In that case either clone it properly
(`git clone <url>`), or apply the patch manually as described at the end of
Step 5.

Ensure the output folder is outside the repo. The command below prints nothing
when that is safe.

```bash
python3 -c "import os; r=os.path.realpath(os.environ['VIPOSLT_REPO']); o=os.path.realpath(os.environ['VIPOSLT_FEATURE_ROOT']); print('OVERLAP!' if o==r or r in o or o in r else 'paths are independent')"
```

Expected: `paths are independent`.

All commands in the following steps are run from the pipeline folder, unless a
step says otherwise.

```bash
cd ~/tools/how2sign_pipeline
```

---

## 7. Step 3: Inspect the dataset (read only)

This reads the How2Sign annotation tables and the media inventory. It writes
nothing to the dataset.

```bash
python3 -m how2sign_pipeline inspect --report "$VIPOSLT_FEATURE_ROOT/inspect_report.json"
```

What it looks for (case and whitespace tolerant, comma, tab, semicolon or pipe
delimited):

```
VIDEO_NAME  SENTENCE_NAME  START_REALIGNED  END_REALIGNED  SENTENCE
```

Optional columns used only for a fallback: `START`, `END`, `SIGNER_ID`.

Expected output, a JSON summary printed to the terminal:

```json
{
  "dataset_root": "/home/jovyan/data/how2sign",
  "samples": 35179,
  "errors": [],
  "splits": { "train": 31268, "val": 1715, "test": 2196 },
  "columns": { "train": ["VIDEO_NAME", "SENTENCE_NAME", "START_REALIGNED", "END_REALIGNED", "SENTENCE", "START", "END", "SIGNER_ID"] },
  "active_modalities": ["rgb_front: CLIP spatial", "rgb_front: VideoMAE motion"],
  "preserved_modalities": "All source files indexed; side/pose/depth are not consumed"
}
```

The exact counts depend on your copy of the dataset. The critical field is
`"errors": []`. If `errors` is not empty, each entry names the split or the
sample and the exact problem. Fix those before continuing. To make the command
fail loudly on errors, add `--strict`.

Useful extras:

- `--probe` measures each video with `ffprobe` and checks that every realigned
  crop fits inside the real video duration. Requires `ffprobe` on PATH.
- `--allow-sentence-clips` enables a fallback that derives the crop from a
  sentence level clip when the full source video is not present.
- `--splits train,val` limits the inspection to some splits.

---

## 8. Step 4: Prepare configs and manifests

This builds every file ViPo-SLT needs except the features themselves.

```bash
mkdir -p "$VIPOSLT_FEATURE_ROOT"
python3 -m how2sign_pipeline prepare
```

You can also pass the paths explicitly instead of relying on the variables.

```bash
python3 -m how2sign_pipeline prepare \
  --repo-root "$VIPOSLT_REPO" \
  --dataset-root "$HOW2SIGN_ROOT" \
  --output-root "$VIPOSLT_FEATURE_ROOT"
```

Expected output, a JSON summary:

```json
{
  "output_root": "/home/jovyan/data/how2sign_features",
  "fingerprint": "9c1f...ef42",
  "counts": { "train": 31268, "val": 1715, "test": 2196 },
  "modes": { "train": "train", "val": "dev", "test": "test" },
  "written": { "reused": 0, "written": 19 },
  "synthetic": false
}
```

Note the `modes` mapping: the official `val` split becomes the model's `dev`
split. `train` and `test` keep their names.

Files created inside `$VIPOSLT_FEATURE_ROOT`:

```
configs/How2Sign.yaml                          dataset info config
configs/how2sign_edm.yaml                      run config (dataset: How2Sign)
configs/pose_encoder.yaml                      minimal placeholder (pose is off)
source_manifest.json                           frozen inventory + fingerprint
annotations/How2Sign/train_info.npy            extractor manifest (+ .json sidecar)
annotations/How2Sign/val_info.npy
annotations/How2Sign/test_info.npy
preprocess/How2Sign/train_info_ml.npy          loader manifest (+ .json sidecar)
preprocess/How2Sign/dev_info_ml.npy
preprocess/How2Sign/test_info_ml.npy
preprocess/How2Sign/gloss_dict.npy             a legitimate empty {}
reports/prepare_report.json
```

Options:

- `--pilot` marks the run as a pilot (metadata only).
- `--force` overwrites existing artifacts (see Step 20). Re-running with the
  same dataset and no changes reuses identical files and reports
  `"written": 0`.

---

## 9. Step 5: Install the integration into the repo

This is the only step that touches the repository. Preview it first.

```bash
python3 scripts/install_into_repo.py \
  --repo-root "$VIPOSLT_REPO" \
  --output-root "$VIPOSLT_FEATURE_ROOT" \
  --apply-patch --link --dry-run
```

Expected output (nothing is changed yet):

```
APPLY patch /home/jovyan/tools/how2sign_pipeline/patches/viposlt_integration.patch
  diff --git a/ablation_visual.py b/ablation_visual.py
  @@ -36,11 +36,20 @@ def build_llm_args(args):
  diff --git a/dataset/loader_ft.py b/dataset/loader_ft.py
  ...
CREATE symlink (copy fallback) .../configs/.viposlt-....staging -> .../configs/How2Sign.yaml
RENAME stage .../configs/.viposlt-....staging -> .../configs/How2Sign.yaml
CREATE symlink (copy fallback) .../preprocess/.viposlt-....staging -> .../preprocess/How2Sign
RENAME stage .../preprocess/.viposlt-....staging -> .../preprocess/How2Sign
WRITE atomic marker .../\.viposlt_integration.json
Suggested .gitignore entries (not edited):
.viposlt_integration.json
configs/How2Sign.yaml
configs/how2sign_edm.yaml
preprocess/How2Sign
```

Now apply it for real.

```bash
python3 scripts/install_into_repo.py \
  --repo-root "$VIPOSLT_REPO" \
  --output-root "$VIPOSLT_FEATURE_ROOT" \
  --apply-patch --link
```

Expected: the same lines as the dry run, but the patch is now applied and the
three artifacts exist. What changed:

- Five repository files got the How2Sign support patch:
  `main.py`, `test.py`, `ablation_visual.py`, `dataset/loader_ft.py`,
  `models/edm_ddp.py`.
- `$VIPOSLT_REPO/configs/How2Sign.yaml` now points to the prepared dataset info
  config.
- `$VIPOSLT_REPO/configs/how2sign_edm.yaml` now points to the prepared run
  config used for training.
- `$VIPOSLT_REPO/preprocess/How2Sign/` now points to the prepared manifests.
- A marker file, `$VIPOSLT_REPO/.viposlt_integration.json`, records what was
  installed so `--revert` can undo it.

Confirm the patch is present:

```bash
git -C "$VIPOSLT_REPO" diff --name-only
```

Expected: exactly the five files listed above.

Notes:

- If any prepared artifact is missing, you will see
  `Missing prepared artifact ...; run prepare first`. Run Step 4 first.
- The installer prefers symlinks. Windows without symlink permission
  automatically falls back to copying. Windows junctions and reparse points are
  refused on purpose.
- It prints the `.gitignore` lines you may want to add. It never edits your
  `.gitignore` for you.
- To add the artifacts before you run `prepare`, apply only the patch:
  `python3 scripts/install_into_repo.py --apply-patch`. Then run Step 4, then run
  the installer again with `--link`.

Manual alternative if the repo has no `.git` folder:

```bash
cd "$VIPOSLT_REPO"
git init
git add -A
git commit -m "baseline before How2Sign integration"
git apply /home/jovyan/tools/how2sign_pipeline/patches/viposlt_integration.patch
```

Then copy the prepared configs and manifests into the repo. Run these from the
repository root so the relative destinations land in the right places.

```bash
cd "$VIPOSLT_REPO"
cp "$VIPOSLT_FEATURE_ROOT/configs/How2Sign.yaml" configs/How2Sign.yaml
cp "$VIPOSLT_FEATURE_ROOT/configs/how2sign_edm.yaml" configs/how2sign_edm.yaml
cp -r "$VIPOSLT_FEATURE_ROOT/preprocess/How2Sign" preprocess/How2Sign
```

On Windows, use `Copy-Item` in PowerShell instead of `cp`.

---

## 10. Step 6: Offline smoke test

This builds a tiny synthetic dataset, generates placeholder features, and runs
the **real** repository loader and collator against it. It uses standard library
mocks for numpy and torch, so it needs no GPU and no data.

```bash
python3 -m how2sign_pipeline smoke-test --repo-root "$VIPOSLT_REPO"
```

Expected output (trimmed):

```json
{
  "loader": {
    "backend": "explicit stdlib numpy/torch mocks",
    "batches": [
      { "split": "train", "ids": ["h...0", "h...1"], "batch_shapes": { "clip": [2, 3, 2048], "videomae": [2, 3, 1024] }, "targets_match": true, "padding_verified": true },
      { "split": "dev",   "targets_match": true, "padding_verified": true },
      { "split": "test",  "targets_match": true, "padding_verified": true }
    ]
  },
  "validation": { "ok": true, "errors": [] },
  "verification": "stdlib-fixture-tested"
}
```

What this proves: the loader discovers the manifest ids, returns six element
samples, collates finite tensors with the right last dimensions, uses the
official English sentence as the target, and pads variable length sequences
correctly. Add `--keep` to keep the temporary folder for inspection.

---

## 11. Step 7: Extract features on the GPU

This stage runs the repository's existing CLIP and VideoMAE extractors. It is
offline. Make sure the two models are already cached, for example:

```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('openai/clip-vit-large-patch14'); snapshot_download('MCG-NJU/videomae-large')"
```

If the models live in a custom cache, pass it with `--cache-dir` or set
`HF_HUB_CACHE`.

First, a dry run that only prints the plan and touches nothing.

```bash
python3 -m how2sign_pipeline extract \
  --features clip,videomae --splits train --device cuda:0 --dry-run
```

Expected output:

```json
{
  "plan": {
    "features": ["clip", "videomae"],
    "splits": ["train"],
    "device": "cuda:0",
    "limit": null,
    "output": "/home/jovyan/data/how2sign_features"
  },
  "samples": 0
}
```

Next, a tiny real extraction to prove the whole path end to end. Two samples,
one feature at a time.

```bash
python3 -m how2sign_pipeline extract \
  --features clip --splits train --device cuda:0 --limit 2 --resume
```

Expected: a small JSON summary, then feature files under

```
$VIPOSLT_FEATURE_ROOT/features/clip-vit-large-patch14_feat_How2Sign/train/<id>.npy
$VIPOSLT_FEATURE_ROOT/features/mae_feat_How2Sign/train/<id>.npy
```

Each array is shape `[number_of_frames, 2048]` for CLIP and `[number_of_frames, 1024]`
for VideoMAE. The per sample report is written to
`$VIPOSLT_FEATURE_ROOT/extraction_report.json`, with one entry per id and its
shape and status.

Now run the full extraction. It resumes, so you can rerun it safely after an
interruption.

```bash
python3 -m how2sign_pipeline extract \
  --repo-root "$VIPOSLT_REPO" \
  --output-root "$VIPOSLT_FEATURE_ROOT" \
  --features clip,videomae --splits train,val,test \
  --device cuda:0 --batch-size 8 --resume
```

Expected: it processes the pending samples, skips already valid ones
(`"status": "reused"`), and writes `extraction_report.json`. It never downloads
anything and never fabricates a feature for a failed decode. A corrupt array is
renamed to `*.corrupt-<n>.npy` and re-extracted.

Notes:

- `--batch-size` bounds memory. It is not "one model per sample".
- `--limit N` caps the number of samples per split. Use it for pilots.
- `--device cpu` runs without a GPU (very slow) and is useful for a 1 sample
  check.
- `--original-timing PATH` is for reviewed repairs only. When a realigned
  interval starts at/after the media end or overruns by more than the 2 second
  clamp limit, the dataset's original `START`/`END` is substituted only if it
  fits inside the media. Both intervals are recorded in `crop_decisions.json`.
  Do not treat the original segmentation as proof that the signer matches the
  transcript.
- End overruns up to 2 seconds are clamped to the probed media duration and
  recorded (never silently); intervals shorter than one frame are extended by at
  most one frame. Samples the policy cannot represent are recorded in the
  batch's `exclusions.json` by `scripts/review_shards.py` instead of being
  silently dropped.
- Output `val` is written to the model's `dev` folder automatically.

---

## 12. Step 8: Validate the artifacts

This checks the loader contract across everything you produced.

```bash
python3 -m how2sign_pipeline validate
```

Expected output, ending in `"ok": true` and an empty `errors` list:

```json
{
  "output_root": "/home/jovyan/data/how2sign_features",
  "synthetic": false,
  "ok": true,
  "errors": [],
  "splits": {
    "train": { "source_split": "train", "count": 31268 },
    "dev":   { "source_split": "val",   "count": 1715 },
    "test":  { "source_split": "test",  "count": 2196 }
  },
  "fingerprint": "9c1f...ef42"
}
```

What it verifies: every manifest id maps to exactly one feature file and back,
no missing and no unexpected files, last dimensions equal the configured widths
(2048 and 1024), arrays are finite floating point, the English target is present
and equals `en_text`, and the gloss is empty.

Useful flags:

- `--no-features` checks only the configs and manifests, useful before
  extraction for a pilot.
- `--no-strict` prints the report but exits 0 even when there are errors. Use it
  to collect a full list of problems.

---

## 13. Step 9: Train

Run this from the repository root, because the loader reads `./preprocess/...`
relative to the current directory.

```bash
cd "$VIPOSLT_REPO"
python main.py --config configs/how2sign_edm.yaml
```

Expected: the usual ViPo-SLT training log. It loads `configs/How2Sign.yaml` (the
installed artifact), builds the dataset for `train` and `dev`, and starts
training. The run config sets `dataset: How2Sign`, `include_ctc: false`,
`include_pose: false`, English target, `sp_hidden_size: 2048`, and
`mo_hidden_size: 1024`.

---

## 14. Optional: run everything at once

You can chain inspect, prepare, extract, and strict validation in a single
command.

```bash
python3 -m how2sign_pipeline all \
  --repo-root "$VIPOSLT_REPO" \
  --dataset-root "$HOW2SIGN_ROOT" \
  --output-root "$VIPOSLT_FEATURE_ROOT" \
  --features clip,videomae --device cuda:0 --resume
```

Expected: a final JSON like:

```json
{
  "prepared": true,
  "validated": true,
  "splits": { "train": { "count": 31268 }, "dev": { "count": 1715 }, "test": { "count": 2196 } }
}
```

This does not run the installer. Apply the integration (Step 5) separately if you
have not already.

---

## 15. Optional: one real GPU model step

After real features exist, this runs exactly one forward, backward, and optimizer
step of the real model on one batch, with no downloads and no saved weights.

```bash
python3 scripts/model_smoke.py \
  --repo-root "$VIPOSLT_REPO" \
  --output-root "$VIPOSLT_FEATURE_ROOT" \
  --device cuda:0 --batch-size 2
```

Expected output:

```json
{"status": "PASS", "verification": "GPU-tested", "batch_ids": ["h...0", "h...1"], "loss": 12.34, "finite_gradients": true, "optimizer_steps": 1}
```

It requires cached LLM weights in the Hugging Face cache and the repo's cached
assets under `$VIPOSLT_REPO/data/models`. It refuses synthetic fixtures.

---

## 16. Optional: offline static gate

This is a fast, standard library only check of the repository integration and
the generated configs. It prints one line per check and exits non zero on any
failure.

```bash
python3 scripts/how2sign_eval_static.py \
  --repo-root "$VIPOSLT_REPO" \
  --output-root "$VIPOSLT_FEATURE_ROOT"
```

Expected output:

```
PASS compiled: external package and five integration modules
PASS static-checked: dataset and run config keys
PASS static-checked: manifest discovery and period-safe IDs
PASS static-checked: How2Sign train/dev/test selection
PASS static-checked: instruction prompt excludes target variables
```

Run it against a clean, unpatched repo and the discovery and split checks are
expected to FAIL, which proves the checks are real and not hardcoded.

---

## 17. Command reference

All pipeline commands:

| Command | What it does | Writes files |
| --- | --- | --- |
| `inspect` | Reads annotations and media. Reports errors. | only with `--report` |
| `prepare` | Builds configs, manifests, empty gloss dict. | yes, under `--output-root` |
| `smoke-test` | Tiny synthetic run through the real loader. | temporary (unless `--keep`) |
| `extract` | Runs CLIP and VideoMAE on the GPU. Resumable, offline. | feature arrays and reports |
| `validate` | Verifies the loader contract. | a validation report |
| `all` | inspect, prepare, extract, validate. | yes |

Common flags:

| Flag | Meaning |
| --- | --- |
| `--repo-root` | ViPo-SLT checkout. Defaults to `VIPOSLT_REPO`. |
| `--output-root` | Output folder. Defaults to `VIPOSLT_FEATURE_ROOT`. |
| `--dataset-root` | How2Sign root. Defaults to `HOW2SIGN_ROOT`. |
| `--splits` | Comma list `train,val,test`. `dev` is accepted as an alias for `val`. |
| `--features` | Comma list `clip,videomae`. |
| `--device` | `cuda:0` or `cpu`. |
| `--batch-size` | Extraction batch size, bounds memory. |
| `--limit` | Max samples per split, for pilots. |
| `--cache-dir` | Hugging Face cache directory. |
| `--resume` | Reuse valid existing features. |
| `--force` | Overwrite or quarantine conflicting output. |
| `--dry-run` | Print the plan, change nothing. |
| `--strict` | Inspect only: fail on errors instead of reporting them. Validate is already strict by default. |

Installer flags:

| Flag | Meaning |
| --- | --- |
| `--apply-patch` | Apply the integration patch to the repo. |
| `--link` | Create the repo relative artifacts (configs and preprocess). |
| `--revert` | Reverse the patch and remove managed artifacts. |
| `--force` | Allow applying on a dirty tree, or back up a pre-existing artifact. |
| `--dry-run` | Print exactly what would change. |

Get help for anything:

```bash
python3 -m how2sign_pipeline --help
python3 -m how2sign_pipeline extract --help
python3 scripts/install_into_repo.py --help
```

---

## 18. Understanding the output layout

Everything under `$VIPOSLT_FEATURE_ROOT`:

| Path | Role | Safe to regenerate |
| --- | --- | --- |
| `source_manifest.json` | Frozen inventory and fingerprint. | yes, with `prepare` |
| `configs/How2Sign.yaml` | Dataset info config read by `main.py`. Path only. | yes |
| `configs/how2sign_edm.yaml` | Run config for training. | yes |
| `configs/pose_encoder.yaml` | Placeholder, never loaded while pose is off. | yes |
| `annotations/How2Sign/<split>_info.npy` | Extractor manifests with `folder` and `original_info`. | yes |
| `preprocess/How2Sign/{train,dev,test}_info_ml.npy` | Loader manifests. | yes |
| `preprocess/How2Sign/gloss_dict.npy` | Genuine empty `{}` gloss dictionary. | yes |
| `features/<feature_dir>/<mode>/<id>.npy` | The feature arrays used by training. | per feature, resumable |
| `extraction_jobs/<fingerprint>/How2Sign/` | Per run extractor manifests. | yes |
| `features/<feature_dir>/extraction.json` | Cache compatibility fingerprint. | yes |
| `extraction_report.json` | Per sample status and shapes. | yes |
| `reports/prepare_report.json` | Summary of the prepare step. | yes |
| `reports/validation_report.json` | Summary of the validate step. | yes |
| `integration-backups/<id>/` | Backups of pre-existing in-repo artifacts. | no, this is user data |
| `.extraction.lock` | Prevents two extractions in one output folder. | yes |

The fingerprint in `source_manifest.json` lets the tools detect that the source
data changed, without hashing the whole dataset every time.

---

## 19. Modalities

- **Used by the default model:** frontal RGB, as CLIP spatial features
  (`sp_hidden_size: 2048`) and VideoMAE motion features (`mo_hidden_size: 1024`).
- **Preserved but not used:** side camera, pose, depth. Pose mode is not
  supported in the baseline and is set to `include_pose: false`.
- **Glosses and CTC:** `include_ctc` is `false`. How2Sign has no verified
  glosses, so the gloss dictionary is a genuine empty `{}`. The pipeline never
  invents gloss labels.

---

## 20. Resume, force, and safety

- **Prepare is resumable.** Re-running with unchanged source reuses identical
  files and reports `"written": 0`. If a file exists with different content, the
  run stops and asks for `--force`.
- **Extraction is resumable.** Valid existing arrays are reused. Corrupt arrays
  are quarantined and re-extracted. If the model, layer, temporal sampling, or
  crop settings change, the feature cache fingerprint no longer matches and the
  old feature folder is quarantined (with `--force`) instead of being mixed.
- **No downloads.** Extraction sets `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1`.
- **No deletion of raw data.** The dataset is only ever read.
- **Extraction lock.** A second extraction against the same output folder fails
  fast with `Another extraction owns ...`.

---

## 21. Troubleshooting

| Message | Meaning and fix |
| --- | --- |
| `--repo-root does not look like the ViPo-SLT checkout` | The path has no `main.py` or `dataset/loader_ft.py`. Point `VIPOSLT_REPO` at the repo root. |
| `output-root must be outside the repository` | Move `VIPOSLT_FEATURE_ROOT` so it is not inside, above, or equal to the repo. |
| `Repository is dirty` | The repo has uncommitted changes and a patch must be applied. Commit or stash them, or pass `--force` if you are sure. |
| `No integration marker; refusing an unmanaged revert` | There is nothing to revert. Revert only works after an install created the marker. |
| `Patch contains unexpected repository files` | A custom patch touches files outside the allowlist. Use the shipped patch, or update the allowlist intentionally. |
| `Missing prepared artifact ...; run prepare first` | `--link` needs the configs and manifests. Run Step 4 first. |
| `Real extraction requires repository dependencies ...` | The repo environment is missing numpy, torch, transformers, av, or Pillow. Activate the repo environment. |
| `CUDA requested but unavailable` | No GPU is visible. Check `nvidia-smi`, or use `--device cpu` for a tiny test. |
| `Model assets must already be cached` | Download the CLIP and VideoMAE models into the Hugging Face cache, or pass `--cache-dir`. |
| `missing N feature file(s), e.g. [...]` | Extraction is incomplete for those ids. Re-run `extract --resume`. |
| `last dim X != configured Y` | A feature width does not match the run config. Fix the extractor settings, or update the measured width in `configs/how2sign_edm.yaml` and document why. |
| `no samples for required split` | The requested split has no rows in the annotation table. Check the table name and `--splits`. |
| `another extraction owns ...` | Another run holds the lock. Wait for it to finish, or reuse its output folder. |
| Symlink permission denied on Windows | Expected. The installer falls back to copying automatically. |
| `Dataset root does not exist` | `HOW2SIGN_ROOT` or `--dataset-root` is wrong. |
| `duplicate sample ID` | The annotation tables repeat a `SENTENCE_NAME`. Clean the source tables. |

Run any command with `--help` for the full flag list and a one line description.

---

## 22. Running the test suite

The suite is standard library only and mocks numpy and torch, so it runs without
a GPU and without the dataset. Tests that need a real checkout are skipped unless
`VIPOSLT_REPO` points at one.

```bash
VIPOSLT_REPO="$VIPOSLT_REPO" python3 -m unittest discover -s tests -v
```

Expected, on Linux or macOS:

```
Ran 73 tests in 2.9s
OK (skipped=1)
```

The single skip is the numpy only resume test. On Windows use `python` instead of
`python3`.

You can also run the offline static gate from Step 16 as part of your checks.

---

## 23. Uninstalling and reverting

To undo the repository integration, reverse the patch and remove the managed
artifacts. Raw data and your output folder are left untouched.

```bash
python3 scripts/install_into_repo.py --repo-root "$VIPOSLT_REPO" --revert --dry-run
python3 scripts/install_into_repo.py --repo-root "$VIPOSLT_REPO" --revert
```

Expected output:

```
RUN git -C /home/jovyan/serverViPo-SLT apply --reverse /home/jovyan/tools/how2sign_pipeline/patches/viposlt_integration.patch
REMOVE managed artifact /home/jovyan/serverViPo-SLT/preprocess/How2Sign
REMOVE managed artifact /home/jovyan/serverViPo-SLT/configs/how2sign_edm.yaml
REMOVE managed artifact /home/jovyan/serverViPo-SLT/configs/How2Sign.yaml
REMOVE marker /home/jovyan/serverViPo-SLT/.viposlt_integration.json
```

One important detail: if the repo **already** contained the integration patch
before you ran the installer (for example, if you applied it by hand), the
installer treats it as pre-existing and does not claim ownership of it. In that
case `--revert` removes the artifacts and the marker but deliberately leaves your
patch in place, so your own work is not discarded.

After reverting, confirm the tree is clean:

```bash
git -C "$VIPOSLT_REPO" status --porcelain
```

Expected: no output.

---

## 24. Known limitations

- No gloss labels, so CTC is disabled by default.
- Pose mode is not supported and fails fast if requested.
- Only the frontal camera is used. Other views are preserved but unused.
- Expected feature widths are validated against the run config (2048 and 1024).
  If a different extractor setting yields another width, update the run config
  to the measured value and document it.
- Samples whose frontal video is missing or ambiguous are reported, never
  guessed.
- The integration must be applied with `git`. A repo without a `.git` folder
  needs the manual steps in Step 5.

---

## 25. Licence and provenance

How2Sign and ViPo-SLT keep their original licences and attribution. This
pipeline only reads the corpus and generates derived feature caches. It does not
relicense the data. Preserve the upstream licence notices when you redistribute
any generated artifacts.

---

## 26. Project decisions and investigation log (append only)

### 2026-11-28: data, resources, bugs and rolling pilot

- Goal: convert the complete How2Sign train, validation and test splits, run ViPo-SLT feature extraction and training, and compare performance with Phoenix. The earlier validation work was a pipeline pilot, not full How2Sign training.
- Input decision: use full frontal source videos and manually realigned timestamps. The official pre-cut sentence clips use the original timings, which need not align with the manual annotations. Source: [How2Sign downloads](https://how2sign.github.io/).
- Server at inspection: 475 GiB free, one 16 GiB RTX 2000 Ada, 62 GiB RAM, 12 physical CPU cores / 24 logical threads. Reserve 50 GiB. User reports roughly 180 GB free in Google Drive. Drive is planned for verified feature/checkpoint backups; connectivity, account capacity and backup verification remain untested. No user data is automatically deleted.
- The [official Dataverse listing](https://dataverse.csuc.cat/dataset.xhtml?persistentId=doi%3A10.34810%2Fdata33) identifies a split train archive. The alternative [frontal video mirror](https://huggingface.co/datasets/aipieces/How2Sign/tree/main/train_raw_videos), revision `1231830fc1e8d77555a245ca22353b144e168111`, has 83 ZIPs totaling 293,808,596,813 bytes; individual ZIPs are 2.65–4.40 GiB. Its first ZIP's directory had 25 MP4s: 24 match 347 local train annotation rows; one did not match and needs investigation. The entire mirror has not been matched to official data or checked for complete coverage.
- The existing validation pilot produced both CLIP and VideoMAE features for 1,734 of 1,741 records; seven were excluded for duration/sub-frame issues. A five-sample independent re-extraction on 2026-11-28 matched both historical feature arrays exactly, but does not establish the provenance of all cached outputs. The historical CLIP cache fingerprint was manually changed after filtering; treat that history explicitly when evaluating.
- Small CPU-loader and GPU-training benchmarks on existing validation features showed about 6 samples/s over four measured training steps for 0, 4 and 8 workers, with matching inputs; this is too short to identify an optimum. Fresh extraction for five samples took 1:53 CLIP and 0:36.63 VideoMAE including startup. The training diagnostic disabled contrastive and CTC objectives and is not a training evaluation.
- Test annotation parsing bug: `csv.Sniffer` sampled sentence text and incorrectly chose commas in a tab-delimited test file. Fix: determine the delimiter using the required schema columns in the header. The actual test file now parses 2,357 records. Validation-only CLI bug: `--splits` was used for inspection but not passed to preparation; pass it for both `prepare` and `all`. A real validation-only `prepare --pilot` produced 1,741 dev records. Regression tests cover comma-heavy text and subset preparation.
- Rolling processing design: preserve the complete expected annotation IDs first; prepare and extract batches in isolated output roots with both feature types. Batch source videos carry SHA-256 hashes and existing extraction guards remain enabled. Final assembly rejects missing, duplicate, unexpected, altered or incompatible batch records and incomplete feature sets; it requires train, val and test, and checks the 50 GiB disk reserve before copying. It never deletes sources. Synthetic tests demonstrate two batches, missing earlier source, incomplete features, overlap and altered marker rejection. **Experimental: real batch processing, interruption recovery, complete coverage, Drive backup and safe source retirement are not yet proven; do not use for a full run until verified.**
- Current known limits: the final assembly copies features, requiring space for a second feature set plus the 50 GiB reserve. An interrupted final copy leaves an incomplete output directory that must not be used for training; successful output alone gets `ROLLING_COMPLETE.json`. No automatic deletion, backup, extraction scheduling or 50 GiB guard during shard download/extraction is implemented yet. The 50 GiB guard is currently enforced only during final assembly.

### 2026-11-28: first real train-shard pilot

- Downloaded `shard_001_083.zip` from the pinned mirror; its SHA-256 was `42965fbe6a4ae2e01a9de104757804af441cb48a930c768e48f72b83c5d35852`, matching the mirror's published LFS digest. Extracted and decoded two videos, each 1280×720. The other 23 videos were not extracted or decoded in this pilot.
- Initialized the separate full expected ledger: 31,165 train, 1,741 validation and 2,357 test samples, 35,263 total. An independent two-record train-only ledger was used for the pilot; it is not the full dataset.
- Extracted both CLIP and VideoMAE features for one sample per batch. Deliberately interrupted the first CLIP extraction, then resumed it successfully. Validated that batch, temporarily moved its raw video out of its recorded path, extracted the second batch, and assembled both into a strictly checked two-sample pilot output. The original video was restored; no source was deleted. A pilot-only completion marker must never be treated as the full-dataset completion marker.
- Four source-guard tests passed. The focused regression suite ran 68 tests, with one skipped and no failures after a compatibility fix in ViPo's configurable loader. The earlier run found four argument-compatibility errors in that loader; those are fixed. The final-assembly test uses two real samples; it does not prove all annotations, archive ingestion, source backup, long-run operation, or training.
- Google Drive access check: the existing `gdrive:` remote reported 15 GiB total, 6.654 GiB free. It is not the 180 GB-free storage reported by the user. No files were uploaded; the correct Drive access and integrity-checked backup remain unresolved.
- As of this checkpoint the 83-shard automation, verified backup/recovery, sample-exclusion decisions and disk-reserve enforcement throughout downloading/extraction remain unimplemented. Do not start the full rolling run or delete any raw material until those safeguards are implemented and tested. Completion assembly requires all three expected splits and valid, compatible features, with no implicit exclusions.

### 2026-11-28: first full shard prepared

- Unpacked all 25 files from the verified first ZIP into isolated staging after checking available disk and the 50 GiB reserve; ZIP decompression checked member CRCs. Prepared batch `train_shard001` with 347 annotations matched to 24 videos. The remaining unmatched video is retained and needs investigation.
- Added a 50 GiB free-space check to rolling feature extraction before processing and at each yielded sample; this does not monitor temporary checkpoints inside a single sample. The ZIP extraction performed above also had a separate preflight. There is still no complete automated download or backup lifecycle.
- After the additional reserve-guard test, 69 regression tests passed with one skip. The two-sample real resume test happened before this last extraction-code change; its results remain evidence for that earlier code, while the new guard has a synthetic test. A full 347-sample extraction was started with `--resume` and separate logs. Do not assume it has completed or delete raw inputs. Both feature types and strict validation must succeed, and the correct backup destination must be verified, before treating the batch as complete.

### 2026-11-28: Drive decision

- The user deferred connecting the larger Google Drive. Retain the first source ZIP and extracted videos locally; do not use the unrelated existing 15 GiB remote as the planned backup. Continue extraction only while the reserve is respected, and do not retire raw sources until recovery and backup arrangements are verified.

### 2026-11-29: first shard restarted

- The first extraction was no longer running at the next inspection; its log ended without a clear failure. It had produced 49 of 347 CLIP feature files and no completed VideoMAE set. The cause of stopping is unknown. Restarted the same batch with `--resume` in a named `tmux` session, `h2s-shard001`, using a separate append-only resume log. The source ZIP and extracted videos remain on disk; this does not start the other 82 shards. The initial detached `nohup` attempt did not remain running and produced no output.
- Paused the restarted job after the user expressed surprise. At the check after stopping, 50 CLIP feature files existed; no extraction process was running. The reason for the previous stop remains unknown.
- The user subsequently requested continuation. Restarted the same first-shard extraction with `--resume` in `tmux` session `h2s-shard001`; raw files remain in place. This job processes this shard only, and completion and strict validation must be checked separately.

### 2026-11-29: monitoring and stop investigation

- At 08:33 EAT, first-shard train extraction was running in `tmux`, with 56 of 347 CLIP files, no completed VideoMAE set and about 467 GiB disk free. The first 49 CLIP outputs on 2026-11-28 took approximately 28 minutes; sample lengths vary, so this is only a rough rate, not a reliable full-dataset runtime forecast.
- The previous extraction log last changed at 22:27:07 EAT on 2026-11-28, without a recorded exception or termination reason. Visible journal records show an SSH disconnect at 22:25 and user systemd session shutdown at 22:32; neither proves why extraction stopped, and the latter occurred after its log stopped. The machine had not rebooted. System-wide logs and JupyterHub configuration files were not accessible to this account, so OOM, session-management or external termination cannot be conclusively ruled in or out.
- The running JupyterHub idle-culler command shows `--timeout=86400 --cull-every=60 --max-age=0`, i.e. a 24-hour inactivity timeout at inspection. `loginctl` reports `Linger=no`. A tmux session helps survive a terminal disconnect but does not guarantee survival of a stopped user service, culling or reboot. Do not change server-wide settings without the administrator's involvement.

### 2026-11-29: first shard stopped on crop boundary

- At approximately 08:42 EAT, the resumed first-shard job was no longer running; 62 of 347 CLIP sample files existed and VideoMAE had not started. The extraction log reports `End time exceeds video duration` and an empty decode for `-06_nJnhORg-5-rgb_front.mp4`, crop 224.24–225.06 seconds. PyAV measured container and stream duration at approximately 225.058167 seconds: the annotated end exceeds this by approximately 0.001833 seconds. The exact frame-boundary behavior and suitable correction policy require investigation; no crop was changed and no sample was excluded. The earlier overnight stop remains separately unexplained.

### 2026-11-29: crop boundary policy

- Decision: tolerate end-of-video overruns up to 0.01 seconds (10 ms). Clamp only the requested end to the measured container duration and record the original and adjusted times in `crop_decisions.json`; leave the source annotations unchanged. Rationale: the observed 1.833 ms overrun was rejected by strict container-duration comparison even though the adjusted crop decodes successfully. In this case the adjusted crop decoded 19 frames. This threshold is a documented engineering compromise, not a statement that annotation alignment is exact.
- Larger end overruns, starts at or past the video end, invalid or unknown durations and empty video decodes are recorded as skips; extraction continues to later samples. Failures unrelated to an individual invalid crop (for example model initialization or disk exhaustion) still stop the run. Final validation and assembly continue to flag missing features; skipped samples do not silently count as complete and require review.
- The first-shard preflight found 346 unchanged crops and one 1.833 ms adjustment, with no large crop deviations. Regression tests include the tolerance boundary, large-overrun skip, empty decode followed by successful later extraction, and incomplete-final-output rejection. The suite ran 72 tests: 71 passed and one skipped.
- Feature-cache safety: the changed extraction policy changes the cache fingerprint. A narrowly scoped migration accepts only the exact immediately preceding extractor code, identical model/settings/dependency/source identities, and previously saved feature arrays that pass shape/finite checks and whose crops need no adjustment. It preserves the original marker in `extraction.previous-policy.json`. A read-only test against the first shard found all 62 existing CLIP files eligible. Other incompatible caches remain rejected; do not manually edit fingerprints.

### 2026-11-29: repository checkpoint

- Published the configurable ViPo-SLT feature loader and the diagnostic benchmark as commit `8a7945ceb0cd8426554a669e84d24fdf70269675` in [serverViPo-SLT](https://github.com/gum-kelvin/serverViPo-SLT). Five loader integration guard tests passed, as did a short two-worker loader check using existing validation features. This does not establish a training speedup. An initial isolated-checkout benchmark failed because its How2Sign manifest link was absent; after linking the existing manifest in that temporary checkout, the check passed. The temporary link and data were not committed.
- First train-shard status at 08:56 EAT: extraction running, 66 of 347 CLIP features complete; VideoMAE has not yet started. The 10 ms policy allowed the prior boundary sample to be extracted. All raw files remain in place.

### 2026-11-29: first train shard validated

- At 15:09 EAT the first shard's extraction had completed: 347 CLIP arrays and 347 VideoMAE arrays; the extraction report recorded zero skips. Strict validation subsequently returned `ok: true`, zero errors, and 347 train records. One end time was clamped by 1.833 ms under the documented 10 ms policy. The archive's unmatched 25th video still needs investigation; this batch milestone does not establish full-dataset coverage or training readiness.
- About 465 GiB remained free on the server. No raw files were deleted. Only the first of 83 train archives has been processed; the other archives do not start automatically. The user is arranging a separate larger Google Drive connection; its capacity, upload, and restore have not yet been verified on the server.

### 2026-11-29: larger Drive connected

- At 15:29 EAT, `rclone about researchdrive:` succeeded and reported 400 GiB total, 386.019 GiB free. Authentication and quota access were verified; a test upload and restore remain outstanding. The connection uses rclone's shared client ID, for which rclone displays a retirement warning. The existing `gdrive:` remote was retained; the unused `drive400gb:` configuration was removed at the user's request without deleting Drive files.
- No train extraction was running at the check. The completed and strictly validated first archive covers 347 train annotations; the remaining 82 archives had not started. The Drive connection does not automatically launch or back up the run.

### 2026-11-29: remaining train archives started

- User requested starting the remaining archives. A sequential runner `scripts/run_train_shards.py` was started in detached `tmux` session `h2s-train-runner`, configured for archives 2–83. It downloads the pinned archive, checks expected size and SHA-256, verifies ZIP member paths and CRCs on extraction, records unmatched video names, prepares the batch, runs CLIP and VideoMAE with resume, and validates output. It records crop skips for review and stops on unexpected failures. The 50 GiB reserve is checked before downloads and archive extraction and at extraction sample boundaries; it is not a hard operating-system quota.
- As of launch, shard 2's archive was SHA-256 verified and unpacked; 25 videos matched 320 training annotations, and extraction started. The runner status is `data/how2sign_evaluation/rolling-pilot-20261128/train-runner-status.json`; per-shard extraction and runner logs live alongside it. The first archive remains validated, with raw files retained.
- A small non-sensitive test file was uploaded to `researchdrive:ViPo-SLT-backups/connection-tests/drive-connection-test-20261129.txt` and read back. Both SHA-256 digests matched `c1306cdab84a99d7c7689d0c12ec1d40a463828878f92cd1510e8f381df89538`. This checks basic upload/read access, not large-archive backup or recovery. The test file was retained on Drive.
- No raw material is automatically deleted and no archive backup is automated at this point. Therefore the runner may stop at the disk reserve before all 83 archives finish. Previously existing files and prior failed downloads are retained for review; partial extraction remnants are not automatically removed. `tmux` is not a guarantee against user-service shutdown or server reboot.
- Runner tests cover checksum-verified download resume, unsafe ZIP names, existing video corruption, recorded skips and the reserve guard. The combined regression suite ran 77 tests: 76 passed and one skipped. These are primarily synthetic safety tests, not proof that all 82 remaining archives will complete without error.
- Started copying the validated first archive to `researchdrive:ViPo-SLT-backups/raw-train/1231830fc1e8d77555a245ca22353b144e168111/shard_001_083.zip` in `tmux` session `h2s-shard001-backup`. Its log is `shard001-drive-backup.log`. A remote full-file readback and SHA-256 comparison is required before considering it verified; upload start alone is not a backup confirmation. No raw source deletion was initiated.

### 2026-11-29: approved verified-backup cleanup

- The user authorized removing a shard's local ZIP and extracted videos only after both feature sets pass validation and the raw ZIP has been uploaded to `researchdrive` and verified. Features, annotation ledgers, logs, exclusions and backup verification records must be kept. Shards with skipped samples must retain raw data for investigation until explicitly resolved. Archive names, source hashes, exact deleted paths and recovery location must be recorded; cleanup must never act recursively or on unverified data.

### 2026-11-29: verified-backup worker started

- Added `scripts/backup_completed_shards.py`, started separately in `tmux` session `h2s-verified-backup`. It waits for completed batches, checks both feature sets and cache markers, uploads each pinned raw ZIP, and reads the entire remote ZIP back to compare its byte count and SHA-256 with the pinned mirror. It validates features again before removing exact matching local MP4s and the local ZIP. It preserves unmatched videos, features, manifests, logs and a `train-shardNNN-backup.json` certificate listing removed and retained paths. No recursive deletion is used. It retains raw data on a mismatch, failed upload, failed verification, skipped sample or changed file.
- It waits for the separately started first-shard upload to finish before handling shard 1. A partial cleanup can resume from its backup certificate; remote content and feature validation are checked again before continuing. The extraction runner checks completed batch results before re-downloading on a subsequent restart. The already-running extraction process uses the version loaded when it started; a restart picks up this later change.
- Synthetic tests cover failed remote hash, skipped features, verified cleanup, interruption/resumption and preservation of unmatched and unrelated files. The combined suite ran 81 tests: 80 passed, one skipped. A full-sized Drive readback and actual cleanup were not yet completed at the time this was written. Monitor `verified-backup.log`, `shard001-drive-backup.log`, per-shard backup certificates and `train-runner-status.json`. The Drive has finite capacity; a failed upload or insufficient quota must be addressed before cleanup can proceed.
- Added an explicit guard refusing cleanup if the shard's raw directory or its parent is a symlink, plus a synthetic regression test. The combined suite then ran 82 tests: 81 passed and one skipped. The backup worker was deliberately interrupted and restarted to load this guard; the resulting `KeyboardInterrupt` in its log is from that deliberate restart, not an extraction failure. The train extraction continued independently.
### 2026-11-29: boundary correction and run supervision

- A shard 2 sample was incorrectly skipped because duration division produced `91.216125` seconds while the decoder's multiplication produced `91.21612499999999`. Its strict comparison rejected the tiny floating-point difference. The crop now uses the decoder's exact calculation; the existing 10 ms boundary tolerance and larger-deviation review policy remain unchanged. The original annotations are preserved. Existing feature markers migrate only after model, settings, source and code compatibility and feature validation checks; altered boundary frames must also be shown equivalent. Assembly recognizes only these two audited extraction versions so previously completed batches remain usable without mixing unrelated settings.
- Reprocessed the affected real sample, then validated shard 2: 320 CLIP and 320 VideoMAE arrays, zero missing and zero skipped. Shard 1 remained validated at 347 samples. The runner and backup worker were deliberately paused and restarted to load the fix; `KeyboardInterrupt` entries at that time are intentional. The backup worker now waits when a result is marked for review, preventing it racing an in-progress repair. Shard 2 backup and full remote readback must finish before approved cleanup; features are not automatically backed up by this raw-archive worker.
- Started `scripts/supervise_run.py` in detached `tmux` session `h2s-supervisor`. Every minute it writes `progress-summary.json`, checks the train and backup sessions, and records local events in `supervisor-alerts.jsonl` and `supervisor.log`. It restarts unexpected session losses and selected transient network failures, with a maximum of three restart attempts per worker per hour. It does not automatically restart a reported integrity or other unclassified failure, and it will not spawn a second worker when its lock is held. A 15-minute extraction-log gap raises an advisory without killing the job. These local alerts are not email or phone notifications.
- To intentionally stop workers without automatic restart, create `supervisor.pause` in the rolling run directory first; remove that file to re-enable supervision. This supervisor is itself a `tmux` process, so it does not survive a server reboot or user-service shutdown by itself. The server's JupyterHub idle timeout is 24 hours; persistent recovery after such events needs an administrator-managed service or equivalent configuration. Remote backup capacity and local disk reserve remain finite.
- Verification: the real shard 2 repair and validation passed; supervisor tests cover failure classification and the worker lock guard. The complete regression suite ran 97 tests, with one skipped, against a temporary ViPo checkout based on `b3f9d9a` with the integration patch applied in its working tree. Using the latest already-integrated ViPo commit directly caused four installer-test failures because those tests expect the patch to start unapplied; this is a test-fixture limitation. The actual auto-restart path has not yet been tested by interrupting the production run.
### 2026-11-29: email alerts requested

- The user requested email alerts. The supervisor can now submit each local alert through the server's `/usr/sbin/sendmail` when `H2S_ALERT_EMAIL` is set; the destination is supplied at launch rather than stored in the code. Email submission failures are logged and do not interrupt supervision. The local JSONL alert log remains the durable record. Submission to the local mail queue does not prove delivery; mailbox confirmation is needed. A test email was submitted and remained queued at the initial check.
- Restarted only the supervisor with the requested address configured; train extraction and backup continued. Four focused supervisor tests passed, covering retry decisions, lock guarding, email submission and email failure handling. Email alerts cannot report an outage of the supervisor or server while it is down.
### 2026-12-01: review of train shards 8 and 10

- Reviewed the seven distinct skipped annotations observed so far while the train run continued; the shard 10 review is a snapshot, not its final result. The approved 10 ms end-overrun limit remains unchanged. Shard 8 remains `needs_review`, and its raw files are retained. Shard 10 remains in progress; no extraction, result or decision files were edited during review.
- Shard 8: `01Dnm-s8rNI_6-3-rgb_front` is 52.60–66.30 s against 65.958333 s duration (341.667 ms over). `01G_nWgaYAQ_10-3-rgb_front` is 88.30–88.31 s, only 10 ms; the source is 24 fps and the interval contains no frame. Nearby frames include 88.291667 s and 88.333333 s.
- Shard 10: `09cQe0gC2-0_14-8-rgb_front` exceeds duration by 275 ms; `0ACeI3_jN3k_23-8-rgb_front` by 143.333 ms; `0AL_w4FP-vA_11-8-rgb_front` by 310 ms; and `0C6TSfqie_Y_7-8-rgb_front` by 31.667 ms. `09KiqMdCSKc_16-8-rgb_front` is 64.64–64.65 s, only 10 ms, with no 24 fps frame in the interval; nearby frames include 64.625 and 64.666667 s. One skipped annotation may produce two feature-specific skip entries; count unique sample IDs.
- Downloaded the original train timing CSV from the [dataset authors' download script](https://github.com/how2sign/how2sign-data/blob/master/download_how2sign.sh), Google Drive file `1kE10vaZh_LQvZtBvT-jxT5nR9DXU6H7N`, into `data/how2sign/how2sign_train.csv`. Size 5,603,209 bytes; SHA-256 `dcec3edab931833bdaeb8469c264d42aee5744a9a999a35a9f8ac15afa3376f1`. Compared with realigned intervals, original timings respectively are 49.25–62.95, 63.81–70.75, 67.18–68.65, 116.31–120.56, 71.64–76.06, 76.98–85.96 and 65.10–66.91 seconds for the samples in the preceding bullets. The [dataset website](https://how2sign.github.io/) describes the original timestamps as How2 segmentation and the realigned timestamps as manually aligned; substituting originals is not evidence that the signer matches the transcript. Treat these as candidates for visual review, not automatic repairs.
- Do not silently clamp the overrun cases or enlarge 10 ms intervals: doing so would change the selected content without evidence of correct signing. Preserve both raw and annotation records and reconcile these IDs into the final manifest's exclusion/review ledger. The two 10 ms intervals are likely annotation defects, not proven decoder corruption; both videos decoded frames near their boundaries.
- Fixed misleading 15-minute stall alerts: the supervisor now considers newly written CLIP/VideoMAE feature files as well as extraction-log updates. VideoMAE can make progress while the log is quiet. The advisory still does not kill jobs and can be raised for a genuinely long sample. Five focused tests passed, including quiet-log/recent-feature behavior. Restarted only the supervisor to load the change; train extraction and backup were not stopped. Email delivery remained unverified and previously timed out on SMTP port 25.
### 2026-12-01: CPU video decoding worker investigation

- With train shard 11 running, measured CPU-only decoding and RGB conversion of six real 2–3 second segments from six distinct videos, with SHA-256 over all decoded RGB bytes. A first exploratory serial/2/4-thread run took 5.076/3.075/2.165 s. The subsequent repeatable script run, including hashing, took 6.305/4.391/3.279/2.615 s for 1/2/4/8 threads respectively; frame counts and hashes matched the first run for all six clips. This is one ordered trial per setting, with a concurrent GPU extraction and possible filesystem cache effects. Eight workers on six videos cannot exercise eight concurrent tasks. It is not an end-to-end throughput benchmark and does not establish feature equivalence or a production speedup.
- Reproduction tool: `scripts/benchmark_decode_workers.py <batch/source_manifest.json> --workers 1 2 4 8`. It needs retained videos and PyAV; it does not modify videos or features. The original results with IDs, counts and hashes are in the rolling run directory as `decode-worker-benchmark-20261201.jsonl`. A separate 20-second one-second-interval GPU utilization sample while shard 11 was running averaged 93%, with 18 of 20 readings at 100%; this short window is not representative proof of the full archive bottleneck.
- Decision: parallel, bounded CPU prefetch is worth implementing and measuring, with checks for identical feature outputs, memory bounds, interruption/resume and compatibility with prior feature fingerprints. The current production extractor was not modified or restarted by this investigation; merely increasing worker count in the separate decode check does not speed up the running conversion.
### 2026-12-01: isolated CLIP prefetch pilot started

- At 04:10 EAT, started `scripts/prefetch_pilot.py` in `tmux` session `h2s-prefetch-pilot` while production extraction and verified backup continued. Six already-extracted short segments from train shard 11 were selected from one source video. Copied the source video and reference arrays to `data/how2sign_evaluation/rolling-pilot-20261128/prefetch-pilot-20261201/`; the 315,453,907-byte copy matched the source SHA-256 `0369932c13647e0afd39345878a60215e24f0f930322604b12ac9d5a5545b772`.
- This isolated experiment loads the same CLIP model, batch size 8, two scales and decoder; compares serial decoding with two decoding threads and at most two queued results; then compares both arrays against copied production references using `rtol=1e-4`, `atol=1e-5`. The pilot requires 6 GiB of free VRAM to start and limits its PyTorch process to 30% of total GPU memory. It shares GPU compute with production, so timings can include contention and may slow the main run; a memory fraction limits the pilot's PyTorch allocations, not all GPU activity.
- Monitor `status.json`, `pilot.log` and, once complete, `results.json` in the pilot directory. This is a small proof of concept using six clips from one video. It is not integrated into the production converter and does not test production interruption/resume or prior-batch fingerprint compatibility. Those are required before enabling it in the production workflow. Its results and speedup were not available at launch.
### 2026-12-01: isolated CLIP prefetch pilot results

- The pilot finished at 04:13:36 EAT. Serial extraction took 105.627 s; two-thread prefetch took 102.556 s, a 3.071 s (2.91%) reduction in this single comparison. All six prefetch arrays had the same shapes and zero maximum absolute difference against both serial arrays and their copied production references. Peak pilot GPU allocation was 2,539,346,432 bytes; max process RSS was 2,260,368 KiB. Raw timings, dimensions, differences and limits are retained in `prefetch-pilot-20261201/results.json`.
- The difference is too small to establish a reliable gain: six short clips from one video, only one run per mode, serial always first, and shared GPU contention with production. The pilot does not use production's checkpoint-writing path, and no production interruption/resume, byte-budget limit or fingerprint migration was verified. No production prefetch change was enabled. A repeated, counterbalanced comparison over more diverse segments with timing by stage is needed before deciding whether to integrate it.
- At 07:45 EAT the runner had advanced to shard 12. Shards 8, 10 and 11 remained `needs_review`, with 2, 5 and 10 distinct missing samples respectively; their raw sources were retained. Of shard 11's ten crop skips, three end beyond video duration and seven start at or beyond video duration. Six of the latter share `0Esq_TAc-1Y-5-rgb_front.mp4` (137.75 s duration; annotation starts 143.32–169.55 s); these need source/timing investigation, not silent clamping. One other starts at 43.71 s in a 35 s video. Runner, backup and supervisor sessions were active; email delivery remained unconfirmed with SMTP errors.
### 2026-12-01: eight-worker request

- The user requested eight workers in the main run. A read-only decode test on twelve short shard 12 clips from distinct videos took 12.199 s with one thread and 5.661 s with eight; all frame counts and RGB hashes matched. This is one ordered trial including hashing, not a full CLIP comparison. Full details are retained in `decode-worker8-validation-20261201.jsonl` in the rolling run directory.
- The running extractor is a serial iterator and has no production worker-count setting. The eight-worker test exercised decoding only; the earlier two-worker GPU pilot did not test production checkpoints, interrupted resumption, bounded decoded-video memory, or feature fingerprint compatibility. Eight workers therefore were not enabled in production on the basis of these tests. Implementation and validation of those safeguards remain outstanding. The production run continued unchanged.
### 2026-12-01: eight-worker production decoder

- At the user's explicit request, implemented ordered CPU video prefetch using up to eight threads for CLIP and VideoMAE. The GPU model remains in the existing extraction process. Frames are handed to the existing extractor in manifest order; a mismatched order fails closed. The queue is limited to eight samples and an estimated 4 GiB of decoded frames; an individually oversized sample is decoded synchronously. This is an estimate, not a hard limit on total process RAM, and actual worker activity depends on sample duration and the memory budget.
- The extractor revision fingerprint is `01fb55535d593ab489aa42f59321f714446a3a16f40bd58f9f85d603f357fe27`. Resume accepts the immediately preceding audited serial extractor only after the existing settings/source checks and array validation; it preserves the previous marker for audit. Final assembly recognizes the explicitly audited revisions under the same crop policy. Other extraction settings remain subject to the existing compatibility checks.
- Tested serial versus prefetched frames for 12 real shard 12 segments: all frame counts and RGB hashes matched, with eight outstanding tasks observed (serial 11.5 s; prefetch 3.9 s, including hashing and concurrent production activity). A real isolated CLIP resume reused an existing array, wrote an audit marker, regenerated another `(433, 2048)` array and matched its production reference exactly (maximum absolute difference 0). Four focused tests cover queue ordering, the estimate budget, oversize synchronous fallback and resuming with remaining records. The full regression suite ran 104 tests, one skipped. These tests do not establish throughput or validate every possible interruption.
- Paused and restarted the train runner at 08:06 EAT to load the change; earlier samples and checkpoint files were retained. The supervisor was temporarily paused during the switch and then re-enabled; backup continued. The runner revalidates completed batches before resuming shard 12. A `KeyboardInterrupt` in the runner log at the switch is intentional. Email alerts remain unreliable. Revert, if needed, requires restoring the prior extractor and rolling compatibility code and handling the new revision's markers; do not simply delete completed features or force a mixed run.

### 2026-12-06: crop policy v2, review repair and exclusion ledger

- At the project lead's request, resolved the train-shard `needs_review` backlog instead of retaining whole shards indefinitely. This supersedes the 2026-12-01 caution against clamping for the bounded cases below; every changed interval is recorded in `crop_decisions.json`, and the previous decision file is archived by SHA-256 before rewrite.
- Crop policy v2 (`version: 2`): an end overrun up to 2.0 s is clamped to the probed container duration (`end_clamped_to_duration`) with the original end, duration and overrun recorded; an interval shorter than one source frame is extended by at most one frame (`end_extended_to_frame`); and `--original-timing PATH` substitutes the dataset's original START/END only when the realigned interval cannot be represented and the original interval fits inside the media (`original_timing_fallback`). A packet-level probe of checked sources showed the last packet end equals the container duration, so clamping does not discard frames present in those files. Original annotations are not modified. Original timings are How2 segmentation, not proof that the signer matches the transcript; the four fallbacks are recorded for review.
- Added `how2sign_pipeline/exclusions.py` and a per-batch `exclusions.json`. Each entry records id, source id, reason, start/end/duration/overrun, original timing where available, source-video skip count, video size, decision and recoverability. `check_batch` accepts an absent feature only when it is a recorded crop skip or an exclusion; `assemble` omits excluded samples and writes `EXCLUSIONS.json` into the final output.
- Repair result across the 21 review shards through shard 37 (112 distinct skipped samples): 56 samples now have both feature arrays - 50 end clamps, 4 original-timing fallbacks and 2 frame extensions - and 56 are excluded (shards 11: 9, 17: 2, 18: 2, 19: 3, 26: 3, 30: 6, 31: 2, 33: 4, 34: 1, 35: 10, 36: 14). All 21 shards report `passed`; no review shard remains unresolved. Excluded samples are recoverable only if a correct source video is reacquired; their remote raw-archive backup is retained.
- Added `scripts/review_shards.py` to classify and apply this policy. It is read-only by default; `--extract`, `--write-exclusions` and `--recheck` are explicit. The supervisor now records a review backlog and projects time to the 50 GiB reserve from an hourly disk sample, alerting when the reserve is projected within 48 hours.
- Verification: the focused suite (crop policy, exclusions, train runner, rolling assembly, review helper) ran 26 tests in the reconciled checkout and passed. The full local suite ran 116 tests: 106 passed, 9 errors from the pre-existing installer git-clone fixture against the dirty ViPo checkout, and 1 skipped.
- Operational: the backup worker and supervisor were deliberately restarted to load the exclusion-aware and alerting code; `KeyboardInterrupt` entries at those times are intentional. The train extraction continued.

### 2026-12-13: train archive extraction completed; coverage gap remains

- The train runner processed all 83 archives and finished the range. Every completed shard reports `passed` after review: 91 exclusions (52 start at or beyond the video end, 26 end overruns beyond the 2 s clamp limit, 13 empty decodes), recorded in per-batch `exclusions.json`. The 13 empty decodes are one truncated source, `CH7AviIr0-0-8-rgb_front.mp4`: its metadata says 158 s but its packets stop at 89.0 s.
- 29,352 of 31,165 expected train samples were represented in a prepared batch (94.18%). 1,813 samples from 139 source videos were never present in any unpacked shard, and no copy exists under the local How2Sign data. Final usable train coverage from this archive is 29,261 samples (93.89%) after exclusions. These 1,813 samples are **not** excluded yet; they need a source decision, and final assembly fails closed until they are resolved or formally excluded.
- The pinned train archives therefore do not contain every annotated train video. Recovering the remainder needs the original How2Sign source or another verified copy.
- Backup/cleanup: 79 shards verified and cleaned; the four most recently resolved shards (78, 79, 80, 82) are queued. Val remains 1,734/1,741 features from October; test conversion has not started (0/2,357).

### 2026-12-21: How2Sign training analysis and restart plan

- **What this covers.** We trained the ViPo-SLT translation model on the assembled How2Sign features and it produced a very weak result. This entry records what was run, what the logs and code showed, what is probably wrong, and what to change before restarting. It is an analysis entry: no new training was started after it.
- **Data used.** The training root is `/home/jupyter-gkelvin1/Ahhh/data/how2sign_training`. Its manifests hold 28,769 train, 1,717 validation and 2,302 test samples. They are the converted How2Sign features after (a) 1,813 train samples that had no source video were recorded as exclusions, (b) 91 train samples were excluded for timing/empty-video reasons, and (c) 492 train, 17 validation and 46 test samples shorter than 14 combined frames were filtered from the manifests because the model's temporal encoder cannot process them. The original manifests are kept as `*_info_ml.npy.unfiltered`, and the removed IDs are in `reports/architecture_minimum_*.json`.
- **How it was trained.** The model is `bigscience/mt0-large` with LoRA rank 16 applied to the `q` and `v` attention projections, batch size 4, gradient accumulation 4 (so 16 sentences per LLM update), bf16 for the frozen language model, gradient checkpointing, and the How2Sign EDM config. The run used 2 warmup epochs (the config says 10; this was overridden), then up to 100 training epochs with early stopping. Hardware was one 16 GiB RTX 2000 Ada GPU.
- **What happened.** The run early-stopped on 2026-12-19 after 35 epochs following warmup, after about 43.5 hours. The best validation BLEU-4 was **0.8599**. The final test scores, using that best checkpoint, were BLEU-1 **9.8685**, BLEU-2 **3.5829**, BLEU-3 **1.6290**, BLEU-4 **0.8323** and ROUGE-L **0.1066**. The generated sentences are fluent English but often repeat a phrase and do not match the reference meaning.
- **The paper numbers are a guide, not a target.** The ViPo-SLT README reports PHOENIX2014-T at BLEU-4 27.1 / ROUGE-L 25.8 and CSL-Daily at 51.5 / 54.5. Those are different datasets, use pose features as well as RGB, and the published recipe is not fully reproduced here. How2Sign is also larger, longer and more varied than Phoenix, so a lower score is expected. A score below 1 is still far outside that expectation and points to a training problem, not just a harder dataset.
- **Two earlier crashes were fixed before the final run.** The first attempt crashed during validation with `Conv1d` kernel size 5 against an input length of 2, and its training loss became `nan` after the first parameter updates. The cause was ultra-short sequences and unstable updates. We filtered samples below 14 combined frames, added a finite-gradient check, skipped batches whose loss is not finite, and clamped the contrastive temperature (`logit_scale`). The final run had **zero** `nan` losses but still skipped **3,788** optimizer steps whose gradient norm was not finite (about 1.5%). The best checkpoint is `how2sign-edm-run-20261217b/best_model.pt`.
- **What the checks showed.** These were run against the best checkpoint:
  - *Can it learn at all?* We trained on 2 fixed sentences for 200 steps. Loss fell from 3.39 to about 0.0016 and the model then reproduced both reference sentences exactly. So the data loader, model wiring, LoRA path and generation code can learn.
  - *Is it overfitting?* No. Cross-entropy (how surprised the model is by the correct next word; lower is better) was **2.719 on a train batch** and **2.578 on a validation batch**. A model that had fitted its training data would be much better on train than validation.
  - *Is it using the signing input?* Only weakly. The validation cross-entropy was 2.578 with the real visual features, 2.672 with them zeroed, and 2.703 with them shuffled between sentences. The gap is small: about 0.1.
  - *Is the contrastive objective useful?* It scored 0.673 on a train batch but 2.474 on a validation batch, so it is not generalising. Its temperature had grown to 4.153, close to the 4.605 clamp.
  - *Is LoRA actually updating?* Yes. The saved LoRA `B` weights are non-zero.
  - *Is the loss log honest?* No. The epoch loss is divided by `accumulate_grad_batches` (4) and never multiplied back, so the printed 0.85 is roughly one quarter of the real average loss.
  - *Is BLEU measured wrongly?* No. It uses sacreBLEU with the standard `13a` tokenizer.
  - *Is validation running as configured?* No. The loop validates every epoch; `validation_interval` is not used.
- **Most likely reasons for the weak result, in order.**
  1. **Too little training.** The run stopped at 36 epochs, and the learning rate had already dropped from 2e-4 to 4e-5 because the plateau scheduler reacted to very noisy BLEU values below 1.
  2. **Limited trainable capacity.** LoRA rank 16 on `q` and `v` only, with `mt0-large`. The paper configs use `mt0-xl` and longer schedules.
  3. **Weak contrastive learning.** With batch 4 there are only a few negatives per step, and the mean pooling ignores padding. Gradient accumulation does not enlarge the contrastive batch.
  4. **No pose input.** The paper's model uses pose plus RGB; How2Sign pose is not supported here.
  5. **Noisy checkpoint selection.** Best-model choice and LR decay are driven by BLEU-4 values below 1, where noise is larger than the signal.
  6. **Data gaps.** About 6% of train tokens are absent (1,813 missing samples plus exclusions), and 555 short samples were filtered.
  7. **Tight GPU memory.** The run used about 15.8 of 16.4 GiB, limiting batch size and sequence length.
- **Measures to take before restarting.**
  - *Make the logs honest:* print LLM cross-entropy, contrastive loss, gradient norm and learning rate separately; do not divide the epoch loss by accumulation.
  - *Fix validation cost and noise:* validate every 3 epochs (or as configured), use greedy or beam-3 decoding during training, and keep the best checkpoint by a smoothed score or validation loss as well as BLEU.
  - *Train longer:* use a cosine learning-rate schedule or much higher patience, and plan for 60-100 epochs after warmup. Do not early-stop on a noisy BLEU-4 below 1.
  - *Restore warmup:* use the configured 10 warmup epochs, or run a short ablation that justifies fewer.
  - *Increase capacity:* try LoRA rank 32 or 64 and include `k` and `o` projections (or all linear layers).
  - *Test the larger language model:* try `mt0-xl` with batch 1-2, bf16 and gradient checkpointing. If it does not fit in 16 GiB, keep `mt0-large` and report the difference.
  - *Fix or drop contrastive:* use masked mean pooling and a larger effective negative set (memory bank or gradient cache), or disable contrastive for the How2Sign baseline. At batch 4 it is currently adding noise.
  - *Reduce memory pressure if needed:* cap very long visual sequences (for example 1,000 frames) to allow a larger batch.
  - *Improve data coverage:* recover the 1,802 sentence-clip samples if the boundary trade-off is accepted, or state the 93.9% train subset in every result.
  - *Check feature quality:* inspect a few extracted clips against their videos to confirm the crop covers the signer.
- **What is not proven.** None of the measures above has been tested yet. They may improve the score substantially, but they may not reach the paper numbers: How2Sign is harder, pose is missing, and only one 16 GiB GPU is available. The current run is a baseline, not a final model. Its best checkpoint, logs and configs are preserved in `/home/jupyter-gkelvin1/Ahhh/data/how2sign_evaluation/how2sign-edm-run-20261217b`.

### 2026-12-22 — How2Sign audit before a second training run

**Decision.** Preserve the features and the December baseline. Fix the short-input path and freeze a reproducible evaluation set before further training. The pipeline processed every available train and test archive. The checkpoint is useful for diagnosis. Its translations are too unreliable for live use.

This entry updates the 21 December interpretation. The CITT snapshot covers 1 November through 4 December only. Evidence includes the December project conversation and recorded tool results, the original handoff, the rolling ledgers, all three training attempts and the PHOENIX run directories. The checks below did not change training code, data or weights.

#### 1. Which samples actually reached ViPo

| Split | Realigned annotations | Feature pairs | Removed below 14 | Loader records | Still at 14–15 | At least 16 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 31,165 | 29,261 | 492 | 28,769 | 105 | 28,664 |
| Validation (dev) | 1,741 | 1,734 | 17 | 1,717 | 7 | 1,710 |
| Test | 2,357 | 2,348 | 46 | 2,302 | 10 | 2,292 |
| Total | 35,263 | 33,343 | 555 | 32,788 | 122 | 32,666 |

Conversion coverage was 94.56% before the architecture filter. Loader coverage was 92.98%. The final column is a diagnostic count for the current unpadded encoder. Permanently discarding more examples would bias evaluation against short utterances. These are sentence counts. Actual optimizer exposure also depends on sampling, dropped batches and rejected updates.

- I compared the active NumPy records against the [How2Sign annotations](https://how2sign.github.io/) on disk, including the original validation TSV backup. I found no cross-split collision of active file IDs, source video names or VIDEO_IDs. Train and test texts matched. Eight validation targets differ only in double quotation marks. Validation crop timestamps match the historical manifest. Rebuild targets consistently from the canonical files and preserve the old scoring set for paired comparisons.
- I read every converted array, including those later filtered. All 33,343 CLIP and 33,343 VideoMAE files matched the unfiltered IDs, had nonempty float32 matrices of width 2,048 and 1,024 respectively, contained finite values and were not entirely zero. Train and test motion window counts agreed with 16 frames, stride 8 and repeated last frame for shorter inputs. These checks establish file integrity. Signer visibility, sentence alignment and semantic content still require inspection.
- In `data/how2sign_evaluation/rolling-pilot-20261128`, the full and test ledgers account for every expected ID. Missing files in each stream exactly matched each batch's exclusions. The 26 train and two test batch validation reports marked false contain only those expected missing files. Preserve both the raw validation result and a separate reconciliation result.
- The [pinned source](https://huggingface.co/datasets/aipieces/How2Sign/tree/1231830fc1e8d77555a245ca22353b144e168111) lacked 139 exact train video names covering 1,813 annotations. Among available train videos, 52 crops started at or past the end, 26 exceeded the clamp limit and 13 decoded no frames. Test had eight late starts and one excessive end. October validation excluded seven. The old test parsing failure came from inferring a delimiter from sentence punctuation. Header-based parsing now reads all 2,357 rows.
- The 56 repairs were an interim count. Comparing prior skipped IDs with current adjusted IDs gives 57 recovered train pairs (50 clamps, five original-timing fallbacks, two extensions). Across all train batches including immediate adjustments, there were 93 clamps, five fallbacks and four extensions. Of the clamps, 88 exceeded 10 ms, up to 1.938333 s. Test had seven clamps, up to 1.286667 s. Policy v2 accepts overruns through two seconds. Both tolerance branches currently clamp. Flag small rounding fixes separately from larger truncations. All four train extensions fell below the loader threshold.
- The earlier clip inventory found **1,802 of 1,813** missing-video names and **24 of 91** other train exclusions, giving **1,826 candidate clips** and 78 unmatched train annotations. Only the 1,802 are flagged in the missing-video ledger. The other 24 come from the recorded 13 December inventory. A name match proves neither decodability nor equivalence to manually realigned timing. Keep any recovery in a separately labelled training variant and hold evaluation fixed. The seven dev and nine test exclusions do not establish that every alternate source is exhausted.

#### 2. Why the three training attempts behaved differently

The run folders below are under `data/how2sign_evaluation`. The four saved files for the last run (`main.py`, `edm_ddp.py`, `loader_ft.py`, `ff.py`) matched the active ViPo code byte for byte.

1. `how2sign-edm-run-20261216` crashed in the temporal encoder. A convolution received length 2 with kernel size 5. The subsequent filter used 14 combined CLIP rows plus VideoMAE windows as the minimum.
2. `how2sign-edm-run-20261217` recorded 79,819 non-finite loss warnings. The first was epoch 0, iteration 24. That follows the first invalid update at iteration 23 in the replay. Checking forward loss alone allowed an invalid gradient to reach the optimizer. Treat that attempt's checkpoint as failed.
3. `how2sign-edm-run-20261217b` guarded the gradient norm and finished. It skipped **3,788 of 66,526 scheduled updates (5.69%)**, leaving 62,738. The discarded groups contained 60,608 example presentations across epochs. Each bad example could discard valid neighbors in the same accumulation group.

**Reproduced cause.** In ViPo `modules/ff.py`, the actual path uses two unpadded kernel-5 convolutions, each followed by stride-2 pooling. Output length is `floor((L - 12) / 4)` for valid inputs. The minimum is **16**. The length tracker uses true division and the attention mask casts to integers. At 14 and 15 the computed 0.5 and 0.75 both become zero. Alone these inputs failed the final pooling operation. In a mixed batch with length 40 they masked every key, giving non-finite attention outputs and gradients. Lengths 16 and 17 passed both tests. Once sliced to zero visual tokens, those seven dev and ten test rows can receive only the prompt.

I replayed the single-rank PyTorch DistributedSampler in manifest order with seed 0 and set_epoch 0 through 36. For each epoch I dropped the final incomplete batch and marked accumulation groups containing any of the 48 length-14 or 57 length-15 train rows. The logged zero-based iteration is `4 * (sample_position // 16) + 3`. Predicted and observed warning sets matched exactly, with zero false positives or misses. Thresholds 15 and 17 predicted 1,755 and 5,349 warnings respectively. This explains the skipped updates. Their contribution to the BLEU deficit still requires a controlled rerun.

#### 3. What the saved model learned

The successful attempt used mT0-large, LoRA rank 16 on q/v, bf16, checkpointing, batch 4, accumulation 4, two data workers, two contrastive warmup epochs and 35 joint epochs. Runtime overrides differ from the saved YAML. The optimizer in code is AdamW with weight decay 0.01 despite the Adam and 0.0001 config entries. The initial learning rate of 0.0002 fell to 0.00004 after joint epoch 15 and 0.000008 after 31. Validation ran every joint epoch despite interval 3. The best checkpoint was overall epoch 27 (joint epoch 25). The log confirms a reload before test.

| Split | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L F1 |
|---|---:|---:|---:|---:|---:|
| Best dev | 9.7184 | 3.5987 | 1.6766 | 0.8599 | 0.1081 |
| Test | 9.8685 | 3.5829 | 1.6290 | 0.8323 | 0.1066 |

The model uses an instruction-only prompt. It lowercases both decoded sides before SacreBLEU 13a and averages stemmed ROUGE-L F1 on a 0–1 scale. Beam width was five. Only the first five examples per evaluation survive in `preds.txt`. Some repeat unrelated phrases. The score is log-confirmed. Exact independent rescoring requires regenerating all hypotheses.

**New checkpoint check.** I loaded all 896 state entries strictly, verified 144 nonzero LoRA B matrices and ran teacher-forced evaluation without gradients. I excluded lengths below 16 for this diagnostic only. I used all eligible dev examples and the first 1,024 shuffled train indices (Python random seed 42, four ineligible). I sorted by combined length, grouped by six and rotated the visual inputs and masks by three while holding the target fixed. Lower token-weighted cross-entropy is better.

| Sample | Target tokens | Matched video | Mismatched video | Sentences favoring correct video |
|---|---:|---:|---:|---:|
| 1,710 dev | 45,078 | 2.9489 | 3.0352 | 1,318 (77.1%) |
| 1,020 train | 27,264 | 2.6155 | 2.7189 | 869 (85.2%) |

The videos help prediction, but the average dev gain is only 0.0863 nats per token. Teacher forcing supplies previous correct words. Free generation can still drift. The larger check shows a train–dev gap. Neither the old one-batch comparison nor these numbers isolate underfitting, overfitting or an optimal training duration. Learning rate, model size, pose and longer warmup remain hypotheses.

#### 4. What to compare against

| Local run | Model and supervision | Dev BLEU-4 | Test BLEU-4 | Test ROUGE-L |
|---|---|---:|---:|---:|
| PHOENIX p14t_v3 | mT0-large, no CTC | 12.6145 | 13.9313 | 0.3424 |
| PHOENIX p14t_v5 | mT0-XL, no CTC | 17.1530 | 17.9626 | 0.3873 |
| PHOENIX p14t_ctc | mT0-XL, gloss CTC, rank 16 | 21.8431 | 22.2424 | 0.4489 |
| PHOENIX p14t_lora_r32 | mT0-XL, gloss CTC, expanded adapters | 20.4268 | 21.5119 | 0.4323 |
| How2Sign 17b | mT0-large, no CTC | 0.8599 | 0.8323 | 0.1066 |

These are historical results from `ViPo-SLT/work_dir/*/log.txt` and the December baseline. The [PHOENIX report](https://github.com/gum-kelvin/serverViPo-SLT/blob/8a7945c/docs/phoenixTrainingReport) explains why earlier target-leaking results must be discarded. Even v3 had batch 8 and 100 warmup epochs, and its saved training script lacks the final best-checkpoint reload. The best PHOENIX system used gloss labels unavailable here. All local rows above have pose disabled. Increasing adapter capacity did not improve that PHOENIX comparison.

[ViPo-MLLM tables 1–4](https://arxiv.org/pdf/2607.03657) report 27.10 on PHOENIX with pose and 25.64 for RGB with contrastive learning. For ASL to English, [YouTube-ASL table 3 and section 5](https://arxiv.org/pdf/2306.15162) discuss 0.86 from scratch, the earlier 8.03 How2Sign result and 12.39 with additional signed-video pretraining. These are contextual references with differing inputs and scoring protocols. [The sentence-context study](https://aclanthology.org/2024.emnlp-main.360/) also documents limits of isolated clips. Use a matched internal comparison and a separate How2Sign benchmark. No evidence supports promising 22 BLEU on this dataset.

#### 5. Priorities for the next experiment

1. **Restore reproducibility.** At review time the converter was at `c70533d`. Local ViPo tracks upstream `eae18f0`, five commits unique locally and nine unique to [serverViPo-SLT](https://github.com/gum-kelvin/serverViPo-SLT/tree/8a7945c). Start from a clean branch of the latter. Port and test the missing guards in `main.py` and `models/edm_ddp.py`. Preserve the original checkout. The installation marker still points to October while the active preprocessing link points to December. The combined root's source manifest, exclusions and validation report describe train only. Create one versioned three-split inventory binding original and effective crop times, split, IDs, text, feature hashes, decisions, architecture filters and resolved runtime config. Never overwrite the old split.
2. **Fix the boundary before tuning.** Compute integer output lengths at each layer. Reject zero valid keys before attention. For genuinely short clips, compare a documented repeat-edge padding policy against a separate ≥16 control. Pad within a modality before fusion. Revisit implausibly short crops separately. Test lengths 1–20 alone and beside long clips, forward and backward, plus a resumed update. Require at least one real visual input, finite outputs and gradients and zero unexplained skipped steps. Save IDs and stop on recurrence. Avoid masking a fault with replacement zeros.
3. **Check the inputs.** Inspect all five timing fallbacks and high-risk clamps, plus a stratified sample of ordinary videos. One fallback moved from 42.15–45.69 s to 29.00–31.90 s. The longest input, `1IHiA_6XXrI_12-5-rgb_front`, has 7,357 CLIP rows and 918 windows for 11 words across 122.62 s. Effective frame rates differ substantially. Test timestamp-based resampling and length bucketing before any truncation. In `preprocess/SP_FT/mae_extract_feature.py`, `outputs[:, 0]` selects the first contextualized patch. [VideoMAE 4.55.0](https://github.com/huggingface/transformers/blob/v4.55.0/src/transformers/models/videomae/modeling_videomae.py) has no dedicated CLS token there. Compare pooled patches on a small matched subset first. A different representation needs a new cache version. Never mix versions.
4. **Measure one change at a time.** Keep the same model, splits and budget for a corrected control. Log unscaled text loss separately from contrastive loss, gradient norms, update counts, learning rate, memory and throughput. Mask text padding in contrastive pooling. Four sentences provide three negatives each even with accumulation. Compare translation loss alone with masked contrastive training. Verify the mT5 checkpoint against its native model class, address tokenizer length warnings and enforce the intended validation interval. Save optimizer, scheduler, epoch and random state for recovery. The current best file holds weights only.
5. **Make evaluation decisive.** Select on dev. Save all IDs, untouched references, predictions, metric signature, length ratios and repetition counts. Compare matched, zeroed and deranged video under free generation. Use paired confidence intervals by source video and repeat promising runs across seeds. Compare against the old checkpoint on the same eligible IDs. Evaluate test once per locked protocol. Only then try longer warmup, XL or domain pretraining. Keep future live latency testing separate.

#### 6. Operations and evidence

- All 83 train certificates record verification before cleanup. A fresh Drive listing matched every ZIP name and byte count (293,808,596,813 bytes total). This check did not re-download the archives. All 83 local ZIPs are absent. One unmatched video and two earlier pilot files remain in the train raw tree. The eight test ZIPs remain local. Approximately 265 GiB were free against the 50 GiB reserve. Confirm restorability of features, manifests, configs and the best checkpoint separately.
- DNS outages, a reboot, session loss and an HTTP/2 transfer error interrupted progress. The runner log contains 15 name-resolution failures and one curl 92. The supervisor and backup polling sessions remain active from the tools directory. No training was active at audit close. Use a restartable service, independent heartbeat, tested notification delivery and a dedicated Drive client before unattended work.
- Converter tests with the project environment and a clean server checkout at `8a7945c` ran 118 tests with 113 passes, one skip, three failures and one error. All four problems concern installer assumptions about an unpatched tree. All 11 installer tests passed against the pre-integration `b3f9d9a` checkout. Pin separate fixtures for fresh installation and already-integrated code. Running against the dirty local checkout instead produced nine clone errors. Set `VIPOSLT_REPO` explicitly and include PyAV.
- SHA-256 of `how2sign-edm-run-20261217b/best_model.pt` is `daa4e9878c8d16b6f402093b303e657b60de47684c3b3c4b169f7bc9e6351200`. Loader manifest SHA-256 values for this baseline follow.

| Manifest | SHA-256 |
|---|---|
| train_info_ml.npy | `4d189fc4fbdf5bf864cda0e6c029572556dfea5fe7a7391da9edfcb0ea755b71` |
| dev_info_ml.npy | `f1ac75aa671bcc4602bbdadc94582133f554ac994035895727df5fba6c70d9fd` |
| test_info_ml.npy | `fe407dd69aed41dae97ff577aec15cb0707bdc6bcdffce0934d6539c827f22ce` |

### 2026-12-23 | Freeze the 17b comparison set

The active development checkout is now the clean serverViPo-SLT branch based on 8a7945c. The December safeguards and temporal repairs are separate commits 33d46fa and bd1fdd8. The old ViPo-SLT directory remains available for historical comparison.

Run `python scripts/freeze_december.py ../data` from this repository with the ViPo Python 3.12 environment to reconstruct the inventory on a fresh server. It intentionally refuses to replace an existing freeze. It requires the original trusted NumPy manifests, rolling ledgers, canonical TSVs, feature arrays and run folder. It verifies the known manifest and checkpoint hashes, matches the split membership, records timing decisions and exclusions, checks every feature matrix and hashes its contents. The seven historical dev exclusions have only a group reason. Eight dev quotation differences retain both texts.

The local result is `data/how2sign_evaluation/inventory-v1/inventory.json`, SHA-256 `ecb86b6ae5fe68101e84e74de48b2f7489d76856c062180b8c6acaf6f1d86390`. It holds all 35,263 decisions including 28,769 active train, 1,717 dev and 2,302 test rows. Of these, 105, 7 and 10 require one or two additional spatial rows respectively. We will keep the same 32,788 loader IDs to isolate the numerical correction. No source array was rewritten. The entire previous run was copied into `inventory-v1/17b` on the same disk and the checkpoint digest again matched `daa4e9878c8d16b6f402093b303e657b60de47684c3b3c4b169f7bc9e6351200`. This preserves a separate local copy. Off-site verification is still pending. No data or weights go into Git.

### 2026-12-23 | Reproducible installer tests

The four historical installer failures reproduced against the reconciled checkout. The patch tests assumed a pre-integration repository. They now check out the known clean base b3f9d9a in temporary clones, and an additional test verifies link-only installation and complete revert on the current branch without changing its source. Use a full clone with that commit available. Never apply the legacy source patch over the reconciled branch.

```sh
cd ~/Ahhh/how2sign_conversion
VIPOSLT_REPO="$PWD/../serverViPo-SLT" PYTHONPATH="$HOME/.local/lib/python3.12/site-packages" ../ViPo-SLT/vipo/bin/python -B -m unittest discover -s tests
```

119 tests ran. 118 passed and the missing-dependencies case skipped in the installed NumPy environment. No production data was modified by the installer tests.

### 2026-12-23 | C1 passed, B1 started

**Goal.** Assess How2Sign translation using ViPo while retaining the existing 17b splits. Compare numerical corrections first, visual learning second, capacity third and coverage separately. A single final training run cannot attribute differences to these changes. Keep test results out of tuning.

**C1, correctness.** Reconciled ViPo at 33d46fa, corrected temporal lengths at bd1fdd8, fixed training configuration and loss reporting at 71b3304 and recorded the real GPU check at 777d043. Four temporal tests plus four monitor tests passed. All 13 controlled optimizer groups completed without a non-finite gradient or loss. C1 covered the original failure at update 6 and stressed all 105 affected train IDs. The next diagnostic update after a fresh checkpoint reload reproduced loss terms and gradient norm within relative tolerance 0.0001. Preserve 17b separately. Do not initialize B1 from either C1 or 17b.

**B1, corrected baseline.** The monitored trainer is at 0dacd24 with service path normalization at 76c57fa. The first systemd launch rejected an unnormalized path before any training. The corrected service started at 08:44:27 EAT on 23 December. It uses the original pretrained mT0-large, rank 16, two warmup epochs, batch 4, accumulation 4, two input workers, BF16, norm clip 1, AdamW at 0.0002 with decay 0.01 and full dev validation every joint epoch. The first 150 updates passed with zero skips. The first 96-example probe at update 6 gave matched CE 3.49322 and swapped CE 3.49604. That near-zero gap is an initialization measurement. Translation training had not begun.

**Evidence.** The new experiment uses the same loader membership as 17b. The corrected frontend repeats one or two end spatial tokens for short sequences. The new single-GPU path also isolates loader random state and omits the identity distributed collective. The paired comparison does not by itself establish an isolated causal effect. On the same dev probe, the saved December model scored 3.00355 matched and 3.11692 swapped, a gain of 0.11337. The first reference attempt passed a generation result object to the tokenizer. Reading its sequences fixed this. The model class and prompt tokenizer warnings remain in the historical backend.

**Controls.** Run `cd ~/Ahhh/serverViPo-SLT` then `bash scripts/b1.sh status`. The private run directory is `../data/how2sign_evaluation/B1-20261223`. Follow `events.jsonl` for live results. Check `iterations.md` after each epoch for the decision, `last.pt` for resume state and `dev-*.json` for complete validation outputs. Service logs are in the adjacent `B1-20261223.log`. Checkpoints are written at update 6, every 300 updates and each epoch. Resume only after investigating a stop. User service shutdown or reboot may require manual resume.

**Decision rules.** Stop on numerical failure. Every 300 updates and at epoch end compare 96 fixed validation targets against matched and rotated videos. After warmup, also generate 24 short greedy predictions. Pause for repeated empty or collapsed generation, or persistent high repetition without a visual gain. At joint epochs 3, 5, 9 and 25 pause if best full dev BLEU-4 trails 17b's corresponding 0.4986, 0.7171, 0.8496 and 0.8599. Read the ViPo README for exact thresholds. Review full predictions and losses before continuing. These checkpoints are practical review triggers.

**Next decisions.** Document the B1 outcome before launching a comparison. Compare translation only against the same architecture with corrected contrastive pooling, then warmup duration. Isolate frame rate and motion pooling with separate caches and a small fixed subset. Evaluate XL only after demonstrating a signal from the videos. Keep the 1,826 potential train recoveries in a new training variant. The final comparison requires a matched PHOENIX run plus locked full-split evaluation. These later experiments have not started.

### 2026-12-23 | B1 completed its comparison window

**Decision.** Retire B1 at its automatic review point. Preserve its checkpoint, features and logs. The corrected run went from 08:44 to 15:05 EAT. All 12,586 updates across two alignment and five joint epochs completed. The corresponding window in 17b had 713 skipped steps. B1's largest gradient norm before clipping was 1,698.14. The finite checks worked throughout this window. The training problem is now translation quality.

| Joint epoch | Training CE | Dev BLEU-4 | Repetitive dev outputs |
| --- | ---: | ---: | ---: |
| 1 | 3.2133 | 0.3502 | 59.23% |
| 2 | 3.1403 | 0.4523 | 44.61% |
| 3 | 3.1068 | 0.6224 | 43.45% |
| 4 | 3.0804 | 0.5465 | 52.30% |
| 5 | 3.0568 | 0.7125 | 30.58% |

**Interpretation.** B1's 0.71247 narrowly missed 17b's 0.7171 at the fifth joint epoch. Treat this as a near tie. At that stage the 1,717 predictions contained 378 distinct sentences and 60,803 words against 1,504 distinct scored references and 30,386 words. A four-word sequence appeared at least three times in 525 predictions. The small greedy check suggested only 8.33% repetition. Use the same beam settings as full evaluation going forward. The fixed 96-example probe measured CE 3.05161 with the correct video and 3.08748 when rotated, a modest gain of 0.03586.

**Padding and duration.** The B1 diagnostic comparing four candidates over five groupings gave video-to-text retrieval of 51.5% with random candidates and 32.75% with similar-length candidates. In reverse the scores were 52.95% and 38.05%. The measured length correlation was 0.769. Duration could help the model guess. In the B1 epoch-zero replay, 41.08% of token slots were padding. In 17,692 of 28,768 examples the summed pad embedding had greater norm than the summed content. A simulated batch size of eight raised those figures to 51.95% and 22,094. Mean cosine between different text embeddings fell from 0.6522 to 0.5808 after masking in batches of four, and from 0.7815 to 0.5809 in batches of eight. B2 excludes padding from contrastive means and explicitly checks retrieval among similar-length candidates.

**PHOENIX context.** Archived test BLEU-4 was 22.2424 for p14t_ctc and 17.9626 for p14t_v5. Warmup and fusion also differed, so we cannot attribute the 4.2798-point gap to CTC alone. The stronger run used mT0-XL BF16, LoRA rank 16, alpha 32, batch eight and 50 warmup epochs. Its alignment budget was about 44,350 optimizer updates. B1's 3,596 were about 8.1% of that. This ratio measures updates, not the amount of learning. No verified gloss targets exist in the active How2Sign inventory.

**Local evidence.** See data/how2sign_evaluation/B1-20261223/events.jsonl, dev-005.json and probe-12586.json, how2sign-edm-run-20261217b/log.txt and the archived configs and log.txt in ViPo-SLT/work_dir/p14t_ctc and p14t_v5. Preserve the December baseline separately. The retrieval and padding diagnostics are exploratory. B2 records its new candidate order and metrics per epoch.

### 2026-12-23 | C2 accepted and B2 launched

**Purpose.** Test whether the stronger configuration uses the correct video more reliably and produces less repetitive translations. Move XL forward in the plan now that B1 showed stable updates and some video sensitivity. Masking, batching, model size and warmup change together. This tests the combined configuration. A matched ablation is still needed for individual causal claims. Keep the same inventory v1, 28,769 active train and 1,717 dev examples. Leave 2,302 test examples sealed. No clip recovery, feature changes, CTC or pose in B2.

**Training configuration.** See serverViPo-SLT/configs/h2s_b2.json and commits 6c38fbe and 6ff00f0. Cached [mT0-XL revision](https://huggingface.co/bigscience/mt0-xl/tree/7332741e6029c63e0226c0b5e81820941414c7fd), BF16 with checkpointing, q/v LoRA rank 16 and alpha 32, dropout 0.1, AdamW at 0.0002, gradient clipping at 1. Eight persistent workers, pinned memory, two batches prefetched per worker. Shuffle by epoch and sort within windows of 64. At most eight examples below 512 combined rows, four for 512–1,023 and two from 1,024. Each epoch uses 1,797 optimizer updates of 16 examples and one of 17. Weight microbatch means by sample count. All 30 planned schedules covered every active train ID once per epoch. The first used 3,145 batches of eight, one of seven, 33 of six, 739 of four and 224 pairs. Contrastive candidate counts vary, so raw losses are not directly comparable with B1.

**Acceptance.** The initial C2a check fit the two longest examples at 13.90 GiB peak allocated. We then fixed the update size across length tiers and added beam decoding to C2. Final C2 training peak was 14.14 GiB on the 16 GB GPU. Tested real inputs as short as 14 rows, the 8,275 and 5,559 row pair, text up to 294 tokens, retained text embedding when padding changed, checkpoint replay and long dev beam decoding. The repeated joint update gave loss 4.835099 and gradient norm 10.101922 both times. See C2-20261223/checks.json, passed.json and adjacent log. The legacy mT5/T5 and prompt truncation warnings persist. No input files were overwritten.

**Launch.** B2 started as h2s-b2 at 17:13:56 EAT. The initial retrieval score on 512 fixed dev samples was 26.17% against 25% chance. After 300 updates, 4,800 examples, zero skipped steps and peak allocation of 8.96 GiB, a CPU read of last.pt confirmed all 336 model tensors and 123 optimizer tensors finite. The status reader originally required a start event even in a partial log. Fixed and covered by regression test in 68f7561. All 14 tests passed.

**Reviews.** Run `cd ~/Ahhh/serverViPo-SLT` then `bash scripts/b2.sh status`. Check after ten minutes and every five warmup epochs. Look for increasing updates, finite losses and stronger retrieval. Warmup trains the visual side while the language model stays frozen. At epochs 5, 10, 15, 20 and 25, pause if the three-epoch mean of similar-length retrieval is at or below 25%. From epoch 10 also pause below 30% or more than seven percentage points below the earlier peak. Otherwise transition at 25 epochs (44,950 updates). A longer warmup needs a fresh decision.

**Translation.** Check each joint epoch. Measure rotated-video CE minus matched CE on 96 dev samples every 300 updates and at epoch end. Positive is preferable. Check 24 beam-5 generations each epoch and score all dev outputs at joint 1, 3 and 5. Pause for 20 or more empty outputs or at most two distinct outputs in 24, or three nonpositive gains with either 80% repetition or joint epoch 3 reached. Review if the best BLEU-4 is below 0.4986 at joint 3. End at joint 5. Compare with the 0.7171 reference, 30.58% repetition and 0.03586 gain. A small BLEU increase alone is insufficient evidence of visual learning. No automatic test scoring.

**Recovery.** Inspect data/how2sign_evaluation/B2-20261223/events.jsonl and iterations.md for per-epoch reasons. Check the adjacent .log on failure or no new events for ten minutes. Numerical failures stop the process. Below 54 GiB free it pauses to protect the 50 GiB reserve. Request a safe pause with `bash scripts/b2.sh pause`. Wait for review before clearing the manual PAUSE marker. After diagnosis use `bash scripts/b2.sh resume`. The user service may end on reboot or user manager shutdown. last.pt is for recovery. best_alignment.pt and best_translation.pt include learned weights and require the pinned base model. These are experimental checkpoints.

### 2026-12-23 | B2 first epoch at 17:17 EAT

**Continue to the first scheduled review.** Warmup epoch 1 completed 1,798 updates over all 28,769 active examples with zero skipped updates. Mean contrastive loss was 1.88053. On the same 512 dev examples, similar-length four-way retrieval averaged 46.00%, up from 26.17% at initialization. Video-to-text reached 46.88% and text-to-video reached 45.12%. With mixed lengths the scores were 44.34% and 43.95%. This is early evidence of improved matching. Translation quality remains unmeasured. The first best_alignment.pt was written and epoch 2 started. Source files are B2-20261223/retrieval-initial.json, retrieval-1.json, events.jsonl and iterations.md. The first training update to the first epoch report took about 168 seconds. Re-estimate the translation phase separately once joint training starts.

### 2026-12-23 | B2 warmup target changed to 50

**Decision.** At the project owner's request, use 50 total visual alignment epochs before the five joint translation epochs. This supersedes the automatic transition at 25. Epoch 25 remains a comparison point. The new schedule matches PHOENIX in epochs. With 1,798 updates per epoch the total is 89,900 alignment updates, about 2.03 times PHOENIX's 44,350. Longer exposure could overfit, so keep retrieval reviews every five epochs through 50 and retain the numerical and storage safeguards. If healthy, start joint training at overall epoch 51, score full dev at 51, 53 and 55, then stop for review. The test split stays sealed.

**Execution.** ViPo commit 700467e updates the schedule, GPU check path and status display. At 17:18:42 EAT we paused after 2,666 successful updates, including 868 updates and 13,888 examples in epoch 2. The running process had already read the old schedule. We backed up its original configuration, last.pt and best_alignment.pt under B2-20261223/before-50-u2666. C2-50-20261223 passed padding, checkpoint replay and beam checks at 14.14 GiB peak training allocation. All 15 unit tests passed and all 55 schedules included each active training ID once per epoch.

**Verification.** The first migration check used a tensor comparison on the scheduler's string mode and raised TypeError before replacing any active file. A type-aware comparison then verified exact equality of both checkpoints after changing only the warmup field in their run identities, including weights, optimizer, scheduler, random states and position. The one-time script and events are in B2-20261223/extend_warmup.py and events.jsonl. No changes to model, dataset or optimizer settings. The service was relaunched at 17:19:59 EAT.

**Resume confirmed.** The service restored epoch 2 at offset 868 and reached update 2,700 at 17:20:39 EAT with all eight loader workers active and zero skipped updates. Monitor from serverViPo-SLT using `bash scripts/b2.sh status`.

### 2026-12-24 | B2 completed at 00:26:42 EAT

**Outcome.** The planned 50 warmup and five joint epochs completed with 98,890 updates, zero reported skips and no failed updates. Peak allocated GPU memory was 13.91 GiB. Training stopped for review as scheduled. No test decoding took place. All three full validations used the same 1,717 IDs and scored references in the same order as B1.

| Joint epoch | Train CE | Matched dev CE on 96 | Wrong minus matched CE | Full dev BLEU-4 | Repetitive outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.9722 | 2.8943 | 0.1874 | 0.9580 | 727 |
| 2 | 2.8291 | 2.8406 | 0.2667 | — | — |
| 3 | 2.7422 | 2.7843 | 0.3334 | 1.3735 | 736 |
| 4 | 2.6718 | 2.7365 | 0.3802 | — | — |
| 5 | 2.6051 | 2.7136 | 0.4314 | 1.5060 | 778 |

**Interpretation.** The final checkpoint gave the best measured dev BLEU-4, up from 0.7125 at B1 joint epoch 5 and 0.8599 at 17b's best. ROUGE-L F1 reached 0.1484. Similar-length four-way retrieval averaged 79.10%. The correct video helped more on the fixed probe. The configuration changed several factors together, so the individual effect of 50 warmup epochs is unresolved.

**Remaining issue.** Distinct predictions rose from 378 to 1,578, yet repetition within predictions rose from 525 to 778 (30.58% to 45.31%). The 24-output sample suggested only 33.33% repetition. B2 produced 72,577 whitespace-separated words against 30,386 reference words. Before extending training, compare the current beam settings with a repetition constraint on the same dev examples using frozen weights. Check BLEU, ROUGE-L, output length, repetition and examples with legitimate repeated phrases. This comparison has not started.

**Evidence.** See data/how2sign_evaluation/B2-20261223/events.jsonl, dev-001.json, dev-003.json, dev-005.json and best_translation.json. CPU inspection of best_translation.pt confirmed epoch 55, update 98,890 and finite values across all 336 saved model tensors and 987 optimizer tensors. SHA-256 is `e08ecdb3f23c5f56a4f7885be78ce27d5145060d0b7ca205e460316bbc45a52e`. Retain the pinned XL base alongside the learned checkpoint.

### 2026-12-24 | Diagnose repetition before extending B2

**Why training stopped.** The configured review limit was 50 alignment epochs followed by five translation epochs. The trainer reached that limit and emitted complete. There was no numerical failure or quality-triggered stop at the end. Dev BLEU-4 increased from 0.9580 to 1.3735 to 1.5060, while repetitive outputs rose from 727 to 736 to 778. The last checkpoint merits investigation before spending another training block.

**What counts as repetition.** Count an output when the same sequence of four whitespace-separated words occurs at least three times in it. On the same 1,717 validation IDs, one human reference and 778 B2 outputs met the criterion. The flagged group contributed 40,528 of the total 42,191 excess words (96.1%). This measures concentration of excess length. It does not mean every extra word is a duplicate.

| Reference length | Flagged B1 joint 5 | Flagged B2 joint 5 | Total examples |
| --- | ---: | ---: | ---: |
| 1–10 words | 47 | 83 | 537 |
| 11–20 words | 134 | 254 | 617 |
| 21 or more words | 344 | 441 | 563 |

**Padding checks.** Padding fills empty positions to batch clips of different lengths. The seven dev clips extended to the temporal minimum had zero flagged outputs. Of 866 examples as long as or longer than their validation partner (including the final singleton), 520 repeated. Of 851 shorter examples, 258 repeated. Length is a confounder. Repetition can occur without a padded video tail. B2 already masks pooling and encoder attention and excludes text padding from the loss. The earlier unmasked text mean alone cannot explain the remaining behavior.

**Remaining training risk.** In serverViPo-SLT/modules/ff.py, temporal convolutions apply BatchNorm1d before the attention mask. Replaying the epoch 55 batch plan and convolution length formulas put 15.61% and 16.21% of the two normalization layers' time slots beyond the valid sequences. The [BatchNorm1d documentation](https://docs.pytorch.org/docs/2.12/generated/torch.nn.BatchNorm1d.html) describes how training statistics include time positions. These counts establish exposure, not causation. Test masked normalization in a separate controlled training comparison if needed. Retain B2's saved running statistics.

**Gloss decision.** The active ViPo CTC branch expects ordered sign labels. The current How2Sign manifests provide English translations without verified gloss sequences. [CTC](https://docs.pytorch.org/docs/2.12/generated/torch.nn.CTCLoss.html) can learn alignments with suitable targets. It does not impose a stopping rule on the English decoder. Keep gloss supervision as a separate experiment. PHOENIX runs also differed in warmup and fusion.

### 2026-12-24 | Frozen-checkpoint decoding diagnostic

**Scope.** Used best_translation.pt at update 98,890 in evaluation mode. No optimization, checkpoint edits, test decoding or changes to the training defaults. Selected 24 complete dev pairs using Python Random(42).sample(range(0, 1716, 2), 24), keeping the original batch partners. The unpaired last dev item was ineligible. The 48 references have 1,021 words. Five beams, deterministic search and the 128-token cap stayed fixed. The two alternatives each change one [generation parameter](https://huggingface.co/docs/transformers/en/main_classes/text_generation).

| Decoder on the same 48 dev items | Flagged | No end token | Words | BLEU-4 | ROUGE-L F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reloaded original settings | 27 | 25 | 2,460 | 1.4106 | 0.1252 |
| Lower length_penalty from 1.0 to 0.6 | 26 | 21 | 2,229 | 1.5350 | 0.1285 |
| Set no_repeat_ngram_size to 4 | 0 | 0 | 1,147 | 4.0565 | 0.1837 |

**Interpretation.** All 25 original outputs missing the end token reached the cap and met the repetition criterion. The result supports a generation loop, without establishing what originally taught the model to repeat. No output was empty. The four-token rule mechanically prevents many loops detected by the four-word metric. It can also prevent natural repetition. In the full set 196 of 1,717 lowercased human references contain at least one repeated four-token sequence under the XL tokenizer. This differs from the three-occurrence word metric. The sampled guitar tablature example still generated clothing-related content under the rule. A cleaner sentence can still be wrong.

**Reproducibility and next decision.** The diagnostic called generate directly under inference_mode, with visual embeddings computed once per pair. Its control exactly reproduced 30/48 saved translations. The archived subset had 29 flagged outputs and 2,575 words. A second reload ran the original model forward under no_grad twice for the first four discrepant pairs. Both passes reproduced all eight archived sentences, including the four that differed in the direct-generation path. The exact source of path sensitivity remains open. The checkpoint SHA-256 still matched the recorded hash afterward. Keep the full-dev result at 1.5060. Before extending training, replay the original validation path with a control and isolated four-token versus more permissive repetition rules on all 1,717 dev examples. Check legitimate repeats, premature endings and meaning alongside the scores. Keep the original decoder available.

**Artifacts.** Private data/how2sign_evaluation/B2-decode-20261224 contains compare.py, predictions.json, summary.json, replay.py, replay.json, inspect_results.py, audit.py, audit.json, padding.py, padding.json and logs. The scripts use the serverViPo-SLT working directory, the ViPo virtual environment, offline caches and the frozen B2 checkpoint.

### 2026-12-24 | Does repetition fade with training?

**PHOENIX comparison.** The archived p14t_v3 example at joint epoch 1 repeated “die wettervorhersage für morgen”. In p14t_v2 a joint epoch 3 example repeated “bis mäßiger”. Neither run had a flagged output in its five saved examples at later epochs. The strongest p14t_ctc run logged dev BLEU-4 of 11.4356, 15.7636, 16.9091 and 20.6178 at joint epochs 1, 5, 10 and 25, peaking at 21.8431 at joint epoch 43. Its test result of 22.2424 is a separate metric. The first five saved CTC translations at each of 53 epochs never met the loop definition. These were the same five reference sentences each time. We cannot recover a full early PHOENIX repetition rate from that panel. Sources are ViPo-SLT/work_dir/{p14t_v2,p14t_v3,p14t_ctc}/{main.py,log.txt,preds.txt}.

**How2Sign comparison.** B1 repetition fell from 1,017 to 525 of 1,717 between joint epochs 1 and 5. B2 showed mixed trends on the same IDs. Of 727 originally flagged at joint epoch 1, 181 cleared the flag and 546 still had it at epoch 5. Another 232 started repeating and 758 were clear at both endpoints. A total of 448 repeated at all three saved full validations. These comparisons use the same four-word phrase appearing at least three times within a sentence.

**Uncertainty.** Resample the 131 dev source videos as clusters with replacement, keeping all their sentences together and pairing epochs in 2,000 draws with NumPy seed 42. Recompute corpus BLEU-4 and the repetition rate in each draw. Epoch 5 minus 1 was +0.548 BLEU-4 (95% percentile interval +0.365 to +0.752) and +2.97 percentage points repetition (−0.25 to +6.16). The translation gain was consistent across resamples. The size and direction of the repetition change are less certain. These intervals describe variation across videos for one trained model and exclude training-seed variation.

**Different lengths behave differently.** For the 333 examples with more than 300 combined visual rows, the proportion flagged fell from 91.9% to 83.8%. For the 857 with 101–300 rows, it rose from 46.7% to 52.4%. For the 527 with at most 100 rows, it rose from 4.0% to 9.5%. Only 74 of 28,769 train references meet the loop criterion. At joint 5 only 133 of 778 repetitive predictions ended with sentence punctuation versus all 939 other predictions. Punctuation is a clue and does not measure the decoder stop token.

**The fingers example.** At dev index 3 the B2 model looped on clay, a toothbrush and fingers at joint epochs 1, 3 and 5. The older December 17b run also logged this reference at every epoch. It looped in 29 of 35 predictions, including all epochs 13–35. The correct keyword emerged in B2, but the action “relax” is still missing. The dev inventory uses the realigned interval 87.84–93.62 seconds, matching how2sign_realigned_val.csv. The original interval was 60.03–61.75. The change by itself does not show a crop error. Review the actual signs before attributing that sentence to timing.

### 2026-12-24 | Isolate the fingers example and check the generation path

**Source check.** Inspected the local full frontal video -d5dN54tH2E-1-rgb_front.mp4 in data/how2sign/val_raw_videos/shard_001_014.zip (1280×720 at 24 fps). At 87.85–89.70 s the signer gestures toward the fingers of the other hand. Both hands remain visible during movement at 90.3–92.2 s and lower near 93.55 s. This is consistent with the topic and shows no obvious empty or static crop. Frame inspection alone cannot certify the translation or its exact boundaries.

**Padding control.** B2 dev index 3 had 154 combined rows, versus 62 for its usual partner. It required no minimum-length extension. We evaluated the frozen joint-5 checkpoint with its normal partner, then as a singleton without batch padding. Both five-beam outputs matched the archive and each other exactly. Both reached the 128-token limit without an end token. The greedy output did change between the two batch shapes, so general invariance across all decoding choices has not been established. The training-time normalization concern remains separate.

**What the decoder sees.** Training supplies the correct preceding words to predict the next token. At inference the model conditions on its own previous choices. For this example we separately scored the stop token after the nine human-reference tokens and after the first nine tokens of the generated beam. The paired scores were 95.55% versus approximately 0.0000065%. The latter prefix is unfinished, so this measures sensitivity to wording and punctuation. It does not isolate a defective stop token. Once the generated prefix had reached 127 tokens the stop probability was still below 0.0001%. A four-token block ended the loop but the sentence talked about pulling fingers out of a hand, missing the action of relaxing them. The distinction between training prefixes and generated prefixes is discussed in [EAMT 2024 on exposure bias](https://aclanthology.org/2024.eamt-1.10/).

**Paired replay.** Reused the same 24 validation pairs (48 items, 1,021 reference words) from the earlier diagnostic, now calling the normal model forward under no_grad for every setting. Only the generation options changed. All 48 original predictions matched the archived outputs exactly. This is the preferred diagnostic over the earlier direct-generation experiment with 30/48 matches. The two extra checks on the fingers example and its partner are excluded from the table.

| Decoder | Repetitive | No stop token | Words | BLEU-4 | ROUGE-L F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original five beams | 29 | 21 | 2,575 | 1.4289 | 0.1256 |
| Greedy, one beam | 15 | 8 | 1,332 | 2.2072 | 0.1675 |
| Five beams with four-token blocking | 0 | 0 | 1,208 | 3.4767 | 0.1815 |

**Interpretation.** Greedy decoding cleared 15 loops, introduced one and left 14 present under both methods. Search contributes to the problem. It cannot explain all the mistakes. In all 29 flagged beam cases the stop token ranked first after the reference text, compared with zero after an equal number of the model's own tokens. Even non-looping translations often have a different length from the reference. This is descriptive evidence, not a causal estimate. Four-token blocking directly constrains the symptom and can suppress valid phrases. Keep the official full validation BLEU-4 at 1.5060.

**Recommendation, pending a decision.** Lock joint epoch 5, validate the decoding comparison on the complete dev split and inspect natural repetitions and action errors. Then continue from the existing optimizer and weights in a separate output directory to joint 10, with no new warmup. Keep the original beam result for continuity and evaluate the alternative separately. Review joint 7 before spending the remaining budget. Track matched-video loss, stop tokens, lengths, repetition, translation scores and a fixed set of examples. Defer changes to BatchNorm, CTC and gloss until they can be isolated. No training or test evaluation was started.

**Evidence.** Under data/how2sign_evaluation/B2-progress-20261224 see history.py, strata.py, paired.py, frames.py, probe.py and score.py with local outputs. The historical p14t directory contains mixed log runs and was excluded from the comparisons. The B2 checkpoint digest still matches the recorded SHA-256.

### 2026-12-24 | B2 continuation launched, joint 6–10

**Decision.** Continue the same training experiment after a full dev comparison at the joint 5 checkpoint. The question is whether more optimizer updates improve translation and whether the generation constraint helps on the same videos. Use all 1,717 archived original outputs as the control. The checksum, IDs and references were checked and rescoring reproduced 1.505957 BLEU-4 and 778 repetitive outputs. This avoids repeating a roughly 42-minute pass. Generate the alternative through the same model forward, with five beams and no_repeat_ngram_size=4. This setting affects validation only. Compare original and constrained decoding again at joint 7 and 10. The test split stays sealed.

**Preservation.** ViPo commit ad5daa4 introduces the continuation in a separate directory. It loads the verified B2-20261223/best_translation.pt at joint 5, overall epoch 55, update 98,890. Keep all 50 completed warmup epochs, XL, LoRA, feature files, batch plan, eight workers and optimizer settings. Each of the five remaining plans covers all 28,769 training IDs exactly once in 1,798 updates. Expected final update 107,880 if all five epochs complete. No repeat warmup or CTC changes.

**Checks.** A test fixture lacked the real batch reference field and caused an IndexError. Corrected the fixture. All 18 tests passed including interruption and resume with a final singleton dev example, protection against changed weights, and the epoch 7 review condition. A simulated control flow check verified comparisons at 5/7/10 and training only at 6–10. On the actual GPU the first 16-example trial produced loss 2.578487 and pre-clip gradient norm 1.377294. Discarded that update and reloaded the parent. An independent CPU comparison confirmed exact equality of weights, buffers, optimizer, scheduler, random states and training position in the new initial checkpoint. No trial updates count towards the schedule.

**Launch.** The h2s-b2-next user service started at 19:40:52 EAT. It began constrained validation at 19:41:07 EAT. On completion it starts joint epoch 6 automatically. The first ten IDs and scored references matched the archive and the fingers prediction matched the previous constrained probe. Monitor with `cd ~/Ahhh/serverViPo-SLT` and `bash scripts/b2_next.sh status`. Follow data/how2sign_evaluation/B2-next-20261224/events.jsonl and iterations.md. Service output is in the adjacent .log. The original training script still describes the completed run. Use the new launcher for this continuation.

**Reviews and restart.** The original decoder controls scheduling and best checkpoint selection. At joint 7 pause if both dev BLEU-4 scores fail to improve over their respective joint 5 scores and matched CE is at least 2.713614. Retain the original non-finite, disk, collapsed-output and nonpositive visual-gain checks. Save milestones separately at 7 and 10. Stop at 10 for review. Request a safe pause with `bash scripts/b2_next.sh pause`. Clear PAUSE after review and use `bash scripts/b2_next.sh resume`. Persist partial dev results every 50 examples after the first two and ten. A reboot or shutdown of the user manager can still interrupt the run.

### 2026-12-24 | Full joint 5 decoding comparison completed at 20:01:58 EAT

All 1,717 dev IDs and scored references matched. The same frozen B2 checkpoint was used for the archived five-beam control and the new four-token blocking run. No test examples were scored. Outputs changed for 1,049 examples.

| Metric | Original | Four-token block |
| --- | ---: | ---: |
| BLEU-4 | 1.5060 | 3.7998 |
| ROUGE-L F1 | 0.1484 | 0.1936 |
| Repeated four-word phrases occurring at least three times, flagged outputs | 778 | 0 |
| Words generated against 30,386 reference words | 72,577 | 34,588 |
| Distinct sentences | 1,578 | 1,631 |
| Empty outputs | 0 | 0 |
| Missing end token | Unrecorded | 2 |

The 2.2938-point BLEU-4 improvement comes from changing generation alone. Re-scoring with SacreBLEU 13a gave 226 clipped matching four-grams out of 74,095 candidates versus 252 out of 32,793 with blocking. The brevity penalty was 1.0 for both. Removing excess text explains much of the gain, with a smaller increase in actual matches. The rule directly prevents many measured loops. It does not guarantee meaning. In the fingers example the output ended but still replaced relaxing the fingers with pulling something out of a hand.

Continue joint training under the unchanged objective. The first retained updates of joint 6 were logged and update 99,000 reached the matched-video probe. At joint 7 compare each decoder with its own joint 5 baseline. Preserve the original score for model selection. Sources are B2-20261223/dev-005.json and B2-next-20261224/{comparison-005.json,dev-005-block4.json,events.jsonl} under data/how2sign_evaluation.

### 2026-12-25 | B2 joint 10 completed and prediction review

**Status.** The service finished at the planned review point at 00:39:28 EAT after 50 alignment and 10 joint epochs. It added 8,990 optimizer updates, reaching 107,880 with zero reported skips or failed updates. No training is running. The test split remains sealed. CPU verification confirmed all 336 saved weight and buffer tensors and 987 optimizer tensors were finite in B2-next-20261224/best_translation.pt. Its SHA-256 is `2dd915256ec5883dfe4cff666d5ff6a6f110ae48e316efe8700372595fe48162`.

| Joint epoch | Train CE | Matched dev CE on 96 | Video swap gap | Original BLEU-4 | Blocked BLEU-4 | Original loops | Blocked loops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 2.6051 | 2.7136 | 0.4314 | 1.5060 | 3.7998 | 778 | 0 |
| 6 | 2.5425 | 2.6685 | 0.4951 | — | — | — | — |
| 7 | 2.4859 | 2.6442 | 0.5567 | 2.4405 | 4.9468 | 541 | 0 |
| 8 | 2.4318 | 2.6323 | 0.5646 | — | — | — | — |
| 9 | 2.3796 | 2.5825 | 0.6249 | — | — | — | — |
| 10 | 2.3296 | 2.5810 | 0.6469 | 2.8775 | 5.7415 | 504 | 0 |

**What improved.** The same 1,717 IDs and scored references were verified across all six full outputs. Recomputed BLEU-4 matched the logged values. With four-token blocking the clipped four-gram match count grew from 252 at joint 5 to 425 at joint 10. The total candidate four-gram count fell from 32,793 to 28,806. ROUGE-L F1 increased from 0.1936 to 0.2272. Sentence-level ROUGE-L F1 rose on 961 examples, held steady on 169 and fell on 587 (tolerance 1e-8). These are text overlap measures. They do not measure the percentage of translations with correct meaning.

**What remains wrong.** Original beam search at joint 10 produced 53,292 words and missed the end token 340 times. Blocking produced 30,693 words against 30,386 reference words, no missing endings and zero outputs meeting the loop rule. The decoder directly constrains that metric. In selected zero-based examples, #230 captures overall body movement and #519 loses the specificity of bluebird. #810 changes drum kit to fire extinguisher while retaining much of the sentence structure. #3 has regressed to brushing hair. A higher overlap score can coexist with serious changes in meaning. Do not treat B2 as a reliable live translator. Retain epoch 10 and assess actions, objects, names and negation on a fixed sample with a fluent signer before claiming semantic accuracy. A bounded continuation to joint 15 with an intermediate review at 12 is a proposal only.

**Evidence.** Under data/how2sign_evaluation/B2-next-20261224 see events.jsonl, comparison-*.json, dev-*.json, verify_joint10.py and verify_joint10.txt. The local validation-translations.html viewer generated by review_outputs.py starts with illustrative examples. Switch to all examples to search both decoder outputs separately, or enter a zero-based index such as #810. Predictions, weights and the viewer stay outside Git.

### 2026-12-25 | Joint epoch 11 started

**Decision.** The previous stop at joint epoch 10 was a review limit set by the trainer. The project owner requested continued training. ViPo commit 96f933f makes evaluation points automatic and removes the fixed epoch stop from this continuation. Full dev comparisons run at joint 12, 15, 18 and every third epoch thereafter. Record results and keep training unless a safeguard triggers. To limit wasted computation, the new progress check pauses only after three consecutive full evaluations without a new best in any of original BLEU-4 (2.877505 at launch), blocked BLEU-4 (5.741538) or matched dev CE (2.580992, lower is better). Improvement in any one resets that counter. The existing manual, disk, numerical failure, collapse and visual-gain safeguards remain active. Only original BLEU-4 controls the scheduler and best checkpoint. Test remains sealed.

**Verification.** All 19 tests passed. The h2s-b2-next service launched at 12:16:40 EAT. Its initial checkpoint matched the preserved epoch 10 model, buffers, optimizer, scheduler, random states and update position exactly in an independent CPU comparison. The first new training update, 107,881, completed at 12:17:19 EAT in joint epoch 11 with loss 2.356336, pre-clip gradient norm 1.446151, learning rate 0.0002, eight active workers and zero skipped updates. No warmup or earlier validation was repeated.

**Monitoring.** The same command `bash scripts/b2_next.sh status` from serverViPo-SLT now reads data/how2sign_evaluation/B2-ongoing-20261225. Review events.jsonl, iterations.md and comparison-*.json in that directory. The original B2-next-20261224 directory remains unchanged. The user service can require manual resume after a reboot or user manager shutdown.

### 2026-12-25 | B2 continues until the first learning-rate drop

**Decision.** The project owner requested training until decay. ViPo commit f5d11b9 replaces the three-review pause above because it could stop training before the scheduler acted. Full reviews continue at joint epoch 12 and every third epoch thereafter. Only original dev BLEU-4 drives ReduceLROnPlateau. Starting from a best of 2.877505 and zero bad reviews, six consecutive reviews without sufficient improvement (patience 5, relative threshold 0.0001) reduce the rate from 0.0002 to 0.00004. An improvement resets the counter. Joint 27 is the earliest possible decay under this schedule. There is no fixed end epoch. The trainer saves the reduced rate and pauses before training at that rate. Existing safety checks stay enabled and test remains sealed.

**Verification.** All 20 tests passed, including a scheduler resume after five flat reviews. To load the changed trainer, we paused at 12:22:01 EAT at update 108,130 (joint 11, offset 250). The prior checkpoint and configuration are preserved in B2-ongoing-20261225/before-decay-u108130. Only the checkpoint's run identity changed. The model, optimizer, scheduler, random states and position matched the backup. The service restarted at 12:22:11 EAT with eight workers. At 12:22:49 it completed update 108,131 with loss 2.2026, learning rate 0.0002 and zero skipped updates. Use `bash scripts/b2_next.sh status` in serverViPo-SLT to check progress and the scheduler counter.
