# Diff+

Diffusion-based outlier rejection with three main models: Diff+OANet,
Diff+U-Match, and Diff+DeMo. This directory contains their training,
evaluation, diffusion, and data-preparation code.

## Models

| Backbone argument | Model implementation | Feature split | Supervised predictions |
| --- | --- | --- | --- |
| `oanet` | `code/dmnet_OANet.py` | First OANBlock / second OANBlock | Final prediction |
| `umatch` | `code/dmnet_UMatch.py` | 5 GUFBlocks / 1 GUFBlock | All 6 stages |
| `demo` | `code/dmnet_DeMo.py` | 3 DMFC stages / 1 DMFC stage | All 4 stages |

`code/diffmatch.py` selects the backbone and wraps diffusion training and
inference. It presents a common output interface without adding learned
parameters or changing the original prediction heads.

## Installation

Install a PyTorch build suitable for your Python version and CUDA environment,
then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

OANet and U-Match use standard PyTorch operators. DeMo can also run with
the included PyTorch KNN/grouping implementation. For the original CUDA
operator path, compile both extensions from their own directories:

```bash
cd code/knn_search
python setup.py build_ext --inplace
cd ../pointnet2_ext
python setup.py build_ext --inplace
cd ../..
```

The extension sources are retained from the original implementation and
require a compatible PyTorch/CUDA compiler toolchain. Precompiled binaries
are not included. The fallback emits a warning when the CUDA extensions are
unavailable. Use the same operator backend when comparing inference runtime.

## Data

The default paths are relative to this project directory:

```text
data_dump/
  yfcc-sift-2000-train.hdf5
  yfcc-sift-2000-val.hdf5
  yfcc-sift-2000-test.hdf5
```

Prepared datasets are not included. Set `--data_tr`, `--data_va`, and
`--data_te` to use files stored elsewhere. Each HDF5 file contains the
`xs`, `ys`, `Rs`, and `ts` groups. The geometric-error column is `ys[..., 0]`.
The ratio/mutual options additionally require `ratios` and `mutuals`;
fundamental-matrix mode requires the camera information used by `code/data.py`.

`dump_match/` contains the original feature extraction and correspondence
generation code, including the YFCC100M and SUN3D split lists. For example:

```bash
cd dump_match
python extract_feature.py --input_path ../raw_data/yfcc100m/
python yfcc.py --raw_data_path ../raw_data/ --dump_dir ../data_dump/
cd ..
```

The legacy `download_data.sh` is included as a data-download helper; its
remote URLs are not validated by the local code checks. SuperPoint extraction
requires its upstream `superpoint_v1.pth` weight file in `dump_match/`.
Pretrained weights and raw datasets are not bundled with this source directory.

## Training

Run commands from this project directory:

```bash
python code/main.py --backbone oanet --run_mode train
python code/main.py --backbone umatch --run_mode train
python code/main.py --backbone demo --run_mode train
```

Defaults retained from the source are Adam, learning rate `1e-4`, batch size
32, and 500,000 optimization steps. From step 80,000, the learning rate is
multiplied by `0.999996` per step. The classification and geometry loss
coefficients are 1 and 0.5. The geometry term starts at step 20,000.
The diffusion loss is added with coefficient 1.

Logs are separated by backbone under `logs/<backbone>/`. Add
`--log_suffix experiment_name` for an independent run. The trainer resumes
`train/checkpoint.pth` automatically when it exists; use a new run directory
for a new training experiment.

```bash
python code/main.py --backbone oanet --gpu_id 0 --log_suffix run1 \
  --data_tr /path/to/train.hdf5 --data_va /path/to/val.hdf5
```

`--device auto` selects CUDA when available. `--device cpu` and
`--device cuda` are also supported. DataLoader worker counts default to
16 for training and 8 for evaluation; use `--train_workers 0 --eval_workers 0`
when debugging data loading.

## Evaluation

Use the same backbone as the checkpoint:

```bash
python code/main.py --backbone oanet --run_mode test \
  --model_path logs/oanet/train --res_path results/oanet

python code/main.py --backbone umatch --run_mode test \
  --model_path logs/umatch/train --res_path results/umatch

python code/main.py --backbone demo --run_mode test \
  --model_path logs/demo/train --res_path results/demo
```

`--model_path` is the directory containing `model_best.pth`. Checkpoints
retain the original `model_filter.*` parameter names. A bare backbone state
dict is different from a full DiffMatch checkpoint.

The default evaluation uses the predicted essential matrix and no RANSAC.
`--use_ransac true` enables RANSAC with a high-score correspondence mask.
The pose error is the maximum of rotation and translation-direction angular
errors. The reported 5/10/20-degree scores retain the source's 5-degree
histogram convention: mean cumulative accuracy through 5, 10, and 20 degrees,
respectively. Per-pair errors and summary text files are saved to `--res_path`.
The best checkpoint is selected by the validation 5-degree score.

## Diffusion settings

`diff.yaml` retains 4096 training timesteps, a linear beta schedule, uniform
timestep sampling, clean-label prediction, label scale 2, and deterministic
DDIM updates. Nested diffusion settings can be overridden with dot-list syntax:

```bash
python code/main.py --backbone oanet --run_mode test \
  --model_path logs/oanet/train diffuser.ddim_steps=2
```

The original sampling loop is preserved: `ddim_steps` is the size of the
respaced chain, and the loop visits indices `ddim_steps-1, ..., 1`.
Thus the copied default `ddim_steps: 3` makes two denoising-network calls;
`ddim_steps: 2` makes one call. Values below 2 are rejected. The final network
prediction provides the clean-label estimate and inlier weights.

## Source organization

```text
code/main.py          Training and evaluation entry point
code/diffmatch.py     Main-model selection and diffusion wrapper
code/dmnet_*.py       The three main denoising networks
code/diffusers/       Label diffusion, loss and sampling implementation
code/ops.py           Parameter-free operator compatibility helpers
code/knn_search/      DeMo KNN CUDA sources
code/pointnet2_ext/   DeMo grouping CUDA sources
dump_match/          Feature extraction and correspondence preparation
```

The model layers, prediction heads, loss definitions, and copied diffusion
hyperparameters are retained. Organization changes comprise explicit backbone
selection, project-relative default paths, common single/multi-stage output
handling, input-device eigenvectors, and optional operator fallbacks.
Evaluation also corrects the RANSAC prefilter to keep high scores, creates
result directories, and handles insufficient correspondences without entering
an interactive debugger. The non-RANSAC score aggregation is unchanged.

The code builds on OANet, U-Match, DeMo, and diffusion-model utilities.
Available upstream license notices are preserved in `LICENSES/`; retain
existing copyright and attribution notices when redistributing these sources.
