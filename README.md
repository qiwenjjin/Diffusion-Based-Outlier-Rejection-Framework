# Rethinking Correspondence Learning: A Universal Diffusion-Based Paradigm for Outlier Rejection

The proposed framework reformulates correspondence outlier rejection as a conditional denoising process. It learns to recover clean inlier labels from noisy label states using correspondence features as guidance. A GCN-based prior injection module integrates diffusion priors into intermediate backbone features, enabling a unified framework for enhancing OANet, U-Match, and DeMo for robust geometric estimation.

## Models

| Backbone argument | Model implementation | Feature split |
| --- | --- | --- |
| `oanet` | `code/dmnet_OANet.py` | First OANBlock / second OANBlock |
| `umatch` | `code/dmnet_UMatch.py` | 5 GUFBlocks / 1 GUFBlock |
| `demo` | `code/dmnet_DeMo.py` | 3 DMFC stages / 1 DMFC stage |

Select a model using the `--backbone` argument. Run the following commands from the project root directory.

## Data

Follow [OANet](https://github.com/zjhthu/OANet#generate-training-and-testing-data) to download and extract YFCC100M and SUN3D from its [Google Drive folder](https://drive.google.com/drive/folders/1qbnrDSXJhnXC0MiZNNqW7vezAHlkBNgo?usp=sharing).

Generate SIFT correspondences for YFCC100M:

```bash
cd dump_match
python extract_feature.py
python yfcc.py
cd ..
```

For SUN3D, prepare both the training and testing subsets, then run:

```bash
cd dump_match
python extract_feature.py --input_path ../raw_data/sun3d_test
python extract_feature.py --input_path ../raw_data/sun3d_train
python sun3d.py
cd ..
```

Generated HDF5 files are saved in `data_dump/`. YFCC100M is used by default; select other datasets with `--data_tr`, `--data_va`, and `--data_te`.

## Train

After preparing the data described above, run the following commands from the project root. Install the dependencies, then select the backbone to train:

```bash
pip install -r requirements.txt
python code/main.py --backbone oanet --run_mode train
python code/main.py --backbone umatch --run_mode train
python code/main.py --backbone demo --run_mode train
```

Training automatically creates `logs/<backbone>/train/` and saves `model_best.pth` when validation selects a new best model.

The default settings use a learning rate of `1e-4` and a batch size of 32. Additional training options are available in `code/config.py`, and diffusion settings are defined in `diff.yaml`.

## Test

Pretrained models are not provided. After training and preparing the test data, select the same backbone to evaluate its best checkpoint:

```bash
python code/main.py --backbone oanet --run_mode test
python code/main.py --backbone umatch --run_mode test
python code/main.py --backbone demo --run_mode test
```

Each command automatically loads `model_best.pth` from its corresponding `logs/<backbone>/train/` directory.

The evaluation reports pose estimation scores at 5, 10, and 20 degrees. Results are saved to `logs/<backbone>/test/`. RANSAC is disabled by default; add `--use_ransac true` to enable it.

## Acknowledgement

This code is borrowed from [OANet](https://github.com/zjhthu/OANet), [U-Match](https://github.com/ZizhuoLi/U-Match), and [DeMo](https://github.com/JiajunLe/DeMo), with diffusion modeling and sampling based on [DDPM](https://github.com/hojonathanho/diffusion) and [DDIM](https://github.com/ermongroup/ddim). If using the parts of the code related to data generation, training, testing, and evaluation, please cite these papers.

```bibtex
@inproceedings{zhang2019oanet,
  title={Learning Two-View Correspondences and Geometry Using Order-Aware Network},
  author={Zhang, Jiahui and Sun, Dawei and Luo, Zixin and Yao, Anbang and Zhou, Lei and Shen, Tianwei and Chen, Yurong and Quan, Long and Liao, Hongen},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  year={2019}
}

@inproceedings{li2023umatch,
  title={U-Match: Two-view Correspondence Learning with Hierarchy-aware Local Context Aggregation},
  author={Li, Zizhuo and Zhang, Shihua and Ma, Jiayi},
  booktitle={Proceedings of the International Joint Conference on Artificial Intelligence},
  year={2023}
}

@inproceedings{lu2025demo,
  title={DeMo: Deep Motion Field Consensus with Learnable Kernels for Two-view Correspondence Learning},
  author={Lu, Yifan and Le, Jiajun and Li, Zizhuo and Yuan, Yixuan and Ma, Jiayi},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2025}
}

@inproceedings{ho2020denoising,
  title={Denoising Diffusion Probabilistic Models},
  author={Ho, Jonathan and Jain, Ajay and Abbeel, Pieter},
  booktitle={Advances in Neural Information Processing Systems},
  year={2020}
}

@inproceedings{song2021denoising,
  title={Denoising Diffusion Implicit Models},
  author={Song, Jiaming and Meng, Chenlin and Ermon, Stefano},
  booktitle={International Conference on Learning Representations},
  year={2021}
}
```
