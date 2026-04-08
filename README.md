# Ours_paper

This repository contains the codebase for a class-incremental learning framework built around:

- parallel adapters on a frozen backbone
- stage-wise soft structured sparsity priors
- memory-aware GNN-based mixed-precision allocation
- protective hardening, recovery, and deployment export

The current training entrypoint is `train_cvpr.py`, and the canonical trainer is `utils/Trainer_cvpr_gnn.py`.

## Repository Layout

- `train_cvpr.py`: main training script
- `config.yaml`: train layer configuration
- `adapter.yaml`: adapter layer configuration
- `utils/`: trainers, models, losses, evaluation, and utilities
- `utils/model/channel_gnn.py`: channel-level GNN for soft keep/bit/protect priors

The following are intentionally excluded from version control:

- `Data/`
- `Pretrained_Model/`
- `result*/`
- IDE/cache files

## Environment

Recommended environment:

- Python 3.10+
- PyTorch
- torchvision
- numpy
- Pillow
- tqdm

Windows + PowerShell has been the main development environment for this project.

## Data and Pretrained Weights

This repository does **not** include datasets, pretrained checkpoints, or experiment result folders.

Expected local directories:

- `Data/`
- `Pretrained_Model/`

Examples of expected pretrained checkpoints:

- `./Pretrained_Model/base50_fullmodel.pth`
- `./Pretrained_Model/base5_fullmodel.pth`

## Typical Commands

### Main experiment

```powershell
python .\train_cvpr.py --trainer joint_gnn --device auto --backbone_name resnet18_no1 --base_class 50 --per_class 10 --session 6 --memory_budget 5000 --replay_selection=herding --balanced_ft_epochs 3 --balanced_ft_lr 1e-4 --balanced_ft_batch_size 256 --balanced_ft_anchor 1e-3 --no-weight_align --compression_after_train --compress_last_session_only --soft_compression_every_session --prior_momentum 0.85 --soft_sparse_lambda 5e-5 --soft_bit_lambda 1e-5 --quant_noise_mode expected --memory_aware_gnn --tail_quant_noise_all_sessions --tail_quant_noise_epochs 3 --tail_quant_noise_bits 8 --channel_sparsity 0.20 --min_layer_keep_ratio 0.75 --protected_keep_share 0.50 --adaptive_keep_floor_strength 0.20 --max_dense_to_mixed_drop 0.06 --max_old_class_drop 0.05 --recovery_epochs 5 --recovery_lr 5e-5 --recovery_feature_anchor 1e-3 --old_class_recovery_weight 1.5 --max_unprune_rounds 2 --unprune_step 0.05 --layer_local_unprune_topk 2 --enable_channel_gain --bit_candidates=6,8 --save_int8
```

### Smaller smoke test

```powershell
python .\train_cvpr.py --trainer joint_gnn --device cpu --backbone_name resnet18_no1_512 --base_class 5 --per_class 1 --session 2 --base_epochs 1 --new_epochs 1 --batch_size 64 --calib_steps 2 --memory_budget 50 --balanced_ft_epochs 1 --recovery_epochs 1 --max_unprune_rounds 1 --result_save_dir result_smoke
```

## Outputs

Typical outputs are saved under `result_save_dir/...` and may include:

- session checkpoints
- deployment bundles
- deployment manifests
- INT8 sanity bundles

Key metrics are exported in `deployment_manifest_task*.json`, including:

- dense / sparse / mixed accuracy
- forgetting
- selected final sparsity
- model size estimates
- FLOPs
- latency
- trainable ratio

## Notes

- `channel_sparsity` is treated as a **maximum allowed sparsity target**, not a hard final sparsity guarantee.
- Final deployment uses a search process that can back off to a safer sparsity level under accuracy constraints.
- Intermediate sessions update soft priors; final hard deployment/export is controlled by trainer flags.

