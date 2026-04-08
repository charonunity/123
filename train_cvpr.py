import argparse
import logging
import os
import time

import torch

from set_seed import seed_setting
from utils.Trainer_cvpr_gnn import Trainer

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None


AUTO_CHECKPOINTS = {
    ("CIFAR100", "resnet18_no1", 50): "./Pretrained_Model/base50_fullmodel.pth",
    ("CIFAR100", "resnet18_no1_512", 5): "./Pretrained_Model/base5_fullmodel.pth",
}


def parse_scalar(value):
    value = value.strip()
    if value.startswith(("'", '"')) and value.endswith(("'", '"')) and len(value) >= 2:
        return value[1:-1]
    if value in {"True", "true"}:
        return True
    if value in {"False", "false"}:
        return False
    if value in {"None", "null"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _prepare_simple_yaml_lines(text):
    prepared = []
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        prepared.append((indent, raw_line.strip()))
    return prepared


def _parse_yaml_dict(lines, index, indent):
    result = {}
    while index < len(lines):
        line_indent, content = lines[index]
        if line_indent < indent:
            break
        if line_indent != indent or content.startswith("- "):
            break

        key, _, raw_value = content.partition(":")
        key = key.strip()
        raw_value = raw_value.strip()
        index += 1
        if raw_value:
            result[key] = parse_scalar(raw_value)
            continue

        if index >= len(lines) or lines[index][0] <= line_indent:
            result[key] = {}
            continue

        child_indent, child_content = lines[index]
        if child_content.startswith("- "):
            value, index = _parse_yaml_list(lines, index, child_indent)
        else:
            value, index = _parse_yaml_dict(lines, index, child_indent)
        result[key] = value
    return result, index


def _parse_yaml_list(lines, index, indent):
    items = []
    while index < len(lines):
        line_indent, content = lines[index]
        if line_indent < indent:
            break
        if line_indent != indent or not content.startswith("- "):
            break

        payload = content[2:].strip()
        index += 1
        if not payload:
            if index >= len(lines) or lines[index][0] <= line_indent:
                items.append({})
                continue
            child_indent, child_content = lines[index]
            if child_content.startswith("- "):
                value, index = _parse_yaml_list(lines, index, child_indent)
            else:
                value, index = _parse_yaml_dict(lines, index, child_indent)
            items.append(value)
            continue

        if ":" in payload:
            key, _, raw_value = payload.partition(":")
            item = {key.strip(): parse_scalar(raw_value.strip()) if raw_value.strip() else None}
            if index < len(lines) and lines[index][0] > indent:
                extra, index = _parse_yaml_dict(lines, index, lines[index][0])
                item.update(extra)
            items.append(item)
            continue

        items.append(parse_scalar(payload))
    return items, index


def load_yaml_file(path):
    with open(path, "r", encoding="utf-8") as handle:
        content = handle.read()
    if yaml is not None:
        return yaml.safe_load(content) or {}

    lines = _prepare_simple_yaml_lines(content)
    if not lines:
        return {}
    parsed, _ = _parse_yaml_dict(lines, 0, lines[0][0])
    return parsed


def load_yaml_into_args(args, path):
    if not path:
        return
    config = load_yaml_file(path)
    for key, value in config.items():
        setattr(args, key, value)


def resolve_device(device_request):
    if device_request == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if device_request.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{device_request}', but CUDA is not available.")
        if ":" in device_request:
            index = int(device_request.split(":")[1])
            if index >= torch.cuda.device_count():
                raise RuntimeError(
                    f"Requested device '{device_request}', but only {torch.cuda.device_count()} CUDA device(s) exist."
                )
    return device_request


def resolve_model_path(args):
    if args.model_path and args.model_path != "auto":
        return args.model_path

    resolved = AUTO_CHECKPOINTS.get((args.dataset_name, args.backbone_name, args.base_class))
    if resolved is None:
        raise RuntimeError(
            "No automatic checkpoint mapping found for "
            f"(dataset={args.dataset_name}, backbone={args.backbone_name}, base_class={args.base_class}). "
            "Please pass --model_path explicitly. "
            "For base_class=5 with the legacy 512-dim checkpoint, use --backbone_name resnet18_no1_512."
        )
    return resolved


def parse_bit_candidates(bit_candidates):
    parsed = []
    for item in bit_candidates.split(","):
        value = item.strip()
        if not value:
            continue
        parsed.append(int(value))
    unique = sorted(set(parsed))
    if not unique:
        raise RuntimeError("bit_candidates cannot be empty.")
    return unique


def build_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="Data/", help="dataset dir")
    parser.add_argument("--dataset_name", type=str, default="CIFAR100", help="dataset name")
    parser.add_argument("--dataset_type", type=str, default="cl", help="dataset preprocessing type")
    parser.add_argument("--loader_type", type=str, default="normal", help="dataloader type")

    parser.add_argument("--base_class", type=int, default=50, help="number of base classes")
    parser.add_argument("--per_class", type=int, default=10, help="classes per incremental task")

    parser.add_argument("--model_name", type=str, default="my", help="model name")
    parser.add_argument("--model_path", type=str, default="auto", help="checkpoint path or auto")
    parser.add_argument("--pretrained", action="store_true", help="use torchvision pretrained weights")
    parser.add_argument("--backbone_name", type=str, default="resnet18_no1", help="backbone name")
    parser.add_argument("--classifier", type=str, default="fc_IL_base", help="classifier head")
    parser.add_argument(
        "--mode",
        type=str,
        default="normal",
        choices=["parallel_adapters", "normal"],
        help="backbone mode",
    )
    parser.add_argument(
        "--trainer",
        type=str,
        default="joint_gnn",
        choices=["joint_gnn"],
        help="canonical trainer name",
    )

    parser.add_argument("--device", type=str, default="auto", help="training device")
    parser.add_argument("--seed", type=int, default=2023, help="random seed")
    parser.add_argument("--loss_type", type=str, default="ce", help="loss type")

    parser.add_argument("--session", type=int, default=6, metavar="N", help="number of sessions")
    parser.add_argument("--base_epochs", type=int, default=100, metavar="N", help="base epochs")
    parser.add_argument("--new_epochs", type=int, default=60, metavar="N", help="incremental epochs")
    parser.add_argument("--batch_size", type=int, default=128, metavar="N", help="batch size")
    parser.add_argument("--num_workers", type=int, default=0, help="dataloader workers")

    parser.add_argument("--opt", type=str, default="opt1", choices=["opt1", "opt2", "opt3"], help="optimizer group type")
    parser.add_argument("--optim", type=str, default="adam", choices=["sgd", "adam"], help="optimizer type")
    parser.add_argument("--lr", type=float, default=0.001, metavar="LR", help="learning rate")
    parser.add_argument("--lr_new", type=float, default=0.0001, metavar="LR", help="incremental learning rate")
    parser.add_argument("--weight_decay", type=float, default=5e-4, metavar="M", help="weight decay")

    parser.add_argument(
        "--val",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="load the base checkpoint for session 0",
    )
    parser.add_argument("--result_save_dir", type=str, default="result", help="result directory")

    parser.add_argument("--save_int8", action="store_true", help="export INT8 sanity bundle")
    parser.add_argument(
        "--channel_sparsity",
        type=float,
        
        default=0.5,
        help="maximum allowed structured sparsity ratio for the final deployment search",
    )
    parser.add_argument("--channel_align", type=int, default=8, help="hardware-aligned structured channel granularity")
    parser.add_argument("--sparse_start_session", type=int, default=1, help="first session that applies structured sparsity")
    parser.add_argument("--thres", type=int, default=5, help="legacy threshold kept for compatibility")
    parser.add_argument("--memory_budget", type=int, default=2000, help="total exemplar memory budget across seen classes")
    parser.add_argument(
        "--replay_selection",
        type=str,
        default="herding",
        choices=["random", "herding"],
        help="exemplar selection strategy",
    )
    parser.add_argument(
        "--compression_after_train",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="train dense with replay, then derive sparse/PTQ deployment plan after training",
    )
    parser.add_argument(
        "--compress_last_session_only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run compression planning/export only on the last incremental session",
    )
    parser.add_argument(
        "--tail_quant_noise_epochs",
        type=int,
        default=5,
        help="apply light quantization noise in the last few epochs of incremental sessions",
    )
    parser.add_argument(
        "--tail_quant_noise_bits",
        type=int,
        default=8,
        help="bitwidth used for light tail quantization noise adaptation",
    )
    parser.add_argument(
        "--tail_quant_noise_all_sessions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply tail quantization noise on every incremental session while keeping compression/export policy separate",
    )
    parser.add_argument(
        "--soft_compression_every_session",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="update soft sparsity and bitwidth priors on every incremental session",
    )
    parser.add_argument(
        "--prior_momentum",
        type=float,
        default=0.8,
        help="EMA momentum for cross-session soft keep/bit priors",
    )
    parser.add_argument(
        "--soft_sparse_lambda",
        type=float,
        default=1e-4,
        help="soft sparsity regularization strength during incremental training",
    )
    parser.add_argument(
        "--soft_bit_lambda",
        type=float,
        default=5e-5,
        help="soft bitwidth regularization strength during incremental training",
    )
    parser.add_argument(
        "--sparsity_type",
        type=str,
        default="channel",
        choices=["channel", "block"],
        help="structured sparsity granularity used during final hardening",
    )
    parser.add_argument(
        "--channel_block_size",
        type=int,
        default=4,
        help="contiguous output-channel block size used when sparsity_type=block",
    )
    parser.add_argument(
        "--quant_noise_mode",
        type=str,
        default="expected",
        choices=["expected", "sampled"],
        help="training-time mixed-precision noise mode",
    )
    parser.add_argument(
        "--memory_aware_gnn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable replay/current memory-aware dual-head graph propagation for soft compression priors",
    )
    parser.add_argument(
        "--max_dense_to_mixed_drop",
        type=float,
        default=0.08,
        help="maximum allowed absolute mixed-precision accuracy drop from the dense baseline during final budget search",
    )
    parser.add_argument(
        "--max_old_class_drop",
        type=float,
        default=0.07,
        help="maximum allowed absolute old-class accuracy drop during final budget search",
    )
    parser.add_argument(
        "--min_layer_keep_ratio",
        type=float,
        default=0.55,
        help="minimum output-channel keep ratio enforced for every compressed layer",
    )
    parser.add_argument(
        "--protected_keep_share",
        type=float,
        default=0.35,
        help="fraction of kept channels reserved for protection-priority core channels during hardening",
    )
    parser.add_argument(
        "--adaptive_keep_floor_strength",
        type=float,
        default=0.10,
        help="extra layer-wise keep-floor boost for replay/protection-sensitive layers",
    )
    parser.add_argument("--balanced_ft_epochs", type=int, default=3, help="balanced classifier finetune epochs")
    parser.add_argument("--balanced_ft_lr", type=float, default=1e-4, help="balanced classifier finetune learning rate")
    parser.add_argument("--balanced_ft_batch_size", type=int, default=256, help="balanced classifier finetune batch size")
    parser.add_argument(
        "--balanced_ft_anchor",
        type=float,
        default=1e-3,
        help="L2 anchor strength that keeps balanced finetune close to the pre-finetune classifier",
    )
    parser.add_argument(
        "--weight_align",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="align new-class classifier weight norms after balanced finetune",
    )
    parser.add_argument(
        "--recovery_epochs",
        type=int,
        default=5,
        help="epochs for post-compression recovery training after hardening",
    )
    parser.add_argument(
        "--recovery_lr",
        type=float,
        default=5e-5,
        help="learning rate for post-compression recovery training",
    )
    parser.add_argument(
        "--recovery_feature_anchor",
        type=float,
        default=1e-3,
        help="feature-norm consistency strength used during post-compression recovery",
    )
    parser.add_argument(
        "--recovery_logit_temperature",
        type=float,
        default=0.2,
        help="logit temperature used by post-compression recovery classification updates",
    )
    parser.add_argument(
        "--recovery_label_smoothing",
        type=float,
        default=0.05,
        help="label smoothing used by post-compression recovery classification updates",
    )
    parser.add_argument(
        "--recovery_proto_weight",
        type=float,
        default=5.0,
        help="prototype augmentation loss weight used during post-compression recovery",
    )
    parser.add_argument(
        "--old_class_recovery_weight",
        type=float,
        default=1.5,
        help="additional sampling and loss weight applied to old-class samples during post-compression recovery",
    )
    parser.add_argument(
        "--max_unprune_rounds",
        type=int,
        default=2,
        help="maximum selective unpruning rounds if the final deployment drop is too large",
    )
    parser.add_argument(
        "--unprune_step",
        type=float,
        default=0.05,
        help="fraction of currently dropped channels recovered in each selective unpruning round",
    )
    parser.add_argument(
        "--layer_local_unprune_topk",
        type=int,
        default=2,
        help="number of highest-risk layers allowed to selectively unprune in each rollback round",
    )
    parser.add_argument(
        "--max_bit_recovery_rounds",
        type=int,
        default=2,
        help="maximum selective bit-promotion rounds used before channel unpruning in final search",
    )
    parser.add_argument(
        "--layer_local_bit_recovery_topk",
        type=int,
        default=1,
        help="number of highest-risk layers allowed to promote to a higher bitwidth in each rollback round",
    )
    parser.add_argument(
        "--prefer_nonzero_sparsity_score_margin",
        type=float,
        default=0.015,
        help="when feasible candidates are close in score, prefer the non-zero sparsity candidate within this margin",
    )
    parser.add_argument(
        "--min_selected_final_sparsity",
        type=float,
        default=0.0,
        help="prefer feasible final candidates whose realized sparsity reaches at least this ratio",
    )
    parser.add_argument(
        "--enable_channel_gain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="learn lightweight per-channel recovery gains after final hard compression",
    )

    parser.add_argument("--bit_candidates", type=str, default="6,8", help="candidate mixed-precision bits")
    parser.add_argument("--gnn_steps", type=int, default=3, help="message-passing steps")
    parser.add_argument("--gnn_hidden_dim", type=int, default=64, help="hidden dimension of the channel GNN")
    parser.add_argument("--export_manifest_path", type=str, default="", help="optional manifest output path")
    parser.add_argument("--calib_steps", type=int, default=64, help="INT8 fallback calibration steps")
    parser.add_argument("--int8_backend", type=str, default="fbgemm", help="INT8 fallback backend label")
    parser.add_argument(
        "--latency_warmup_steps",
        type=int,
        default=20,
        help="warmup iterations used for deployment latency measurement",
    )
    parser.add_argument(
        "--latency_steps",
        type=int,
        default=50,
        help="timed iterations used for deployment latency measurement",
    )
    parser.add_argument(
        "--latency_batch_size",
        type=int,
        default=32,
        help="batch size used for deployment latency measurement",
    )
    parser.add_argument(
        "--latency_use_amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use CUDA AMP during deployment latency measurement when running on GPU",
    )
    parser.add_argument(
        "--latency_channels_last",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use channels-last memory format for GPU deployment latency measurement",
    )

    parser.add_argument("--train_layers_path", type=str, default="config.yaml", help="train-layer config path")
    parser.add_argument("--adapter_layers_path", type=str, default="adapter.yaml", help="adapter-layer config path")
    parser.add_argument("--GF_cfg_path", type=str, default="./utils/model/GF_cfg.yaml", help="gradient-filter config path")
    return parser.parse_args()


def main():
    args = build_args()
    load_yaml_into_args(args, args.train_layers_path)
    load_yaml_into_args(args, args.adapter_layers_path)
    load_yaml_into_args(args, args.GF_cfg_path)
    seed_setting(args.seed)

    args.device = resolve_device(args.device)
    args.pin_memory = args.device.startswith("cuda")
    args.model_path = resolve_model_path(args)
    args.bit_candidates = parse_bit_candidates(args.bit_candidates)
    args.data_path = os.path.join(args.data_dir, args.dataset_name)
    args.tasks = args.session - 1
    args.all_class = args.base_class + args.per_class * args.tasks

    os.makedirs(args.result_save_dir, exist_ok=True)
    args.result_save_name = (
        f"{args.dataset_name}_{args.base_class}_{args.per_class}_"
        f"{args.model_name}({args.backbone_name})_{args.trainer}_"
        f"s{args.channel_sparsity:.2f}_bits{'-'.join(map(str, args.bit_candidates))}"
    )
    args.result_save_path = os.path.join(args.result_save_dir, args.result_save_name)
    os.makedirs(args.result_save_path, exist_ok=True)

    now_time = time.strftime("%Y-%m-%d-%H_%M_%S", time.localtime())
    log_path = os.path.join(
        args.result_save_path,
        f"log_{args.dataset_name}_{args.base_class}_{args.per_class}_{args.trainer}_{now_time}.log",
    )
    logging.basicConfig(level=logging.INFO, filename=log_path, format="%(message)s", force=True)

    for key in sorted(vars(args)):
        logging.info(f"{key}: {getattr(args, key)}")

    trainer = Trainer(args)
    for session in range(args.session):
        trainer.training(session)
        trainer.validation(session, end_flag=True)


if __name__ == "__main__":
    main()
