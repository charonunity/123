import copy
import json
import logging
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.ao.quantization import DeQuantStub, QuantStub, convert, get_default_qconfig, prepare
from torch import nn
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
try:
    from tqdm import tqdm
except ImportError:
    class _TqdmFallback:
        def __init__(self, iterable):
            self._iterable = iterable

        def __iter__(self):
            return iter(self._iterable)

        def __len__(self):
            return len(self._iterable)

        def set_description(self, _):
            return None

    def tqdm(iterable):
        return _TqdmFallback(iterable)

from utils.data import datatypes, loadertypes
from utils.data.data_manager_tiny import DataManager
from utils.evaluate import Evaluator
from utils.loss import MyLosses
from utils.model import backbones, prepare_model
from utils.model.channel_gnn import ChannelSensitivityGNN
from utils.model.gradient_filter import add_grad_filter


class ReplayDataset(Dataset):
    def __init__(self, entries, transform):
        self.entries = entries
        self.transform = transform
        self.labels = [int(label) for _, label in entries]

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        sample, label = self.entries[index]
        if isinstance(sample, np.ndarray):
            image = Image.fromarray(sample)
        elif isinstance(sample, Image.Image):
            image = sample.copy()
        else:
            image = Image.open(sample).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label)


class MergedReplayDataset(Dataset):
    def __init__(self, primary_dataset, primary_labels, replay_dataset):
        self.primary_dataset = primary_dataset
        self.primary_len = len(primary_dataset)
        self.replay_dataset = replay_dataset
        self.replay_len = len(replay_dataset) if replay_dataset is not None else 0
        self.labels = [int(label) for label in primary_labels]
        if replay_dataset is not None:
            self.labels.extend(replay_dataset.labels)

    def __len__(self):
        return self.primary_len + self.replay_len

    def __getitem__(self, index):
        if index < self.primary_len:
            return self.primary_dataset[index]
        if self.replay_dataset is None:
            raise IndexError(index)
        return self.replay_dataset[index - self.primary_len]


class StaticPTQWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.quant = QuantStub()
        self.model = model
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x


class Trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)

        if self.args.dataset_name == "CIFAR100":
            prepare_data = datatypes[args.dataset_type]
            self.dataset = prepare_data(args.dataset_name, args)
        elif self.args.dataset_name == "TinyImageNet":
            self.dataset = None
        else:
            raise NotImplementedError(f"Unsupported dataset: {self.args.dataset_name}")

        self.dataloader = loadertypes[args.loader_type]
        self.label_per_task = []
        base_class_list = list(np.array(range(args.base_class)))
        self.label_per_task.append(base_class_list)
        for task_id in range(args.tasks):
            task_list = list(np.array(range(args.per_class)) + args.per_class * task_id + args.base_class)
            self.label_per_task.append(task_list)

        self.model = prepare_model(self.args).to(self.device)
        self.criterion = MyLosses(weight=None, args=self.args).build_loss(mode=args.loss_type)
        self.evaluator = Evaluator(args.all_class, self.device)
        self.replay_memory = {}
        self.tiny_data_manager = None
        if self.args.dataset_name == "CIFAR100":
            self.train_transform = self.dataset[0].transform
            self.eval_transform = self.dataset[1].transform
        elif self.args.dataset_name == "TinyImageNet":
            self.train_transform = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            self.eval_transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
        else:
            self.train_transform = None
            self.eval_transform = None

        self.acc_history = []
        self.forget_history = []
        self.layer_bits = {}
        self.importance = {}
        self.quant_sensitivity = {}
        self.covar_matrix = {}
        self.activation_stats = {}
        self.channel_keep_indices = {}
        self.channel_output_masks = {}
        self.channel_input_masks = {}
        self.channel_successors = defaultdict(list)
        self.soft_keep_logits = {}
        self.soft_bit_logits = {}
        self.soft_protect_logits = {}
        self.soft_keep_scores = {}
        self.soft_expected_bits = {}
        self.soft_protect_scores = {}
        self.current_importance = {}
        self.replay_importance = {}
        self.graph_state = {}
        self.channel_recovery_pool = {}
        self.channel_gain_values = {}
        self.layer_bit_floor = {}
        self.session_metrics = {}
        self.last_dense_sparse_delta = None
        self.selected_final_sparsity = None
        self.recovery_rounds = 0
        self.bit_recovery_rounds = 0
        self.unpruned_channels = {}
        self.promoted_bit_layers = {}
        self.post_recovery_dense_acc = None
        self.post_recovery_mixed_acc = None
        self.post_recovery_old_class_acc = None
        self.dense_reference_acc = None
        self.dense_reference_old_class_acc = None
        self._adapters_installed = False

        self.refresh_model_views()
        self.validate_setup()

    def refresh_model_views(self):
        self.named_parameters_cache = dict(self.model.named_parameters())
        self.named_modules_cache = dict(self.model.named_modules())

    def _prune_layer_names(self):
        prune_layers = getattr(self.args, "prune_layers", None)
        if prune_layers:
            return list(prune_layers)
        return list(self.args.train_layers)

    def _prunable_weight_keys(self):
        return {f"{name}.weight" for name in self._prune_layer_names()}

    def _quantize_only_layer_names(self):
        quantize_only = getattr(self.args, "quantize_only_layers", None)
        if quantize_only:
            return list(quantize_only)
        dense_protect = set(self._dense_protect_layer_names())
        prune_layers = set(self._prune_layer_names())
        return [name for name in self.args.train_layers if name not in prune_layers and name not in dense_protect]

    def _dense_protect_layer_names(self):
        dense_protect = getattr(self.args, "dense_protect_layers", None)
        if dense_protect:
            return list(dense_protect)
        return []

    def _dense_protect_weight_keys(self):
        return {f"{name}.weight" for name in self._dense_protect_layer_names()}

    def _quantize_only_weight_keys(self):
        return {f"{name}.weight" for name in self._quantize_only_layer_names()}

    def _layer_role(self, weight_key):
        if weight_key in self._dense_protect_weight_keys():
            return "dense_protect"
        if weight_key in self._prunable_weight_keys():
            return "prune_quant"
        if weight_key in self._quantize_only_weight_keys():
            return "quant_only"
        return "quant_only"

    def log(self, message):
        print(message)
        logging.info(message)

    @staticmethod
    def _extract_state_dict(checkpoint):
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            return checkpoint["state_dict"]
        return checkpoint

    def validate_setup(self):
        if self.args.trainer != "joint_gnn":
            raise RuntimeError(f"Unsupported trainer '{self.args.trainer}'.")

        if self.args.model_path and not os.path.isfile(self.args.model_path):
            raise RuntimeError(f"Checkpoint not found: {self.args.model_path}")

        missing_train_layers = [name for name in self.args.train_layers if name not in self.named_modules_cache]
        if missing_train_layers:
            raise RuntimeError(f"train_layers not found in canonical backbone: {missing_train_layers}")
        train_layer_set = set(self.args.train_layers)

        prune_layers = getattr(self.args, "prune_layers", None)
        if prune_layers:
            missing_prune_layers = [name for name in prune_layers if name not in self.named_modules_cache]
            if missing_prune_layers:
                raise RuntimeError(f"prune_layers not found in canonical backbone: {missing_prune_layers}")
            unexpected_prune_layers = [name for name in prune_layers if name not in train_layer_set]
            if unexpected_prune_layers:
                raise RuntimeError(f"prune_layers must be a subset of train_layers: {unexpected_prune_layers}")

        quantize_only_layers = getattr(self.args, "quantize_only_layers", None)
        if quantize_only_layers:
            missing_quantize_only_layers = [name for name in quantize_only_layers if name not in self.named_modules_cache]
            if missing_quantize_only_layers:
                raise RuntimeError(f"quantize_only_layers not found in canonical backbone: {missing_quantize_only_layers}")
            unexpected_quantize_only_layers = [name for name in quantize_only_layers if name not in train_layer_set]
            if unexpected_quantize_only_layers:
                raise RuntimeError(f"quantize_only_layers must be a subset of train_layers: {unexpected_quantize_only_layers}")

        dense_protect_layers = getattr(self.args, "dense_protect_layers", None)
        if dense_protect_layers:
            missing_dense_protect_layers = [name for name in dense_protect_layers if name not in self.named_modules_cache]
            if missing_dense_protect_layers:
                raise RuntimeError(f"dense_protect_layers not found in canonical backbone: {missing_dense_protect_layers}")
            unexpected_dense_protect_layers = [name for name in dense_protect_layers if name not in train_layer_set]
            if unexpected_dense_protect_layers:
                raise RuntimeError(f"dense_protect_layers must be a subset of train_layers: {unexpected_dense_protect_layers}")

        prune_layer_set = set(prune_layers or [])
        quantize_only_layer_set = set(quantize_only_layers or [])
        dense_protect_layer_set = set(dense_protect_layers or [])
        overlap_prune_quant = sorted(prune_layer_set & quantize_only_layer_set)
        overlap_prune_dense = sorted(prune_layer_set & dense_protect_layer_set)
        overlap_quant_dense = sorted(quantize_only_layer_set & dense_protect_layer_set)
        if overlap_prune_quant or overlap_prune_dense or overlap_quant_dense:
            raise RuntimeError(
                "Layer-role overlap detected. "
                f"prune∩quant_only={overlap_prune_quant}, "
                f"prune∩dense_protect={overlap_prune_dense}, "
                f"quant_only∩dense_protect={overlap_quant_dense}"
            )

        adapter_args = copy.copy(self.args)
        adapter_args.mode = "parallel_adapters"
        adapter_model = prepare_model(adapter_args)
        adapter_module_names = set(dict(adapter_model.named_modules()).keys())
        missing_adapter_layers = [name for name in self.args.adapter_layers if name not in adapter_module_names]
        if missing_adapter_layers:
            raise RuntimeError(f"adapter_layers not found in adapter backbone: {missing_adapter_layers}")

        self.validate_checkpoint_compatibility(self.args.model_path, self.model)

    def validate_checkpoint_compatibility(self, model_path, model):
        state = self._extract_state_dict(torch.load(model_path, map_location="cpu"))
        model_state = model.state_dict()

        missing = sorted(k for k in model_state.keys() if k not in state)
        unexpected = sorted(k for k in state.keys() if k not in model_state)
        mismatch = sorted(
            k for k in model_state.keys() if k in state and tuple(model_state[k].shape) != tuple(state[k].shape)
        )

        if missing or unexpected or mismatch:
            lines = []
            if missing:
                lines.append(f"missing keys: {missing[:10]}")
            if unexpected:
                lines.append(f"unexpected keys: {unexpected[:10]}")
            if mismatch:
                sample = mismatch[:10]
                details = [
                    f"{k}: checkpoint={tuple(state[k].shape)} model={tuple(model_state[k].shape)}" for k in sample
                ]
                lines.append("shape mismatch: " + "; ".join(details))
            raise RuntimeError("Checkpoint/backbone mismatch. " + " | ".join(lines))

    def get_session_class_range(self, session):
        if session == 0:
            session_class_last = 0
        else:
            session_class_last = self.args.base_class + self.args.per_class * (session - 1)
        session_class = self.args.base_class + self.args.per_class * session
        return session_class_last, session_class

    def build_train_dataset(self, session, include_replay=True):
        session_class_last, session_class = self.get_session_class_range(session)
        if self.args.dataset_name == "CIFAR100":
            classes = [session_class_last, session_class]
            train_dataset = self.dataset[0]
            train_dataset.getTrainData(classes)
            if include_replay:
                return self.attach_replay_dataset(train_dataset, session)
            return train_dataset

        if self.args.dataset_name == "TinyImageNet":
            class_set = list(range(200))
            if session == 0:
                classes = class_set[: self.args.base_class]
            else:
                classes = class_set[session_class_last:session_class]
            train_transform = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            self.tiny_data_manager = DataManager(self.args)
            train_dataset = self.tiny_data_manager.get_dataset(train_transform, index=classes, train=True)
            if include_replay:
                return self.attach_replay_dataset(train_dataset, session)
            return train_dataset

        raise NotImplementedError

    def build_test_dataset(self, session):
        session_class = self.args.base_class + self.args.per_class * session
        if self.args.dataset_name == "CIFAR100":
            classes = [0, session_class]
            test_dataset = self.dataset[1]
            test_dataset.getTestData_up2now(classes)
            return test_dataset

        if self.args.dataset_name == "TinyImageNet":
            class_set = list(range(200))
            test_transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            data_manager = DataManager(self.args)
            return data_manager.get_dataset(test_transform, index=class_set[:session_class], train=False)

        raise NotImplementedError

    def build_eval_loader(self, dataset):
        return DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=self.args.pin_memory,
        )

    @staticmethod
    def get_dataset_labels(dataset):
        if hasattr(dataset, "TrainLabels") and len(getattr(dataset, "TrainLabels")) > 0:
            return list(np.asarray(dataset.TrainLabels).astype(int).tolist())
        if hasattr(dataset, "labels"):
            return list(np.asarray(dataset.labels).astype(int).tolist())
        if hasattr(dataset, "targets"):
            return list(np.asarray(dataset.targets).astype(int).tolist())
        raise RuntimeError(f"Cannot infer labels for dataset type: {type(dataset)}")

    def flatten_replay_entries(self, max_class_exclusive=None):
        entries = []
        for class_id in sorted(self.replay_memory.keys()):
            if max_class_exclusive is not None and class_id >= max_class_exclusive:
                continue
            entries.extend(self.replay_memory[class_id])
        return entries

    def build_replay_dataset(self, train=True, max_class_exclusive=None):
        entries = self.flatten_replay_entries(max_class_exclusive=max_class_exclusive)
        if not entries:
            return None
        transform = self.train_transform if train else self.eval_transform
        return ReplayDataset(entries, transform=transform)

    def merge_primary_and_replay(self, primary_dataset, replay_dataset):
        if replay_dataset is None or len(replay_dataset) == 0:
            return primary_dataset
        primary_labels = self.get_dataset_labels(primary_dataset)
        return MergedReplayDataset(primary_dataset, primary_labels, replay_dataset)

    def attach_replay_dataset(self, train_dataset, session):
        if session <= 0 or self.args.memory_budget <= 0 or not self.replay_memory:
            return train_dataset
        replay_dataset = self.build_replay_dataset(train=True)
        if replay_dataset is None or len(replay_dataset) == 0:
            return train_dataset
        primary_labels = self.get_dataset_labels(train_dataset)
        merged = MergedReplayDataset(train_dataset, primary_labels, replay_dataset)
        self.log(
            f"[Replay] Added {len(replay_dataset)} exemplar samples to session {session} training set "
            f"(total {len(merged)} samples)."
        )
        return merged

    def build_train_loader(self, dataset, session):
        if session <= 0 or self.args.memory_budget <= 0 or not hasattr(dataset, "labels"):
            return self.dataloader(dataset, self.args)

        labels = np.asarray(dataset.labels, dtype=np.int64)
        if labels.size == 0:
            return self.dataloader(dataset, self.args)
        class_counts = np.bincount(labels)
        sample_weights = torch.tensor([1.0 / max(1, class_counts[label]) for label in labels], dtype=torch.double)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(labels), replacement=True)
        return DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            sampler=sampler,
            num_workers=self.args.num_workers,
            pin_memory=self.args.pin_memory,
        )

    def get_current_session_labels(self, session):
        session_class_last, session_class = self.get_session_class_range(session)
        return list(range(session_class_last, session_class))

    def get_raw_class_samples(self, class_id):
        if self.args.dataset_name == "CIFAR100":
            return self.dataset[0].get_image_class(class_id)

        if self.args.dataset_name == "TinyImageNet":
            if self.tiny_data_manager is None:
                self.tiny_data_manager = DataManager(self.args)
            x = self.tiny_data_manager._train_data
            y = self.tiny_data_manager._train_targets
            indices = np.where(y == class_id)[0]
            return x[indices]

        raise NotImplementedError(f"Replay memory is not implemented for {self.args.dataset_name}")

    def select_exemplars(self, class_id, raw_samples, budget):
        raw_samples = list(raw_samples)
        if budget <= 0 or not raw_samples:
            return []
        if len(raw_samples) <= budget:
            return [(sample, int(class_id)) for sample in raw_samples]

        if self.args.replay_selection == "random":
            selected = np.random.permutation(len(raw_samples))[:budget]
            return [(raw_samples[idx], int(class_id)) for idx in selected.tolist()]

        dataset = ReplayDataset([(sample, int(class_id)) for sample in raw_samples], transform=self.eval_transform)
        loader = DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=self.args.pin_memory,
        )

        features = []
        self.model.eval()
        with torch.no_grad():
            for images, _ in loader:
                feature = self.model.feature_extractor(images.to(self.device))
                feature = F.normalize(feature, p=2, dim=1)
                features.append(feature.detach().cpu())
        features = torch.cat(features, dim=0)
        class_mean = F.normalize(features.mean(dim=0, keepdim=True), p=2, dim=1)

        selected_indices = []
        exemplar_features = torch.zeros((budget, features.shape[1]), dtype=features.dtype)
        feature_bank = features.clone()
        for k in range(budget):
            if k > 0:
                exemplar_sum = exemplar_features[:k].sum(dim=0, keepdim=True)
                candidate_means = (feature_bank + exemplar_sum) / (k + 1)
            else:
                candidate_means = feature_bank
            distances = torch.norm(candidate_means - class_mean, p=2, dim=1)
            index_selected = int(torch.argmin(distances).item())
            while index_selected in selected_indices:
                distances[index_selected] = float("inf")
                index_selected = int(torch.argmin(distances).item())
            selected_indices.append(index_selected)
            exemplar_features[k] = features[index_selected]
            feature_bank[index_selected] = feature_bank[index_selected] + 1e6

        return [(raw_samples[idx], int(class_id)) for idx in selected_indices]

    def update_replay_memory(self, session):
        if self.args.memory_budget <= 0:
            return

        seen_classes = self.args.base_class + self.args.per_class * session
        per_class_budget = max(1, self.args.memory_budget // max(1, seen_classes))

        for class_id in list(self.replay_memory.keys()):
            self.replay_memory[class_id] = self.replay_memory[class_id][:per_class_budget]

        current_labels = self.get_current_session_labels(session)
        for class_id in current_labels:
            raw_samples = self.get_raw_class_samples(class_id)
            self.replay_memory[class_id] = self.select_exemplars(class_id, raw_samples, per_class_budget)

        total = sum(len(items) for items in self.replay_memory.values())
        self.log(
            f"[Replay] Updated exemplar memory: {len(self.replay_memory)} classes, "
            f"{per_class_budget} samples/class, total={total}"
        )

    def balanced_finetune(self, session):
        if session <= 0 or self.args.balanced_ft_epochs <= 0 or self.args.memory_budget <= 0:
            return
        replay_dataset = self.build_replay_dataset(train=False)
        if replay_dataset is None or len(replay_dataset) == 0:
            return

        previous_flags = {name: param.requires_grad for name, param in self.model.named_parameters()}
        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.classifier.parameters():
            param.requires_grad = True

        anchor_state = {
            name: tensor.detach().clone().to(self.device)
            for name, tensor in self.model.classifier.state_dict().items()
        }
        best_state = copy.deepcopy(self.model.classifier.state_dict())
        best_loss = float("inf")

        batch_size = min(self.args.batch_size, self.args.balanced_ft_batch_size)
        loader = DataLoader(
            replay_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.args.num_workers,
            pin_memory=self.args.pin_memory,
        )
        optimizer = torch.optim.Adam(
            self.model.classifier.parameters(),
            lr=self.args.balanced_ft_lr,
            weight_decay=self.args.weight_decay,
        )
        scheduler = lr_scheduler.StepLR(
            optimizer,
            step_size=max(1, self.args.balanced_ft_epochs // 2),
            gamma=0.1,
        )
        self.model.train()
        for epoch in range(1, self.args.balanced_ft_epochs + 1):
            running_loss = 0.0
            tbar = tqdm(loader)
            for step, (images, labels) in enumerate(tbar):
                images = images.to(self.device)
                labels = labels.to(self.device).long()
                optimizer.zero_grad()
                output = self.model(images)
                loss = nn.CrossEntropyLoss()(output / 0.1, labels)
                anchor_loss = torch.tensor(0.0, device=self.device)
                if self.args.balanced_ft_anchor > 0:
                    for name, param in self.model.classifier.state_dict().items():
                        anchor_loss = anchor_loss + F.mse_loss(param, anchor_state[name])
                    loss = loss + self.args.balanced_ft_anchor * anchor_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.classifier.parameters(), max_norm=1.0)
                optimizer.step()
                running_loss += loss.item()
                tbar.set_description(f"Balanced FT loss: {running_loss / (step + 1):.3f}")
            scheduler.step()

            epoch_loss = running_loss / max(1, len(loader))
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                best_state = copy.deepcopy(self.model.classifier.state_dict())
            self.log(f"[BalancedFT] session={session} epoch={epoch} loss={epoch_loss:.4f}")

        self.model.classifier.load_state_dict(best_state)
        self.log(f"[BalancedFT] session={session} restored best classifier state with loss={best_loss:.4f}")

        for name, param in self.model.named_parameters():
            param.requires_grad = previous_flags[name]

    def weight_align(self, session):
        if not getattr(self.args, "weight_align", True) or session <= 0:
            return
        classifier = getattr(self.model.classifier, "fc", None)
        if classifier is None or classifier.weight.shape[0] < self.args.base_class + self.args.per_class:
            return

        old_class_count = self.args.base_class + self.args.per_class * (session - 1)
        new_class_count = self.args.base_class + self.args.per_class * session
        if old_class_count <= 0 or new_class_count <= old_class_count:
            return

        with torch.no_grad():
            old_weight = classifier.weight.data[:old_class_count]
            new_weight = classifier.weight.data[old_class_count:new_class_count]
            old_norm = old_weight.norm(p=2, dim=1).mean()
            new_norm = new_weight.norm(p=2, dim=1).mean().clamp_min(1e-12)
            gamma = float((old_norm / new_norm).item())
            classifier.weight.data[old_class_count:new_class_count] *= gamma
        self.log(f"[WeightAlign] session={session} gamma={gamma:.4f}")

    def build_compression_plan(self, session, train_loader, report=True):
        if getattr(self.args, "soft_compression_every_session", True):
            if not self.importance:
                self.current_importance = self.collect_projected_channel_scores(self.model, train_loader)
                self.replay_importance = {
                    key: torch.zeros_like(value) for key, value in self.current_importance.items()
                }
                self.importance = {key: value.clone() for key, value in self.current_importance.items()}
                self.prepare_dense_channel_state(self.importance)
                self.build_channel_mappings()
                self.compute_covariance(train_loader)
                self.estimate_quantization_sensitivity(train_loader, session)
                self.fit_quantizer_and_allocate_bits(use_hard_mask=False)
            self.finalize_hard_compression_from_priors(session, train_loader, report=report)
            return

        self.compute_channel_importance_mask(self.model, session, train_loader)
        self.build_channel_mappings()
        self.compute_covariance(train_loader)
        self.estimate_quantization_sensitivity(train_loader, session)
        self.fit_quantizer_and_allocate_bits()
        self.build_channel_mappings()
        self.compute_dense_sparse_delta(session)
        if report:
            sparse_preview = copy.deepcopy(self.model)
            self.apply_structured_sparsity(sparse_preview, session)
            self.report_structured_sparsity(sparse_preview)

    def register_filter(self, filter_install_cfgs):
        for cfg in filter_install_cfgs:
            layer_path = cfg["filter_layer"].split(".")
            target = self.model.backbone
            for name in layer_path:
                target = getattr(target, name)
            updated = add_grad_filter(target, cfg)
            parent = self.model.backbone
            for name in layer_path[:-1]:
                parent = getattr(parent, name)
            setattr(parent, layer_path[-1], updated)

    def maybe_install_adapters(self):
        if self._adapters_installed:
            return

        backbone = backbones[self.args.backbone_name](mode="parallel_adapters", args=self.args).to(self.device)
        new_state = backbone.state_dict()
        old_state = self.model.backbone.state_dict()

        for key, value in old_state.items():
            if key in new_state and tuple(new_state[key].shape) == tuple(value.shape):
                new_state[key] = value.detach().clone()

        for key in list(new_state.keys()):
            if not key.endswith("adapter.weight"):
                continue
            conv_key = key.replace("adapter", "conv")
            if conv_key in new_state and new_state[conv_key].ndim == 4 and new_state[conv_key].shape[-2:] == (3, 3):
                new_state[key] = new_state[conv_key][:, :, 1:2, 1:2].clone()
                new_state[conv_key][:, :, 1:2, 1:2] = 0.0
            else:
                new_state[key] = torch.zeros_like(new_state[key])

        backbone.load_state_dict(new_state, strict=True)
        self.model.backbone = backbone
        self.model = self.model.to(self.device)
        if getattr(self.args, "if_gradient_filter", False):
            self.register_filter(self.args.filter_install_cfgs)
        self._adapters_installed = True
        self.refresh_model_views()

    def load_base_checkpoint(self):
        checkpoint = torch.load(self.args.model_path, map_location=self.device)
        state_dict = self._extract_state_dict(checkpoint)
        self.model.load_state_dict(state_dict, strict=True)
        self.refresh_model_views()
        self.log(f"[Checkpoint] Loaded base checkpoint: {self.args.model_path}")

    def build_optimizer(self, session):
        lr = self.args.lr if session == 0 else self.args.lr_new
        params = [param for param in self.model.parameters() if param.requires_grad]
        if self.args.optim == "sgd":
            optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=self.args.weight_decay)
        else:
            optimizer = torch.optim.Adam(params, lr=lr, weight_decay=self.args.weight_decay)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=max(1, self.args.new_epochs // 2), gamma=0.1)
        return optimizer, scheduler

    @staticmethod
    def normalize_tensor(tensor):
        tensor = tensor.float()
        if tensor.numel() == 0:
            return tensor
        min_value = tensor.min()
        max_value = tensor.max()
        if torch.isclose(max_value, min_value):
            return torch.full_like(tensor, 0.5)
        return (tensor - min_value) / (max_value - min_value)

    @staticmethod
    def _safe_logit(prob, eps=1e-4):
        prob = prob.clamp(eps, 1.0 - eps)
        return torch.log(prob / (1.0 - prob))

    def _bit_candidates_tensor(self, device="cpu"):
        return torch.tensor(self.args.bit_candidates, dtype=torch.float32, device=device)

    def _default_keep_prob(self, total_channels):
        return torch.full((total_channels,), 0.5, dtype=torch.float32)

    def _default_bit_probs(self, total_channels):
        candidate_count = max(1, len(self.args.bit_candidates))
        return torch.full((total_channels, candidate_count), 1.0 / candidate_count, dtype=torch.float32)

    def _default_protect_prob(self, total_channels):
        return torch.full((total_channels,), 0.5, dtype=torch.float32)

    def get_soft_keep_prob(self, key, total_channels):
        logits = self.soft_keep_logits.get(key)
        if logits is None or logits.numel() != total_channels:
            return self._default_keep_prob(total_channels)
        return torch.sigmoid(logits.float())

    def get_soft_bit_probs(self, key, total_channels):
        logits = self.soft_bit_logits.get(key)
        if logits is None or logits.shape != (total_channels, len(self.args.bit_candidates)):
            return self._default_bit_probs(total_channels)
        probs = torch.softmax(logits.float(), dim=1)
        return probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-6)

    def get_soft_protect_prob(self, key, total_channels):
        logits = self.soft_protect_logits.get(key)
        if logits is None or logits.numel() != total_channels:
            return self._default_protect_prob(total_channels)
        return torch.sigmoid(logits.float())

    def expected_bits_from_probs(self, probs):
        bit_values = self._bit_candidates_tensor(device=probs.device)
        return torch.sum(probs * bit_values.view(1, -1), dim=1)

    def normalize_expected_bits(self, probs):
        expected_bits = self.expected_bits_from_probs(probs)
        return self.normalize_tensor(expected_bits)

    def bit_score_to_probs(self, score):
        score = score.float().clamp(0.0, 1.0).view(-1, 1)
        positions = torch.linspace(
            0.0,
            1.0,
            steps=max(1, len(self.args.bit_candidates)),
            dtype=torch.float32,
            device=score.device,
        ).view(1, -1)
        logits = -6.0 * (score - positions).pow(2)
        probs = torch.softmax(logits, dim=1)
        return probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-6)

    def prepare_dense_channel_state(self, importance_scores):
        self.channel_keep_indices = {}
        self.channel_output_masks = {}
        self.channel_input_masks = {}
        self.channel_recovery_pool = {}
        self.layer_bit_floor = {}
        for key, score in importance_scores.items():
            total_channels = score.numel()
            keep_indices = torch.arange(total_channels, dtype=torch.long)
            mask = torch.ones(total_channels, dtype=torch.bool)
            self.channel_keep_indices[key] = keep_indices
            self.channel_output_masks[key] = mask
            self.channel_recovery_pool[key] = torch.empty(0, dtype=torch.long)

    def _uses_block_sparsity(self):
        return str(getattr(self.args, "sparsity_type", "channel")).lower() == "block"

    def _channel_block_size(self):
        return max(1, int(getattr(self.args, "channel_block_size", 4)))

    def _channel_blocks(self, total_channels):
        total_channels = max(0, int(total_channels))
        block_size = self._channel_block_size()
        blocks = []
        start = 0
        while start < total_channels:
            end = min(total_channels, start + block_size)
            blocks.append((start, end))
            start = end
        return blocks

    def _reduce_blocks(self, tensor, total_channels, reduce="mean"):
        tensor = tensor.float().view(-1)
        block_values = []
        for start, end in self._channel_blocks(total_channels):
            block_tensor = tensor[start:end]
            if block_tensor.numel() == 0:
                continue
            if reduce == "max":
                block_values.append(block_tensor.max())
            elif reduce == "min":
                block_values.append(block_tensor.min())
            else:
                block_values.append(block_tensor.mean())
        if not block_values:
            return torch.empty(0, dtype=torch.float32)
        return torch.stack(block_values).float()

    def _expand_block_indices(self, block_indices, total_channels):
        channels = []
        blocks = self._channel_blocks(total_channels)
        for block_idx in block_indices.long().tolist():
            if block_idx < 0 or block_idx >= len(blocks):
                continue
            start, end = blocks[block_idx]
            channels.extend(range(start, end))
        if not channels:
            return torch.empty(0, dtype=torch.long)
        return torch.tensor(sorted(set(channels)), dtype=torch.long)

    def _channel_keep_to_block_indices(self, keep_indices, total_channels):
        if keep_indices is None:
            return torch.empty(0, dtype=torch.long)
        keep_mask = torch.zeros(total_channels, dtype=torch.bool)
        keep_mask[keep_indices.long()] = True
        kept_blocks = []
        for block_idx, (start, end) in enumerate(self._channel_blocks(total_channels)):
            if keep_mask[start:end].all():
                kept_blocks.append(block_idx)
        if not kept_blocks:
            return torch.empty(0, dtype=torch.long)
        return torch.tensor(kept_blocks, dtype=torch.long)

    def _resolve_block_keep_count(self, total_channels, keep_count):
        num_blocks = max(1, len(self._channel_blocks(total_channels)))
        keep_blocks = max(1, int(np.ceil(float(max(1, keep_count)) / float(self._channel_block_size()))))
        return min(num_blocks, keep_blocks)

    @staticmethod
    def _uncertainty_from_prob(prob):
        prob = prob.float().clamp(0.0, 1.0)
        return (1.0 - torch.abs(prob - 0.5) * 2.0).clamp(0.0, 1.0)

    def _snapshot_soft_priors(self):
        return {
            "soft_keep_logits": {k: v.clone() for k, v in self.soft_keep_logits.items()},
            "soft_bit_logits": {k: v.clone() for k, v in self.soft_bit_logits.items()},
            "soft_protect_logits": {k: v.clone() for k, v in self.soft_protect_logits.items()},
            "soft_keep_scores": {k: v.clone() for k, v in self.soft_keep_scores.items()},
            "soft_expected_bits": {k: v.clone() for k, v in self.soft_expected_bits.items()},
            "soft_protect_scores": {k: v.clone() for k, v in self.soft_protect_scores.items()},
            "graph_state": copy.deepcopy(self.graph_state),
        }

    def _restore_soft_priors(self, snapshot):
        self.soft_keep_logits = {k: v.clone() for k, v in snapshot.get("soft_keep_logits", {}).items()}
        self.soft_bit_logits = {k: v.clone() for k, v in snapshot.get("soft_bit_logits", {}).items()}
        self.soft_protect_logits = {k: v.clone() for k, v in snapshot.get("soft_protect_logits", {}).items()}
        self.soft_keep_scores = {k: v.clone() for k, v in snapshot.get("soft_keep_scores", {}).items()}
        self.soft_expected_bits = {k: v.clone() for k, v in snapshot.get("soft_expected_bits", {}).items()}
        self.soft_protect_scores = {k: v.clone() for k, v in snapshot.get("soft_protect_scores", {}).items()}
        self.graph_state = copy.deepcopy(snapshot.get("graph_state", {}))

    def _snapshot_hard_state(self):
        return {
            "model_state": copy.deepcopy(self.model.state_dict()),
            "channel_keep_indices": {k: v.clone() for k, v in self.channel_keep_indices.items()},
            "channel_output_masks": {k: v.clone() for k, v in self.channel_output_masks.items()},
            "channel_input_masks": {k: v.clone() for k, v in self.channel_input_masks.items()},
            "channel_recovery_pool": {k: v.clone() for k, v in self.channel_recovery_pool.items()},
            "layer_bits": dict(self.layer_bits),
            "layer_bit_floor": dict(self.layer_bit_floor),
            "channel_gain_values": {k: v.clone() for k, v in self.channel_gain_values.items()},
            "graph_state": copy.deepcopy(self.graph_state),
        }

    def _restore_hard_state(self, snapshot):
        self.model.load_state_dict(snapshot["model_state"], strict=True)
        self.channel_keep_indices = {k: v.clone() for k, v in snapshot["channel_keep_indices"].items()}
        self.channel_output_masks = {k: v.clone() for k, v in snapshot["channel_output_masks"].items()}
        self.channel_input_masks = {k: v.clone() for k, v in snapshot["channel_input_masks"].items()}
        self.channel_recovery_pool = {k: v.clone() for k, v in snapshot["channel_recovery_pool"].items()}
        self.layer_bits = dict(snapshot["layer_bits"])
        self.layer_bit_floor = dict(snapshot.get("layer_bit_floor", {}))
        self.channel_gain_values = {k: v.clone() for k, v in snapshot["channel_gain_values"].items()}
        self.graph_state = copy.deepcopy(snapshot["graph_state"])
        self.model = self.model.to(self.device)
        self.refresh_model_views()

    @staticmethod
    def _module_name_from_weight_key(weight_key):
        if not weight_key.endswith(".weight"):
            raise RuntimeError(f"Expected a weight key, got: {weight_key}")
        return weight_key[: -len(".weight")]

    @classmethod
    def _block_name_from_weight_key(cls, weight_key):
        module_name = cls._module_name_from_weight_key(weight_key)
        if module_name.endswith(".conv"):
            return module_name[: -len(".conv")]
        return module_name

    @staticmethod
    def _bias_name_from_weight_key(weight_key):
        if not weight_key.endswith(".weight"):
            raise RuntimeError(f"Expected a weight key, got: {weight_key}")
        return weight_key[: -len(".weight")] + ".bias"

    def _align_keep_count(self, total_channels, desired):
        desired = min(total_channels, max(1, int(desired)))
        alignment = max(1, int(getattr(self.args, "channel_align", 8)))
        if total_channels < alignment:
            return desired
        aligned = int(np.ceil(desired / alignment) * alignment)
        return min(total_channels, max(alignment, aligned))

    def _resolve_min_keep_count(self, total_channels):
        min_ratio = float(getattr(self.args, "min_layer_keep_ratio", 0.0))
        desired = max(1, int(np.ceil(total_channels * max(0.0, min_ratio))))
        return self._align_keep_count(total_channels, desired)

    def _layer_keep_floor_ratio(self, key, total_channels):
        del total_channels
        base_ratio = float(getattr(self.args, "min_layer_keep_ratio", 0.0))
        boost_strength = float(getattr(self.args, "adaptive_keep_floor_strength", 0.20))
        protect_prob = self.get_soft_protect_prob(key, self.importance[key].numel())
        protect_mean = float(protect_prob.mean().item()) if protect_prob.numel() > 0 else 0.5

        replay_score = self.replay_importance.get(key)
        current_score = self.current_importance.get(key)
        if replay_score is not None and replay_score.numel() > 0:
            replay_mean = float(self.normalize_tensor(replay_score.float()).mean().item())
        else:
            replay_mean = 0.0
        if current_score is not None and current_score.numel() > 0:
            current_mean = float(self.normalize_tensor(current_score.float()).mean().item())
        else:
            current_mean = 0.0

        stability_bias = max(0.0, replay_mean - current_mean)
        adaptive_ratio = base_ratio + boost_strength * (0.6 * protect_mean + 0.4 * stability_bias)
        return float(np.clip(adaptive_ratio, base_ratio, 0.95))

    def _resolve_layer_keep_count(self, key, total_channels, target_sparsity=None):
        base_keep = self._resolve_keep_count(total_channels, target_sparsity=target_sparsity)
        layer_floor_ratio = self._layer_keep_floor_ratio(key, total_channels)
        layer_floor_keep = self._align_keep_count(total_channels, int(np.ceil(total_channels * layer_floor_ratio)))
        return max(base_keep, layer_floor_keep)

    def _resolve_keep_count(self, total_channels, target_sparsity=None):
        if target_sparsity is None:
            target_sparsity = self.args.channel_sparsity
        target_sparsity = float(np.clip(target_sparsity, 0.0, 1.0))
        desired = max(1, int(round(total_channels * (1.0 - target_sparsity))))
        desired = max(desired, self._resolve_min_keep_count(total_channels))
        return self._align_keep_count(total_channels, desired)

    @staticmethod
    def _index_from_mask(mask):
        if mask is None:
            return None
        return torch.nonzero(mask, as_tuple=False).view(-1).long()

    @staticmethod
    def quantize_with_range(tensor, bits, min_value=None, max_value=None, signed=None):
        bits = int(bits)
        tensor = tensor.detach().float()
        if bits >= 16:
            params = {"bits": bits, "scale": 1.0, "zero_point": 0, "signed": True}
            return tensor.clone(), params, tensor.clone().to(torch.int32)

        if min_value is None:
            min_value = float(tensor.min()) if tensor.numel() else 0.0
        if max_value is None:
            max_value = float(tensor.max()) if tensor.numel() else 0.0
        min_value = float(min_value)
        max_value = float(max_value)

        if signed is None:
            signed = min_value < 0.0
        signed = bool(signed)

        if signed:
            qmin = -(1 << (bits - 1))
            qmax = (1 << (bits - 1)) - 1
            max_abs = max(abs(min_value), abs(max_value))
            if max_abs < 1e-8:
                scale = 1.0
                int_tensor = torch.zeros_like(tensor, dtype=torch.int32)
                params = {"bits": bits, "scale": scale, "zero_point": 0, "signed": True}
                return tensor.clone(), params, int_tensor
            scale = max_abs / max(1, qmax)
            quantized = torch.clamp(torch.round(tensor / scale), qmin, qmax)
            dequantized = quantized * scale
            params = {"bits": bits, "scale": float(scale), "zero_point": 0, "signed": True}
            return dequantized, params, quantized.to(torch.int32)

        qmin = 0
        qmax = (1 << bits) - 1
        if abs(max_value - min_value) < 1e-8:
            scale = 1.0
            zero_point = 0
            int_tensor = torch.zeros_like(tensor, dtype=torch.int32)
            params = {"bits": bits, "scale": scale, "zero_point": zero_point, "signed": False}
            return tensor.clone(), params, int_tensor

        scale = (max_value - min_value) / max(1, qmax - qmin)
        zero_point = int(round(qmin - min_value / scale))
        zero_point = max(qmin, min(qmax, zero_point))
        quantized = torch.clamp(torch.round(tensor / scale + zero_point), qmin, qmax)
        dequantized = (quantized - zero_point) * scale
        params = {"bits": bits, "scale": float(scale), "zero_point": int(zero_point), "signed": False}
        return dequantized, params, quantized.to(torch.int32)

    def _make_activation_hook_state(self):
        state = {}
        ordered_keys = [f"{name}.weight" for name in self.args.train_layers]
        for key in ordered_keys:
            state[key] = {
                "inputs": [],
                "outputs": [],
                "input_min": None,
                "input_max": None,
                "output_min": None,
                "output_max": None,
            }
        return state

    @staticmethod
    def _update_range(entry, prefix, tensor):
        if tensor is None or tensor.numel() == 0:
            return
        current_min = float(tensor.min().item())
        current_max = float(tensor.max().item())
        min_key = f"{prefix}_min"
        max_key = f"{prefix}_max"
        entry[min_key] = current_min if entry[min_key] is None else min(entry[min_key], current_min)
        entry[max_key] = current_max if entry[max_key] is None else max(entry[max_key], current_max)

    def collect_activation_statistics(self, model, loader, max_batches, keep_samples=False):
        module_map = dict(model.named_modules())
        hook_state = self._make_activation_hook_state()
        handles = []
        sample_limit = max(1, min(8, max_batches))

        def make_pre_hook(layer_key):
            def hook(_, inputs):
                if not inputs:
                    return
                tensor = inputs[0].detach().cpu()
                self._update_range(hook_state[layer_key], "input", tensor)
                if keep_samples and len(hook_state[layer_key]["inputs"]) < sample_limit:
                    hook_state[layer_key]["inputs"].append(tensor)

            return hook

        def make_post_hook(layer_key):
            def hook(_, __, output):
                if not torch.is_tensor(output):
                    return
                tensor = output.detach().cpu()
                self._update_range(hook_state[layer_key], "output", tensor)
                if keep_samples and len(hook_state[layer_key]["outputs"]) < sample_limit:
                    hook_state[layer_key]["outputs"].append(tensor)

            return hook

        for layer_name in self.args.train_layers:
            key = f"{layer_name}.weight"
            block_name = self._block_name_from_weight_key(key)
            block = module_map.get(block_name)
            if block is None:
                continue
            handles.append(block.register_forward_pre_hook(make_pre_hook(key)))
            handles.append(block.register_forward_hook(make_post_hook(key)))

        model.eval()
        with torch.no_grad():
            for step, (inputs, _) in enumerate(loader):
                if step >= max_batches:
                    break
                model(inputs.to(self.device))

        for handle in handles:
            handle.remove()

        return hook_state

    @staticmethod
    def _reduce_channel_error(error, eps=1e-6):
        if error.numel() == 0:
            return error
        denom = error.mean().clamp_min(eps)
        return error / denom

    def collect_projected_channel_scores(self, model, train_loader, max_batches=None):
        model.eval()
        model.zero_grad(set_to_none=True)

        batch_count = 0
        for step, (inputs, targets) in enumerate(train_loader):
            if max_batches is not None and step >= max_batches:
                break
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs / 0.1, targets.long())
            loss.backward()
            batch_count += 1

        importance = {}
        covered_train_weights = set()
        train_weight_names = {f"{name}.weight" for name in self.args.train_layers}
        for name, param in model.named_parameters():
            if not name.endswith("weight"):
                continue
            if name.rsplit(".", 1)[0] not in self.args.adapter_layers:
                continue
            grad = param.grad.detach().abs() if param.grad is not None else torch.zeros_like(param)
            if grad.ndim != 4:
                continue
            channel_score = grad.mean(dim=(1, 2, 3))
            conv_weight_name = name.replace("adapter", "conv")
            importance[conv_weight_name] = importance.get(
                conv_weight_name, torch.zeros_like(channel_score)
            ) + channel_score
            covered_train_weights.add(conv_weight_name)

        for name, param in model.named_parameters():
            if name not in train_weight_names or name in covered_train_weights:
                continue
            if not name.endswith("weight"):
                continue
            grad = param.grad.detach().abs() if param.grad is not None else torch.zeros_like(param)
            if grad.ndim != 4:
                continue
            channel_score = grad.mean(dim=(1, 2, 3))
            importance[name] = importance.get(name, torch.zeros_like(channel_score)) + channel_score

        reduced = {}
        for name, score in importance.items():
            reduced[name] = (score / max(1, batch_count)).detach().cpu()

        model.zero_grad(set_to_none=True)
        return reduced

    def compute_channel_importance_mask(self, model, session, train_loader):
        importance = self.collect_projected_channel_scores(model, train_loader)
        self.importance = {}
        prunable_keys = self._prunable_weight_keys()
        for name, score in importance.items():
            total_channels = score.numel()
            if name not in prunable_keys or session < self.args.sparse_start_session:
                keep_indices = torch.arange(total_channels, dtype=torch.long)
            else:
                keep_count = self._resolve_keep_count(total_channels)
                if self._uses_block_sparsity():
                    block_score = self._reduce_blocks(score, total_channels, reduce="mean")
                    keep_blocks = self._resolve_block_keep_count(total_channels, keep_count)
                    block_indices = torch.topk(block_score, k=keep_blocks).indices.sort().values
                    keep_indices = self._expand_block_indices(block_indices, total_channels)
                else:
                    keep_indices = torch.topk(score, k=keep_count).indices.sort().values
            mask = torch.zeros(total_channels, dtype=torch.bool)
            mask[keep_indices] = True
            self.importance[name] = score.detach().cpu()
            self.channel_keep_indices[name] = keep_indices.detach().cpu()
            self.channel_output_masks[name] = mask
            self.log(
                f"[Sparse Induction] {name}: keep {int(mask.sum())}/{total_channels} "
                f"({1 - float(mask.sum()) / float(total_channels):.2%} sparsity)"
            )

    def harden_soft_priors(self, session, target_sparsity=None, unprune_map=None):
        ordered_keys = [f"{name}.weight" for name in self.args.train_layers if f"{name}.weight" in self.importance]
        prunable_keys = self._prunable_weight_keys()
        self.channel_keep_indices = {}
        self.channel_output_masks = {}
        self.channel_recovery_pool = {}
        total_channels_global = 0
        total_kept_global = 0
        for key in ordered_keys:
            score = self.importance[key].float()
            total_channels = score.numel()
            is_prunable = key in prunable_keys
            layer_role = self._layer_role(key)
            if is_prunable:
                total_channels_global += total_channels
            if (not is_prunable) or session < self.args.sparse_start_session:
                keep_indices = torch.arange(total_channels, dtype=torch.long)
                keep_prob = self.get_soft_keep_prob(key, total_channels) if key in self.soft_keep_logits else torch.ones(total_channels, dtype=torch.float32)
                protect_prob = self.get_soft_protect_prob(key, total_channels) if key in self.soft_protect_logits else torch.ones(total_channels, dtype=torch.float32)
                recovery_pool = torch.empty(0, dtype=torch.long)
            else:
                keep_prob = self.get_soft_keep_prob(key, total_channels)
                protect_prob = self.get_soft_protect_prob(key, total_channels)
                uncertainty = self._uncertainty_from_prob(keep_prob)
                normalized_score = self.normalize_tensor(score)
                keep_count = self._resolve_layer_keep_count(key, total_channels, target_sparsity=target_sparsity)
                protected_keep_share = float(getattr(self.args, "protected_keep_share", 0.5))
                if self._uses_block_sparsity():
                    keep_score = self._reduce_blocks(keep_prob, total_channels, reduce="mean")
                    protect_score = self._reduce_blocks(protect_prob, total_channels, reduce="mean")
                    uncertainty_score = self._reduce_blocks(uncertainty, total_channels, reduce="mean")
                    normalized_block_score = self._reduce_blocks(normalized_score, total_channels, reduce="mean")
                    keep_blocks = self._resolve_block_keep_count(total_channels, keep_count)
                    protected_count = min(
                        keep_blocks,
                        max(1, int(round(keep_blocks * max(0.0, protected_keep_share)))),
                    )

                    protected_core = torch.topk(protect_score, k=protected_count).indices
                    hardening_score = 0.5 * keep_score + 0.2 * protect_score + 0.3 * normalized_block_score
                    candidate_indices = torch.arange(keep_score.numel(), dtype=torch.long)
                    candidate_mask = torch.ones(keep_score.numel(), dtype=torch.bool)
                    candidate_mask[protected_core] = False
                    remaining = keep_blocks - protected_core.numel()
                    adaptive_blocks = torch.empty(0, dtype=torch.long)
                    if remaining > 0 and candidate_mask.any():
                        adaptive_pool = candidate_indices[candidate_mask]
                        adaptive_scores = hardening_score[candidate_mask]
                        adaptive_blocks = adaptive_pool[
                            torch.topk(adaptive_scores, k=min(remaining, adaptive_pool.numel())).indices
                        ]

                    keep_blocks_idx = torch.cat([protected_core, adaptive_blocks]).unique().sort().values
                    if unprune_map is not None and key in unprune_map and unprune_map[key].numel() > 0:
                        keep_blocks_idx = torch.cat([keep_blocks_idx, unprune_map[key].long()]).unique().sort().values
                    keep_indices = self._expand_block_indices(keep_blocks_idx, total_channels)

                    dropped_block_mask = torch.ones(keep_score.numel(), dtype=torch.bool)
                    dropped_block_mask[keep_blocks_idx] = False
                    dropped_blocks = torch.arange(keep_score.numel(), dtype=torch.long)[dropped_block_mask]
                    if dropped_blocks.numel() > 0:
                        recovery_priority = (protect_score[dropped_block_mask] * uncertainty_score[dropped_block_mask]).float()
                        recovery_order = torch.argsort(recovery_priority, descending=True)
                        recovery_pool = dropped_blocks[recovery_order]
                    else:
                        recovery_pool = torch.empty(0, dtype=torch.long)
                else:
                    protected_count = min(
                        keep_count,
                        max(1, int(round(keep_count * max(0.0, protected_keep_share)))),
                    )

                    protected_core = torch.topk(protect_prob, k=protected_count).indices
                    hardening_score = 0.5 * keep_prob + 0.2 * protect_prob + 0.3 * normalized_score
                    candidate_indices = torch.arange(total_channels, dtype=torch.long)
                    candidate_mask = torch.ones(total_channels, dtype=torch.bool)
                    candidate_mask[protected_core] = False
                    remaining = keep_count - protected_core.numel()
                    adaptive_indices = torch.empty(0, dtype=torch.long)
                    if remaining > 0 and candidate_mask.any():
                        adaptive_pool = candidate_indices[candidate_mask]
                        adaptive_scores = hardening_score[candidate_mask]
                        adaptive_indices = adaptive_pool[torch.topk(adaptive_scores, k=min(remaining, adaptive_pool.numel())).indices]

                    keep_indices = torch.cat([protected_core, adaptive_indices]).unique().sort().values
                    if unprune_map is not None and key in unprune_map and unprune_map[key].numel() > 0:
                        keep_indices = torch.cat([keep_indices, unprune_map[key].long()]).unique().sort().values

                    dropped_mask = torch.ones(total_channels, dtype=torch.bool)
                    dropped_mask[keep_indices] = False
                    dropped_indices = torch.arange(total_channels, dtype=torch.long)[dropped_mask]
                    if dropped_indices.numel() > 0:
                        recovery_priority = (protect_prob[dropped_mask] * uncertainty[dropped_mask]).float()
                        recovery_order = torch.argsort(recovery_priority, descending=True)
                        recovery_pool = dropped_indices[recovery_order]
                    else:
                        recovery_pool = torch.empty(0, dtype=torch.long)
            mask = torch.zeros(total_channels, dtype=torch.bool)
            mask[keep_indices] = True
            self.channel_keep_indices[key] = keep_indices.detach().cpu()
            self.channel_output_masks[key] = mask.detach().cpu()
            self.channel_recovery_pool[key] = recovery_pool.detach().cpu()
            self.soft_keep_scores[key] = keep_prob.detach().cpu()
            self.soft_protect_scores[key] = protect_prob.detach().cpu()
            if is_prunable:
                total_kept_global += int(mask.sum().item())
            self.log(
                f"[Soft->Hard Sparse] {key}: keep {int(mask.sum())}/{total_channels} "
                f"({1 - float(mask.sum()) / float(total_channels):.2%} sparsity) "
                f"protect_mean={float(protect_prob.mean().item()):.4f} "
                f"floor_ratio={self._layer_keep_floor_ratio(key, total_channels):.4f} "
                f"recovery_pool={int(recovery_pool.numel())} "
                f"type={'block' if self._uses_block_sparsity() else 'channel'} "
                f"role={layer_role} "
                f"prunable={is_prunable}"
            )
        if total_channels_global > 0:
            self.selected_final_sparsity = 1.0 - float(total_kept_global) / float(total_channels_global)

    def compute_covariance(self, train_loader, max_batches=None):
        self.covar_matrix = {}
        cov_counts = defaultdict(int)
        handles = []

        def make_hook(weight_key):
            def hook(_, __, output):
                if output.ndim != 4:
                    return
                features = output.detach()
                channels = features.shape[1]
                flat = features.permute(1, 0, 2, 3).reshape(channels, -1)
                flat = flat - flat.mean(dim=1, keepdim=True)
                cov = flat @ flat.t()
                cov = cov / max(1, flat.shape[1] - 1)
                self.covar_matrix[weight_key] = self.covar_matrix.get(weight_key, torch.zeros_like(cov.cpu())) + cov.cpu()
                cov_counts[weight_key] += 1

            return hook

        for layer_name in self.args.train_layers:
            weight_key = f"{layer_name}.weight"
            block_name = self._block_name_from_weight_key(weight_key)
            module = self.named_modules_cache[block_name]
            handles.append(module.register_forward_hook(make_hook(weight_key)))

        self.model.eval()
        with torch.no_grad():
            for step, (inputs, _) in enumerate(train_loader):
                if max_batches is not None and step >= max_batches:
                    break
                inputs = inputs.to(self.device)
                self.model(inputs)

        for handle in handles:
            handle.remove()

        for key, cov in list(self.covar_matrix.items()):
            self.covar_matrix[key] = cov / max(1, cov_counts[key])

    def estimate_quantization_sensitivity(self, train_loader, session):
        if session < self.args.sparse_start_session:
            self.quant_sensitivity = {key: value.clone() for key, value in self.importance.items()}
            self.activation_stats = {}
            return

        sparse_model = copy.deepcopy(self.model).to(self.device)
        self.apply_structured_sparsity(sparse_model, session)
        sparse_params = dict(sparse_model.named_parameters())
        sparse_modules = dict(sparse_model.named_modules())

        calib_batches = max(1, min(int(self.args.calib_steps), len(train_loader)))
        hook_state = self.collect_activation_statistics(
            sparse_model,
            train_loader,
            max_batches=calib_batches,
            keep_samples=True,
        )

        self.activation_stats = {}
        self.quant_sensitivity = {}
        bit_weights = []
        max_bit = max(self.args.bit_candidates)
        min_bit = min(self.args.bit_candidates)
        for bit in sorted(self.args.bit_candidates):
            penalty = max(1.0, float(max_bit - bit + 1))
            if bit == min_bit:
                penalty += 1.0
            bit_weights.append((bit, penalty))

        for layer_name in self.args.train_layers:
            key = f"{layer_name}.weight"
            base_score = self.importance.get(key)
            if base_score is None or key not in sparse_params:
                continue

            state = hook_state.get(key, {})
            self.activation_stats[key] = {
                "input_min": state.get("input_min"),
                "input_max": state.get("input_max"),
                "output_min": state.get("output_min"),
                "output_max": state.get("output_max"),
            }

            inputs = state.get("inputs", [])
            outputs = state.get("outputs", [])
            if not inputs or not outputs:
                self.quant_sensitivity[key] = self.normalize_tensor(base_score)
                continue

            module = sparse_modules[self._module_name_from_weight_key(key)]
            weight = sparse_params[key].detach().cpu().float()
            adapter_key = self.paired_adapter_key(key)
            if adapter_key and adapter_key in sparse_params:
                adapter_weight = sparse_params[adapter_key].detach().cpu().float()
                if adapter_weight.ndim == 4 and adapter_weight.shape[-2:] == (1, 1):
                    weight = weight + F.pad(adapter_weight, [1, 1, 1, 1], mode="constant", value=0)

            bias = module.bias.detach().cpu().float() if module.bias is not None else None
            channel_curve = torch.zeros(weight.shape[0], dtype=torch.float32)
            total_penalty = 0.0

            for bit, penalty in bit_weights:
                q_weight, _, _ = self.quantize_with_range(weight, bit, signed=True)
                batch_error = torch.zeros(weight.shape[0], dtype=torch.float32)
                batch_count = 0
                for input_tensor, output_tensor in zip(inputs, outputs):
                    q_input, _, _ = self.quantize_with_range(
                        input_tensor,
                        bit,
                        min_value=state.get("input_min"),
                        max_value=state.get("input_max"),
                        signed=state.get("input_min", 0.0) is not None and state.get("input_min", 0.0) < 0.0,
                    )
                    q_output = F.conv2d(
                        q_input,
                        q_weight,
                        bias=bias,
                        stride=module.stride,
                        padding=module.padding,
                        dilation=module.dilation,
                        groups=module.groups,
                    )
                    q_output, _, _ = self.quantize_with_range(
                        q_output,
                        bit,
                        min_value=state.get("output_min"),
                        max_value=state.get("output_max"),
                        signed=state.get("output_min", 0.0) is not None and state.get("output_min", 0.0) < 0.0,
                    )
                    error = (q_output - output_tensor).pow(2).mean(dim=(0, 2, 3))
                    ref = output_tensor.pow(2).mean(dim=(0, 2, 3)).clamp_min(1e-6)
                    batch_error += (error / ref)
                    batch_count += 1

                if batch_count > 0:
                    batch_error = batch_error / batch_count
                channel_curve += penalty * batch_error
                total_penalty += penalty

            if total_penalty > 0:
                channel_curve = channel_curve / total_penalty

            combined = 0.7 * self.normalize_tensor(channel_curve) + 0.3 * self.normalize_tensor(base_score.float())
            self.quant_sensitivity[key] = combined.detach().cpu()

    def build_channel_mappings(self):
        self.refresh_model_views()
        self.channel_successors = defaultdict(list)
        ordered_keys = [f"{name}.weight" for name in self.args.train_layers if f"{name}.weight" in self.named_parameters_cache]

        for src_key, dst_key in zip(ordered_keys[:-1], ordered_keys[1:]):
            src_weight = self.named_parameters_cache[src_key]
            dst_weight = self.named_parameters_cache[dst_key]
            if src_weight.shape[0] == dst_weight.shape[1]:
                self.channel_successors[src_key].append(dst_key)
                dst_adapter_key = dst_key.replace(".conv.weight", ".adapter.weight")
                if dst_adapter_key in self.named_parameters_cache:
                    adapter_weight = self.named_parameters_cache[dst_adapter_key]
                    if src_weight.shape[0] == adapter_weight.shape[1]:
                        self.channel_successors[src_key].append(dst_adapter_key)

        self.channel_input_masks = {}
        for src_key, out_mask in self.channel_output_masks.items():
            for dst_key in self.channel_successors.get(src_key, []):
                dst_weight = self.named_parameters_cache.get(dst_key)
                if dst_weight is None or dst_weight.shape[1] != out_mask.numel():
                    continue
                existing = self.channel_input_masks.get(dst_key, torch.ones(out_mask.numel(), dtype=torch.bool))
                self.channel_input_masks[dst_key] = existing & out_mask

    def paired_adapter_key(self, conv_key):
        adapter_key = conv_key.replace(".conv.weight", ".adapter.weight")
        if adapter_key in self.named_parameters_cache:
            return adapter_key
        return None

    def apply_structured_sparsity(self, model, session):
        if session < self.args.sparse_start_session:
            return

        param_map = dict(model.named_parameters())
        with torch.no_grad():
            for conv_key, mask in self.channel_output_masks.items():
                if conv_key in param_map:
                    target_mask = mask.to(param_map[conv_key].device)
                    param_map[conv_key].data[~target_mask] = 0
                adapter_key = self.paired_adapter_key(conv_key)
                if adapter_key and adapter_key in param_map:
                    target_mask = mask.to(param_map[adapter_key].device)
                    param_map[adapter_key].data[~target_mask] = 0

            for dst_key, mask in self.channel_input_masks.items():
                if dst_key in param_map:
                    target_mask = mask.to(param_map[dst_key].device)
                    param_map[dst_key].data[:, ~target_mask] = 0

    def report_structured_sparsity(self, model):
        rows = []
        for name, module in model.named_modules():
            if not isinstance(module, nn.Conv2d):
                continue
            weight = module.weight.detach()
            elem_zero = (weight == 0).float().mean().item()
            out_zero = (weight.abs().sum(dim=(1, 2, 3)) == 0).float().mean().item()
            in_zero = (weight.abs().sum(dim=(0, 2, 3)) == 0).float().mean().item()
            rows.append((name, elem_zero, out_zero, in_zero))
        for name, elem_zero, out_zero, in_zero in rows:
            self.log(
                f"[Sparse Report] {name}: elem_zero={elem_zero:.2%} out_zero={out_zero:.2%} in_zero={in_zero:.2%}"
            )

    def current_mask_sparsity(self):
        prunable_keys = self._prunable_weight_keys()
        total = 0
        kept = 0
        for key, mask in self.channel_output_masks.items():
            if prunable_keys and key not in prunable_keys:
                continue
            total += int(mask.numel())
            kept += int(mask.sum().item())
        if total <= 0:
            return 0.0
        return 1.0 - float(kept) / float(total)

    def _old_class_mean_from_acc(self, acc_class_list, session):
        session_class_last, _ = self.get_session_class_range(session)
        if session_class_last <= 0 or acc_class_list.numel() < session_class_last:
            return None
        return float(torch.mean(acc_class_list[:session_class_last].float()).item())

    def register_channel_gain_hooks(self, model, gain_values):
        if not gain_values:
            return []

        module_map = dict(model.named_modules())
        handles = []

        def make_hook(gain_tensor):
            def hook(_, __, output):
                if not torch.is_tensor(output):
                    return output
                gain = gain_tensor.to(output.device, dtype=output.dtype)
                if output.ndim == 4 and output.shape[1] == gain.numel():
                    return output * gain.view(1, -1, 1, 1)
                if output.ndim == 2 and output.shape[1] == gain.numel():
                    return output * gain.view(1, -1)
                return output

            return hook

        for weight_key, gain_tensor in gain_values.items():
            block_name = self._block_name_from_weight_key(weight_key)
            block = module_map.get(block_name)
            if block is None:
                continue
            handles.append(block.register_forward_hook(make_hook(gain_tensor)))

        return handles

    def apply_channel_gains_to_model(self, model):
        if not self.channel_gain_values:
            return model

        state_dict = model.state_dict()
        for conv_key, gain_tensor in self.channel_gain_values.items():
            gain_tensor = gain_tensor.detach().cpu().float()
            if conv_key in state_dict and state_dict[conv_key].shape[0] == gain_tensor.numel():
                view_shape = (-1,) + (1,) * (state_dict[conv_key].ndim - 1)
                state_dict[conv_key] = state_dict[conv_key] * gain_tensor.view(*view_shape)

            adapter_key = conv_key.replace(".conv.weight", ".adapter.weight")
            if adapter_key in state_dict and state_dict[adapter_key].shape[0] == gain_tensor.numel():
                view_shape = (-1,) + (1,) * (state_dict[adapter_key].ndim - 1)
                state_dict[adapter_key] = state_dict[adapter_key] * gain_tensor.view(*view_shape)

            bias_key = self._bias_name_from_weight_key(conv_key)
            if bias_key in state_dict and state_dict[bias_key].shape[0] == gain_tensor.numel():
                state_dict[bias_key] = state_dict[bias_key] * gain_tensor.view(-1)

        model.load_state_dict(state_dict, strict=False)
        return model

    def _build_recovery_gain_params(self):
        gain_params = {}
        if not getattr(self.args, "enable_channel_gain", True):
            return gain_params

        for key, score in self.importance.items():
            total_channels = score.numel()
            init_tensor = torch.ones(total_channels, device=self.device, dtype=torch.float32)
            if key in self.channel_gain_values and self.channel_gain_values[key].numel() == total_channels:
                init_tensor = self.channel_gain_values[key].to(self.device).float().clone()
            gain_params[key] = nn.Parameter(init_tensor)
        return gain_params

    def post_compression_recovery(self, session, train_loader, epochs=None):
        if session <= 0:
            self.channel_gain_values = {}
            return

        epochs = int(self.args.recovery_epochs if epochs is None else epochs)
        if epochs <= 0:
            self.channel_gain_values = {}
            return

        previous_flags = {name: param.requires_grad for name, param in self.model.named_parameters()}
        for param in self.model.parameters():
            param.requires_grad = False
        for name, param in self.model.named_parameters():
            if name.endswith("adapter.weight"):
                param.requires_grad = True
        for param in self.model.classifier.parameters():
            param.requires_grad = True

        gain_params = self._build_recovery_gain_params()
        gain_handles = self.register_channel_gain_hooks(self.model, gain_params)
        self.apply_structured_sparsity(self.model, session)
        anchor_model = copy.deepcopy(self.model).to(self.device)
        anchor_model.eval()

        trainable = [param for param in self.model.parameters() if param.requires_grad]
        trainable.extend(gain_params.values())
        if not trainable:
            for handle in gain_handles:
                handle.remove()
            for name, param in self.model.named_parameters():
                param.requires_grad = previous_flags[name]
            self.channel_gain_values = {}
            return

        optimizer = torch.optim.Adam(trainable, lr=self.args.recovery_lr, weight_decay=self.args.weight_decay)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 2), gamma=0.5)
        session_class_last, _ = self.get_session_class_range(session)
        recovery_loader = self.build_recovery_loader(getattr(train_loader, "dataset", None), session)
        if recovery_loader is None:
            recovery_loader = train_loader
        old_weight = float(getattr(self.args, "old_class_recovery_weight", 1.5))
        recovery_temperature = max(0.1, float(getattr(self.args, "recovery_logit_temperature", 0.2)))
        recovery_proto_weight = max(0.0, float(getattr(self.args, "recovery_proto_weight", 5.0)))
        recovery_label_smoothing = max(0.0, float(getattr(self.args, "recovery_label_smoothing", 0.05)))
        cls_criterion = nn.CrossEntropyLoss(reduction="none", label_smoothing=recovery_label_smoothing)
        self.model.train()
        self._set_batchnorm_eval(self.model)
        best_loss = float("inf")
        best_model_state = copy.deepcopy(self.model.state_dict())
        best_gain_state = {key: value.detach().clone() for key, value in gain_params.items()}

        for epoch in range(1, epochs + 1):
            running_loss = 0.0
            tbar = tqdm(recovery_loader)
            for step, (images, labels) in enumerate(tbar):
                images = images.to(self.device)
                labels = labels.to(self.device).long()

                optimizer.zero_grad()
                outputs = self.model(images)
                cls_loss = cls_criterion(outputs / recovery_temperature, labels)
                if session_class_last > 0 and old_weight > 1.0:
                    sample_weight = torch.ones_like(cls_loss)
                    sample_weight = sample_weight + (labels < session_class_last).float() * (old_weight - 1.0)
                    cls_loss = (cls_loss * sample_weight).mean()
                else:
                    cls_loss = cls_loss.mean()
                loss = cls_loss
                if session_class_last > 0 and hasattr(self, "prototype") and self.prototype.numel() > 0:
                    proto_aug = []
                    proto_aug_label = []
                    index = list(range(session_class_last))
                    for _ in range(self.args.batch_size):
                        np.random.shuffle(index)
                        proto_aug.append(self.prototype[index[0]])
                        proto_aug_label.append(self.class_label[index[0]])
                    proto_aug = torch.stack(proto_aug).float().to(self.device)
                    proto_aug_label = torch.stack(proto_aug_label).long().to(self.device)
                    soft_feat_aug = self.model.classifier(proto_aug, 0)
                    loss = loss + recovery_proto_weight * nn.CrossEntropyLoss(label_smoothing=recovery_label_smoothing)(
                        soft_feat_aug / recovery_temperature,
                        proto_aug_label,
                    )
                if self.args.recovery_feature_anchor > 0:
                    current_features = self.model.feature_extractor(images)
                    with torch.no_grad():
                        anchor_features = anchor_model.feature_extractor(images)
                    current_norm = torch.norm(current_features, p=2, dim=1)
                    anchor_norm = torch.norm(anchor_features, p=2, dim=1)
                    loss = loss + self.args.recovery_feature_anchor * F.mse_loss(current_norm, anchor_norm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                for gain in gain_params.values():
                    gain.data.clamp_(0.5, 1.5)
                self.apply_structured_sparsity(self.model, session)

                running_loss += loss.item()
                tbar.set_description(f"Recovery loss: {running_loss / (step + 1):.3f}")

            scheduler.step()
            epoch_loss = running_loss / max(1, len(recovery_loader))
            if epoch_loss <= best_loss:
                best_loss = epoch_loss
                best_model_state = copy.deepcopy(self.model.state_dict())
                best_gain_state = {key: value.detach().clone() for key, value in gain_params.items()}
            self.log(f"[Recovery] session={session} epoch={epoch} loss={epoch_loss:.4f}")

        for handle in gain_handles:
            handle.remove()

        self.model.load_state_dict(best_model_state, strict=True)
        self.model = self.model.to(self.device)
        self.refresh_model_views()
        self.apply_structured_sparsity(self.model, session)
        self.channel_gain_values = {
            key: value.detach().cpu().clamp(0.5, 1.5) for key, value in best_gain_state.items()
        } if best_gain_state else {}
        for name, param in self.model.named_parameters():
            param.requires_grad = previous_flags[name]

    def selective_unprune(self):
        recovered = {}
        step = max(0.0, float(getattr(self.args, "unprune_step", 0.05)))
        if step <= 0:
            return recovered

        candidate_layers = []
        for key, pool in self.channel_recovery_pool.items():
            if pool is None or pool.numel() == 0:
                continue
            current_keep = self.channel_keep_indices.get(key)
            if current_keep is None:
                continue
            candidate_layers.append((self._layer_unprune_priority(key), key))

        if not candidate_layers:
            return recovered

        topk = max(1, int(getattr(self.args, "layer_local_unprune_topk", 2)))
        selected_keys = [key for _, key in sorted(candidate_layers, key=lambda item: item[0], reverse=True)[:topk]]

        for key in selected_keys:
            pool = self.channel_recovery_pool.get(key)
            if pool is None or pool.numel() == 0:
                continue
            current_keep = self.channel_keep_indices.get(key)
            if current_keep is None:
                continue
            total_channels = self.importance[key].numel()
            if self._uses_block_sparsity():
                current_blocks = self._channel_keep_to_block_indices(current_keep, total_channels)
                dropped_blocks = max(0, len(self._channel_blocks(total_channels)) - current_blocks.numel())
                add_count = min(pool.numel(), max(1, int(np.ceil(dropped_blocks * step))))
                add_blocks = pool[:add_count].long()
                if add_blocks.numel() == 0:
                    continue
                new_blocks = torch.cat([current_blocks.long(), add_blocks]).unique().sort().values
                new_keep = self._expand_block_indices(new_blocks, total_channels)
                self.channel_recovery_pool[key] = pool[add_count:].cpu()
                recovered[key] = int(new_keep.numel() - current_keep.numel())
            else:
                dropped_count = max(0, total_channels - current_keep.numel())
                add_count = min(pool.numel(), max(1, int(np.ceil(dropped_count * step))))
                add_indices = pool[:add_count].long()
                if add_indices.numel() == 0:
                    continue
                new_keep = torch.cat([current_keep.long(), add_indices]).unique().sort().values
                self.channel_recovery_pool[key] = pool[add_count:].cpu()
                recovered[key] = int(add_indices.numel())
            new_mask = torch.zeros(self.importance[key].numel(), dtype=torch.bool)
            new_mask[new_keep] = True
            self.channel_keep_indices[key] = new_keep.cpu()
            self.channel_output_masks[key] = new_mask.cpu()
        if recovered:
            self.selected_final_sparsity = self.current_mask_sparsity()
            self.log(f"[SelectiveUnprune] recovered={recovered}")
        return recovered

    def evaluate_compression_candidate(self, session, calibration_loader, test_loader):
        dense_model = copy.deepcopy(self.model).cpu()
        dense_model = self.apply_channel_gains_to_model(dense_model)
        dense_acc, dense_mean = self.evaluate_model(session, dense_model, loader=test_loader, silent=True)
        dense_old_mean = self._old_class_mean_from_acc(dense_acc, session)

        fused_model = self.fuse_adapters_into_copy(self.model)
        fused_model = self.apply_channel_gains_to_model(fused_model)
        self.apply_structured_sparsity(fused_model, session)

        calib_batches = max(1, min(int(self.args.calib_steps), len(calibration_loader)))
        activation_stats = self.collect_activation_statistics(
            fused_model.to(self.device),
            calibration_loader,
            max_batches=calib_batches,
            keep_samples=False,
        )
        fused_model = fused_model.cpu()
        sparse_acc, sparse_mean = self.evaluate_model(session, fused_model, loader=test_loader, silent=True)
        mixed_model, _ = self.simulate_mixed_precision(fused_model)
        mixed_acc, mixed_mean = self.evaluate_fake_quantized_model(
            session,
            mixed_model,
            activation_stats,
            loader=test_loader,
            return_details=True,
        )
        calibrated_bundle = self.build_calibrated_quant_bundle(fused_model, activation_stats)
        dense_size_bytes = self._state_dict_size_bytes(dense_model.state_dict())
        mixed_size_bytes = self.estimate_mixed_precision_size(mixed_model)
        compact_size_bytes = self.estimate_compact_mixed_precision_size(calibrated_bundle["compact_state_dict"])

        dense_flops = None
        sparse_flops = None
        mixed_flops = None
        try:
            sample_batch = next(iter(calibration_loader))[0]
        except StopIteration:
            sample_batch = None
        if sample_batch is not None:
            flops_sample = self._prepare_latency_batch(sample_batch)
            dense_flops = self.estimate_model_flops(copy.deepcopy(dense_model), flops_sample, use_weight_sparsity=False)
            sparse_flops = self.estimate_model_flops(copy.deepcopy(fused_model), flops_sample, use_weight_sparsity=True)
            mixed_flops = self.estimate_model_flops(copy.deepcopy(mixed_model), flops_sample, use_weight_sparsity=True)

        return {
            "dense_acc": dense_acc,
            "dense_mean": float(dense_mean),
            "dense_old_mean": dense_old_mean,
            "sparse_acc": sparse_acc,
            "sparse_mean": float(sparse_mean),
            "sparse_old_mean": self._old_class_mean_from_acc(sparse_acc, session),
            "mixed_acc": mixed_acc,
            "mixed_mean": float(mixed_mean),
            "mixed_old_mean": self._old_class_mean_from_acc(mixed_acc, session),
            "activation_stats": activation_stats,
            "selected_sparsity": self.current_mask_sparsity(),
            "dense_size_bytes": dense_size_bytes,
            "estimated_mixed_precision_size_bytes": mixed_size_bytes,
            "estimated_compact_mixed_precision_size_bytes": compact_size_bytes,
            "dense_flops": dense_flops,
            "sparse_flops": sparse_flops,
            "mixed_flops": mixed_flops,
        }

    def _candidate_meets_constraints(self, metrics, dense_reference_mean, dense_reference_old_mean):
        mixed_drop = float(dense_reference_mean) - float(metrics["mixed_mean"])
        if mixed_drop > float(getattr(self.args, "max_dense_to_mixed_drop", 0.06)):
            return False
        if dense_reference_old_mean is not None and metrics["mixed_old_mean"] is not None:
            old_drop = float(dense_reference_old_mean) - float(metrics["mixed_old_mean"])
            if old_drop > float(getattr(self.args, "max_old_class_drop", 0.05)):
                return False
        return True

    def _candidate_system_score(self, metrics, dense_reference_mean, dense_reference_old_mean):
        dense_reference_mean = max(1e-6, float(dense_reference_mean))
        mixed_mean = float(metrics["mixed_mean"])
        acc_retention = max(0.0, min(1.0, mixed_mean / dense_reference_mean))
        mixed_drop = max(0.0, float(dense_reference_mean) - mixed_mean)

        old_drop = 0.0
        if dense_reference_old_mean is not None and metrics["mixed_old_mean"] is not None:
            old_drop = max(0.0, float(dense_reference_old_mean) - float(metrics["mixed_old_mean"]))

        dense_flops = metrics.get("dense_flops")
        mixed_flops = metrics.get("mixed_flops")
        if dense_flops and mixed_flops is not None:
            flops_gain = max(0.0, 1.0 - float(mixed_flops) / max(1e-6, float(dense_flops)))
        else:
            flops_gain = 0.0

        dense_size_bytes = metrics.get("dense_size_bytes")
        compact_size_bytes = metrics.get("estimated_compact_mixed_precision_size_bytes")
        if dense_size_bytes and compact_size_bytes is not None:
            size_gain = max(0.0, 1.0 - float(compact_size_bytes) / max(1e-6, float(dense_size_bytes)))
        else:
            size_gain = 0.0

        sparsity_gain = max(0.0, float(metrics.get("selected_sparsity", 0.0) or 0.0))
        base_score = 0.30 * flops_gain + 0.20 * size_gain + 0.10 * sparsity_gain + 0.40 * acc_retention
        penalty = 4.0 * mixed_drop + 2.5 * old_drop
        return float(base_score - penalty)

    def _candidate_budget_sequence(self):
        target = max(0.0, float(self.args.channel_sparsity))
        budgets = []
        while True:
            target = round(target, 4)
            if not budgets or budgets[-1] != target:
                budgets.append(target)
            if target <= 0.0:
                break
            step = 0.05 if target > 0.10 else 0.025
            target = max(0.0, target - step)
        return budgets

    def _layer_unprune_priority(self, key):
        total_channels = self.importance[key].numel()
        keep_indices = self.channel_keep_indices.get(key, torch.arange(total_channels, dtype=torch.long))
        dropped_ratio = 1.0 - float(keep_indices.numel()) / float(max(1, total_channels))
        protect_prob = self.get_soft_protect_prob(key, total_channels)
        protect_mean = float(protect_prob.mean().item()) if protect_prob.numel() > 0 else 0.5
        replay_score = self.replay_importance.get(key)
        current_score = self.current_importance.get(key)
        replay_mean = float(self.normalize_tensor(replay_score.float()).mean().item()) if replay_score is not None and replay_score.numel() > 0 else 0.0
        current_mean = float(self.normalize_tensor(current_score.float()).mean().item()) if current_score is not None and current_score.numel() > 0 else 0.0
        stability_bias = max(0.0, replay_mean - current_mean)
        graph_protect = float(self.graph_state.get("layer_protect_mean", {}).get(key, protect_mean))
        return 0.40 * protect_mean + 0.30 * stability_bias + 0.20 * dropped_ratio + 0.10 * graph_protect

    def build_recovery_loader(self, dataset, session):
        if dataset is None:
            return None
        labels = np.asarray(self.get_dataset_labels(dataset), dtype=np.int64)
        if labels.size == 0:
            return self.build_train_loader(dataset, session)

        session_class_last, _ = self.get_session_class_range(session)
        class_counts = np.bincount(labels)
        sample_weights = np.asarray([1.0 / max(1, class_counts[label]) for label in labels], dtype=np.float64)
        old_weight = float(getattr(self.args, "old_class_recovery_weight", 1.5))
        if session_class_last > 0 and old_weight > 1.0:
            sample_weights[labels < session_class_last] *= old_weight
        sampler = WeightedRandomSampler(torch.tensor(sample_weights, dtype=torch.double), num_samples=len(labels), replacement=True)
        return DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            sampler=sampler,
            num_workers=self.args.num_workers,
            pin_memory=self.args.pin_memory,
        )

    @staticmethod
    def _layer_stability(cov):
        if cov is None or cov.numel() == 0:
            return 0.0
        cov = cov.float()
        cov = 0.5 * (cov + cov.t())
        try:
            eigvals = torch.linalg.eigvalsh(cov)
            eigvals = torch.clamp(torch.real(eigvals), min=0.0)
        except Exception:
            eigvals = torch.linalg.svdvals(cov)
            eigvals = torch.clamp(eigvals, min=0.0)

        total = eigvals.sum()
        if float(total) <= 0:
            return 0.0
        topk = max(1, int(0.1 * eigvals.numel()))
        return float(eigvals[-topk:].sum() / total)

    def build_channel_graph(self, use_hard_mask=False):
        self.refresh_model_views()
        ordered_keys = [f"{name}.weight" for name in self.args.train_layers if f"{name}.weight" in self.importance]
        if not ordered_keys:
            self.layer_bits = {}
            self.graph_state = {}
            return None

        node_features = []
        keep_targets = []
        bit_targets = []
        protect_targets = []
        node_context = []
        layer_ranges = {}
        layer_keep = {}
        edge_src = []
        edge_dst = []
        edge_weight = []
        node_offset = 0

        for depth, key in enumerate(ordered_keys):
            layer_role = self._layer_role(key)
            scores = self.importance[key].float()
            current_scores = self.current_importance.get(key, scores).float()
            replay_scores = self.replay_importance.get(key, torch.zeros_like(scores)).float()
            quant_scores = self.quant_sensitivity.get(key, scores).float()
            total_channels = scores.numel()
            keep_prior = self.get_soft_keep_prob(key, total_channels).float()
            bit_prior_probs = self.get_soft_bit_probs(key, total_channels).float()
            bit_prior_scalar = self.normalize_expected_bits(bit_prior_probs)
            protect_prior = self.get_soft_protect_prob(key, total_channels).float()
            if use_hard_mask and key in self.channel_keep_indices:
                keep = self.channel_keep_indices[key].long()
            else:
                keep = torch.arange(total_channels, dtype=torch.long)
            layer_keep[key] = keep
            kept_scores = scores.index_select(0, keep)
            kept_current = current_scores.index_select(0, keep)
            kept_replay = replay_scores.index_select(0, keep)
            kept_quant = quant_scores.index_select(0, keep)
            kept_keep_prior = keep_prior.index_select(0, keep)
            kept_bit_prior = bit_prior_scalar.index_select(0, keep)
            kept_protect_prior = protect_prior.index_select(0, keep)

            cov = self.covar_matrix.get(key, None)
            if cov is None or cov.numel() == 0:
                cov = torch.eye(scores.numel(), dtype=torch.float32)
            cov = cov.float()
            cov = cov.index_select(0, keep).index_select(1, keep)

            weight = self.named_parameters_cache[key].detach().cpu().float()
            weight_norm = weight.abs().mean(dim=(1, 2, 3)).index_select(0, keep)
            cov_diag = torch.diag(cov) if cov.numel() > 0 else torch.ones_like(kept_scores)
            stability = self._layer_stability(cov)

            norm_imp = self.normalize_tensor(kept_scores)
            norm_current = self.normalize_tensor(kept_current)
            norm_replay = self.normalize_tensor(kept_replay)
            norm_cov = self.normalize_tensor(cov_diag)
            norm_weight = self.normalize_tensor(weight_norm)
            norm_quant = self.normalize_tensor(kept_quant)
            depth_feature = torch.full_like(norm_imp, float(depth) / max(1, len(ordered_keys) - 1))
            stability_feature = torch.full_like(norm_imp, stability)
            plasticity_gap = torch.clamp(norm_current - norm_replay, min=0.0)
            uncertainty_feature = self._uncertainty_from_prob(kept_keep_prior)

            feats = torch.stack(
                [
                    norm_imp,
                    norm_current,
                    norm_replay,
                    norm_cov,
                    norm_weight,
                    norm_quant,
                    kept_keep_prior,
                    kept_bit_prior,
                    kept_protect_prior,
                    depth_feature,
                    plasticity_gap,
                    uncertainty_feature,
                    stability_feature,
                ],
                dim=1,
            )
            keep_target = torch.clamp(
                0.55 * norm_replay + 0.25 * norm_current + 0.10 * norm_cov + 0.10 * kept_keep_prior,
                0.0,
                1.0,
            )
            bit_target = torch.clamp(
                0.40 * norm_quant + 0.20 * norm_current + 0.20 * norm_replay + 0.10 * kept_bit_prior + 0.10 * norm_weight,
                0.0,
                1.0,
            )
            protect_target = torch.clamp(
                0.50 * norm_replay + 0.20 * norm_cov + 0.15 * kept_protect_prior + 0.15 * (1.0 - plasticity_gap),
                0.0,
                1.0,
            )
            if layer_role == "quant_only":
                keep_target = torch.ones_like(keep_target)
                bit_target = torch.clamp(torch.maximum(bit_target, 0.65 * torch.ones_like(bit_target)), 0.0, 1.0)
            elif layer_role == "dense_protect":
                keep_target = torch.ones_like(keep_target)
                bit_target = torch.ones_like(bit_target)
                protect_target = torch.clamp(torch.maximum(protect_target, 0.85 * torch.ones_like(protect_target)), 0.0, 1.0)

            start = node_offset
            end = node_offset + feats.shape[0]
            layer_ranges[key] = (start, end)
            node_offset = end

            node_features.append(feats)
            keep_targets.append(keep_target)
            bit_targets.append(bit_target)
            protect_targets.append(protect_target)
            node_context.append(torch.stack([norm_replay, norm_current], dim=1))

            if cov.shape[0] > 1:
                cov_abs = cov.abs()
                cov_abs.fill_diagonal_(0)
                neighbours = min(8, cov_abs.shape[0] - 1)
                if neighbours > 0:
                    values, indices = torch.topk(cov_abs, k=neighbours, dim=1)
                    for row in range(cov_abs.shape[0]):
                        for col, weight_value in zip(indices[row].tolist(), values[row].tolist()):
                            if weight_value <= 0:
                                continue
                            edge_src.append(start + row)
                            edge_dst.append(start + col)
                            edge_weight.append(float(weight_value))

        for src_key, dst_key in zip(ordered_keys[:-1], ordered_keys[1:]):
            src_range = layer_ranges[src_key]
            dst_range = layer_ranges[dst_key]
            src_keep = layer_keep[src_key]
            dst_keep = layer_keep[dst_key]
            dst_weight_tensor = self.named_parameters_cache[dst_key].detach().cpu().float()
            if dst_weight_tensor.shape[1] != self.importance[src_key].numel():
                continue
            transfer = dst_weight_tensor.abs().mean(dim=(2, 3))
            transfer = transfer.index_select(0, dst_keep).index_select(1, src_keep)
            neighbours = min(8, transfer.shape[1]) if transfer.numel() > 0 else 0
            if neighbours == 0:
                continue
            values, indices = torch.topk(transfer, k=neighbours, dim=1)
            for dst_local in range(transfer.shape[0]):
                for src_local, weight_value in zip(indices[dst_local].tolist(), values[dst_local].tolist()):
                    if weight_value <= 0:
                        continue
                    edge_src.append(src_range[0] + src_local)
                    edge_dst.append(dst_range[0] + dst_local)
                    edge_weight.append(float(weight_value))

        node_features = torch.cat(node_features, dim=0)
        keep_targets = torch.cat(keep_targets, dim=0)
        bit_targets = torch.cat(bit_targets, dim=0)
        protect_targets = torch.cat(protect_targets, dim=0)
        node_context = torch.cat(node_context, dim=0)

        if edge_weight:
            edge_weight_tensor = torch.tensor(edge_weight, dtype=torch.float32)
            edge_weight_tensor = self.normalize_tensor(edge_weight_tensor).clamp_min(1e-3)
            edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        else:
            edge_weight_tensor = torch.zeros(0, dtype=torch.float32)
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        return {
            "ordered_keys": ordered_keys,
            "node_features": node_features.to(self.device),
            "keep_targets": keep_targets.to(self.device),
            "bit_targets": bit_targets.to(self.device),
            "protect_targets": protect_targets.to(self.device),
            "node_context": node_context.to(self.device),
            "edge_index": edge_index.to(self.device),
            "edge_weight": edge_weight_tensor.to(self.device),
            "layer_ranges": layer_ranges,
            "layer_keep": layer_keep,
        }

    def update_soft_priors(self, graph, keep_scores, bit_scores, protect_scores):
        momentum = float(getattr(self.args, "prior_momentum", 0.8))
        bit_probs = self.bit_score_to_probs(bit_scores.detach().cpu())

        layer_keep_mean = {}
        layer_bit_mean = {}
        layer_protect_mean = {}
        for key, (start, end) in graph["layer_ranges"].items():
            total_channels = self.importance[key].numel()
            prev_keep = self.get_soft_keep_prob(key, total_channels)
            current_keep = prev_keep.clone()
            selected_indices = graph["layer_keep"][key].long()
            current_keep[selected_indices] = keep_scores[start:end].detach().cpu().clamp(1e-4, 1.0 - 1e-4)
            merged_keep = momentum * prev_keep + (1.0 - momentum) * current_keep
            self.soft_keep_logits[key] = self._safe_logit(merged_keep).cpu()
            self.soft_keep_scores[key] = merged_keep.detach().cpu()

            prev_bit = self.get_soft_bit_probs(key, total_channels)
            current_bit = prev_bit.clone()
            current_bit[selected_indices] = bit_probs[start:end]
            merged_bit = momentum * prev_bit + (1.0 - momentum) * current_bit
            merged_bit = merged_bit / merged_bit.sum(dim=1, keepdim=True).clamp_min(1e-6)
            self.soft_bit_logits[key] = torch.log(merged_bit.clamp_min(1e-6)).cpu()
            expected_bits = self.expected_bits_from_probs(merged_bit)
            self.soft_expected_bits[key] = expected_bits.detach().cpu()

            prev_protect = self.get_soft_protect_prob(key, total_channels)
            current_protect = prev_protect.clone()
            current_protect[selected_indices] = protect_scores[start:end].detach().cpu().clamp(1e-4, 1.0 - 1e-4)
            merged_protect = momentum * prev_protect + (1.0 - momentum) * current_protect
            self.soft_protect_logits[key] = self._safe_logit(merged_protect).cpu()
            self.soft_protect_scores[key] = merged_protect.detach().cpu()

            layer_keep_mean[key] = float(merged_keep.mean())
            layer_bit_mean[key] = float(expected_bits.mean())
            layer_protect_mean[key] = float(merged_protect.mean())
            self.log(
                f"[SoftPrior] {key}: keep_mean={layer_keep_mean[key]:.4f} "
                f"expected_bit={layer_bit_mean[key]:.4f} "
                f"protect_mean={layer_protect_mean[key]:.4f}"
            )

        return layer_keep_mean, layer_bit_mean, layer_protect_mean

    def allocate_bits_from_soft_priors(self):
        ordered_keys = [f"{name}.weight" for name in self.args.train_layers if f"{name}.weight" in self.importance]
        self.layer_bits = {}
        bits = self._bit_candidates_tensor(device="cpu")
        sorted_bits = sorted(int(bit) for bit in self.args.bit_candidates)
        max_bit = float(bits.max().item()) if bits.numel() else 8.0
        for key in ordered_keys:
            total_channels = self.importance[key].numel()
            layer_role = self._layer_role(key)
            keep_indices = self.channel_keep_indices.get(key, torch.arange(total_channels, dtype=torch.long))
            probs = self.get_soft_bit_probs(key, total_channels)
            protect = self.get_soft_protect_prob(key, total_channels)
            if keep_indices.numel() > 0:
                probs = probs.index_select(0, keep_indices.long())
                protect = protect.index_select(0, keep_indices.long())
            mean_probs = probs.mean(dim=0) if probs.numel() > 0 else self._default_bit_probs(1).view(-1)
            expected_bit = float(torch.sum(mean_probs * bits).item())
            protect_mean = float(protect.mean().item()) if protect.numel() > 0 else 0.0
            quant_scores = self.quant_sensitivity.get(key)
            replay_scores = self.replay_importance.get(key)
            current_scores = self.current_importance.get(key)
            quant_mean = float(self.normalize_tensor(quant_scores.float()).mean().item()) if quant_scores is not None and quant_scores.numel() > 0 else 0.0
            replay_mean = float(self.normalize_tensor(replay_scores.float()).mean().item()) if replay_scores is not None and replay_scores.numel() > 0 else 0.0
            current_mean = float(self.normalize_tensor(current_scores.float()).mean().item()) if current_scores is not None and current_scores.numel() > 0 else 0.0
            stability_bias = max(0.0, replay_mean - current_mean)
            precision_bias = 0.35 * protect_mean + 0.30 * quant_mean + 0.20 * stability_bias
            if layer_role == "dense_protect":
                precision_bias = max(precision_bias, 0.95)
            elif layer_role == "quant_only":
                precision_bias = max(precision_bias, 0.45 * protect_mean + 0.25 * quant_mean)
            expected_bit = expected_bit + precision_bias * max(0.0, max_bit - expected_bit)
            nearest_bit = min(sorted_bits, key=lambda item: abs(float(item) - expected_bit))
            if layer_role == "dense_protect":
                nearest_bit = max(sorted_bits)
            floor_bit = self.layer_bit_floor.get(key)
            if floor_bit is not None:
                nearest_bit = max(int(nearest_bit), int(floor_bit))
            self.layer_bits[key] = int(nearest_bit)
            self.soft_expected_bits[key] = self.expected_bits_from_probs(self.get_soft_bit_probs(key, total_channels)).cpu()
        self.log(f"[SoftPrior] Layer bit allocation: {self.layer_bits}")

    @staticmethod
    def _set_batchnorm_eval(model):
        bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
        for module in model.modules():
            if isinstance(module, bn_types):
                module.eval()

    def _next_higher_bit(self, current_bit):
        sorted_bits = sorted(int(bit) for bit in self.args.bit_candidates)
        for bit in sorted_bits:
            if bit > int(current_bit):
                return int(bit)
        return None

    def _layer_bit_recovery_priority(self, key):
        quant_scores = self.quant_sensitivity.get(key)
        replay_scores = self.replay_importance.get(key)
        current_scores = self.current_importance.get(key)
        protect_prob = self.get_soft_protect_prob(key, self.importance[key].numel())
        quant_mean = float(self.normalize_tensor(quant_scores.float()).mean().item()) if quant_scores is not None and quant_scores.numel() > 0 else 0.0
        replay_mean = float(self.normalize_tensor(replay_scores.float()).mean().item()) if replay_scores is not None and replay_scores.numel() > 0 else 0.0
        current_mean = float(self.normalize_tensor(current_scores.float()).mean().item()) if current_scores is not None and current_scores.numel() > 0 else 0.0
        protect_mean = float(protect_prob.mean().item()) if protect_prob.numel() > 0 else 0.0
        graph_protect = float(self.graph_state.get("layer_protect_mean", {}).get(key, protect_mean))
        stability_bias = max(0.0, replay_mean - current_mean)
        return 0.40 * quant_mean + 0.25 * protect_mean + 0.20 * stability_bias + 0.15 * graph_protect

    def selective_bit_recovery(self):
        candidate_layers = []
        for key, current_bit in self.layer_bits.items():
            next_bit = self._next_higher_bit(current_bit)
            if next_bit is None:
                continue
            candidate_layers.append((self._layer_bit_recovery_priority(key), key, next_bit))

        if not candidate_layers:
            return {}

        topk = max(1, int(getattr(self.args, "layer_local_bit_recovery_topk", 1)))
        promoted = {}
        for _, key, next_bit in sorted(candidate_layers, key=lambda item: item[0], reverse=True)[:topk]:
            self.layer_bit_floor[key] = int(next_bit)
            promoted[key] = int(next_bit)

        if promoted:
            self.allocate_bits_from_soft_priors()
            self.log(f"[SelectiveBitRecovery] promoted={promoted}")
        return promoted

    def fit_quantizer_and_allocate_bits(self, use_hard_mask=False):
        graph = self.build_channel_graph(use_hard_mask=use_hard_mask)
        if graph is None:
            self.layer_bits = {}
            self.graph_state = {}
            return

        quantizer = ChannelSensitivityGNN(
            input_dim=graph["node_features"].shape[1],
            hidden_dim=self.args.gnn_hidden_dim,
            steps=self.args.gnn_steps,
        ).to(self.device)
        optimizer = torch.optim.Adam(quantizer.parameters(), lr=1e-2, weight_decay=1e-4)
        fit_steps = max(20, self.args.gnn_steps * 10)

        for _ in range(fit_steps):
            keep_pred, bit_pred, protect_pred, gates = quantizer(
                graph["node_features"],
                graph["edge_index"],
                graph["edge_weight"],
                graph["node_context"],
            )
            keep_recon = F.mse_loss(keep_pred, graph["keep_targets"])
            bit_recon = F.mse_loss(bit_pred, graph["bit_targets"])
            protect_recon = F.mse_loss(protect_pred, graph["protect_targets"])
            if graph["edge_weight"].numel() > 0:
                src, dst = graph["edge_index"]
                keep_smooth = torch.mean(graph["edge_weight"] * (keep_pred[src] - keep_pred[dst]).pow(2))
                bit_smooth = torch.mean(graph["edge_weight"] * (bit_pred[src] - bit_pred[dst]).pow(2))
                protect_smooth = torch.mean(graph["edge_weight"] * (protect_pred[src] - protect_pred[dst]).pow(2))
            else:
                keep_smooth = torch.tensor(0.0, device=self.device)
                bit_smooth = torch.tensor(0.0, device=self.device)
                protect_smooth = torch.tensor(0.0, device=self.device)
            stability_target = graph["node_context"][:, 0]
            plasticity_target = graph["node_context"][:, 1]
            gate_target = torch.clamp(stability_target / (stability_target + plasticity_target + 1e-6), 0.0, 1.0)
            gate_reg = F.mse_loss(gates, gate_target)
            loss = (
                keep_recon
                + bit_recon
                + protect_recon
                + 0.10 * (keep_smooth + bit_smooth + protect_smooth)
                + 0.05 * gate_reg
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            keep_scores, bit_scores, protect_scores, gates = quantizer(
                graph["node_features"],
                graph["edge_index"],
                graph["edge_weight"],
                graph["node_context"],
            )

        layer_keep_mean, layer_bit_mean, layer_protect_mean = self.update_soft_priors(
            graph,
            keep_scores,
            bit_scores,
            protect_scores,
        )
        if use_hard_mask:
            self.allocate_bits_from_soft_priors()

        self.graph_state = {
            "layer_scores": layer_bit_mean,
            "layer_keep_mean": layer_keep_mean,
            "layer_protect_mean": layer_protect_mean,
            "node_keep_scores": keep_scores.detach().cpu(),
            "node_bit_scores": bit_scores.detach().cpu(),
            "node_protect_scores": protect_scores.detach().cpu(),
            "gates": gates.detach().cpu(),
            "layer_ranges": graph["layer_ranges"],
            "layer_keep": {key: value.detach().cpu() for key, value in graph["layer_keep"].items()},
        }
        if use_hard_mask:
            self.log(f"[GNN] Hardened layer bit allocation: {self.layer_bits}")

    def update_soft_compression_priors(self, session, current_loader, replay_loader=None, combined_loader=None):
        if session <= 0 or not getattr(self.args, "soft_compression_every_session", True):
            return

        max_batches = max(1, int(self.args.calib_steps))
        self.current_importance = self.collect_projected_channel_scores(self.model, current_loader, max_batches=max_batches)

        if replay_loader is not None:
            self.replay_importance = self.collect_projected_channel_scores(self.model, replay_loader, max_batches=max_batches)
        else:
            self.replay_importance = {
                key: torch.zeros_like(value) for key, value in self.current_importance.items()
            }

        self.importance = {}
        for key, current_score in self.current_importance.items():
            replay_score = self.replay_importance.get(key, torch.zeros_like(current_score))
            if getattr(self.args, "memory_aware_gnn", True):
                self.importance[key] = (0.55 * replay_score + 0.45 * current_score).detach().cpu()
            else:
                self.importance[key] = current_score.detach().cpu()

        self.prepare_dense_channel_state(self.importance)
        self.build_channel_mappings()
        stats_loader = combined_loader if combined_loader is not None else current_loader
        self.compute_covariance(stats_loader, max_batches=max_batches)
        self.estimate_quantization_sensitivity(stats_loader, session)
        self.fit_quantizer_and_allocate_bits(use_hard_mask=False)

    def finalize_hard_compression_from_priors(self, session, train_loader, report=True):
        prior_snapshot = self._snapshot_soft_priors()
        dense_state = copy.deepcopy(self.model.state_dict())
        test_loader = self.build_eval_loader(self.build_test_dataset(session))
        dense_reference_acc, dense_reference_mean = self.evaluate_model(
            session,
            model=copy.deepcopy(self.model),
            loader=test_loader,
            silent=True,
        )
        dense_reference_old_mean = self._old_class_mean_from_acc(dense_reference_acc, session)

        best_result = None
        fallback_result = None
        feasible_results = []
        budget_candidates = self._candidate_budget_sequence()
        self.log(f"[FinalSearch] session={session} budget candidates={budget_candidates}")

        for target_sparsity in budget_candidates:
            self.model.load_state_dict(dense_state, strict=True)
            self.model = self.model.to(self.device)
            self.refresh_model_views()
            self._restore_soft_priors(prior_snapshot)
            self.layer_bits = {}
            self.layer_bit_floor = {}
            self.channel_gain_values = {}
            self.recovery_rounds = 0
            self.bit_recovery_rounds = 0
            self.unpruned_channels = {}
            self.promoted_bit_layers = {}

            self.harden_soft_priors(session, target_sparsity=target_sparsity)
            self.build_channel_mappings()
            self.fit_quantizer_and_allocate_bits(use_hard_mask=True)
            self.build_channel_mappings()
            self.post_compression_recovery(session, train_loader, epochs=self.args.recovery_epochs)
            metrics = self.evaluate_compression_candidate(session, train_loader, test_loader)
            recovery_rounds = 0
            bit_recovery_rounds = 0
            unpruned_channels = {}
            promoted_bit_layers = {}

            while (
                not self._candidate_meets_constraints(metrics, dense_reference_mean, dense_reference_old_mean)
                and (
                    bit_recovery_rounds < int(getattr(self.args, "max_bit_recovery_rounds", 2))
                    or recovery_rounds < int(getattr(self.args, "max_unprune_rounds", 2))
                )
            ):
                updated = False

                if bit_recovery_rounds < int(getattr(self.args, "max_bit_recovery_rounds", 2)):
                    promoted = self.selective_bit_recovery()
                    if promoted:
                        promoted_bit_layers.update({key: int(value) for key, value in promoted.items()})
                        bit_recovery_rounds += 1
                        self.post_compression_recovery(
                            session,
                            train_loader,
                            epochs=max(1, int(self.args.recovery_epochs) // 3),
                        )
                        metrics = self.evaluate_compression_candidate(session, train_loader, test_loader)
                        updated = True
                        if self._candidate_meets_constraints(metrics, dense_reference_mean, dense_reference_old_mean):
                            break

                recovered = self.selective_unprune()
                if not recovered:
                    if not updated:
                        break
                    continue
                for key, value in recovered.items():
                    unpruned_channels[key] = unpruned_channels.get(key, 0) + int(value)
                self.build_channel_mappings()
                self.fit_quantizer_and_allocate_bits(use_hard_mask=True)
                self.build_channel_mappings()
                recovery_rounds += 1
                updated = True
                self.post_compression_recovery(
                    session,
                    train_loader,
                    epochs=max(1, int(self.args.recovery_epochs) // 2),
                )
                metrics = self.evaluate_compression_candidate(session, train_loader, test_loader)

            current_sparsity = self.current_mask_sparsity()
            candidate_state = self._snapshot_hard_state()
            candidate_result = {
                "state": candidate_state,
                "target_sparsity": float(target_sparsity),
                "selected_sparsity": float(current_sparsity),
                "recovery_rounds": int(recovery_rounds),
                "bit_recovery_rounds": int(bit_recovery_rounds),
                "unpruned_channels": dict(unpruned_channels),
                "promoted_bit_layers": dict(promoted_bit_layers),
                "metrics": metrics,
                "score": self._candidate_system_score(metrics, dense_reference_mean, dense_reference_old_mean),
            }
            is_feasible = self._candidate_meets_constraints(metrics, dense_reference_mean, dense_reference_old_mean)
            if (
                fallback_result is None
                or candidate_result["score"] > fallback_result["score"]
                or (
                    candidate_result["score"] == fallback_result["score"]
                    and candidate_result["selected_sparsity"] > fallback_result["selected_sparsity"]
                )
            ):
                fallback_result = candidate_result

            mixed_drop = float(dense_reference_mean) - float(metrics["mixed_mean"])
            old_drop = None
            if dense_reference_old_mean is not None and metrics["mixed_old_mean"] is not None:
                old_drop = float(dense_reference_old_mean) - float(metrics["mixed_old_mean"])
            self.log(
                f"[FinalSearch] target={target_sparsity:.2f} selected={current_sparsity:.2f} "
                f"mixed={metrics['mixed_mean']:.4f} sparse={metrics['sparse_mean']:.4f} "
                f"dense_post={metrics['dense_mean']:.4f} mixed_drop={mixed_drop:.4f} "
                f"old_drop={old_drop if old_drop is not None else 'n/a'} "
                f"score={candidate_result['score']:.4f} feasible={is_feasible} "
                f"bit_rounds={bit_recovery_rounds} rounds={recovery_rounds}"
            )

            if is_feasible and (
                best_result is None
                or candidate_result["score"] > best_result["score"]
                or (
                    candidate_result["score"] == best_result["score"]
                    and candidate_result["selected_sparsity"] > best_result["selected_sparsity"]
                )
            ):
                best_result = candidate_result
            if is_feasible:
                feasible_results.append(candidate_result)

        chosen = None
        if feasible_results:
            best_feasible_score = max(item["score"] for item in feasible_results)
            score_margin = max(0.0, float(getattr(self.args, "prefer_nonzero_sparsity_score_margin", 0.015)))
            min_selected_sparsity = max(0.0, float(getattr(self.args, "min_selected_final_sparsity", 0.0)))
            target_sparse_candidates = [
                item for item in feasible_results if item["selected_sparsity"] >= min_selected_sparsity
            ] if min_selected_sparsity > 0.0 else []
            if target_sparse_candidates:
                chosen = max(
                    target_sparse_candidates,
                    key=lambda item: (
                        item["score"],
                        float(item["metrics"]["mixed_mean"]),
                        item["selected_sparsity"],
                    ),
                )
                self.log(
                    f"[FinalSearch] preferring candidate meeting minimum final sparsity "
                    f"{min_selected_sparsity:.4f}: sparsity={chosen['selected_sparsity']:.4f} "
                    f"score={chosen['score']:.4f}"
                )
            sparse_candidates = [
                item
                for item in feasible_results
                if item["selected_sparsity"] > 1e-6 and item["score"] >= (best_feasible_score - score_margin)
            ] if chosen is None else []
            if chosen is None and sparse_candidates:
                chosen = max(
                    sparse_candidates,
                    key=lambda item: (
                        item["selected_sparsity"],
                        float(item["metrics"]["mixed_mean"]),
                        item["score"],
                    ),
                )
                self.log(
                    f"[FinalSearch] preferring non-zero sparsity candidate within score margin "
                    f"{score_margin:.4f}: sparsity={chosen['selected_sparsity']:.4f} score={chosen['score']:.4f}"
                )
            elif chosen is None:
                chosen = best_result
        if chosen is None:
            chosen = fallback_result
        if chosen is None:
            raise RuntimeError("Final compression search failed to produce any candidate state.")

        self._restore_hard_state(chosen["state"])
        self.selected_final_sparsity = chosen["selected_sparsity"]
        self.recovery_rounds = chosen["recovery_rounds"]
        self.bit_recovery_rounds = chosen.get("bit_recovery_rounds", 0)
        self.unpruned_channels = dict(chosen["unpruned_channels"])
        self.promoted_bit_layers = dict(chosen.get("promoted_bit_layers", {}))
        self.post_recovery_dense_acc = float(chosen["metrics"]["dense_mean"])
        self.post_recovery_mixed_acc = float(chosen["metrics"]["mixed_mean"])
        self.post_recovery_old_class_acc = chosen["metrics"]["mixed_old_mean"]
        self.dense_reference_acc = float(dense_reference_mean)
        self.dense_reference_old_class_acc = dense_reference_old_mean
        self.last_dense_sparse_delta = float(chosen["metrics"]["sparse_mean"]) - float(dense_reference_mean)
        self.build_channel_mappings()

        if report:
            sparse_preview = self.fuse_adapters_into_copy(self.model)
            sparse_preview = self.apply_channel_gains_to_model(sparse_preview)
            self.apply_structured_sparsity(sparse_preview, session)
            self.report_structured_sparsity(sparse_preview)
            self.log(
                f"[FinalSearch] chosen_sparsity={self.selected_final_sparsity:.4f} "
                f"score={chosen['score']:.4f} bit_recovery_rounds={self.bit_recovery_rounds} "
                f"recovery_rounds={self.recovery_rounds} promoted_bits={self.promoted_bit_layers} "
                f"unpruned={self.unpruned_channels}"
            )

    def should_run_compression_for_session(self, session):
        if session <= 0:
            return False
        if getattr(self.args, "compress_last_session_only", True):
            return session == (self.args.session - 1)
        return True

    def should_apply_tail_quant_noise(self, session):
        if session <= 0:
            return False
        if getattr(self.args, "tail_quant_noise_all_sessions", True):
            return True
        return self.should_run_compression_for_session(session)

    @staticmethod
    def quantize_tensor(tensor, bits):
        return Trainer.quantize_with_range(tensor, bits, signed=True)

    def _scheduled_training_bits(self, final_bits, epoch, total_epochs):
        max_bits = max(self.args.bit_candidates)
        if final_bits >= max_bits or total_epochs <= 1:
            return final_bits
        progress = float(epoch - 1) / max(1, total_epochs - 1)
        scheduled = max_bits - (max_bits - final_bits) * progress
        return max(final_bits, int(round(scheduled)))

    def _soft_channel_bit_probs(self, canonical_key, out_channels):
        probs = self.get_soft_bit_probs(canonical_key, out_channels)
        return probs.to(self.device)

    def _apply_channel_mixed_quant_noise(self, weight, canonical_key):
        if weight.ndim < 1:
            return weight

        out_channels = weight.shape[0]
        bit_probs = self._soft_channel_bit_probs(canonical_key, out_channels)
        bit_candidates = self.args.bit_candidates
        dequantized = torch.empty_like(weight)

        if getattr(self.args, "quant_noise_mode", "expected") == "sampled":
            sampled_indices = torch.multinomial(bit_probs, num_samples=1).view(-1)
            for channel_idx in range(out_channels):
                bit = int(bit_candidates[int(sampled_indices[channel_idx].item())])
                channel_tensor, _, _ = self.quantize_tensor(weight[channel_idx : channel_idx + 1], bit)
                dequantized[channel_idx : channel_idx + 1] = channel_tensor.to(weight.device)
            return dequantized

        for channel_idx in range(out_channels):
            channel_tensor = weight[channel_idx : channel_idx + 1]
            mixed_channel = torch.zeros_like(channel_tensor)
            for bit_idx, bit in enumerate(bit_candidates):
                channel_dequant, _, _ = self.quantize_tensor(channel_tensor, int(bit))
                mixed_channel = mixed_channel + bit_probs[channel_idx, bit_idx] * channel_dequant.to(weight.device)
            dequantized[channel_idx : channel_idx + 1] = mixed_channel
        return dequantized

    def progressive_quantization(self, session, model, epoch, total_epochs):
        if session <= 0 or not self.layer_bits:
            return

        for name, param in model.named_parameters():
            if "backbone" not in name or not name.endswith("weight"):
                continue
            if "conv" not in name and "adapter" not in name:
                continue
            canonical = name.replace("adapter", "conv")
            bits = self.layer_bits.get(canonical)
            if bits is None:
                continue
            scheduled_bits = self._scheduled_training_bits(bits, epoch, total_epochs)
            dequantized, _, _ = self.quantize_tensor(param.data, scheduled_bits)
            param.data.copy_(dequantized.to(param.device))

    def apply_tail_quantization_noise(self, session, model):
        if not self.should_apply_tail_quant_noise(session):
            return
        tail_bits = int(getattr(self.args, "tail_quant_noise_bits", 8))
        max_bit = max(self.args.bit_candidates) if self.args.bit_candidates else tail_bits
        for name, param in model.named_parameters():
            if "backbone" not in name or not name.endswith("weight"):
                continue
            if "conv" not in name and "adapter" not in name:
                continue
            canonical = name.replace("adapter", "conv")
            if (
                getattr(self.args, "soft_compression_every_session", True)
                and canonical in self.importance
                and tail_bits < max_bit
            ):
                param.data.copy_(self._apply_channel_mixed_quant_noise(param.data, canonical).to(param.device))
            else:
                dequantized, _, _ = self.quantize_tensor(param.data, tail_bits)
                param.data.copy_(dequantized.to(param.device))

    def _activation_signed(self, stats, prefix):
        min_value = stats.get(f"{prefix}_min")
        return min_value is not None and min_value < 0.0

    def attach_fake_quant_hooks(self, model, activation_stats):
        handles = []
        module_map = dict(model.named_modules())

        def make_pre_hook(bits, stats):
            def hook(_, inputs):
                if not inputs:
                    return inputs
                dequantized, _, _ = self.quantize_with_range(
                    inputs[0],
                    bits,
                    min_value=stats.get("input_min"),
                    max_value=stats.get("input_max"),
                    signed=self._activation_signed(stats, "input"),
                )
                return (dequantized.to(inputs[0].device),)

            return hook

        def make_post_hook(bits, stats):
            def hook(_, __, output):
                if not torch.is_tensor(output):
                    return output
                dequantized, _, _ = self.quantize_with_range(
                    output,
                    bits,
                    min_value=stats.get("output_min"),
                    max_value=stats.get("output_max"),
                    signed=self._activation_signed(stats, "output"),
                )
                return dequantized.to(output.device)

            return hook

        for key, bits in self.layer_bits.items():
            stats = activation_stats.get(key)
            if not stats:
                continue
            block_name = self._block_name_from_weight_key(key)
            block = module_map.get(block_name)
            if block is None:
                continue
            handles.append(block.register_forward_pre_hook(make_pre_hook(bits, stats)))
            handles.append(block.register_forward_hook(make_post_hook(bits, stats)))

        return handles

    @staticmethod
    def count_parameters(model, trainable_only=False):
        params = model.parameters()
        if trainable_only:
            params = [param for param in params if param.requires_grad]
        return int(sum(param.numel() for param in params))

    def trainable_ratio(self, model=None):
        if model is None:
            model = self.model
        total = max(1, self.count_parameters(model, trainable_only=False))
        trainable = self.count_parameters(model, trainable_only=True)
        return float(trainable) / float(total), trainable, total

    @staticmethod
    def _state_dict_size_bytes(state_dict):
        return float(sum(tensor.numel() * tensor.element_size() for tensor in state_dict.values()))

    def _latency_device(self):
        if self.device.type == "cuda" and torch.cuda.is_available():
            return self.device
        return torch.device("cpu")

    def _prepare_latency_batch(self, sample_batch):
        latency_device = self._latency_device()
        batch_size = max(1, int(getattr(self.args, "latency_batch_size", sample_batch.shape[0])))
        sample_batch = sample_batch[: min(batch_size, sample_batch.shape[0])].to(latency_device)
        if (
            latency_device.type == "cuda"
            and getattr(self.args, "latency_channels_last", True)
            and sample_batch.ndim == 4
        ):
            sample_batch = sample_batch.contiguous(memory_format=torch.channels_last)
        return sample_batch

    def measure_latency(self, model, sample_input, steps=None, warmup_steps=None, use_amp=None):
        device = sample_input.device
        steps = max(1, int(getattr(self.args, "latency_steps", 50) if steps is None else steps))
        warmup_steps = max(
            1,
            int(getattr(self.args, "latency_warmup_steps", 20) if warmup_steps is None else warmup_steps),
        )
        if use_amp is None:
            use_amp = bool(getattr(self.args, "latency_use_amp", True))
        use_amp = bool(use_amp and device.type == "cuda")

        latency_model = copy.deepcopy(model).to(device)
        if (
            device.type == "cuda"
            and getattr(self.args, "latency_channels_last", True)
            and sample_input.ndim == 4
        ):
            latency_model = latency_model.to(memory_format=torch.channels_last)
        latency_model.eval()

        def _forward_once():
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    latency_model(sample_input)
            else:
                latency_model(sample_input)

        if device.type == "cuda":
            benchmark_prev = torch.backends.cudnn.benchmark
            torch.backends.cudnn.benchmark = True
            try:
                with torch.inference_mode():
                    for _ in range(warmup_steps):
                        _forward_once()
                torch.cuda.synchronize(device)

                starter = torch.cuda.Event(enable_timing=True)
                ender = torch.cuda.Event(enable_timing=True)
                with torch.inference_mode():
                    starter.record()
                    for _ in range(steps):
                        _forward_once()
                    ender.record()
                torch.cuda.synchronize(device)
                return float(starter.elapsed_time(ender)) / 1000.0 / float(steps)
            finally:
                torch.backends.cudnn.benchmark = benchmark_prev

        with torch.inference_mode():
            for _ in range(warmup_steps):
                _forward_once()
            start = time.perf_counter()
            for _ in range(steps):
                _forward_once()
            elapsed = time.perf_counter() - start
        return float(elapsed) / float(steps)

    def estimate_model_flops(self, model, sample_input, use_weight_sparsity=False):
        model = model.to(sample_input.device)
        model.eval()
        flops = {"total": 0.0}
        handles = []

        def conv_hook(module, inputs, output):
            if not inputs or not torch.is_tensor(output):
                return
            input_tensor = inputs[0]
            if input_tensor.ndim != 4 or output.ndim != 4:
                return
            batch = int(output.shape[0])
            out_channels = int(output.shape[1])
            out_h = int(output.shape[2])
            out_w = int(output.shape[3])
            kernel_h, kernel_w = module.kernel_size
            in_per_group = int(module.in_channels // max(1, module.groups))
            macs = batch * out_channels * out_h * out_w * in_per_group * kernel_h * kernel_w
            ops = 2.0 * float(macs)
            if module.bias is not None:
                ops += float(batch * out_channels * out_h * out_w)
            if use_weight_sparsity:
                density = float((module.weight.detach() != 0).float().mean().item())
                ops *= density
            flops["total"] += ops

        def linear_hook(module, inputs, output):
            if not inputs or not torch.is_tensor(output):
                return
            input_tensor = inputs[0]
            batch = int(input_tensor.shape[0]) if input_tensor.ndim > 0 else 1
            macs = batch * int(module.in_features) * int(module.out_features)
            ops = 2.0 * float(macs)
            if module.bias is not None:
                ops += float(batch * module.out_features)
            if use_weight_sparsity:
                density = float((module.weight.detach() != 0).float().mean().item())
                ops *= density
            flops["total"] += ops

        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                handles.append(module.register_forward_hook(conv_hook))
            elif isinstance(module, nn.Linear):
                handles.append(module.register_forward_hook(linear_hook))

        with torch.no_grad():
            model(sample_input)

        for handle in handles:
            handle.remove()

        return float(flops["total"])

    def simulate_mixed_precision(self, model):
        mixed_model = copy.deepcopy(model).cpu()
        mixed_model.eval()
        state_dict = mixed_model.state_dict()
        weight_quant_params = {}
        for key, bits in self.layer_bits.items():
            if key not in state_dict:
                continue
            dequantized, params, int_tensor = self.quantize_tensor(state_dict[key], bits)
            state_dict[key] = dequantized
            weight_quant_params[key] = {
                **params,
                "int_min": int(int_tensor.min().item()) if int_tensor.numel() else 0,
                "int_max": int(int_tensor.max().item()) if int_tensor.numel() else 0,
            }
        mixed_model.load_state_dict(state_dict, strict=False)
        return mixed_model, weight_quant_params

    def evaluate_fake_quantized_model(self, session, base_model, activation_stats, loader=None, return_details=False):
        quantized_model = copy.deepcopy(base_model).to(self.device)
        handles = self.attach_fake_quant_hooks(quantized_model, activation_stats)
        try:
            acc_list, mean_acc = self.evaluate_model(session, model=quantized_model, loader=loader, silent=True)
        finally:
            for handle in handles:
                handle.remove()
        if return_details:
            return acc_list, float(mean_acc)
        return float(mean_acc)

    def fuse_adapters_into_copy(self, model):
        fused = copy.deepcopy(model).cpu()
        state_dict = fused.state_dict()
        for key in list(state_dict.keys()):
            if not key.endswith("adapter.weight"):
                continue
            conv_key = key.replace("adapter", "conv")
            if conv_key not in state_dict:
                continue
            adapter_weight = state_dict[key]
            if adapter_weight.ndim != 4 or adapter_weight.shape[-2:] != (1, 1):
                continue
            padded = F.pad(adapter_weight, [1, 1, 1, 1], mode="constant", value=0)
            state_dict[conv_key] = state_dict[conv_key] + padded
            state_dict[key] = torch.zeros_like(adapter_weight)
        fused.load_state_dict(state_dict, strict=False)
        return fused

    def build_compact_sparse_state(self, model):
        state_dict = model.state_dict()
        compact_state = {}
        compact_meta = {}

        for name, tensor in state_dict.items():
            compact_tensor = tensor.detach().cpu().clone()
            out_indices = None
            in_indices = None

            if name.endswith(".weight"):
                out_indices = self.channel_keep_indices.get(name)
                in_indices = self._index_from_mask(self.channel_input_masks.get(name))
                if out_indices is not None and compact_tensor.ndim >= 1:
                    compact_tensor = compact_tensor.index_select(0, out_indices.long())
                if in_indices is not None and compact_tensor.ndim >= 2:
                    compact_tensor = compact_tensor.index_select(1, in_indices.long())
            elif name.endswith(".bias"):
                weight_name = name[: -len(".bias")] + ".weight"
                out_indices = self.channel_keep_indices.get(weight_name)
                if out_indices is not None and compact_tensor.ndim >= 1:
                    compact_tensor = compact_tensor.index_select(0, out_indices.long())

            if name == "classifier.fc.weight":
                last_key = None
                ordered_keys = [f"{layer_name}.weight" for layer_name in self.args.train_layers if f"{layer_name}.weight" in self.channel_keep_indices]
                if ordered_keys:
                    last_key = ordered_keys[-1]
                if last_key is not None:
                    last_keep = self.channel_keep_indices.get(last_key)
                    if last_keep is not None and compact_tensor.shape[1] == self.importance[last_key].numel():
                        compact_tensor = compact_tensor.index_select(1, last_keep.long())
                        in_indices = last_keep.long()

            compact_state[name] = compact_tensor
            if out_indices is not None or in_indices is not None or compact_tensor.shape != tensor.shape:
                compact_meta[name] = {
                    "original_shape": list(tensor.shape),
                    "compact_shape": list(compact_tensor.shape),
                    "keep_out_indices": out_indices.tolist() if out_indices is not None else [],
                    "keep_in_indices": in_indices.tolist() if in_indices is not None else [],
                }

        return compact_state, compact_meta

    def build_calibrated_quant_bundle(self, fused_model, activation_stats):
        quantized_weights = {}
        weight_quant_params = {}
        for key, bits in self.layer_bits.items():
            tensor = fused_model.state_dict().get(key)
            if tensor is None:
                continue
            _, params, int_tensor = self.quantize_tensor(tensor, bits)
            quantized_weights[key] = {
                "shape": list(tensor.shape),
                "bits": int(bits),
                "int_repr": int_tensor.cpu(),
            }
            weight_quant_params[key] = {
                **params,
                "int_min": int(int_tensor.min().item()) if int_tensor.numel() else 0,
                "int_max": int(int_tensor.max().item()) if int_tensor.numel() else 0,
            }

        activation_quant_params = {}
        for key, bits in self.layer_bits.items():
            stats = activation_stats.get(key, {})
            activation_quant_params[key] = {
                "bits": int(bits),
                "input_min": stats.get("input_min"),
                "input_max": stats.get("input_max"),
                "output_min": stats.get("output_min"),
                "output_max": stats.get("output_max"),
                "input_signed": self._activation_signed(stats, "input") if stats else False,
                "output_signed": self._activation_signed(stats, "output") if stats else False,
            }

        compact_state, compact_meta = self.build_compact_sparse_state(fused_model)
        return {
            "quantized_weights": quantized_weights,
            "weight_quant_params": weight_quant_params,
            "activation_quant_params": activation_quant_params,
            "compact_state_dict": compact_state,
            "compact_meta": compact_meta,
        }

    def estimate_mixed_precision_size(self, model):
        size_bytes = 0.0
        for name, tensor in model.state_dict().items():
            if name in self.layer_bits:
                size_bytes += tensor.numel() * (self.layer_bits[name] / 8.0)
            else:
                size_bytes += tensor.numel() * tensor.element_size()
        return float(size_bytes)

    def estimate_compact_mixed_precision_size(self, compact_state):
        size_bytes = 0.0
        for name, tensor in compact_state.items():
            if name in self.layer_bits:
                size_bytes += tensor.numel() * (self.layer_bits[name] / 8.0)
            else:
                size_bytes += tensor.numel() * tensor.element_size()
        return float(size_bytes)

    def export_int8_sanity_bundle(self, session, train_dataset):
        fused_model = self.fuse_adapters_into_copy(self.model)
        fused_model = self.apply_channel_gains_to_model(fused_model)
        self.apply_structured_sparsity(fused_model, session)
        path = os.path.join(
            self.args.result_save_path,
            f"INT8_sanity_bundle_{self.args.dataset_name}_{self.args.base_class}_{self.args.per_class}_task{session}.pt",
        )

        backend = self.args.int8_backend
        if backend not in torch.backends.quantized.supported_engines:
            backend = torch.backends.quantized.engine

        try:
            torch.backends.quantized.engine = backend
            wrapper = StaticPTQWrapper(copy.deepcopy(fused_model).cpu().eval())
            wrapper.qconfig = get_default_qconfig(backend)
            prepared = prepare(wrapper, inplace=False)

            calib_loader = self.build_eval_loader(train_dataset)
            prepared.eval()
            with torch.no_grad():
                for step, (inputs, _) in enumerate(calib_loader):
                    if step >= self.args.calib_steps:
                        break
                    prepared(inputs.cpu())

            quantized_model = convert(prepared, inplace=False)
            bundle = {
                "backend": backend,
                "session": session,
                "backbone": self.args.backbone_name,
                "model_type": str(type(quantized_model).__name__),
                "state_dict": quantized_model.state_dict(),
                "is_real_ptq": True,
            }
            torch.save(bundle, path)
            self.log(f"[INT8] Saved real PTQ sanity bundle: {path}")
            return path
        except Exception as exc:
            self.log(f"[INT8] Real PTQ export failed, falling back to calibrated weight bundle: {exc}")

        int8_weights = {}
        for name, tensor in fused_model.state_dict().items():
            if not name.endswith("weight") or tensor.ndim not in (2, 4):
                continue
            _, params, int_tensor = self.quantize_tensor(tensor, 8)
            int8_weights[name] = {
                "shape": list(tensor.shape),
                "scale": params["scale"],
                "zero_point": params["zero_point"],
                "bits": 8,
                "int_repr": int_tensor.cpu(),
            }

        bundle = {
            "quantized_weights": int8_weights,
            "state_dict_float": fused_model.state_dict(),
            "session": session,
            "backbone": self.args.backbone_name,
            "backend": backend,
            "is_real_ptq": False,
        }
        torch.save(bundle, path)
        self.log(f"[INT8] Saved sanity bundle: {path}")
        return path

    def export_deployment_bundle(self, session, train_dataset):
        if session <= 0:
            return

        self.build_channel_mappings()
        dense_view = copy.deepcopy(self.model).cpu()
        dense_view = self.apply_channel_gains_to_model(dense_view)
        fused_model = self.fuse_adapters_into_copy(self.model)
        fused_model = self.apply_channel_gains_to_model(fused_model)
        self.apply_structured_sparsity(fused_model, session)
        train_loader = self.build_eval_loader(train_dataset)
        calib_batches = max(1, min(int(self.args.calib_steps), len(train_loader)))
        activation_stats = self.collect_activation_statistics(
            fused_model.to(self.device),
            train_loader,
            max_batches=calib_batches,
            keep_samples=False,
        )
        fused_model = fused_model.cpu()
        mixed_model, weight_quant_params = self.simulate_mixed_precision(fused_model)
        calibrated_bundle = self.build_calibrated_quant_bundle(fused_model, activation_stats)

        test_dataset = self.build_test_dataset(session)
        test_loader = self.build_eval_loader(test_dataset)
        sparse_acc, sparse_mean = self.evaluate_model(session, fused_model, loader=test_loader, silent=True)
        mixed_acc, mixed_mean = self.evaluate_fake_quantized_model(
            session,
            mixed_model,
            calibrated_bundle["activation_quant_params"],
            loader=test_loader,
            return_details=True,
        )
        dense_mean = self.dense_reference_acc
        if dense_mean is None and self.last_dense_sparse_delta is not None:
            dense_mean = sparse_mean - self.last_dense_sparse_delta
        dense_post_mean = self.post_recovery_dense_acc
        if dense_post_mean is None:
            dense_post_mean = self.evaluate_model(session, dense_view, loader=test_loader, silent=True)[1]

        sample_batch = next(iter(train_loader))[0]
        latency_batch = self._prepare_latency_batch(sample_batch)
        dense_latency = self.measure_latency(dense_view, latency_batch)
        sparse_latency = self.measure_latency(fused_model, latency_batch)
        mixed_latency = self.measure_latency(mixed_model, latency_batch)
        dense_flops = self.estimate_model_flops(copy.deepcopy(dense_view), latency_batch, use_weight_sparsity=False)
        sparse_flops = self.estimate_model_flops(copy.deepcopy(fused_model), latency_batch, use_weight_sparsity=True)
        mixed_flops = self.estimate_model_flops(copy.deepcopy(mixed_model), latency_batch, use_weight_sparsity=True)
        trainable_ratio, trainable_params, total_params = self.trainable_ratio(self.model)
        dense_size_bytes = self._state_dict_size_bytes(dense_view.state_dict())
        mixed_size_bytes = self.estimate_mixed_precision_size(mixed_model)
        compact_size_bytes = self.estimate_compact_mixed_precision_size(calibrated_bundle["compact_state_dict"])

        layer_entries = []
        prunable_weight_keys = self._prunable_weight_keys()
        quantize_only_weight_keys = self._quantize_only_weight_keys()
        dense_protect_weight_keys = self._dense_protect_weight_keys()
        for key, bits in self.layer_bits.items():
            keep_indices = self.channel_keep_indices.get(key, torch.arange(self.named_parameters_cache[key].shape[0])).tolist()
            input_mask = self.channel_input_masks.get(key)
            input_indices = (
                torch.nonzero(input_mask, as_tuple=False).view(-1).tolist() if input_mask is not None else []
            )
            soft_keep = self.soft_keep_scores.get(key)
            soft_expected = self.soft_expected_bits.get(key)
            soft_protect = self.soft_protect_scores.get(key)
            layer_entries.append(
                {
                    "layer": key,
                    "role": self._layer_role(key),
                    "prunable": key in prunable_weight_keys,
                    "quantize_only": key in quantize_only_weight_keys,
                    "dense_protect": key in dense_protect_weight_keys,
                    "sparsity_type": str(getattr(self.args, "sparsity_type", "channel")),
                    "channel_block_size": int(getattr(self.args, "channel_block_size", 4)),
                    "bitwidth": int(bits),
                    "keep_out_indices": keep_indices,
                    "kept_block_count": int(self._channel_keep_to_block_indices(torch.tensor(keep_indices, dtype=torch.long), self.named_parameters_cache[key].shape[0]).numel()) if self._uses_block_sparsity() else None,
                    "propagated_input_indices": input_indices,
                    "soft_keep_mean": float(soft_keep.mean().item()) if soft_keep is not None else None,
                    "soft_expected_bit": float(soft_expected.mean().item()) if soft_expected is not None else None,
                    "protect_mean": float(soft_protect.mean().item()) if soft_protect is not None else None,
                    "weight_quant_params": weight_quant_params.get(key, {}),
                    "activation_quant_params": calibrated_bundle["activation_quant_params"].get(key, {}),
                    "next_layers": self.channel_successors.get(key, []),
                    "node_score_mean": self.graph_state.get("layer_scores", {}).get(key, None),
                    "graph_keep_mean": self.graph_state.get("layer_keep_mean", {}).get(key, None),
                    "graph_protect_mean": self.graph_state.get("layer_protect_mean", {}).get(key, None),
                    "compact_meta": calibrated_bundle["compact_meta"].get(key, {}),
                }
            )

        old_class_mean = self._old_class_mean_from_acc(mixed_acc, session)
        forget_avg = None
        if old_class_mean is None and self.forget_history:
            old_values = self.forget_history[-1][:-1] if len(self.forget_history[-1]) > 1 else self.forget_history[-1]
            if old_values:
                old_class_mean = float(sum(old_values) / len(old_values))
        if len(self.forget_history) > 1:
            last = len(self.forget_history) - 1
            forget_values = []
            for idx in range(last):
                if idx < len(self.forget_history[idx]) and idx < len(self.forget_history[last]):
                    forget_values.append(self.forget_history[idx][idx] - self.forget_history[last][idx])
            if forget_values:
                forget_avg = float(sum(forget_values) / len(forget_values))

        manifest = {
            "meta": {
                "dataset_name": self.args.dataset_name,
                "base_class": self.args.base_class,
                "per_class": self.args.per_class,
                "session": session,
                "trainer": self.args.trainer,
                "backbone_name": self.args.backbone_name,
                "model_path": self.args.model_path,
                "prune_layers": list(getattr(self.args, "prune_layers", self.args.train_layers)),
                "quantize_only_layers": list(getattr(self.args, "quantize_only_layers", self._quantize_only_layer_names())),
                "dense_protect_layers": list(getattr(self.args, "dense_protect_layers", self._dense_protect_layer_names())),
                "sparsity_type": str(getattr(self.args, "sparsity_type", "channel")),
                "channel_block_size": int(getattr(self.args, "channel_block_size", 4)),
                "pruning_granularity": int(getattr(self.args, "channel_align", 8)),
                "soft_compression_every_session": bool(getattr(self.args, "soft_compression_every_session", True)),
                "memory_aware_gnn": bool(getattr(self.args, "memory_aware_gnn", True)),
                "selected_final_sparsity": self.selected_final_sparsity,
                "latency_device": str(self._latency_device()),
                "latency_use_amp": bool(
                    getattr(self.args, "latency_use_amp", True) and self._latency_device().type == "cuda"
                ),
                "latency_channels_last": bool(getattr(self.args, "latency_channels_last", True)),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            },
            "layers": layer_entries,
            "metrics": {
                "dense_vs_sparse_delta": self.last_dense_sparse_delta,
                "dense_vs_mixed_precision_delta": (mixed_mean - dense_mean) if dense_mean is not None else None,
                "dense_mean_acc": dense_mean,
                "post_recovery_dense_acc": dense_post_mean,
                "sparse_mean_acc": sparse_mean,
                "mixed_mean_acc": mixed_mean,
                "old_class_mean_acc": old_class_mean,
                "forgetting": forget_avg,
                "selected_final_sparsity": self.selected_final_sparsity,
                "recovery_rounds": self.recovery_rounds,
                "bit_recovery_rounds": self.bit_recovery_rounds,
                "unpruned_channels": self.unpruned_channels,
                "promoted_bit_layers": self.promoted_bit_layers,
                "post_recovery_mixed_acc": self.post_recovery_mixed_acc,
                "post_recovery_old_class_acc": self.post_recovery_old_class_acc,
                "dense_latency_sec": dense_latency,
                "sparse_latency_sec": sparse_latency,
                "mixed_latency_sec": mixed_latency,
                "dense_latency_ms": dense_latency * 1000.0,
                "sparse_latency_ms": sparse_latency * 1000.0,
                "mixed_latency_ms": mixed_latency * 1000.0,
                "dense_flops": dense_flops,
                "sparse_flops": sparse_flops,
                "mixed_flops": mixed_flops,
                "trainable_ratio": trainable_ratio,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "dense_size_bytes": dense_size_bytes,
                "estimated_mixed_precision_size_bytes": mixed_size_bytes,
                "estimated_compact_mixed_precision_size_bytes": compact_size_bytes,
                "mixed_flops_reduction_ratio": max(0.0, 1.0 - float(mixed_flops) / max(1e-6, float(dense_flops))),
                "compact_size_reduction_ratio": max(0.0, 1.0 - float(compact_size_bytes) / max(1e-6, float(dense_size_bytes))),
            },
        }

        if self.args.export_manifest_path:
            if self.args.export_manifest_path.endswith(".json"):
                manifest_path = self.args.export_manifest_path
            else:
                os.makedirs(self.args.export_manifest_path, exist_ok=True)
                manifest_path = os.path.join(self.args.export_manifest_path, f"deployment_manifest_task{session}.json")
        else:
            manifest_path = os.path.join(self.args.result_save_path, f"deployment_manifest_task{session}.json")

        bundle_path = os.path.join(self.args.result_save_path, f"deployment_bundle_task{session}.pt")
        torch.save(
            {
                "state_dict": fused_model.state_dict(),
                "layer_bits": self.layer_bits,
                "output_masks": {k: v.clone() for k, v in self.channel_output_masks.items()},
                "input_masks": {k: v.clone() for k, v in self.channel_input_masks.items()},
                "channel_gains": {k: v.clone() for k, v in self.channel_gain_values.items()},
                "weight_quant_params": weight_quant_params,
                "activation_quant_params": calibrated_bundle["activation_quant_params"],
                "quantized_weights": calibrated_bundle["quantized_weights"],
                "compact_state_dict": calibrated_bundle["compact_state_dict"],
                "compact_meta": calibrated_bundle["compact_meta"],
                "channel_mappings": dict(self.channel_successors),
                "manifest": manifest,
            },
            bundle_path,
        )
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)

        self.log(f"[Deploy] Saved deployment bundle: {bundle_path}")
        self.log(f"[Deploy] Saved deployment manifest: {manifest_path}")
        self.session_metrics[session] = manifest["metrics"]

    def save_session_checkpoint(self, session):
        checkpoint_path = os.path.join(
            self.args.result_save_path,
            f"model_{self.args.dataset_name}_{self.args.base_class}_{self.args.per_class}_{self.args.model_name}_task{session}.pth",
        )
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "soft_keep_logits": {k: v.clone() for k, v in self.soft_keep_logits.items()},
                "soft_bit_logits": {k: v.clone() for k, v in self.soft_bit_logits.items()},
                "soft_protect_logits": {k: v.clone() for k, v in self.soft_protect_logits.items()},
                "layer_bits": dict(self.layer_bits),
                "selected_final_sparsity": self.selected_final_sparsity,
                "channel_gain_values": {k: v.clone() for k, v in self.channel_gain_values.items()},
            },
            checkpoint_path,
        )
        self.log(f"[Checkpoint] Saved session checkpoint: {checkpoint_path}")

    def compute_dense_sparse_delta(self, session):
        if session < self.args.sparse_start_session:
            self.last_dense_sparse_delta = None
            return

        dense_model = copy.deepcopy(self.model)
        dense_model = self.apply_channel_gains_to_model(dense_model)
        sparse_model = self.fuse_adapters_into_copy(self.model)
        sparse_model = self.apply_channel_gains_to_model(sparse_model)
        self.apply_structured_sparsity(sparse_model, session)
        dense_mean = self.evaluate_model(session, dense_model, silent=True)[1]
        sparse_mean = self.evaluate_model(session, sparse_model, silent=True)[1]
        self.last_dense_sparse_delta = sparse_mean - dense_mean
        self.log(
            f"[SparseEval] session={session} dense_mean={dense_mean:.4f} sparse_mean={sparse_mean:.4f} "
            f"delta={self.last_dense_sparse_delta:+.4f}"
        )

    def compute_soft_compression_regularizer(self, session):
        if session <= 0 or not getattr(self.args, "soft_compression_every_session", True):
            return torch.tensor(0.0, device=self.device)

        sparse_lambda = float(getattr(self.args, "soft_sparse_lambda", 0.0))
        bit_lambda = float(getattr(self.args, "soft_bit_lambda", 0.0))
        if sparse_lambda <= 0 and bit_lambda <= 0:
            return torch.tensor(0.0, device=self.device)

        bit_candidates = self._bit_candidates_tensor(device=self.device)
        max_bit = float(bit_candidates.max().item())
        min_bit = float(bit_candidates.min().item())
        sparse_terms = []
        bit_terms = []

        for name, param in self.model.named_parameters():
            if not name.endswith("adapter.weight") or param.ndim != 4:
                continue
            canonical = name.replace("adapter", "conv")
            keep_prob = self.get_soft_keep_prob(canonical, param.shape[0]).to(self.device)
            bit_probs = self.get_soft_bit_probs(canonical, param.shape[0]).to(self.device)
            protect_prob = self.get_soft_protect_prob(canonical, param.shape[0]).to(self.device)
            expected_bits = torch.sum(bit_probs * bit_candidates.view(1, -1), dim=1)
            channel_energy = param.abs().mean(dim=(1, 2, 3))
            protection_mask = (1.0 - protect_prob.detach()).clamp_min(0.05)
            sparse_terms.append((((1.0 - keep_prob.detach()) * protection_mask) * channel_energy).mean())
            if max_bit > min_bit:
                bit_pressure = (max_bit - expected_bits.detach()) / max(1e-6, max_bit - min_bit)
                bit_terms.append(((bit_pressure * protection_mask) * channel_energy).mean())

        sparse_loss = torch.stack(sparse_terms).mean() if sparse_terms else torch.tensor(0.0, device=self.device)
        bit_loss = torch.stack(bit_terms).mean() if bit_terms else torch.tensor(0.0, device=self.device)
        return sparse_lambda * sparse_loss + bit_lambda * bit_loss

    def _compute_loss_pretrain(self, imgs, target):
        output = self.model.forward(imgs)
        target = target.long()
        loss_cls = nn.CrossEntropyLoss(reduction="none")(output / 0.1, target)
        return torch.mean(loss_cls, dim=0)

    def _compute_loss(self, imgs, target, old_class=0):
        output = self.model.forward(imgs)
        target = target.long()
        loss_cls = nn.CrossEntropyLoss(reduction="none")(output / 0.1, target)
        loss_cls = torch.mean(loss_cls, dim=0)

        if old_class <= 0 or not hasattr(self, "prototype") or self.prototype.numel() == 0:
            return loss_cls

        proto_aug = []
        proto_aug_label = []
        index = list(range(old_class))
        for _ in range(self.args.batch_size):
            np.random.shuffle(index)
            proto_aug.append(self.prototype[index[0]])
            proto_aug_label.append(self.class_label[index[0]])

        proto_aug = torch.stack(proto_aug).float().to(self.device)
        proto_aug_label = torch.stack(proto_aug_label).long().to(self.device)
        soft_feat_aug = self.model.classifier(proto_aug, 0)
        loss_proto_aug = nn.CrossEntropyLoss()(soft_feat_aug / 0.1, proto_aug_label)
        return loss_cls + 10 * loss_proto_aug

    def train_epoch(self, session, train_loader, optimizer, apply_compression):
        session_class_last, _ = self.get_session_class_range(session)
        self.model.train()
        train_loss = 0.0
        tbar = tqdm(train_loader)

        for i, sample in enumerate(tbar):
            query_image, query_target = sample
            query_image = query_image.to(self.device)
            query_target = query_target.to(self.device)

            optimizer.zero_grad()
            if session > 0:
                loss = self._compute_loss(query_image, query_target, session_class_last)
                loss = loss + self.compute_soft_compression_regularizer(session)
            else:
                loss = self._compute_loss_pretrain(query_image, query_target)
            loss.backward()
            optimizer.step()
            if apply_compression:
                self.apply_structured_sparsity(self.model, session)

            train_loss += loss.item()
            tbar.set_description(f"Epoch Train loss: {train_loss / (i + 1):.3f}")

        return train_loss / max(1, len(train_loader))

    def training(self, session, start_time=None):
        del start_time
        train_dataset = self.build_train_dataset(session)
        train_loader = self.build_train_loader(train_dataset, session)
        _, session_class = self.get_session_class_range(session)

        if session == 0 and self.args.val:
            self.load_base_checkpoint()
        else:
            if session > 0:
                self.maybe_install_adapters()
                self.model.classifier.Incremental_learning(session_class)
                self.model = self.model.to(self.device)
                self.refresh_model_views()
                self.model.fix_backbone_adapter()
                run_session_compression = self.should_run_compression_for_session(session)
                if run_session_compression and not getattr(self.args, "compression_after_train", True):
                    self.build_compression_plan(session, train_loader, report=True)
                    self.apply_structured_sparsity(self.model, session)
            else:
                self.model.train()

            epochs = self.args.base_epochs if session == 0 else self.args.new_epochs
            optimizer, scheduler = self.build_optimizer(session)

            for epoch in range(1, epochs + 1):
                run_session_compression = self.should_run_compression_for_session(session)
                run_tail_quant_noise = self.should_apply_tail_quant_noise(session)
                if run_session_compression and not getattr(self.args, "compression_after_train", True):
                    self.progressive_quantization(session, self.model, epoch, epochs)
                elif (
                    session > 0
                    and getattr(self.args, "compression_after_train", True)
                    and run_tail_quant_noise
                    and getattr(self.args, "tail_quant_noise_epochs", 0) > 0
                    and epoch > max(0, epochs - int(self.args.tail_quant_noise_epochs))
                ):
                    self.apply_tail_quantization_noise(session, self.model)

                epoch_loss = self.train_epoch(
                    session,
                    train_loader,
                    optimizer,
                    apply_compression=(
                        session > 0
                        and run_session_compression
                        and not getattr(self.args, "compression_after_train", True)
                    ),
                )
                scheduler.step()
                self.log(f"[Train] session={session} epoch={epoch} loss={epoch_loss:.4f}")

                if epoch % 10 == 0:
                    self.validation(session, epoch=epoch, end_flag=False)

        session_class_last, _ = self.get_session_class_range(session)
        prior_replay_dataset = None
        if session > 0 and self.args.memory_budget > 0:
            prior_replay_dataset = self.build_replay_dataset(train=True, max_class_exclusive=session_class_last)

        self.update_replay_memory(session)
        export_dataset = train_dataset
        if session > 0:
            self.balanced_finetune(session)
            self.weight_align(session)
            current_only_dataset = self.build_train_dataset(session, include_replay=False)
            replay_stats_dataset = prior_replay_dataset
            combined_dataset = self.merge_primary_and_replay(current_only_dataset, replay_stats_dataset)
            current_loader = self.build_eval_loader(current_only_dataset)
            replay_loader = self.build_eval_loader(replay_stats_dataset) if replay_stats_dataset is not None else None
            combined_loader = self.build_train_loader(combined_dataset, session)

            if getattr(self.args, "soft_compression_every_session", True):
                self.update_soft_compression_priors(
                    session,
                    current_loader=current_loader,
                    replay_loader=replay_loader,
                    combined_loader=combined_loader,
                )

            if self.should_run_compression_for_session(session):
                compression_dataset = combined_dataset
                compression_loader = self.build_train_loader(compression_dataset, session)
                self.build_compression_plan(session, compression_loader, report=True)
                export_dataset = compression_dataset

        proto_loader = train_loader
        replay_eval_dataset = self.build_replay_dataset(train=False)
        if replay_eval_dataset is not None and len(replay_eval_dataset) > 0:
            proto_loader = self.build_eval_loader(replay_eval_dataset)
        self.protoSave(self.model, proto_loader, session)
        self.save_session_checkpoint(session)
        if self.should_run_compression_for_session(session):
            self.export_deployment_bundle(session, export_dataset)
            if self.args.save_int8:
                self.export_int8_sanity_bundle(session, export_dataset)

    def protoSave(self, model, loader, current_task):
        features = []
        labels = []
        model.eval()
        with torch.no_grad():
            for images, target in loader:
                feature = model.feature_extractor(images.to(self.device))
                labels.append(target.to(self.device))
                features.append(feature)

        labels_set = torch.unique(torch.cat(labels))
        labels = torch.cat(labels).view(-1)
        features = torch.cat(features).view(-1, features[0].shape[-1])

        prototype = []
        class_label = []
        for item in labels_set:
            index = (item == labels).nonzero(as_tuple=True)[0]
            class_label.append(item)
            feature_classwise = features[index]
            prototype.append(torch.mean(feature_classwise, dim=0))

        prototype = torch.stack(prototype)
        class_label = torch.stack(class_label)
        if current_task == 0 or not hasattr(self, "prototype"):
            self.prototype = prototype
            self.class_label = class_label
        else:
            self.prototype = torch.cat((prototype, self.prototype), axis=0)
            self.class_label = torch.cat((class_label, self.class_label), axis=0)

    def evaluate_model(self, session, model=None, loader=None, silent=False):
        if model is None:
            model = self.model
        if loader is None:
            test_dataset = self.build_test_dataset(session)
            loader = self.build_eval_loader(test_dataset)

        model = model.to(self.device)
        model.eval()
        self.evaluator.reset()
        gain_handles = []
        if model is self.model and self.channel_gain_values:
            gain_handles = self.register_channel_gain_hooks(model, self.channel_gain_values)

        try:
            with torch.no_grad():
                for image, target in loader:
                    image = image.to(self.device)
                    target = target.to(self.device)
                    output = model(image)
                    pred = torch.argmax(output.data, dim=1)
                    self.evaluator.add_batch(target, pred)
        finally:
            for handle in gain_handles:
                handle.remove()

        session_class = self.args.base_class + self.args.per_class * session
        acc_class_list, mean_acc = self.evaluator.Acc(session_class)
        if silent:
            return acc_class_list.detach().cpu(), float(mean_acc)
        return acc_class_list, mean_acc

    def validation(self, session, epoch=None, end_flag=False, model=None):
        acc_class_list, mean_acc = self.evaluate_model(session, model=model, silent=False)
        session_class = self.args.base_class + self.args.per_class * session

        base_rows = max(1, (self.args.base_class + self.args.per_class - 1) // self.args.per_class)
        arr = torch.full((base_rows, self.args.per_class), float("nan")).to(self.device)
        arr.view(-1)[: self.args.base_class] = acc_class_list[: self.args.base_class]
        history_acc_matrix = arr.view(base_rows, self.args.per_class)
        history_session_id = torch.full((base_rows, 1), 0).to(self.device)
        history_acc_matrix = torch.cat((history_session_id, history_acc_matrix), dim=1)

        incremental_acc_matrix = torch.full((self.args.tasks, self.args.per_class), float("nan")).to(self.device)
        remaining_elements = acc_class_list[self.args.base_class :]
        rows = len(remaining_elements) // self.args.per_class
        cols = len(remaining_elements) % self.args.per_class
        incremental_acc_matrix[:rows, :] = remaining_elements[: rows * self.args.per_class].view(
            rows, self.args.per_class
        )
        if cols != 0:
            incremental_acc_matrix[rows, :cols] = remaining_elements[rows * self.args.per_class :]
        incremental_session_id = torch.arange(1, self.args.session).view(self.args.tasks, 1).to(self.device)
        incremental_acc_matrix = torch.cat((incremental_session_id, incremental_acc_matrix), dim=1)
        display_rows = max(history_acc_matrix.shape[0], incremental_acc_matrix.shape[0])
        if history_acc_matrix.shape[0] < display_rows:
            pad = torch.full(
                (display_rows - history_acc_matrix.shape[0], history_acc_matrix.shape[1]),
                float("nan"),
                device=self.device,
            )
            pad[:, 0] = 0
            history_acc_matrix = torch.cat((history_acc_matrix, pad), dim=0)
        if incremental_acc_matrix.shape[0] < display_rows:
            pad = torch.full(
                (display_rows - incremental_acc_matrix.shape[0], incremental_acc_matrix.shape[1]),
                float("nan"),
                device=self.device,
            )
            pad[:, 0] = 0
            incremental_acc_matrix = torch.cat((incremental_acc_matrix, pad), dim=0)
        total_matrix = torch.cat((history_acc_matrix, incremental_acc_matrix), dim=1)

        if end_flag:
            msg = f"\n[*][Session={session}, Num_Test_Class={session_class}]\nThe final class acc matrix:"
        else:
            msg = f"\n[Session={session}, Epoch={epoch}, Num_Test_Class={session_class}]\nThe total class acc matrix:"
        self.log(msg)
        for row in total_matrix:
            line = (
                " ".join(
                    [f"[{int(item):02d}]" if i == 0 else f"{item:.4f}" for i, item in enumerate(row[: self.args.per_class + 1])]
                )
                + " | "
                + " ".join(
                    [f"[{int(item):02d}]" if i == 0 else f"{item:.4f}" for i, item in enumerate(row[self.args.per_class + 1 :])]
                )
            )
            self.log(line)

        final_msg = f"The final mean acc: {round(float(mean_acc), 4)}" if end_flag else f"The mean acc: {round(float(mean_acc), 4)}"
        self.log(final_msg)

        if end_flag:
            self.acc_history.append(round(float(mean_acc), 4))
            forget_history = []
            for j in range(session + 1):
                if j == 0:
                    forget_history.append(round(torch.mean(acc_class_list[: self.args.base_class]).item(), 4))
                else:
                    start = self.args.base_class + self.args.per_class * (j - 1)
                    end = self.args.base_class + self.args.per_class * j
                    forget_history.append(round(torch.mean(acc_class_list[start:end]).item(), 4))
            self.forget_history.append(forget_history)

            if session == (self.args.session - 1) and len(self.forget_history) > 1:
                last = len(self.forget_history) - 1
                forget_values = []
                for idx in range(last):
                    if idx < len(self.forget_history[idx]) and idx < len(self.forget_history[last]):
                        forget_values.append(round(self.forget_history[idx][idx] - self.forget_history[last][idx], 4))
                forget_avg = sum(forget_values) / max(1, len(forget_values))
                self.log(f"Average forget: {round(forget_avg, 4)}")
                self.log(f"Forget for every session: {forget_values}")
                self.log(f"Last acc: {round(self.acc_history[-1], 4)}")
                self.log(f"Average acc: {round(torch.mean(torch.tensor(self.acc_history)).item(), 4)}")
                self.log(f"Acc for every session: {self.acc_history}")

        return float(mean_acc)
