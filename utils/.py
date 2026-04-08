import copy
import sys
import time
import numpy as np

import psutil
# from torch.nn import grad  # (patched) avoid name clash with grad tensor
from tqdm import tqdm
import os
import logging
import torch.nn.utils.prune as prune
import torch
from torch import nn, optim
import torch.nn.functional as F
from torch.optim import lr_scheduler
from torchvision import transforms
from copy import deepcopy
#from utils.train_loader import train_loader, val_loader, train_dataset, val_dataset
from utils.model import prepare_model
from utils.data import datatypes
from utils.data import loadertypes
from utils.model_para import filter_para
from utils.loss import MyLosses
from utils.evaluate import Evaluator
from torch.utils.data import DataLoader
from utils.model import backbones
from utils.data.data_manager_tiny import DataManager
from utils.adam_transform import Adam

from collections import defaultdict

from functools import reduce
from utils.model.gradient_filter import add_grad_filter

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.animation import PillowWriter


torch.set_printoptions(profile='full')

class Trainer(object):
    def __init__(self, args):
        self.args = args
        self.args.save_int8 = getattr(args, 'save_int8', True)  # 从命令行 --save_int8 控制
        self.args.int8_post_train_fuse = getattr(args, 'int8_post_train_fuse', True)
        # (v6) 训练期是否让主模型持久化结构化稀疏（更符合论文“诱导后直接用于后续训练/推理”描述）
        self.args.train_with_sparse = getattr(args, 'train_with_sparse', False)
        # (v6) 是否在应用稀疏后立刻做一次 dense vs sparse 对照验证（更侵入式，耗时）
        self.args.sparse_train_check = getattr(args, 'sparse_train_check', False)
        # 自动检测设备，避免 CUDA 错误
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[Device] Using {self.device}")
        if self.args.dataset_name == 'CIFAR100':
            prepare_data = datatypes[args.dataset_type]
            self.dataset = prepare_data(args.dataset_name, args)
        self.dataloader = loadertypes[args.loader_type]

        self.label_per_task = []
        base_class_list = list(np.array(range(args.base_class)))
        self.label_per_task.append(base_class_list)
        for task_id in range(args.tasks):
            task_list = list(np.array(range(args.per_class)) + args.per_class * task_id + args.base_class)
            self.label_per_task.append(task_list)

        model = prepare_model(self.args)
        model = model.to(self.device)
        self.model = model

        # self.criterion=loss.MSELoss
        self.criterion = MyLosses(weight=None, args=self.args).build_loss(mode=args.loss_type)

        # Define Evaluator
        self.evaluator = Evaluator(args.all_class, self.device)

        self.old_model = None

        # Resuming checkpoint
        self.best_pred = 0.0
        self.test_out = None
        self.ii = 0

        # history of prediction
        self.acc_history = []
        self.forget_history = []

        self.covar_matirx = defaultdict(dict)
        self.eigens = defaultdict(dict)
        self.transforms = defaultdict(dict)

        self.sparsed_channel_indices = defaultdict(dict)

        self.final_sparse_masks = {}  # 新增：最终固定的稀疏掩码（置零用）
        self.current_sparsity = 0.1  # 初始稀疏率
        self.final_sparsity = 0.35  # 最终稀疏率（可调）
        self.sparsity_warmup_sessions = args.session - 1  # 渐进式增加

        self.importance = defaultdict(dict)
        self.masked_covar_matrix = defaultdict(dict)
        self.layer_bits = {}  # 每一层的自适应 bit 数，由 compute_layer_bitwidths 填充

        # (patched) ensure save directory exists to avoid torch.save FileNotFoundError
        if hasattr(self.args, 'result_save_path') and self.args.result_save_path:
            os.makedirs(self.args.result_save_path, exist_ok=True)

    # 在 Trainer 类中添加
    def progressive_quantization(self, session, model):
        """
        渐进式量化：随着 session 增大，逐渐降低有效比特数，模拟量化噪声。
        注意：这里仍然是 dequantize 回 float32，不改变文件大小，只是训练时加扰动。
        """
        # 把 session 映射到 [8, 4] 比特区间（可以自己调整）
        max_bits, min_bits = 8, 4
        num_stage = max(1, self.args.session - 1)
        t = min(session, self.args.session - 1) / num_stage
        default_bitwidth = int(round(max_bits - t * (max_bits - min_bits)))


        # (paper-align) use per-layer bitwidths if available (self.layer_bits from compute_layer_bitwidths);

        # fallback to progressive schedule when a layer is not in the dict.

        layer_bits = getattr(self, "layer_bits", None) or {}

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "backbone" not in name:
                continue
            if "conv" not in name:
                continue
            if "weight" not in name:
                continue
            # choose bitwidth for this layer

            bw = int(layer_bits.get(name, default_bitwidth))

            bw = max(min_bits, min(max_bits, bw))

            levels = 2 ** bw

            w = param.data
            w_min = w.min()
            w_max = w.max()
            if w_min == w_max:
                continue  # 常数张量没必要量化
            # per-tensor 线性量化
            scale = (w_max - w_min) / (levels - 1)
            if scale == 0:
                continue
            zero_point = torch.round(-w_min / scale)
            q = torch.clamp(torch.round(w / scale + zero_point), 0, levels - 1)
            w_q = (q - zero_point) * scale
            param.data.copy_(w_q)

    # 3. 更新模型结构，删除冗余通道（修复：添加通道传播和BN处理）
    def update_model_structure(self, model):
        prev_keep_out = None
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                key = f"{name}.weight"
                keep_indices = self.sparsed_channel_indices.get(key, torch.arange(module.in_channels, device=self.device))
                if prev_keep_out is not None:
                    keep_indices = prev_keep_out  # propagation from previous out to current in
                new_in = len(keep_indices)
                module.in_channels = new_in
                module.weight.data = module.weight.data[:, keep_indices, :, :]
                # Bias per Cout, no need to slice
                keep_out = torch.arange(module.out_channels, device=self.device)  # Assume no Cout pruning
                prev_keep_out = keep_out
            elif isinstance(module, nn.BatchNorm2d):
                if prev_keep_out is not None:
                    new_features = len(prev_keep_out)
                    module.num_features = new_features
                    module.weight.data = module.weight.data[prev_keep_out]
                    module.bias.data = module.bias.data[prev_keep_out]
                    module.running_mean = module.running_mean[prev_keep_out]
                    module.running_var = module.running_var[prev_keep_out]

    def post_training_quantization_finetune(self, model, train_loader):
        """
        量化后微调：在量化后对模型进行微调，帮助恢复性能。（修复：改为QAT风格，先prepare再train，最后convert）
        """
        # 先准备QAT，而不是直接convert
        model = self.qat_preparation(model)

        # 设置优化器（假设使用 Adam）
        optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=self.args.weight_decay)

        # 设置损失函数（交叉熵损失）
        criterion = nn.CrossEntropyLoss()

        # 微调训练周期
        for epoch in range(10):  # 微调 10 个 epoch
            model.train()  # 将模型设置为训练模式

            running_loss = 0.0
            tbar = tqdm(train_loader)  # 使用训练集 DataLoader
            for i, (query_image, query_target) in enumerate(tbar):
                query_image, query_target = query_image.to(self.device), query_target.to(self.device)
                query_target = query_target.long()
                optimizer.zero_grad()  # 清除之前的梯度

                # 前向传播
                output = model(query_image)

                # 计算损失
                loss = criterion(output, query_target)
                loss.backward()  # 反向传播

                # 优化步骤
                optimizer.step()  # 更新模型参数

                # 累积损失
                running_loss += loss.item()

                # 更新进度条
                tbar.set_description(f"Epoch {epoch + 1}, Loss: {running_loss / (i + 1):.3f}")

            # 每个epoch后更新学习率
            self.scheduler.step()

            # 每 5 个 epoch 进行一次验证
            if epoch % 5 == 0:  # 每 5 个 epoch 验证一次
                self.validation(self.args.session, epoch)

        # 微调后转换到int8
        model.eval()
        model = torch.quantization.convert(model)
        # 微调后返回模型
        return model

    # 推理时利用稀疏计算（修复：计算indices和values）
    def inference_with_sparse(self, input_tensor):
        self.model.eval()
        with torch.no_grad():
            for name, module in self.model.named_modules():
                if isinstance(module, nn.Conv2d):
                    weight = module.weight.data
                    # 计算非零元素的indices和values
                    nonzero = torch.nonzero(weight)
                    if nonzero.numel() == 0:
                        continue
                    indices = nonzero.t().to(torch.long)
                    values = weight[nonzero[:,0], nonzero[:,1], nonzero[:,2], nonzero[:,3]]
                    sparse_weight = torch.sparse_coo_tensor(indices, values, weight.shape).to(self.device)
                    module.weight.data = sparse_weight.to_dense()  # Conv不支持sparse，dense化（临时，实际用自定义Conv）

            output = self.model(input_tensor)
        return output

    # 后训练微调（修复：同post_training_quantization_finetune，合并逻辑避免重复）
    def fine_tune_after_pruning(self, model, train_loader, num_epochs=5):
        return self.post_training_quantization_finetune(model, train_loader)  # 复用修复后的QAT微调

    def qat_preparation(self, model):
        """
        准备量化感知训练（QAT），包括模型融合和配置量化策略。
        """
        model.train()  # 将模型设置为训练模式

        # 融合卷积层和批归一化层（确保这些层已经存在）
        model = torch.quantization.fuse_modules(model,
                                                [['conv1', 'bn1', 'relu'], ['conv2', 'bn2', 'relu']])  # 根据模型结构调整层名

        # 配置量化感知训练的量化方案
        model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')  # 'fbgemm' 是适合 x86 系统的量化方案

        # 准备模型进行QAT
        model = torch.quantization.prepare_qat(model)  # 准备模型进行量化感知训练

        return model

    def layer_wise_quantization(self, model, session):
        """
        根据不同层的类型，应用不同的量化精度。
        对卷积层使用较低精度，对全连接层使用较高精度（这里只能使用 qint8 或 quint8）。
        """
        for name, param in model.named_parameters():
            if 'conv' in name:  # 卷积层使用较低精度
                param_tensor = param.data.detach()  # 获取参数的普通张量数据
                quantized_tensor = torch.quantize_per_tensor(param_tensor, scale=0.05, zero_point=0, dtype=torch.qint8)
                param.data.copy_(quantized_tensor.dequantize())  # 量化后去量化并赋值回参数

            elif 'fc' in name:  # 全连接层使用较高精度（使用 qint8）
                param_tensor = param.data.detach()  # 获取参数的普通张量数据
                quantized_tensor = torch.quantize_per_tensor(param_tensor, scale=0.1, zero_point=0, dtype=torch.qint8)
                param.data.copy_(quantized_tensor.dequantize())  # 量化后去量化并赋值回参数

            else:
                # 对其他层（如BN层）保持较高精度，或者不做量化
                continue


    def apply_structured_sparsity(self, model, session):
        if session <= 0 or not hasattr(self, 'sparsed_channel_indices'):
            return

        applied_layers = 0
        total_sparsity = 0.0

        for name, module in model.named_modules():
            if not isinstance(module, nn.Conv2d):
                continue

            key = f"{name}.weight"
            if key not in self.sparsed_channel_indices:
                continue

            keep_indices = self.sparsed_channel_indices[key]
            if not isinstance(keep_indices, torch.Tensor):
                continue

            weight_shape = module.weight.shape  # [Cout, Cin, kH, kW]
            in_channels = weight_shape[1]

            mask = torch.zeros(in_channels, device=module.weight.device)
            keep_indices = keep_indices.to(module.weight.device).to(torch.long)
            keep_indices = keep_indices[(keep_indices >= 0) & (keep_indices < in_channels)]
            if keep_indices.numel() == 0:
                continue

            mask[keep_indices] = 1.0
            full_mask = mask.view(1, -1, 1, 1).expand(weight_shape)  # broadcast over Cout,kH,kW

            prune.custom_from_mask(module, name='weight', mask=full_mask)
            prune.remove(module, 'weight')

            actual_sparsity = 1 - mask.sum() / in_channels
            total_sparsity += float(actual_sparsity)
            applied_layers += 1

            print(f"[Sparse Applied] {key}: kept {int(mask.sum().item())}/{in_channels} "
                  f"({float(actual_sparsity):.1%} sparsity)")

        if applied_layers > 0:
            avg_sparsity = total_sparsity / applied_layers
            print(f"[Sparse Summary] Average sparsity: {avg_sparsity:.1%} across {applied_layers} layers")

    def report_structured_sparsity(self, model, only_keys=None, topk=30):
        """打印真实稀疏效果：
        - elem_zero: 权重元素为 0 的比例
        - in0: 输入通道(沿 Cout,kH,kW 求和)整通道为 0 的比例（与你当前按 Cin 置零对齐）
        说明：如果你改成按 Cout 剪枝，把 in0 换成 out0 即可。
        """
        rows = []
        for name, module in model.named_modules():
            if not isinstance(module, nn.Conv2d):
                continue
            key = f"{name}.weight"
            if only_keys is not None and key not in only_keys:
                continue
            w = module.weight.detach()
            if w.numel() == 0:
                continue

            elem_zero = (w == 0).float().mean().item()
            # 输入通道是否整通道为 0: w[:, cin, :, :]
            in_zero = (w.abs().sum(dim=(0, 2, 3)) == 0).float().mean().item()

            rows.append((key, tuple(w.shape), elem_zero, in_zero))

        rows.sort(key=lambda x: x[3], reverse=True)
        print("\n[Structured Sparsity Report] (elem_zero, in0_channel)")
        for i, (k, shp, ez, inz) in enumerate(rows[:topk]):
            print(f"{i:02d} {k:65s} shape={str(shp):18s}  elem_zero={ez:.2%}  in0={inz:.2%}")
        if not rows:
            print("[Structured Sparsity Report] (no conv layers matched / only_keys filtered everything)")

    def eval_sparse_pair(self, session):
        """在不破坏训练主模型的前提下：对比 dense vs (deepcopy + apply sparsity) 的验证精度"""
        if not getattr(self, 'sparsed_channel_indices', None):
            print("[SparseEval] skipped: sparsed_channel_indices is empty")
            return None

        # dense
        dense_mean = self.validation(session, epoch="end_dense", model=self.model)

        # sparse copy（不会影响 self.model）
        sparse_model = copy.deepcopy(self.model)
        self.apply_structured_sparsity(sparse_model, session)

        # 打印真实稀疏落地
        only_keys = set(self.sparsed_channel_indices.keys())
        self.report_structured_sparsity(sparse_model, only_keys=only_keys, topk=20)

        sparse_mean = self.validation(session, epoch="end_sparse", model=sparse_model)
        if dense_mean is not None and sparse_mean is not None:
            print(f"[SparseEval] session={session} dense_mean={dense_mean:.4f} sparse_mean={sparse_mean:.4f} delta={sparse_mean - dense_mean:+.4f}")
        return sparse_mean

    def register_sparse_hooks(self, model):
        def sparse_hook(grad, mask):
            if mask is not None:
                return grad * mask.view(1, -1, 1, 1)
            return grad

        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                key = f"{name}.weight"
                if key in self.final_sparse_masks:
                    mask = self.final_sparse_masks[key].to(module.weight.device)
                    module.weight.register_hook(lambda grad, m=mask: sparse_hook(grad, m))


    def training(self, session, start_time=None):
        print(
            f"[DEBUG] Current session: {session}, total sessions: {self.args.session}, last session should be {self.args.session - 1}")
        if session == 0:
            session_class_last = 0
        else:
            session_class_last = self.args.base_class + self.args.per_class * (session - 1)
        session_class = self.args.base_class + self.args.per_class * session

        # ================== 准备训练数据 ==================
        if self.args.dataset_name == 'CIFAR100':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            classes = [session_class_last, session_class]
            train_dataset = self.dataset[0]
            train_dataset.getTrainData(classes)
        elif self.args.dataset_name == 'TinyImageNet':
            class_set = list(range(200))
            if session == 0:
                classes = class_set[:self.args.base_class]
            else:
                classes = class_set[session_class_last: session_class]
            train_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
            data_manager = DataManager(self.args)
            train_dataset = data_manager.get_dataset(train_transform, index=classes, train=True)

        train_loader = self.dataloader(train_dataset, self.args)

        # ================== 每个 session 的 epoch / lr ==================
        if session == 0:
            epochs = self.args.base_epochs
            lr = self.args.lr
        else:
            epochs = self.args.new_epochs
            lr = self.args.lr_new

        # ================== base session: 加载预训练模型 ==================
        if session == 0 and self.args.val:
            self.model.eval()
            para = torch.load(self.args.model_path)
            para_dict = para['state_dict']
            para_dict_re = self.structure_reorganization(para_dict)
            model_dict = self.model.state_dict()
            state_dict = {k: v for k, v in para_dict_re.items() if k in model_dict.keys()}
            model_dict.update(state_dict)
            self.model.load_state_dict(model_dict)
        else:
            # ================== 增量 session：切 backbone + 扩展 head ==================
            if session > 0:
                if session == 1:
                    self.model.eval()
                    backbone = backbones[self.args.backbone_name](
                        mode='parallel_adapters', args=self.args
                    ).to(self.device)

                    model_dict = backbone.state_dict()
                    para_dict = self.model.backbone.state_dict()
                    state_dict = {k: v for k, v in para_dict.items() if k in model_dict.keys()}
                    model_dict.update(state_dict)
                    backbone.load_state_dict(model_dict)
                    self.model.backbone = backbone

                    # 初始化 adapter：用 conv3 的中心点初始化，然后把 conv3 中心置 0
                    model_dict = self.model.state_dict()
                    for k, v in model_dict.items():
                        if 'adapter' in k:
                            k_conv3 = k.replace('adapter', 'conv')
                            model_dict[k] = model_dict[k_conv3][:, :, 1:2, 1:2].clone()
                            model_dict[k_conv3][:, :, 1:2, 1:2] = 0
                    self.model.load_state_dict(model_dict)

            # 扩展分类头
            self.model.classifier.Incremental_learning(session_class)
            self.model = self.model.to(self.device)

            # 安装梯度过滤器
            if session == 1:
                if self.args.if_gradient_filter:
                    self.register_filter(self.args.filter_install_cfgs)
            self.model.fix_backbone_adapter()

            # 先算 channel importance，为后续 SVD 的 mask 做准备
            if session > 0 and session < self.args.session:
                self.model.eval()
                self.model.zero_grad()
                self.compute_channel_importance_mask(self.model, session, train_loader)

            # (v6) 可选：把诱导到的结构化稀疏直接应用到“主训练模型”，并在后续 epoch/推理中保持
            # 这比“只在导出副本上做稀疏”更侵入式，但也更贴近论文里“诱导 -> 触发稀疏内核 -> 后续阶段持续使用”的叙述
            if getattr(self.args, 'train_with_sparse', False) and session > 0 and \
               session >= getattr(self.args, 'sparse_session', 1) and getattr(self.args, 'channel_sparsity', 0) != 0:
                dense_snapshot = None
                if getattr(self.args, 'sparse_train_check', False):
                    # 注意：deepcopy 会额外占用显存/内存；只用于做一次“应用稀疏前后”对照验证
                    dense_snapshot = deepcopy(self.model)

                print(f"[SparseTrain] Applying structured sparsity to TRAINING model (session {session})...")
                self.apply_structured_sparsity(self.model, session)

                # 稀疏后清理梯度（上面 importance 计算会产生梯度）
                try:
                    self.model.zero_grad(set_to_none=True)
                except TypeError:
                    self.model.zero_grad()

                # 可选：立刻做一次 dense vs sparse 对照验证，量化“稀疏带来的精度掉点”
                if dense_snapshot is not None:
                    dense_snapshot.eval()
                    self.model.eval()
                    acc_dense = self.validation(session,epoch = 'sparse_check_dense', end_flag=False, model=dense_snapshot)
                    acc_sparse = self.validation(session, epoch = 'sparse_check_sparse',end_flag=False, model=self.model)
                    print(f"[SparseTrainCheck] dense_mean={acc_dense:.4f}  sparse_mean={acc_sparse:.4f}  delta={acc_sparse-acc_dense:+.4f}")
                    self.model.train()

            # ================== 原论文版：SVD Adam + 普通 Adam ==================
            optim_para_svd = filter_para(self.model, self.args, lr, svd=True)
            optim_para = filter_para(self.model, self.args, lr, svd=False)
            self.normal_optimizer = torch.optim.Adam(
                optim_para, weight_decay=self.args.weight_decay
            )
            self.optimizer = Adam(
                **optim_para_svd, weight_decay=self.args.weight_decay
            )
            self.scheduler = lr_scheduler.StepLR(self.optimizer, step_size=45, gamma=0.1)

            # 这里用上一轮算好的协方差矩阵做特征变换
            self.mask_covar_matrix()
            # ★ 新增：根据 importance + 协方差，为每一层计算自适应 bit 数
            self.compute_layer_bitwidths()

            self.optimizer.get_eigens(self.masked_covar_matrix)
            self.optimizer.get_transforms()
            self.optimizer.get_sparsed_channel_indices(self.sparsed_channel_indices)

            # ================== 训练循环 ==================
            self.model.train()
            '''
            warmup_ratio = 0.3
            quant_start_epoch = max(1, int(epochs * warmup_ratio))
            '''
            for epoch in range(1, epochs + 1):
                if session > 0 :
                    self.progressive_quantization(session, self.model)

                tbar = tqdm(train_loader)
                train_loss = 0.0
                for i, sample in enumerate(tbar):
                    query_image, query_target = sample
                    query_image, query_target = query_image.to(self.device), query_target.to(self.device)

                    self.optimizer.zero_grad()
                    if session > 0:
                        loss = self._compute_loss(query_image, query_target, session_class_last)
                        loss.backward()
                        self.optimizer.step()
                    else:
                        loss = self._compute_loss_pretrain(query_image, query_target, session_class_last)
                        loss.backward()
                        self.normal_optimizer.step()

                    train_loss += loss.item()
                    tbar.set_description(
                        'Epoch: %d, Train loss: %.3f' % (epoch, train_loss / (i + 1))
                    )

                self.scheduler.step()

                if epoch % 10 == 0:
                    self.validation(session, epoch=epoch)
                    self.model.train()

        # ================== 每个 session 结束后的处理 ==================
        if session >= 0:
            self.protoSave(self.model, train_loader, session)
            self.validation(session,end_flag=True,model= self.model)
            # ===== 新增：可选稀疏对照评估（dense vs sparse copy）=====
            if getattr(self.args, 'eval_sparse', False):
                try:
                    print('[SparseEval] running dense vs sparse validation at session end...')
                    self.eval_sparse_pair(session)
                except Exception as e:
                    print('[SparseEval] failed:', repr(e))
                self.model.train()

            # ===== 新增：每个 task 训练完后：可选 PTQ 并保存 int8 模型 =====
            # 说明：这里默认只在最后一个 session 导出（避免中间频繁导出耗时/占空间）
            if self.args.save_int8 and session == (self.args.session - 1):
                import copy
                os.makedirs(self.args.result_save_path, exist_ok=True)

                try:
                    quantized_model = copy.deepcopy(self.model).to('cpu')  # deepcopy + cpu，防止影响原模型
                    quantized_model.eval()

                    # 1) 把结构化稀疏真正应用到副本上（置零）
                    self.apply_structured_sparsity(quantized_model, session)

                    # 2) 打印真实稀疏效果（看 in0 是否接近目标稀疏率）
                    self.report_structured_sparsity(
                        quantized_model,
                        only_keys=set(self.sparsed_channel_indices.keys()),
                        topk=50
                    )

                    # 3) （可选）Conv+BN(+ReLU) fuse：先用“名字列表”构造，避免 getattr/tuple 拼接错误
                    if self.args.int8_post_train_fuse:
                        name_set = set(n for n, _ in quantized_model.named_modules())
                        fuse_groups = []

                        for n in list(name_set):
                            if n.endswith('conv1'):
                                prefix = n[:-5]
                                if (prefix + 'bn1') in name_set:
                                    if (prefix + 'relu') in name_set:
                                        fuse_groups.append([prefix + 'conv1', prefix + 'bn1', prefix + 'relu'])
                                    else:
                                        fuse_groups.append([prefix + 'conv1', prefix + 'bn1'])

                            if n.endswith('conv2'):
                                prefix = n[:-5]
                                if (prefix + 'bn2') in name_set:
                                    fuse_groups.append([prefix + 'conv2', prefix + 'bn2'])

                        if fuse_groups:
                            torch.quantization.fuse_modules(quantized_model, fuse_groups, inplace=True)
                            print(f"[INT8] fused groups: {len(fuse_groups)}")
                        else:
                            print("[INT8] fuse skipped: no matching (conv/bn[/relu]) patterns found")

                    # 4) PTQ：准备/校准/转换
                    backend = getattr(self.args, "int8_backend", "fbgemm")  # x86: fbgemm, arm: qnnpack
                    try:
                        torch.backends.quantized.engine = backend
                    except Exception:
                        pass

                    quantized_model.qconfig = torch.quantization.get_default_qconfig(backend)
                    torch.quantization.prepare(quantized_model, inplace=True)

                    # calibration：用当前 task 的训练集跑 100~200 个 batch 即可
                    calib_loader = DataLoader(
                        train_dataset,
                        batch_size=self.args.batch_size,
                        shuffle=False,
                        num_workers=0,          # CPU 校准建议 0，更稳
                        pin_memory=False
                    )

                    with torch.no_grad():
                        calib_steps = getattr(self.args, "calib_steps", 200)
                        for i, (img, _) in enumerate(calib_loader):
                            if i >= calib_steps:
                                break
                            quantized_model(img.cpu())

                    int8_model = torch.quantization.convert(quantized_model, inplace=True)

                    # 5) 保存 int8 模型
                    int8_path = os.path.join(
                        self.args.result_save_path,
                        f"INT8_model_{self.args.dataset_name}_{self.args.base_class}_{self.args.per_class}_task{session}.pt"
                    )
                    torch.save(int8_model, int8_path)
                    print(f"[Quantized] INT8 model saved: {int8_path} | Size: {os.path.getsize(int8_path) / 1024 / 1024:.2f} MB")

                    # （可选）顺便保存 float32 权重，方便对比
                    float_path = os.path.join(
                        self.args.result_save_path,
                        f"model_{self.args.dataset_name}_{self.args.base_class}_{self.args.per_class}_{self.args.model_name}_task{session}.pth"
                    )
                    torch.save({'state_dict': self.model.state_dict()}, float_path)

                except Exception as e:
                    print("[INT8] export failed:", repr(e))

        if session == self.args.session - 1:
            self.model.eval()
            with torch.no_grad():
                self.afterTrain(session)

        if session >= 0 and session < self.args.session - 1:
            self.model.eval()
            with torch.no_grad():
                self.compute_covariance(train_loader, session)

    def register_filter(self, filter_install_cfgs):
        for cfg in filter_install_cfgs:
            assert 'filter_layer' in cfg.keys()
            layer_path = cfg['filter_layer'].split('.')
            target = reduce(getattr, layer_path, self.model.backbone)
            upd_layer = add_grad_filter(target, cfg)
            parent = reduce(getattr, layer_path[:-1], self.model.backbone)
            setattr(parent, layer_path[-1], upd_layer)

    def compute_channel_importance_mask(self, model, session, train_loader):
        model.zero_grad(set_to_none=True)
        param_map = dict(model.named_parameters())

        for x, y in train_loader:
            x = x.to(self.device)
            y = y.to(self.device)

            output = model.forward(x)
            loss_vec = nn.CrossEntropyLoss(reduction='none')(output / 0.1, y.long())
            loss = loss_vec.mean()
            loss.backward()

        grads = {}
        for name, param in model.named_parameters():
            if 'weight' not in name:
                continue
            if 'conv' not in name:
                continue

            conv_weight_name = name.replace('adapter', 'conv')  # key: xxx.conv.weight
            g = param.grad.detach() if param.grad is not None else torch.zeros_like(param.data)

            conv_w = param_map.get(conv_weight_name, None)

            if conv_w is not None:
                proj = g.abs() * conv_w.detach().abs()
            else:
                proj = g.abs()

            grads[conv_weight_name] = grads.get(conv_weight_name, 0) + proj

        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        self.importance = grads

        # 计算渐进稀疏率并生成indices（从你的原逻辑中提取）
        for name, value in self.importance.items():
            if value.ndim == 4:
                importance_vec = value.mean(dim=(0, 2, 3))   # -> [Cin]
            elif value.ndim == 2:
                importance_vec = value.mean(dim=0)           # -> [Cin]
            else:
                importance_vec = value.reshape(-1)

            progress = session / max(1, self.args.session - 2)
            target_sparsity = self.current_sparsity + progress * (self.final_sparsity - self.current_sparsity)

            num_keep = int(importance_vec.numel() * (1 - target_sparsity))
            num_keep = max(1, min(num_keep, importance_vec.numel()))

            _, top_indices = torch.topk(importance_vec, k=num_keep)
            self.sparsed_channel_indices[name] = top_indices.detach().cpu()

            print(f"[Sparse Induction] Layer {name}: keep {num_keep}/{importance_vec.numel()} "
                  f"(sparsity {1 - num_keep / importance_vec.numel():.2%} -> target {target_sparsity:.2%})")


    def standardize(self, grad):
        if torch.all(grad==0):
            pass
        else:
            grad_shape = grad.shape
            grad = grad.view(-1)
            ret = (grad - grad.mean()) / grad.std()
            ret = ret.view(*grad_shape)
            ret = torch.tanh(ret)
            return ret

    def compute_covariance(self, train_loader, session):
        self.module_names = []

        # TODO
        if session == 0:
            for name, module in self.model.named_modules():
                if name in self.args.train_layers:
                    self.module_names.append(name)
        else:
            for name, module in self.model.named_modules():
                if name in self.args.adapter_layers:
                    self.module_names.append(name)

        handles = []
        for name in self.module_names:
            module = dict(self.model.named_modules())[name]
            handles.append(module.register_forward_hook(hook=self.compute_conv))

        for i, sample in enumerate(train_loader):
            input, target = sample
            input = input.to(self.device)
            self.model.forward(input)

        for handle in handles:
            handle.remove()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    def compute_conv(self, module, fea_in, fea_out):
        if isinstance(module, nn.Conv2d):
            kernel_size = module.kernel_size
            stride = module.stride
            padding = module.padding

            unfold = nn.Unfold(kernel_size=1, padding=0, stride=1)
            fea_in_ = unfold(torch.mean(fea_in[0], 0, True))

            fea_in_ = fea_in_.permute(0, 2, 1)
            fea_in_ = fea_in_.reshape(-1, fea_in_.shape[-1]) # [16, 512]

            module_name = next(name for name, mod in self.model.named_modules() if mod is module)

            if 'adapter' in module_name:
                module_name = module_name.replace('adapter', 'conv')
            self.update_conv(fea_in_, f'{module_name}.weight')

        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return None

    def update_conv(self, fea_in, module_name):
        covar = torch.mm(fea_in.transpose(0, 1), fea_in)
        if len(self.covar_matirx[module_name]) == 0:
            self.covar_matirx[module_name] = covar
        else:
            self.covar_matirx[module_name] = self.covar_matirx[module_name] + covar


    def mask_covar_matrix(self):
        """根据保留的通道索引，对每层协方差矩阵做子矩阵裁剪。"""
        for name, cov in self.covar_matirx.items():
            indice = self.sparsed_channel_indices.get(name, None)
            if indice is None:
                continue

            if not isinstance(indice, torch.Tensor):
                indice = torch.as_tensor(indice, dtype=torch.long)
            indice = indice.to(torch.long)

            C = cov.shape[0]
            indice = indice[(indice >= 0) & (indice < C)]
            if indice.numel() == 0:
                continue

            fea_in_mask = torch.zeros(1, C, device=cov.device)
            fea_in_mask[:, indice] = 1

            covar_matrix_mask = (fea_in_mask.t() @ fea_in_mask).bool()
            true_indices = torch.where(covar_matrix_mask)

            unique_row_indices = torch.unique(true_indices[0], sorted=True)
            unique_col_indices = torch.unique(true_indices[1], sorted=True)

            self.masked_covar_matrix[name] = cov[unique_row_indices][:, unique_col_indices]


    def compute_layer_bitwidths(self):
        """
        基于梯度重要性 + 协方差特征值谱，为每个 conv 层自适应分配 bit 数。
        越重要、越不稳定的层 → bit 越高；不太重要且稳定 → bit 可以低一些。
        """
        self.layer_bits = {}
        scores = {}

        def _safe_psd_spectrum(cov_cpu: torch.Tensor) -> torch.Tensor:
            """对称PSD矩阵的稳定谱分解：先做对称化 + nan/inf 清理 + double + 对角抖动；失败则回退到 SVD。"""
            cov = torch.nan_to_num(cov_cpu, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float64)
            if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.numel() == 0:
                return torch.zeros(0, dtype=torch.float64)
            cov = 0.5 * (cov + cov.t())  # 强制对称
            n = cov.shape[0]
            # 用 trace/n 做一个尺度，避免不同层数值差异导致 eps 不合适
            scale = (torch.trace(cov).abs() / max(1, n)).clamp(min=1.0)
            eye = torch.eye(n, dtype=cov.dtype, device=cov.device)

            # 逐步加大对角抖动，尽量让 LAPACK 收敛
            for rel_eps in (1e-10, 1e-8, 1e-6, 1e-4, 1e-3):
                try:
                    cov_j = cov + (rel_eps * scale) * eye
                    eig = torch.linalg.eigvalsh(cov_j)
                    eig = torch.real(eig)
                    eig = torch.clamp(eig, min=0.0)
                    return eig
                except Exception:
                    continue

            # 回退：SVD 的奇异值对 PSD 矩阵等价于特征值（数值更稳）
            try:
                s = torch.linalg.svdvals(cov)
                s = torch.clamp(s, min=0.0)
                return torch.sort(s).values  # 升序
            except Exception:
                # 最后兜底：只用对角线近似
                d = torch.diag(cov).clamp(min=0.0)
                return torch.sort(d).values


        # 1. 先为每个层算一个 (importance, stability) 分数
        for name, imp in self.importance.items():
            # importance: 用通道梯度绝对值的均值做一个标量
            # imp 的 shape 类似 [C_out, C_in] 或 [C_out, ...]
            importance_mean = imp.mean(dim=0).abs()
            imp_l = importance_mean.mean().item()  # 一个标量

            # stability: 用 masked 协方差矩阵的特征值能量集中度来度量
            cov = self.masked_covar_matrix.get(name, None)
            if cov is not None and cov.numel() > 0:
                # 移到 CPU，避免显存浪费
                cov_cpu = cov.detach().cpu()
                eigvals = _safe_psd_spectrum(cov_cpu)

                eigvals = torch.clamp(eigvals, min=0)  # 保证非负
                if eigvals.sum() > 0:
                    # 取最后 top-k 的能量占比，这里 k 取总数的 10%，至少为 1
                    n_eig = eigvals.numel()
                    k = max(1, int(0.1 * n_eig))
                    k = min(k, n_eig)
                    energy_topk = eigvals[-k:].sum() / eigvals.sum()
                    stab = float(energy_topk)  # 越接近 1 → 越稳定、冗余越高
                else:
                    stab = 0.0
            else:
                stab = 0.0

            scores[name] = (imp_l, stab)

        if not scores:
            # 没有可用分数，就不做自适应，后面 progressive_quantization 会用默认 bit
            return

        # 2. 归一化 importance，并组合 importance + stability 得到 Q_l
        imp_vals = [v[0] for v in scores.values()]
        imp_min, imp_max = min(imp_vals), max(imp_vals)

        # 全局允许的 bit 范围，可以用 args 传，否则默认为 [6, 8]
        max_bits = getattr(self.args, "max_bits", 8)
        min_bits = getattr(self.args, "min_bits", 6)

        for name, (imp_l, stab_l) in scores.items():
            if imp_max > imp_min:
                norm_imp = (imp_l - imp_min) / (imp_max - imp_min)
            else:
                norm_imp = 0.5  # 全一样时给个中间值

            norm_stab = max(0.0, min(1.0, stab_l))  # [0,1]

            # Q_l 越大 → 层越重要/不稳定 → bit 要高
            Q_l = 0.7 * norm_imp - 0.3 * norm_stab
            Q_l = max(0.0, min(1.0, Q_l))

            bits = int(round(min_bits + (max_bits - min_bits) * Q_l))
            bits = max(min_bits, min(max_bits, bits))
            self.layer_bits[name] = bits

    def afterTrain(self, current_task):
        if current_task == 0:
            torch.save({'state_dict': self.model.state_dict()}, os.path.join(self.args.result_save_path, f'model_{self.args.dataset_name}_{self.args.base_class}_{self.args.per_class}_{self.args.model_name}({self.args.backbone_name})_pretrained.pth'))
        torch.save({'state_dict': self.model.state_dict()}, os.path.join(self.args.result_save_path, f'model_{self.args.dataset_name}_{self.args.base_class}_{self.args.per_class}_{self.args.model_name}({self.args.backbone_name})_{current_task}.pth'))

        if current_task > 0:
            model_dict = self.model.state_dict()
            for k, v in model_dict.items():
                if 'adapter' in k:
                    k_conv3 = k.replace('adapter', 'conv')
                    model_dict[k_conv3] = model_dict[k_conv3] + F.pad(v, [1, 1, 1, 1], 'constant', 0)
                    model_dict[k] = torch.zeros_like(v)
            self.model.load_state_dict(model_dict)

    def _compute_loss_pretrain(self, imgs, target, old_class=0):
        output = self.model.forward(imgs)
        # 原始写法：reduce=False，再自己求均值
        loss_cls = nn.CrossEntropyLoss(reduce=False)(output / 0.1, target.long())
        loss_cls = torch.mean(loss_cls, dim=0)
        return loss_cls

    def _compute_loss(self, imgs, target, old_class=0):
        output = self.model.forward(imgs)
        target = target.long()
        loss_cls = nn.CrossEntropyLoss(reduce=False)(output / 0.1, target)
        loss_cls = torch.mean(loss_cls, dim=0)

        # ===== 原论文的 prototype augmentation =====
        proto_aug = []
        proto_aug_label = []
        index = list(range(old_class))
        for _ in range(self.args.batch_size):
            np.random.shuffle(index)
            temp = self.prototype[index[0]]
            proto_aug.append(temp)
            proto_aug_label.append(self.class_label[index[0]])

        # ⭐⭐ 关键：放到正确 device，并且 label 用 long() ⭐⭐
        proto_aug = torch.stack(proto_aug).float().to(self.device)
        proto_aug_label = torch.stack(proto_aug_label).long().to(self.device)

        soft_feat_aug = self.model.classifier(proto_aug, 0)
        loss_protoAug = nn.CrossEntropyLoss()(soft_feat_aug / 0.1, proto_aug_label)
        return loss_cls + 10 * loss_protoAug


    def structure_reorganization(self, para_dict):
        para_dict_re = copy.deepcopy(para_dict)
        for k, v in para_dict.items():
            if 'bn.weight' in k or 'bn1.weight' in k or 'downsample.1.weight' in k:
                if 'bn.weight' in k:
                    k_conv3 = k.replace('bn', 'conv')
                elif 'bn1.weight' in k:
                    k_conv3 = k.replace('bn1', 'conv1')
                elif 'downsample.1.weight' in k:
                    k_conv3 = k.replace('1', '0')
                k_conv3_bias = k_conv3.replace('weight', 'bias')
                k_bn_bias = k.replace('weight', 'bias')
                k_bn_mean = k.replace('weight', 'running_mean')
                k_bn_var = k.replace('weight', 'running_var')

                gamma = para_dict[k]
                beta = para_dict[k_bn_bias]
                running_mean = para_dict[k_bn_mean]
                running_var = para_dict[k_bn_var]
                eps = 1e-5
                std = (running_var + eps).sqrt()
                t = (gamma / std).reshape(-1, 1, 1, 1)
                para_dict_re[k_conv3] *= t
                para_dict_re[k_conv3_bias] = beta - running_mean * gamma / std
        return para_dict_re

    def protoSave(self, model, loader, current_task):
        features = []
        labels = []
        model.eval()
        with torch.no_grad():
            for i, (images, target) in enumerate(loader):
                feature = model.feature_extractor(images.to(self.device))
                if feature.shape[0] == self.args.batch_size:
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
        if current_task == 0:
            self.prototype = prototype
            self.class_label = class_label
        else:

            self.prototype = torch.cat((prototype, self.prototype), axis=0)
            self.class_label = torch.cat((class_label, self.class_label), axis=0)

    def validation(self, session, epoch=None, end_flag=False, model=None):
        if model is None:
            model = self.model
        model.eval()
        self.evaluator.reset()
        forget_history = []

        session_class = self.args.base_class + self.args.per_class * session
        if self.args.dataset_name == 'CIFAR100':
            classes = [0, session_class]
            test_dataset = self.dataset[1]  # [dataset_train, dataset_test]
            test_dataset.getTestData_up2now(classes)
        elif self.args.dataset_name == 'TinyImageNet':
            classe_set = list(range(200))
            test_transform = transforms.Compose([transforms.ToTensor(),
                                                 transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                                      std=[0.229, 0.224, 0.225])])
            data_manager = DataManager(self.args)
            test_dataset = data_manager.get_dataset(test_transform, index=classe_set[:session_class], train=False)
        test_loader = DataLoader(test_dataset, batch_size=self.args.batch_size, shuffle=False, num_workers=4)

        for i, sample in enumerate(test_loader):
            image, target = sample
            image, target = image.to(self.device), target.to(self.device)
            with torch.no_grad():
                output = model(image)
            pred = output.data
            target = target
            pred = torch.argmax(pred, dim=1)
            self.evaluator.add_batch(target, pred)

        acc_class_list, mean_acc = self.evaluator.Acc(session_class)
        arr = torch.full((self.args.tasks, self.args.per_class), float('nan')).to(self.device)
        arr.view(-1)[:len(acc_class_list[:self.args.base_class])] = acc_class_list[:self.args.base_class]
        history_acc_matrix = arr.view(self.args.tasks, self.args.per_class)
        history_session_id = torch.full((self.args.tasks, 1), 0).to(self.device)
        history_acc_matrix = torch.cat((history_session_id, history_acc_matrix), dim=1)
        incremental_acc_matrix = torch.full((self.args.tasks, self.args.per_class), float('nan')).to(self.device)
        remaining_elements = acc_class_list[self.args.base_class:]
        rows = len(remaining_elements) // self.args.per_class
        cols = len(remaining_elements) % self.args.per_class
        incremental_acc_matrix[:rows, :] = remaining_elements[:rows * self.args.per_class].view(rows,
                                                                                                self.args.per_class)
        if cols != 0:
            incremental_acc_matrix[rows, :cols] = remaining_elements[rows * self.args.per_class:]
        incremental_session_id = torch.arange(1, self.args.session).view(self.args.tasks, 1).to(self.device)
        incremental_acc_matrix = torch.cat((incremental_session_id, incremental_acc_matrix), dim=1)
        total_matrix = torch.cat((history_acc_matrix, incremental_acc_matrix), dim=1)
        if end_flag:
            msg = f'\n[*][Session={session}, Num_Test_Image={i * self.args.batch_size + image.data.shape[0]}]\nThe final class acc matrix:'
        else:
            msg = f'\n[Session={session}, Epoch={epoch}, Num_Test_Image={i * self.args.batch_size + image.data.shape[0]}]\nThe total class acc matrix:'
        print(msg)
        logging.info(msg)
        for row in total_matrix:
            print(' '.join([f'[{int(item):02d}]' if i == 0 else f'{item:.4f}' for i, item in
                            enumerate(row[:self.args.per_class + 1])])
                  + ' | '
                  + ' '.join([f'[{int(item):02d}]' if i == 0 else f'{item:.4f}' for i, item in
                              enumerate(row[self.args.per_class + 1:])]))
        for row in total_matrix:
            logging.info(' '.join([f'[{int(item):02d}]' if i == 0 else f'{item:.4f}' for i, item in
                                   enumerate(row[:self.args.per_class + 1])])
                         + ' | '
                         + ' '.join([f'[{int(item):02d}]' if i == 0 else f'{item:.4f}' for i, item in
                                     enumerate(row[self.args.per_class + 1:])]))

        if end_flag:
            final_msg = f'The final mean acc: {round(mean_acc.item(), 4)}'
        else:
            final_msg = f'The mean acc: {round(mean_acc.item(), 4)}'
        print(final_msg + '\n')
        logging.info(final_msg)

        if end_flag:
            self.acc_history.append(round(mean_acc.item(), 4))
            for j in range(session + 1):  # 0-11
                if j == 0:
                    forget_history.append(round(torch.mean(acc_class_list[:self.args.base_class]).item(), 4))
                else:
                    forget_history.append(round(torch.mean(acc_class_list[self.args.base_class + self.args.per_class * (
                                j - 1): self.args.base_class + self.args.per_class * j]).item(), 4))
            self.forget_history.append(
                forget_history)
            forget_list = []
            if session == (self.args.session - 1):
                # ===== (patched) robust forgetting calc =====
                # 触发 IndexError 的最常见原因：
                # - 你没有从 session=0 一路跑到最后（比如只跑了最后一个 session / 断点续训没加载历史），
                #   导致 self.forget_history 的长度 < self.args.session
                # 这里用“实际已有的 history 长度”作为基准；不够就跳过 forgetting 统计。
                last = len(self.forget_history) - 1
                if last < 1:
                    print(f"[WARN] Not enough history to compute forgetting: len(forget_history)={len(self.forget_history)}. "
                          f"Expected >=2. (Maybe you didn't run all sessions from 0?)")
                else:
                    forget_avg = 0.0
                    forget_list = []
                    # 按实际已有 session 数来算，而不是硬用 args.session
                    for ff in range(last):  # 0 .. last-1
                        if ff >= len(self.forget_history[ff]):
                            continue
                        if ff >= len(self.forget_history[last]):
                            continue
                        delta = self.forget_history[ff][ff] - self.forget_history[last][ff]
                        forget_avg += delta
                        forget_list.append(round(delta, 4))

                    denom = max(1, len(forget_list))
                    forget_avg /= denom
                print(f'Average forget: {round(forget_avg, 4)}')
                logging.info(f'\nAverage forget: {round(forget_avg, 4)}')
                print(f'Forget for every session: {forget_list}')
                logging.info(f'Forget for every session: {forget_list}')

                print(f'Last acc: {round(self.acc_history[-1], 4)}')
                logging.info(f'Last acc: {round(self.acc_history[-1], 4)}')
                print(f'Average acc: {round(torch.mean(torch.tensor(self.acc_history)).item(), 4)}')
                logging.info(f'Average acc: {round(torch.mean(torch.tensor(self.acc_history)).item(), 4)}')
                print(f'Acc for every session: {self.acc_history}')
                logging.info(f'Acc for every session: {self.acc_history}')
        # (v6) 统一返回 float，便于做 dense vs sparse 的 delta 统计
        try:
            return float(mean_acc)
        except Exception:
            return mean_acc.item() if torch.is_tensor(mean_acc) else mean_acc
