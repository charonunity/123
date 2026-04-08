# data_loader.py
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

# 定义数据预处理操作（数据增强和归一化）
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),   # 随机水平翻转
    transforms.ToTensor(),               # 转换为Tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 归一化
])

# 指定数据集所在的路径
data_root = 'E:/BIG/postgraduate/demo/Ours/Data/CIFAR100/cifar-100-python'

# 加载CIFAR-100训练数据集
train_dataset = datasets.CIFAR100(root=data_root, train=True, download=False, transform=transform)

# 创建数据加载器（DataLoader），每次加载64个样本
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4)

# 如果有验证集，也可以定义验证集加载器
val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_dataset = datasets.CIFAR100(root=data_root, train=False, download=False, transform=val_transform)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4)

# 如果需要可以将train_loader和val_loader返回
