import torch
import torch.nn as nn


__all__ = ["ResNet", "resnet18_cbam1", "resnet18_cbam1_512", "resnet34_cbam"]


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=True,
    )


def conv1x1(in_planes, out_planes, stride=1, bias=True):
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=1,
        stride=stride,
        bias=bias,
    )


class conv_block(nn.Module):
    def __init__(self, in_planes, planes, mode, stride=1):
        super().__init__()
        self.conv = conv3x3(in_planes, planes, stride)
        self.mode = mode
        self.add = nn.quantized.FloatFunctional()
        if mode == "parallel_adapters":
            self.adapter = conv1x1(in_planes, planes, stride=stride, bias=False)

    def forward(self, x):
        y = self.conv(x)
        if self.mode == "parallel_adapters":
            y = self.add.add(y, self.adapter(x))
        return y


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, mode, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv_block(inplanes, planes, mode, stride)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv_block(planes, planes, mode)
        self.downsample = downsample
        self.stride = stride
        self.mode = mode
        self.skip_add = nn.quantized.FloatFunctional()

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.skip_add.add(out, residual)
        out = self.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=100, mode="normal", args=None, stage_channels=None):
        super().__init__()
        del num_classes  # unused but kept for compatibility
        self.args = args
        self.mode = mode
        self.inplanes = 64
        self.stage_channels = stage_channels or [64, 128, 128, 256]
        self.normal_mode = "normal"
        self.active_mode = "parallel_adapters" if mode == "parallel_adapters" else "normal"

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()

        self.layer1 = self._make_layer(block, self.stage_channels[0], layers[0], stride=1, mode=self.normal_mode)
        self.layer2 = self._make_layer(block, self.stage_channels[1], layers[1], stride=2, mode=self.normal_mode)
        self.layer3 = self._make_layer(block, self.stage_channels[2], layers[2], stride=2, mode=self.normal_mode)
        self.layer4 = self._make_layer(block, self.stage_channels[3], layers[3], stride=2, mode=self.active_mode)

        self.feature = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = self.stage_channels[3]

        self._reset_parameters()

    def _make_layer(self, block, planes, blocks, stride=1, mode="normal"):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride=stride, bias=True)
            )

        layers = [block(self.inplanes, planes, "normal", stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, mode))

        return nn.Sequential(*layers)

    def _reset_parameters(self):
        if self.mode == "parallel_adapters":
            for module in self.modules():
                if isinstance(module, nn.Conv2d):
                    module.weight.data.zero_()
                    if module.bias is not None:
                        module.bias.data.zero_()
        else:
            for module in self.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                    if module.bias is not None:
                        module.bias.data.zero_()

    def switch(self, mode="normal"):
        for _, module in self.named_modules():
            if hasattr(module, "mode"):
                module.mode = mode

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.feature(x)
        x = torch.flatten(x, 1)
        return x


def resnet18_cbam1(pretrained=False, **kwargs):
    if pretrained:
        raise NotImplementedError(
            "resnet18_no1 is a custom no-BN backbone and does not support torchvision pretrained weights."
        )
    return ResNet(BasicBlock, [2, 2, 2, 2], stage_channels=[64, 128, 128, 256], **kwargs)


def resnet18_cbam1_512(pretrained=False, **kwargs):
    if pretrained:
        raise NotImplementedError(
            "resnet18_no1_512 is a custom no-BN backbone and does not support torchvision pretrained weights."
        )
    return ResNet(BasicBlock, [2, 2, 2, 2], stage_channels=[64, 128, 256, 512], **kwargs)


def resnet34_cbam(pretrained=False, **kwargs):
    if pretrained:
        raise NotImplementedError(
            "resnet18_no1 is a custom no-BN backbone and does not support torchvision pretrained weights."
        )
    return ResNet(BasicBlock, [3, 4, 6, 3], **kwargs)
