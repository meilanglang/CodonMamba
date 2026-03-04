import torch
import torch.nn as nn


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        #self.bn1 = nn.BatchNorm2d(planes)
        self.bn1 = nn.LayerNorm(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        #self.bn2 = nn.BatchNorm2d(planes)
        self.bn2 = nn.LayerNorm(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck2D(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck2D, self).__init__()
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = nn.InstanceNorm2d(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn2 = nn.InstanceNorm2d(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.InstanceNorm2d(planes * self.expansion)
        self.relu = nn.ELU()
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


def conv1d_3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv1d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1d_1x1(in_planes, out_planes, stride=1, padding=1):
    """1x1 convolution"""
    return nn.Conv1d(in_planes, out_planes, kernel_size=1, stride=stride, padding=padding, bias=False)


class BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock1D, self).__init__()
        self.conv1 = conv1d_3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv1d_3x3(planes, planes)
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck1D(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck1D, self).__init__()
        self.conv1 = conv1d_1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = conv1d_3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm1d(planes)
        self.conv3 = conv1d_1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm1d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet2D(nn.Module):
    def __init__(self, f2d_dim, block, layers, zero_init_residual=False):
        super(ResNet2D, self).__init__()
        self.inplanes = 32
        self.f2d_dim = f2d_dim

        # first section
        self.conv1 = nn.Conv2d(self.f2d_dim, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.InstanceNorm2d(32)
        self.relu = nn.ELU()
        # self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # second section
        self.layer1 = self._make_layer(block, 32, layers[0])
        self.layer2 = self._make_layer(block, self.f2d_dim, layers[1], stride=1)
        # self.layer3 = self._make_layer(block, 256, layers[2], stride=1)
        # self.layer4 = self._make_layer(block, self.f2d_dim, layers[3], stride=1)
        # self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # third section
        # self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck2D):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.InstanceNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        # x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        # x = self.layer3(x)
        # x = self.layer4(x)

        # x = self.avgpool(x)
        # x = x.view(x.size(0), -1)
        # x = self.fc(x)

        return x


class ResNet1D(nn.Module):
    def __init__(self, f2d_dim, block, layers, num_classes, zero_init_residual=False):
        super(ResNet1D, self).__init__()
        self.inplanes = 64
        self.f2d_dim = f2d_dim

        # first section
        self.conv1 = nn.Conv1d(self.f2d_dim, 64, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # second section
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=1)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=1)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=1)
        self.avgpool = nn.AdaptiveAvgPool1d((1))

        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck1D):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1d_1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm1d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x


class ResBlock1D_bs1(nn.Module):
    def __init__(
            self,
            in_planes,
            out_planes,
            stride=1,
    ):
        super(ResBlock1D_bs1, self).__init__()
        self.bn1 = nn.InstanceNorm1d(in_planes)
        self.relu1 = nn.ELU(inplace=True)
        self.conv1 = conv1d_3x3(in_planes, out_planes, stride)
        self.bn2 = nn.InstanceNorm1d(out_planes)
        self.relu2 = nn.ELU(inplace=True)
        self.conv2 = conv1d_3x3(out_planes, out_planes)

        if stride > 1 or out_planes != in_planes:
            self.downsample = nn.Sequential(
                conv1d_1x1(in_planes, out_planes, stride=stride, padding=0),
                nn.InstanceNorm1d(out_planes),
            )
        else:
            self.downsample = None

        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.bn1(x)
        out = self.relu1(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return out


class UtrResNet1D_bs1(nn.Module):
    def __init__(
            self,
            in_planes,
            main_planes,
            out_planes,
            dropout=0.2,
    ):
        super(UtrResNet1D_bs1, self).__init__()
        self.net = nn.Sequential(
            conv1d_3x3(in_planes, main_planes),
            ResBlock1D_bs1(main_planes * 1, main_planes * 1, stride=2),
            ResBlock1D_bs1(main_planes * 1, main_planes * 1, stride=1),
            ResBlock1D_bs1(main_planes * 1, main_planes * 1, stride=2),
            ResBlock1D_bs1(main_planes * 1, main_planes * 1, stride=1),
            ResBlock1D_bs1(main_planes * 1, main_planes * 1, stride=2),
            ResBlock1D_bs1(main_planes * 1, main_planes * 1, stride=1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(main_planes * 1, out_planes),
        )

        for m in self.modules():
            classname = m.__class__.__name__
            if classname.find('Linear') != -1:
                nn.init.normal_(m.weight, std=0.001)
                if isinstance(m.bias, nn.Parameter):
                    nn.init.constant_(m.bias, 0.0)
            elif classname.find('Conv') != -1:
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif classname.find('InstanceNorm') != -1:
                if m.affine:
                    nn.init.constant_(m.weight, 1.0)
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.net(x)
        return x


class ResBlock1D_layernorm(nn.Module):
    def __init__(
            self,
            in_planes,
            out_planes,
            stride=1,
    ):
        super(ResBlock1D, self).__init__()
        #self.bn1 = nn.BatchNorm1d(in_planes)
        self.bn1 = nn.LayerNorm(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = conv1d_3x3(in_planes, out_planes, stride)
        #self.bn2 = nn.BatchNorm1d(out_planes)
        self.bn2 = nn.LayerNorm(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = conv1d_3x3(out_planes, out_planes)

        if stride > 1 or out_planes != in_planes:
            self.downsample = nn.Sequential(
                conv1d_1x1(in_planes, out_planes, stride=stride, padding=0),
                nn.LayerNorm(out_planes),
            )
        else:
            self.downsample = None

        self.stride = stride

    def forward(self, x):
        #print(x.shape)
        identity = x
        out = x.permute(0, 2, 1)
        out = self.bn1(out)
        out = out.permute(0, 2, 1)

        out = self.relu1(out)
        out = self.conv1(out)

        out = out.permute(0, 2, 1)
        out = self.bn2(out)
        out = out.permute(0, 2, 1)

        out = self.relu2(out)
        out = self.conv2(out)

        #if self.downsample is not None:
        #    identity = self.downsample(x)
        # 处理下采样分支的LayerNorm
        if self.downsample is not None:
            identity = self.downsample[0](x)  # 卷积层
            identity = identity.permute(0, 2, 1)  # [B,C,L] -> [B,L,C]
            identity = self.downsample[1](identity)  # LayerNorm
            identity = identity.permute(0, 2, 1)  # [B,L,C] -> [B,C,L]

        out += identity
        out += identity
        return out


class ResBlock1D(nn.Module):
    def __init__(
            self,
            in_planes,
            out_planes,
            stride=1,
    ):
        super(ResBlock1D, self).__init__()
        self.bn1 = nn.BatchNorm1d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = conv1d_3x3(in_planes, out_planes, stride)
        self.bn2 = nn.BatchNorm1d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = conv1d_3x3(out_planes, out_planes)

        if stride > 1 or out_planes != in_planes:
            self.downsample = nn.Sequential(
                conv1d_1x1(in_planes, out_planes, stride=stride, padding=0),
                nn.BatchNorm1d(out_planes),
            )
        else:
            self.downsample = None

        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.bn1(x)
        out = self.relu1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return out


class UtrResNet1D(nn.Module):
    def __init__(
            self,
            in_planes,
            main_planes,
            out_planes,
            dropout=0.2,
    ):
        super(UtrResNet1D, self).__init__()
        self.net = nn.Sequential(
            conv1d_3x3(in_planes, main_planes),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=2),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=1),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=2),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=1),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=2),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(main_planes * 1, out_planes),
        )

        for m in self.modules():
            classname = m.__class__.__name__
            if classname.find('Linear') != -1:
                nn.init.normal_(m.weight, std=0.001)
                if isinstance(m.bias, nn.Parameter):
                    nn.init.constant_(m.bias, 0.0)
            elif classname.find('Conv') != -1:
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif classname.find("BatchNorm1d") != -1:
                if m.affine:
                    nn.init.constant_(m.weight, 1.0)
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.net(x)
        return x


class APAResNet1D(nn.Module):
    def __init__(
            self,
            in_planes,
            main_planes,
    ):
        super(APAResNet1D, self).__init__()
        self.net = nn.Sequential(
            conv1d_3x3(in_planes, main_planes),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=2),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=1),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=2),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=1),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=2),
            ResBlock1D(main_planes * 1, main_planes * 1, stride=1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        for m in self.modules():
            classname = m.__class__.__name__
            if classname.find("Linear") != -1:
                nn.init.normal_(m.weight, std=0.001)
                if isinstance(m.bias, nn.Parameter):
                    nn.init.constant_(m.bias, 0.0)
            elif classname.find("Conv") != -1:
                nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif classname.find("BatchNorm1d") != -1:
                if m.affine:
                    nn.init.constant_(m.weight, 1.0)
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.net(x)
        return x


class APACNN1D(nn.Module):
    def __init__(
            self,
            in_planes,
            inner_planes,
            out_planes,
            stride=1,
    ):
        super(APACNN1D, self).__init__()
        self.conv1 = nn.Conv1d(in_planes, inner_planes, kernel_size=8, stride=stride, padding=0,
                               bias=False)  # inplane:32, innerplane:96
        self.conv2 = nn.Conv1d(inner_planes, out_planes, kernel_size=6, stride=stride, padding=0,
                               bias=False)  # innerplane:96, out_planes:128
        self.maxpool = nn.MaxPool1d(2)
        self.bn1 = nn.BatchNorm1d(inner_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.bn2 = nn.BatchNorm1d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.flatten = nn.Flatten()

        for m in self.modules():
            classname = m.__class__.__name__
            if classname.find("Linear") != -1:
                nn.init.normal_(m.weight, std=0.001)
                if isinstance(m.bias, nn.Parameter):
                    nn.init.constant_(m.bias, 0.0)
            elif classname.find("Conv") != -1:
                nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif classname.find("BatchNorm1d") != -1:
                if m.affine:
                    nn.init.constant_(m.weight, 1.0)
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.maxpool(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.flatten(out)
        return out
