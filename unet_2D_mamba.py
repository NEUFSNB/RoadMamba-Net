import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.ops import DeformConv2d
# from .mamba_sys import VSSBlock
from code.networks.mamba_sys import VSSBlock
import math
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from timm.models.swin_transformer import SwinTransformerBlock
from torch_geometric.nn import GCNConv
class StripConv(nn.Module):
    """条带卷积模块，增强对道路等条状特征的敏感性"""
    def __init__(self, channels, kernel_size=21):
        super().__init__()
        # 水平条带卷积
        self.h_conv = nn.Conv2d(channels, channels, (1, kernel_size),
                                padding=(0, kernel_size//2), groups=channels, bias=False)
        # 垂直条带卷积
        self.v_conv = nn.Conv2d(channels, channels, (kernel_size, 1),
                                padding=(kernel_size//2, 0), groups=channels, bias=False)
        # 点卷积融合特征
        self.point_conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        # 水平特征提取
        h_feat = self.h_conv(x)
        # 垂直特征提取
        v_feat = self.v_conv(x)
        # 特征融合
        fused = h_feat + v_feat
        # 点卷积增强
        out = self.point_conv(fused)
        out = self.norm(out)
        out = self.act(out)
        return out


class DeformableStripConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=15, direction='horizontal', groups=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.direction = direction

        # 主卷积层
        if direction == 'horizontal':
            self.conv = nn.Conv2d(in_channels, out_channels, (1, kernel_size),
                                  padding=(0, kernel_size // 2), groups=groups)
        else:  # vertical
            self.conv = nn.Conv2d(in_channels, out_channels, (kernel_size, 1),
                                  padding=(kernel_size // 2, 0), groups=groups)

        # 偏移量预测网络
        self.offset_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, kernel_size * 2, 3, padding=1)  # 输出H和W两个方向的偏移
        )

        # 初始化偏移量为0
        self.offset_conv[-1].weight.data.zero_()
        self.offset_conv[-1].bias.data.zero_()

    def forward(self, x):
        # 确保输入在正确设备
        device = next(self.parameters()).device
        if x.device != device:
            x = x.to(device)

        # 预测偏移量 [B, 2*K, H, W]
        offset = self.offset_conv(x)

        # 分离水平和垂直偏移
        offset_h, offset_v = torch.chunk(offset, 2, dim=1)

        # 根据卷积方向选择偏移
        if self.direction == 'horizontal':
            # 水平卷积: 主要使用水平偏移
            offset = torch.cat([offset_h, offset_v * 0.1], dim=1)  # 垂直偏移权重小
        else:
            # 垂直卷积: 主要使用垂直偏移
            offset = torch.cat([offset_h * 0.1, offset_v], dim=1)  # 水平偏移权重小

        # 采样网格
        grid = self._create_grid(x.size(), offset)

        # 可变形采样
        sampled_x = F.grid_sample(
            x,
            grid,
            align_corners=True,
            padding_mode='border',  # 使用border模式避免边缘伪影
            mode='bilinear'
        )

        # 应用条带卷积
        return self.conv(sampled_x)

    def _create_grid(self, size, offset):
        """创建可变形采样网格 (修正网格形状问题)"""
        B, C, H, W = size
        device = offset.device

        # 处理1x1特征图的情况
        if H <= 1 and W <= 1:
            return torch.zeros(B, 1, 1, 2, device=device)

        # 创建基础网格
        rows = torch.arange(H, device=device).float()
        cols = torch.arange(W, device=device).float()

        # 创建网格并归一化到[-1, 1]
        y_grid, x_grid = torch.meshgrid(rows, cols, indexing='ij')
        x_grid = 2.0 * x_grid / (W - 1) - 1.0
        y_grid = 2.0 * y_grid / (H - 1) - 1.0

        # 重塑偏移量 [B, 2, K, H, W]
        offset = offset.view(B, 2, self.kernel_size, H, W)

        # 选择中心位置的偏移 (K//2)
        center_idx = self.kernel_size // 2
        x_offset = offset[:, 0, center_idx, :, :]  # [B, H, W]
        y_offset = offset[:, 1, center_idx, :, :]  # [B, H, W]

        # 根据方向应用缩放
        if self.direction == 'horizontal':
            x_grid = x_grid + x_offset * 0.1
            y_grid = y_grid + y_offset * 0.02
        else:  # vertical
            x_grid = x_grid + x_offset * 0.02
            y_grid = y_grid + y_offset * 0.1

        # 组合网格 [B, H, W, 2]
        grid = torch.stack([x_grid, y_grid], dim=-1)

        return grid

class CBAM(nn.Module):
    """Convolutional Block Attention Module"""

    def __init__(self, channels, reduction_ratio=16):
        super().__init__()
        # 通道注意力
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction_ratio, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction_ratio, channels, 1),
            nn.Sigmoid()
        )

        # 空间注意力
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力分支
        channel_att = self.channel_att(x)
        channel_out = x * channel_att

        # 空间注意力分支
        avg_out = torch.mean(channel_out, dim=1, keepdim=True)
        max_out, _ = torch.max(channel_out, dim=1, keepdim=True)
        spatial_att = self.spatial_att(torch.cat([avg_out, max_out], dim=1))
        spatial_out = channel_out * spatial_att

        return spatial_out

def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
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


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        # 利用1x1卷积下降通道数
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        # 利用3x3卷积进行特征提取
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        # 利用1x1卷积上升通道数
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)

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



class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000):
        # -----------------------------------------------------------#
        #   假设输入图像为600,600,3
        #   当我们使用resnet50的时候
        # -----------------------------------------------------------#
        self.inplanes = 64
        super(ResNet, self).__init__()
        # 600,600,3 -> 300,300,64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # 300,300,64 -> 150,150,64
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=0, ceil_mode=True)  # change
        # 150,150,64 -> 150,150,256
        self.layer1 = self._make_layer(block, 64, layers[0])
        # 150,150,256 -> 75,75,512
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        # 75,75,512 -> 38,38,1024
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        # 38,38,1024 -> 19,19,2048
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AvgPool2d(7)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        feat1 = self.relu(x)

        x = self.maxpool(feat1)
        feat2 = self.layer1(x)

        feat3 = self.layer2(feat2)
        feat4 = self.layer3(feat3)
        feat5 = self.layer4(feat4)
        return [feat1, feat2, feat3, feat4, feat5]


def resnet50(pretrained=False, **kwargs):
    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    if pretrained:
        model.load_state_dict(
            model_zoo.load_url('https://s3.amazonaws.com/pytorch/models/resnet50-19c8e357.pth', model_dir='model_data'),
            strict=False)

    del model.avgpool
    del model.fc
    return model


# class MambaBottleneck(nn.Module):
#     """Mamba瓶颈层，用于深层特征建模"""
#     def __init__(self, dim, depth=2, d_state=16, dropout=0.0):
#         super().__init__()
#         self.blocks = nn.ModuleList([
#             VSSBlock(
#                 hidden_dim=dim,
#                 drop_path=0.1,
#                 norm_layer=nn.LayerNorm,
#                 attn_drop_rate=dropout,
#                 d_state=d_state
#             ) for _ in range(depth)
#         ])
#         self.norm = nn.LayerNorm(dim)
#
#     def forward(self, x):
#         # 输入形状: (B, C, H, W)
#         B, C, H, W = x.shape
#
#         # 转换为Mamba需要的格式 (B, H, W, C)
#         x = x.permute(0, 2, 3, 1).contiguous()
#
#         for blk in self.blocks:
#             x = blk(x)
#
#         x = self.norm(x)
#
#         # 转换回标准格式 (B, C, H, W)
#         x = x.permute(0, 3, 1, 2).contiguous()
#         return x

class AdaptiveGateFusion(nn.Module):
    """
    自适应门控融合模块
    根据输入特征动态调整SA-Mamba和CBAM分支的权重
    """

    def __init__(self, channels, reduction_ratio=16):
        super().__init__()
        self.channels = channels

        # 轻量级特征分析模块，生成门控权重
        self.weight_generator = nn.Sequential(
            # 全局上下文池化
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction_ratio, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction_ratio, 2, 1),  # 输出两个分支的权重
            nn.Softmax(dim=1)  # 确保权重和为1
        )

        # 可选的通道调整层（如果两个分支通道数不同）
        self.mamba_proj = nn.Conv2d(channels, channels, 1) if channels != channels else nn.Identity()
        self.cbam_proj = nn.Conv2d(channels, channels, 1) if channels != channels else nn.Identity()

        # 融合后的增强卷积
        self.enhance_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels)
        )

    def forward(self, mamba_feat, cbam_feat):
        """
        参数:
            mamba_feat: SA-Mamba分支输出 [B, C, H, W]
            cbam_feat: CBAM分支输出 [B, C, H, W]
        返回:
            fused_feat: 融合特征 [B, C, H, W]
        """
        # 1. 通道调整（如果需要）
        mamba_feat = self.mamba_proj(mamba_feat)
        cbam_feat = self.cbam_proj(cbam_feat)

        # 2. 生成自适应门控权重
        # 使用输入特征（可以是任一分支，或两者的平均）
        context_feat = (mamba_feat + cbam_feat) / 2
        weights = self.weight_generator(context_feat)  # [B, 2, 1, 1]

        # 分离两个分支的权重
        weight_mamba = weights[:, 0:1, :, :]  # [B, 1, 1, 1]
        weight_cbam = weights[:, 1:2, :, :]  # [B, 1, 1, 1]

        # 3. 加权融合
        fused_feat = weight_mamba * mamba_feat + weight_cbam * cbam_feat

        # 4. 残差增强
        enhanced = self.enhance_conv(fused_feat)
        fused_feat = fused_feat + enhanced

        return fused_feat

class SequenceAwareMamba(nn.Module):
    """专门处理1D序列的Mamba模块"""

    def __init__(self, dim, depth=2, d_state=16, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=0.1,
                norm_layer=nn.LayerNorm,
                attn_drop_rate=dropout,
                d_state=d_state
            ) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # 输入形状: (B, L, C) - 1D序列
        for blk in self.blocks:
            # 将1D序列转换为伪2D格式 (B, L, C) -> (B, 1, L, C)
            x_2d = x.unsqueeze(1)
            x_2d = blk(x_2d)
            # 转换回1D (B, 1, L, C) -> (B, L, C)
            x = x_2d.squeeze(1)

        x = self.norm(x)
        return x


class SpatialAwareMamba(nn.Module):
    """修复版的空间感知Mamba模块"""

    def __init__(self, dim, depth=2, d_state=16, dropout=0.0):
        super().__init__()
        # 使用专门处理序列的Mamba
        self.sequence_mamba = SequenceAwareMamba(dim, depth, d_state, dropout)

    def forward(self, x):
        # 输入形状: (B, C, H, W)
        B, C, H, W = x.shape

        # 方法1: 行列分离处理（更稳定）
        row_features = []

        # 处理每一行
        for i in range(H):
            row_seq = x[:, :, i, :]  # [B, C, W]
            row_seq = row_seq.permute(0, 2, 1).contiguous()  # [B, W, C]

            # 使用序列Mamba处理
            row_seq = self.sequence_mamba(row_seq)  # [B, W, C]
            row_seq = row_seq.permute(0, 2, 1).contiguous()  # [B, C, W]
            row_features.append(row_seq)

        # 重建特征图 [B, C, H, W]
        row_reconstructed = torch.stack(row_features, dim=2)  # [B, C, H, W]

        return row_reconstructed

class SpatialAwareMamba2D(nn.Module):
    """
    行列双向扫描的 Mamba 模块
    """
    def __init__(self, dim, depth=2, d_state=16, dropout=0.0):
        super().__init__()
        # 行、列各自独立的 SequenceAwareMamba
        self.row_mamba = SequenceAwareMamba(dim, depth, d_state, dropout)
        self.col_mamba = SequenceAwareMamba(dim, depth, d_state, dropout)

        # 融合门控：轻量级 1×1 卷积 → sigmoid
        self.gate = nn.Sequential(
            nn.Conv2d(dim*2, dim, 1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        x: (B, C, H, W)
        return: (B, C, H, W)
        """
        B, C, H, W = x.shape

        # ---------- 1. 行扫描 ----------
        row_out = []
        for i in range(H):
            row = x[:, :, i, :].permute(0, 2, 1).contiguous()  # (B,W,C)
            row = self.row_mamba(row)                          # (B,W,C)
            row = row.permute(0, 2, 1).contiguous()            # (B,C,W)
            row_out.append(row)
        row_feat = torch.stack(row_out, dim=2)                 # (B,C,H,W)

        # ---------- 2. 列扫描 ----------
        col_out = []
        for j in range(W):
            col = x[:, :, :, j].permute(0, 2, 1).contiguous()  # (B,H,C)
            col = self.col_mamba(col)                          # (B,H,C)
            col = col.permute(0, 2, 1).contiguous()            # (B,C,H)
            col_out.append(col)
        col_feat = torch.stack(col_out, dim=3)                 # (B,C,H,W)

        # ---------- 3. 融合 ----------
        concat = torch.cat([row_feat, col_feat], dim=1)        # (B,2C,H,W)
        gate = self.gate(concat)                               # (B,C,H,W)
        out = gate * row_feat + (1 - gate) * col_feat          # 软选择
        return out + x                                         # 残差


class OptimizedSpatialAwareMamba2D(nn.Module):
    """
    优化版的行列双向扫描Mamba模块
    包含内存优化：梯度检查点、序列合并、更轻量的融合
    """

    def __init__(self, dim, depth=1, d_state=8, dropout=0.0, use_checkpoint=False):
        super().__init__()
        # 使用更小的配置减少内存
        self.use_checkpoint = use_checkpoint

        # 行、列共享Mamba以减少参数量和内存
        self.shared_mamba = SequenceAwareMamba(dim, depth, d_state, dropout)

        # 更轻量的融合
        self.fusion = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        # 投影层，如果需要维度调整
        self.proj = nn.Conv2d(dim, dim, 1) if dim != dim else nn.Identity()

    def _process_rows(self, x):
        """处理行序列"""
        B, C, H, W = x.shape
        row_out = []

        for i in range(H):
            row = x[:, :, i, :]  # (B, C, W)
            # 重新排列为序列
            row_seq = row.permute(0, 2, 1).contiguous()  # (B, W, C)

            # 使用checkpoint减少内存
            if self.use_checkpoint and self.training:
                row_seq = checkpoint.checkpoint(self.shared_mamba, row_seq)
            else:
                row_seq = self.shared_mamba(row_seq)

            # 恢复形状
            row_feat = row_seq.permute(0, 2, 1).contiguous()  # (B, C, W)
            row_out.append(row_feat)

        return torch.stack(row_out, dim=2)  # (B, C, H, W)

    def _process_cols(self, x):
        """处理列序列"""
        B, C, H, W = x.shape
        col_out = []

        for j in range(W):
            col = x[:, :, :, j]  # (B, C, H)
            # 重新排列为序列
            col_seq = col.permute(0, 2, 1).contiguous()  # (B, H, C)

            # 使用checkpoint减少内存
            if self.use_checkpoint and self.training:
                col_seq = checkpoint.checkpoint(self.shared_mamba, col_seq)
            else:
                col_seq = self.shared_mamba(col_seq)

            # 恢复形状
            col_feat = col_seq.permute(0, 2, 1).contiguous()  # (B, C, H)
            col_out.append(col_feat)

        return torch.stack(col_out, dim=3)  # (B, C, H, W)

    def forward(self, x):
        """
        x: (B, C, H, W)
        return: (B, C, H, W)
        """
        B, C, H, W = x.shape
        identity = x

        # ---------- 1. 行扫描 ----------
        row_feat = self._process_rows(x)

        # ---------- 2. 列扫描 ----------
        col_feat = self._process_cols(x)

        # ---------- 3. 更轻量的融合 ----------
        # 创建门控权重
        gate_row = torch.mean(row_feat, dim=1, keepdim=True)  # (B, 1, H, W)
        gate_col = torch.mean(col_feat, dim=1, keepdim=True)  # (B, 1, H, W)
        gates = torch.cat([gate_row, gate_col], dim=1)  # (B, 2, H, W)
        gate_weights = self.fusion(gates)  # (B, 1, H, W)

        # 加权融合
        out = gate_weights * row_feat + (1 - gate_weights) * col_feat

        # 残差连接
        return out + identity


class FusionGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        return x1 * self.gate(torch.cat([x1, x2], dim=1))

class RoadGCN_Simple(nn.Module):
    def __init__(self, in_channels, num_nodes=49, hidden_dim=64, num_classes=2):
        super().__init__()
        self.num_nodes = num_nodes
        self.grid_size = int(num_nodes ** 0.5)
        self.fusion_gate = FusionGate(num_classes)


        # 节点特征提取器
        self.node_extractor = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 3, padding=1),
            nn.ReLU()
        )

        # 图卷积层（使用PyG的GCNConv）
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_classes)

        # 投影层
        self.projector = nn.Conv2d(hidden_dim, num_classes, 1)

        # 创建默认图结构
        self.edge_index = self._create_grid_graph()

    def _create_grid_graph(self):
        """创建默认道路图结构"""
        grid_size = self.grid_size
        edges = []

        # 添加水平连接
        for i in range(grid_size):
            for j in range(grid_size - 1):
                idx = i * grid_size + j
                edges.append([idx, idx + 1])
                edges.append([idx + 1, idx])

        # 添加垂直连接
        for i in range(grid_size - 1):
            for j in range(grid_size):
                idx = i * grid_size + j
                edges.append([idx, idx + grid_size])
                edges.append([idx + grid_size, idx])

        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        return edge_index

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. 提取节点特征
        node_feats = self.node_extractor(x)  # [B, hidden_dim, H, W]

        # 创建采样网格
        grid_y = torch.linspace(0, H - 1, self.grid_size, device=x.device)
        grid_x = torch.linspace(0, W - 1, self.grid_size, device=x.device)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing='ij')
        grid = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1)  # [num_nodes, 2]

        # 归一化网格
        norm_grid = torch.zeros_like(grid)
        norm_grid[:, 0] = 2.0 * grid[:, 0] / max(W - 1, 1) - 1.0
        norm_grid[:, 1] = 2.0 * grid[:, 1] / max(H - 1, 1) - 1.0
        norm_grid = norm_grid.view(1, 1, self.num_nodes, 2).expand(B, -1, -1, -1)

        # 采样节点特征 [B, hidden_dim, num_nodes]
        node_features = F.grid_sample(node_feats, norm_grid, align_corners=False)
        node_features = node_features.squeeze(2).permute(0, 2, 1)  # [B, num_nodes, hidden_dim]

        # 2. 图卷积处理（支持批处理）
        edge_index = self.edge_index.to(x.device)

        # 将批处理数据视为单个大图
        batch_node_features = node_features.reshape(-1, node_features.size(-1))  # [B*num_nodes, hidden_dim]

        # 为每个图创建独立的edge_index
        edge_indices = []
        for i in range(B):
            offset = i * self.num_nodes
            edge_indices.append(edge_index + offset)
        batch_edge_index = torch.cat(edge_indices, dim=1)

        # 应用图卷积
        graph_out = F.relu(self.conv1(batch_node_features, batch_edge_index))
        graph_out = self.conv2(graph_out, batch_edge_index)  # [B*num_nodes, num_classes]

        # 重塑为 [B, num_nodes, num_classes]
        graph_out = graph_out.view(B, self.num_nodes, -1)

        # 3. 将图输出投影回特征图空间
        # 创建全图网格 [B, H, W, 2]
        y_grid, x_grid = torch.meshgrid(
            torch.arange(H, device=x.device),
            torch.arange(W, device=x.device),
            indexing='ij'
        )
        full_grid = torch.stack([x_grid, y_grid], dim=-1).float()
        full_grid = full_grid.view(1, H, W, 2).expand(B, -1, -1, -1)

        # 计算距离权重 [B, H*W, num_nodes]
        dist = torch.cdist(full_grid.view(B, H * W, 2), grid.unsqueeze(0).expand(B, -1, -1))
        weights = F.softmax(-dist * 10, dim=-1)

        # 加权投影 [B, H*W, num_classes]
        projected = torch.bmm(weights, graph_out)

        # 重塑为特征图 [B, num_classes, H, W]
        graph_map = projected.permute(0, 2, 1).view(B, -1, H, W)

        # 4. 与原始特征融合
        base_map = self.projector(node_feats)  # 使用节点特征作为基础

        # 融合: 原始特征 + 拓扑约束
        fused_map = self.fusion_gate(base_map, graph_map)
        # fused_map = base_map + graph_map

        return fused_map

class RoadTopologyModule(nn.Module):
    """道路拓扑连续性约束模块（优化批处理支持）"""

    def __init__(self, in_channels, num_nodes=49, hidden_dim=64, num_classes=2, drop_rate=0.3):
        super().__init__()
        self.num_nodes = num_nodes
        self.grid_size = int(num_nodes ** 0.5)
        self.drop_rate = drop_rate

        # 节点特征提取器
        self.node_extractor = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
            nn.Dropout2d(drop_rate)
        )

        # 图卷积层
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_classes)
        self.graph_bn = nn.BatchNorm1d(hidden_dim)

        # 投影层
        self.projector = nn.Conv2d(hidden_dim, num_classes, 1)
        self.fusion_gate = FusionGate(num_classes)

    def _create_dynamic_graph(self, features):
        """根据特征相似度和空间位置构建动态拓扑"""
        device = features.device
        num_nodes = features.size(0)

        # 计算语义相似度
        features_norm = F.normalize(features, p=2, dim=-1)
        cos_sim = torch.mm(features_norm, features_norm.t())  # [num_nodes, num_nodes]

        # 计算空间位置（基于网格索引）
        # 生成节点在网格中的坐标
        grid_coords = torch.zeros(num_nodes, 2, device=device)
        for i in range(num_nodes):
            grid_coords[i, 0] = i % self.grid_size  # x坐标
            grid_coords[i, 1] = i // self.grid_size  # y坐标

        # 计算空间距离权重（距离越近权重越大）
        spatial_dist = torch.cdist(grid_coords, grid_coords)
        max_dist = spatial_dist.max().clamp(min=1)  # 避免除以零
        spatial_weight = torch.exp(-spatial_dist / max_dist)

        # 结合语义相似度和空间距离
        combined_sim = 0.7 * cos_sim + 0.3 * spatial_weight

        # 获取每个节点的top-k最近邻
        k = min(6, num_nodes - 1)  # 确保k不超过节点数
        topk = torch.topk(combined_sim, k=k, dim=1)

        # 构建边索引
        row = torch.repeat_interleave(torch.arange(num_nodes, device=device), k)
        col = topk.indices.flatten()
        edge_index = torch.stack([row, col], dim=0)

        return edge_index

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. 提取节点特征
        node_feats = self.node_extractor(x)  # [B, hidden_dim, H, W]

        # 创建采样网格
        grid_y = torch.linspace(0, H - 1, self.grid_size, device=x.device)
        grid_x = torch.linspace(0, W - 1, self.grid_size, device=x.device)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing='ij')
        grid = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1)  # [num_nodes, 2]

        # 归一化网格
        norm_grid = torch.zeros_like(grid)
        norm_grid[:, 0] = 2.0 * grid[:, 0] / max(W - 1, 1) - 1.0
        norm_grid[:, 1] = 2.0 * grid[:, 1] / max(H - 1, 1) - 1.0
        norm_grid = norm_grid.view(1, 1, self.num_nodes, 2).expand(B, -1, -1, -1)

        # 采样节点特征 [B, hidden_dim, num_nodes]
        node_features = F.grid_sample(node_feats, norm_grid, align_corners=False)
        node_features = node_features.squeeze(2).permute(0, 2, 1)  # [B, num_nodes, hidden_dim]

        # 2. 动态图构建与图卷积处理
        batch_node_features = node_features.reshape(-1, node_features.size(-1))  # [B*num_nodes, hidden_dim]

        # 为每个样本创建动态图结构
        edge_indices = []
        for i in range(B):
            # 获取当前样本的特征
            sample_features = node_features[i]  # [num_nodes, hidden_dim]

            # 为当前样本创建动态图
            edge_index = self._create_dynamic_graph(sample_features)

            # 添加节点索引偏移
            offset = i * self.num_nodes
            edge_indices.append(edge_index + offset)

        batch_edge_index = torch.cat(edge_indices, dim=1).to(x.device)

        # 应用图卷积
        graph_out = F.relu(self.graph_bn(self.conv1(batch_node_features, batch_edge_index)))
        graph_out = F.dropout(graph_out, p=self.drop_rate, training=self.training)
        graph_out = self.conv2(graph_out, batch_edge_index)  # [B*num_nodes, num_classes]
        graph_out = F.dropout(graph_out, p=self.drop_rate / 2, training=self.training)

        # 重塑为 [B, num_nodes, num_classes]
        graph_out = graph_out.view(B, self.num_nodes, -1)

        # 3. 将图输出投影回特征图空间
        y_grid, x_grid = torch.meshgrid(
            torch.arange(H, device=x.device),
            torch.arange(W, device=x.device),
            indexing='ij'
        )
        full_grid = torch.stack([x_grid, y_grid], dim=-1).float()
        full_grid = full_grid.view(1, H, W, 2).expand(B, -1, -1, -1)

        # 计算距离权重 [B, H*W, num_nodes]
        dist = torch.cdist(full_grid.view(B, H * W, 2), grid.unsqueeze(0).expand(B, -1, -1))
        weights = F.softmax(-dist * 10, dim=-1)

        # 加权投影 [B, H*W, num_classes]
        projected = torch.bmm(weights, graph_out)

        # 重塑为特征图 [B, num_classes, H, W]
        graph_map = projected.permute(0, 2, 1).view(B, -1, H, W)

        # 4. 与原始特征融合
        base_map = self.projector(node_feats)
        fused_map = self.fusion_gate(base_map, graph_map)

        return fused_map

class unetUp(nn.Module):
    def __init__(self, in_size, out_size):
        super(unetUp, self).__init__()
        self.conv1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_size, out_size, kernel_size=3, padding=1)
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, inputs1, inputs2):
        outputs = torch.cat([inputs1, self.up(inputs2)], 1)
        # outputs = torch.cat([inputs1, temp], 1)
        outputs = self.conv1(outputs)
        outputs = self.relu(outputs)
        outputs = self.conv2(outputs)
        outputs = self.relu(outputs)
        return outputs


class GlobalContextModule(nn.Module):
    """全局上下文模块的工厂类，支持Mamba/Swin/Transformer"""

    def __init__(self, module_type, dim, depth=4, d_state=12, num_heads=8, input_resolution=(7, 7)):
        super().__init__()
        self.module_type = module_type
        self.input_resolution = input_resolution
        self.dim = dim

        if module_type == "mamba":
            self.module = OptimizedSpatialAwareMamba2D(
                dim=dim,
                depth=depth,
                d_state=d_state,
                dropout=0.1
            )
        elif module_type == "swin":
            self.blocks = nn.ModuleList()
            for i in range(depth):
                self.blocks.append(
                    SwinTransformerBlock(
                        dim=dim,
                        input_resolution=input_resolution,
                        num_heads=num_heads,
                        window_size=min(7, input_resolution[0], input_resolution[1]),
                        shift_size=0 if (i % 2 == 0) else min(3, input_resolution[0] // 2 - 1),
                        mlp_ratio=4.,
                        qkv_bias=True,
                        attn_drop=0.1,
                        drop_path=0.1,
                        norm_layer=nn.LayerNorm
                    )
                )
        elif module_type == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=num_heads,
                dim_feedforward=dim * 4,
                dropout=0.1,
                activation="gelu",
                batch_first=True
            )
            self.module = nn.TransformerEncoder(encoder_layer, num_layers=depth)
            # 添加位置编码
            self.pos_embed = nn.Parameter(torch.zeros(1, input_resolution[0] * input_resolution[1], dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        elif module_type == "none":
            # 不使用任何全局上下文模块
            self.module = None
        else:
            raise ValueError(f"Unsupported module type: {module_type}")

    def forward(self, x):
        """处理不同模块的输入输出格式转换"""
        B, C, H, W = x.shape

        if self.module_type == "none":
            return x
        # 更新输入分辨率（如果特征图尺寸变化）
        if H != self.input_resolution[0] or W != self.input_resolution[1]:
            self.input_resolution = (H, W)
            if self.module_type == "swin":
                for block in self.blocks:
                    block.input_resolution = (H, W)

        if self.module_type == "mamba":
            return self.module(x)

        # 将特征图转换为序列 (B, C, H, W) -> (B, H*W, C)
        x_seq = x.flatten(2).permute(0, 2, 1)

        if self.module_type == "swin":
            # 将序列转换为Swin需要的格式 (B, H*W, C) -> (B, H, W, C)
            x_swin = x_seq.view(B, H, W, C)
            for blk in self.blocks:
                x_swin = blk(x_swin)
            # 转换回特征图格式 (B, H, W, C) -> (B, C, H, W)
            x_out = x_swin.permute(0, 3, 1, 2)
        elif self.module_type == "transformer":
            # 添加位置编码
            x_seq = x_seq + self.pos_embed[:, :H * W, :]
            x_out = self.module(x_seq)
            # 转换回特征图格式 (B, H*W, C) -> (B, C, H, W)
            x_out = x_out.permute(0, 2, 1).view(B, C, H, W)

        return x_out

class Unet(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, backbone='resnet50', global_module_type='mamba',
                 use_cbam=True, use_strip_conv=True, use_topology=True):
        super(Unet, self).__init__()
        if backbone == 'vgg':
            self.vgg = VGG16(pretrained=pretrained)
            in_filters = [192, 384, 768, 1024]
        elif backbone == "resnet50":
            self.resnet = resnet50(pretrained=pretrained)
            in_filters = [192, 512, 1024, 3072]
        else:
            raise ValueError('Unsupported backbone - `{}`, Use vgg, resnet50.'.format(backbone))
        out_filters = [64, 128, 256, 512]

        # upsampling
        # 64,64,512
        self.up_concat4 = unetUp(in_filters[3], out_filters[3])
        # 128,128,256
        self.up_concat3 = unetUp(in_filters[2], out_filters[2])
        # 256,256,128
        self.up_concat2 = unetUp(in_filters[1], out_filters[1])
        # 512,512,64
        self.up_concat1 = unetUp(in_filters[0], out_filters[0])

        self.global_module_type = global_module_type
        if global_module_type != 'none':
            self.global_module = GlobalContextModule(
                module_type=global_module_type,
                dim=2048,  # 对应feat5的通道数
                depth=6,
                d_state=16,
                num_heads=8  # 对Transformer/Swin有效
            )

        self.use_strip_conv = use_strip_conv
        if use_strip_conv:
            self.strip_conv1_v = DeformableStripConv(64, 64, direction='vertical')
            self.strip_conv1_h = DeformableStripConv(64, 64)

            self.strip_conv2_v = DeformableStripConv(256, 256, direction='vertical')
            self.strip_conv2_h = DeformableStripConv(256, 256)

            self.strip_conv3 = StripConv(512)
            self.strip_conv4 = StripConv(1024)
            self.fusion1 = nn.Sequential(
                nn.Conv2d(128, 64, 1),  # 1x1卷积压缩通道
                nn.BatchNorm2d(64),
                nn.ReLU()
            )
            self.fusion2 = nn.Sequential(
                nn.Conv2d(512, 256, 1),  # 1x1卷积压缩通道
                nn.BatchNorm2d(256),
                nn.ReLU()
            )

        # self.cbam_mamba = nn.Sequential(
        #     nn.Conv2d(4096, 2048, kernel_size=3, padding=1)
        # )
        # mamba和CBAM是自适应的情况
        self.adaptive_fusion = AdaptiveGateFusion(channels=2048, reduction_ratio=16)
        self.use_cbam = use_cbam
        if use_cbam:
            self.cbam = CBAM(2048)

        self.use_topology = use_topology
        if use_topology:
            # 在最终输出前添加拓扑约束
            self.topology_layer = RoadTopologyModule(
                in_channels=out_filters[0],  # 对应up1的通道数
                num_classes=num_classes
            )
        if backbone == 'resnet50':
            self.up_conv = nn.Sequential(
                nn.UpsamplingBilinear2d(scale_factor=2),
                nn.Conv2d(out_filters[0], out_filters[0], kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(out_filters[0], out_filters[0], kernel_size=3, padding=1),
                nn.ReLU(),
            )
        else:
            self.up_conv = None

        self.final = nn.Conv2d(out_filters[0], num_classes, 1)

        self.backbone = backbone

    def forward(self, inputs):
        if self.backbone == "vgg":
            [feat1, feat2, feat3, feat4, feat5] = self.vgg.forward(inputs)
        elif self.backbone == "resnet50":
            [feat1, feat2, feat3, feat4, feat5] = self.resnet.forward(inputs)
            '''
            feat1 : [16, 64, 112, 112]
            feat2 : [16, 256, 56, 56]
            feat3 : [16, 512, 28, 28]
            feat4 : [16, 1024, 14, 14]
            feat5 : [16, 2048, 7, 7]
            '''
        if self.use_cbam:
            cbam_feat5 = self.cbam(feat5)

        # if self.use_mamba:
        #     feat5 = self.bottleneck(feat5)
        if hasattr(self, 'global_module'):
            feat5 = self.global_module(feat5)

        if self.use_strip_conv:
            feat1_v = self.strip_conv1_v(feat1)
            feat1_h = self.strip_conv1_h(feat1)
            feat1 = self.fusion1(torch.cat([feat1_v, feat1_h], dim=1))
            # feat2_v = self.strip_conv2_v(feat2)
            # feat2_h = self.strip_conv2_h(feat2)
            # feat2 = self.fusion2(torch.cat([feat2_v, feat2_h], dim=1))

            # feat1 = self.strip_conv1(feat1)
            # feat2 = self.strip_conv2(feat2)
            # feat3 = self.strip_conv3(feat3)
            # feat4 = self.strip_conv4(feat4)

            # CBAM与全局模块融合 (仅当两者都启用)
        # if self.use_cbam and self.global_module_type != 'none':
        #     feat5 = self.cbam_mamba(torch.cat((feat5, cbam_feat5), dim=1))
        if self.use_cbam and self.global_module_type != 'none':
            feat5 = self.adaptive_fusion(feat5, cbam_feat5)
        up4 = self.up_concat4(feat4, feat5)
        up3 = self.up_concat3(feat3, up4)
        up2 = self.up_concat2(feat2, up3)
        up1 = self.up_concat1(feat1, up2)

        if self.up_conv != None:
            up1 = self.up_conv(up1)


        if self.use_topology:
            # 原始输出用于拓扑约束
            topology_output = self.topology_layer(up1)
            # 最终输出 = 原始分割 + 拓扑约束
            final = self.final(up1) + topology_output
        else:
            final = self.final(up1)

        return final

    def freeze_backbone(self):
        if self.backbone == "vgg":
            for param in self.vgg.parameters():
                param.requires_grad = False
        elif self.backbone == "resnet50":
            for param in self.resnet.parameters():
                param.requires_grad = False

    def unfreeze_backbone(self):
        if self.backbone == "vgg":
            for param in self.vgg.parameters():
                param.requires_grad = True
        elif self.backbone == "resnet50":
            for param in self.resnet.parameters():
                param.requires_grad = True

if __name__ == "__main__":
    # check_vssm_equals_vmambadp()
    model = Unet(global_module_type='mamba').to('cuda')
    int = torch.randn(16, 3, 224, 224).cuda()
    out = model(int)
    print(out.shape)