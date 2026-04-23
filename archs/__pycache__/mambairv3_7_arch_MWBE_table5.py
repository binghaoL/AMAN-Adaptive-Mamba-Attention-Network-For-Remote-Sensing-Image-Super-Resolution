import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.archs.arch_util import to_2tuple, trunc_normal_
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
from basicsr.utils.registry import ARCH_REGISTRY
from einops import rearrange, repeat


def index_reverse(index):
    index_r = torch.zeros_like(index)
    ind = torch.arange(0, index.shape[-1]).to(index.device)
    for i in range(index.shape[0]):
        index_r[i, index[i, :]] = ind
    return index_r


def semantic_neighbor(x, index):
    dim = index.dim()
    assert x.shape[:dim] == index.shape, "x ({:}) and index ({:}) shape incompatible".format(x.shape, index.shape)

    for _ in range(x.dim() - index.dim()):
        index = index.unsqueeze(-1)
    index = index.expand(x.shape)

    shuffled_x = torch.gather(x, dim=dim - 1, index=index)
    return shuffled_x


class dwconv(nn.Module):
    def __init__(self, hidden_features, kernel_size=5):
        super(dwconv, self).__init__()
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_features, hidden_features, kernel_size=kernel_size, stride=1,
                      padding=(kernel_size - 1) // 2, dilation=1,
                      groups=hidden_features), nn.GELU())
        self.hidden_features = hidden_features

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.hidden_features, x_size[0], x_size[1]).contiguous()  # b Ph*Pw c
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x


class ConvFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, kernel_size=5, act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.dwconv = dwconv(hidden_features=hidden_features, kernel_size=kernel_size)
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x, x_size):
        x = self.fc1(x)
        x = self.act(x)
        x = x + self.dwconv(x, x_size)
        x = self.fc2(x)
        return x


class Gate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=2, groups=dim)  # DW Conv

    def forward(self, x, H, W):
        x1, x2 = x.chunk(2, dim=-1)
        B, N, C = x.shape
        x2 = self.conv(self.norm(x2).transpose(1, 2).contiguous().view(B, C // 2, H, W)).flatten(2).transpose(-1, -2).contiguous()
        return x1 * x2


class GatedMLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.sg = Gate(hidden_features // 2)
        self.fc2 = nn.Linear(hidden_features // 2, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, x_size):
        """
        Input: x: (B, H*W, C), H, W
        Output: x: (B, H*W, C)
        """
        H, W = x_size
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)

        x = self.sg(x, H, W)
        x = self.drop(x)

        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (b, h, w, c)
        window_size (int): window size

    Returns:
        windows: (num_windows*b, window_size, window_size, c)
    """
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)
    return windows


def window_reverse(windows, window_size, h, w):
    """
    Args:
        windows: (num_windows*b, window_size, window_size, c)
        window_size (int): Window size
        h (int): Height of image
        w (int): Width of image

    Returns:
        x: (b, h, w, c)
    """
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x


class WindowAttention(nn.Module):
    r"""
    Shifted Window-based Multi-head Self-Attention

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        self.qkv_bias = qkv_bias
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        self.proj = nn.Linear(dim, dim)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qkv, rpi, mask=None):
        r"""
        Args:
            qkv: Input query, key, and value tokens with shape of (num_windows*b, n, c*3)
            rpi: Relative position index
            mask (0/-inf):  Mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        b_, n, c3 = qkv.shape
        c = c3 // 3
        qkv = qkv.reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[rpi.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.window_size}, num_heads={self.num_heads}, qkv_bias={self.qkv_bias}'


class ASSM(nn.Module):
    def __init__(self, dim, d_state, input_resolution, num_tokens=64, inner_rank=128, mlp_ratio=2., enable_dynamic_prompt=True):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_tokens = num_tokens
        self.enable_dynamic_prompt = enable_dynamic_prompt
        self.inner_rank = inner_rank

        # Mamba params
        self.expand = mlp_ratio
        hidden = int(self.dim * self.expand)
        self.d_state = d_state #状态空间的维度（Mamba 的隐藏状态大小）。
        self.selectiveScan = Selective_Scan(d_model=hidden, d_state=self.d_state, expand=1) #Mamba 的核心算子，捕捉长程依赖。
        self.out_norm = nn.LayerNorm(hidden)
        self.act = nn.SiLU() #AGTSR用的方法
        self.out_proj = nn.Linear(hidden, dim, bias=True) #线性映射回原始维度。

        self.in_proj = nn.Sequential(
            nn.Conv2d(self.dim, hidden, 1, 1, 0),
        ) #用 1×1 卷积把输入通道投影到 hidden 维度。

        self.CPE = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden),
        ) #卷积位置编码（深度可分离卷积），引入空间位置信息。

        self.embeddingB = nn.Embedding(self.num_tokens, self.inner_rank)  # [64,32] [32, 48] = [64,48] 定义 embeddingB，大小 [num_tokens, inner_rank]，作为 token 字典。
        self.embeddingB.weight.data.uniform_(-1 / self.num_tokens, 1 / self.num_tokens) #初始化权重为均匀分布。

        self.route = nn.Sequential(
            nn.Linear(self.dim, self.dim // 3),# 降维
            nn.GELU(),
            nn.Linear(self.dim // 3, self.num_tokens),# 映射到 token 数量,num_tokens为64
            nn.LogSoftmax(dim=-1)# 输出概率分布
        ) #路由网络，把输入特征映射到 token 分布。

        # 条件初始化动态 Prompt 权重调制机制
        if self.enable_dynamic_prompt:
            # 轻量化的动态权重生成器（参数增加很少）
            self.dynamic_weight_gen = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),  # 全局平均池化，无参数
                nn.Conv2d(self.dim, self.num_tokens // 4, 1),  # 只有 dim * num_tokens//4 个参数
                nn.ReLU(),
                nn.Conv2d(self.num_tokens // 4, self.num_tokens, 1),  # num_tokens//4 * num_tokens 个参数
                nn.Sigmoid()  # 输出 [0,1] 的权重
            )

            # 遥感图像特征感知器（利用遥感图像的光谱特性）
            # 确保 groups 能够整除 dim，找到最大的公约数（最多分成 dim//4 组）
            def find_largest_divisor(n, max_val):
                for i in range(min(max_val, n), 0, -1):
                    if n % i == 0:
                        return i
                return 1

            spectral_groups = find_largest_divisor(self.dim, self.dim // 4)  # 最多分成 dim//4 组
            spectral_hidden = max(self.dim // 4, 1)

            self.spectral_attention = nn.Sequential(
                nn.Conv2d(self.dim, spectral_hidden, 1, groups=spectral_groups),  # 深度可分离，参数少
                nn.ReLU(),
                nn.Conv2d(spectral_hidden, 1, 1),  # 生成光谱重要性权重
                nn.Sigmoid()
            )
        else:
            self.dynamic_weight_gen = None
            self.spectral_attention = None

    def forward(self, x, x_size, token):
        B, n, C = x.shape
        H, W = x_size

        # 动态 Prompt 权重调制机制 - 条件执行
        if self.enable_dynamic_prompt and self.dynamic_weight_gen is not None:
            # 步骤1：生成图像级别的动态权重
            x_2d = x.transpose(1, 2).view(B, C, H, W)
            dynamic_weights = self.dynamic_weight_gen(x_2d).view(B, self.num_tokens)  # [B, 64]

            # 步骤2：生成光谱感知权重
            spectral_weight = self.spectral_attention(x_2d)  # [B, 1, H, W]
            spectral_weight = spectral_weight.view(B, n, 1)  # [B, HW, 1]
        else:
            # 使用固定权重
            dynamic_weights = torch.ones(B, self.num_tokens, device=x.device)
            spectral_weight = torch.ones(B, n, 1, device=x.device)

        # 步骤3：动态调制 Prompt 池
        # 原始：full_embedding = self.embeddingB.weight @ token.weight
        base_embedding = self.embeddingB.weight @ token.weight  # [64, 174]

        # 动态调制：根据输入图像特性调整 Prompt 强度
        # 扩展 dynamic_weights 以匹配 batch 中每个样本
        modulated_embedding = base_embedding.unsqueeze(0) * dynamic_weights.unsqueeze(-1)  # [B, 64, 174]

        # 步骤4：路由选择（加入光谱权重）
        pred_route = self.route(x * spectral_weight)  # [B, HW, num_token]
        # 步骤5：使用 Gumbel Softmax 进行可微分的离散选择
        cls_policy = F.gumbel_softmax(pred_route, hard=True, dim=-1)  # [B, HW, num_token]

        # 步骤6：生成动态 Prompt
        # 对每个 batch 样本分别计算
        prompt_list = []
        for b_idx in range(B):
            prompt_b = torch.matmul(cls_policy[b_idx], modulated_embedding[b_idx])  # [HW, 174]
            prompt_list.append(prompt_b)
        prompt = torch.stack(prompt_list, dim=0).view(B, n, self.d_state)  # [B, HW, d_state]

        # 步骤7：基于 Prompt 选择进行语义分组
        detached_index = torch.argmax(cls_policy.detach(), dim=-1, keepdim=False).view(B, n)  # [B, HW]
        x_sort_values, x_sort_indices = torch.sort(detached_index, dim=-1, stable=False)
        x_sort_indices_reverse = index_reverse(x_sort_indices)

        x = x.permute(0, 2, 1).reshape(B, C, H, W).contiguous()
        x = self.in_proj(x)
        x = x * torch.sigmoid(self.CPE(x))
        cc = x.shape[1]
        x = x.view(B, cc, -1).contiguous().permute(0, 2, 1)  # b,n,c

        # 步骤8：基于 Prompt 选择进行语义分组
        semantic_x = semantic_neighbor(x, x_sort_indices) # SGN-unfold
        y = self.selectiveScan(semantic_x, prompt)
        y = self.out_proj(self.out_norm(y))
        x = semantic_neighbor(y, x_sort_indices_reverse) # SGN-fold

        return x


class Selective_Scan(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            expand=2.,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=4, N, inner)
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K=4, inner)
        del self.dt_projs
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=1, merge=True)  # (K=4, D, N)
        self.Ds = self.D_init(self.d_inner, copies=1, merge=True)  # (K=4, D, N)
        self.selective_scan = selective_scan_fn

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor, prompt):
        B, L, C = x.shape
        K = 1  # mambairV2 needs noly 1 scan
        xs = x.permute(0, 2, 1).view(B, 1, C, L).contiguous()  # B, 1, C ,L

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)
        #  our ASE here ---
        # 步骤6：基于 Prompt 选择进行语义分组
        Cs = Cs.float().view(B, K, -1, L) + prompt  # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)
        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        return out_y[:, 0]

    def forward(self, x: torch.Tensor, prompt, **kwargs):
        b, l, c = prompt.shape
        prompt = prompt.permute(0, 2, 1).contiguous().view(b, 1, c, l)
        y = self.forward_core(x, prompt)  # [B, L, C]
        y = y.permute(0, 2, 1).contiguous()
        return y


class AdvancedRemoteSensingBoundaryEnhancement(nn.Module):
    """
    先进遥感边界增强模块（Advanced Remote Sensing Boundary Enhancement）

    核心创新（借鉴HAT、DAT等SOTA模型，轻量级设计）：
    1. 轻量级跨窗口信息交换（Lightweight Cross-Window Exchange，from HAT思想）
    2. 高效双重注意力（Efficient Dual Attention，from DAT思想）
    3. 遥感特征增强（Remote Sensing Feature Enhancement，原创）

    针对遥感图像特点：
    - 地物边界经常跨越窗口（需要跨窗口信息交换）
    - 多光谱特征丰富（需要通道注意力）
    - 边缘和纹理重要（需要边缘保持）

    参数量：~156K per layer（控制在10%限制内）
    """
    def __init__(self, dim=180, window_size=16, reduction=8,
                 enable_cross_window=True,
                 enable_dual_attention=True,
                 enable_rs_enhancement=True,
                 enable_identity=True):
        super().__init__()

        self.dim = dim
        self.window_size = window_size
        self.reduction = reduction

        # Table 5 消融实验开关
        self.enable_cross_window = enable_cross_window
        self.enable_dual_attention = enable_dual_attention
        self.enable_rs_enhancement = enable_rs_enhancement
        self.enable_identity = enable_identity

        # ============================================================================
        # 1. 轻量级跨窗口信息交换（from HAT思想，极简实现）
        # ============================================================================
        if self.enable_cross_window:
            # 使用深度可分离卷积实现跨窗口信息交换
            self.cross_window_exchange = nn.Sequential(
                # 大核卷积捕获跨窗口信息（保持尺寸不变）
                nn.Conv2d(dim, dim, kernel_size=7, stride=1,
                         padding=3, groups=dim),  # Depthwise，7x7核，padding=3保持尺寸
                nn.GELU(),
                nn.Conv2d(dim, dim, 1),  # Pointwise
            )
        else:
            self.cross_window_exchange = None

        # ============================================================================
        # 2. 高效双重注意力（from DAT思想，轻量级实现）
        # ============================================================================
        if self.enable_dual_attention:
            # 2.1 通道注意力（Channel Attention）
            self.channel_attn = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dim, dim // reduction, 1),
                nn.GELU(),
                nn.Conv2d(dim // reduction, dim, 1),
                nn.Sigmoid()
            )

            # 2.2 空间注意力（Spatial Attention）
            self.spatial_attn = nn.Sequential(
                nn.Conv2d(dim, dim // reduction, 1),
                nn.GELU(),
                nn.Conv2d(dim // reduction, 1, 1),
                nn.Sigmoid()
            )
        else:
            self.channel_attn = None
            self.spatial_attn = None

        # ============================================================================
        # 3. 遥感特征增强（Remote Sensing Feature Enhancement，原创）
        # ============================================================================
        if self.enable_rs_enhancement:
            # 3.1 光谱特征增强（针对遥感多光谱特性）
            self.spectral_enhance = nn.Sequential(
                nn.Conv2d(dim, dim // reduction, 1),  # 降维
                nn.GELU(),
                nn.Conv2d(dim // reduction, dim, 1),  # 升维
            )

            # 3.2 边缘保持卷积（针对遥感图像边缘重要性）
            self.edge_preserve = nn.Sequential(
                nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),  # Depthwise
                nn.GELU(),
                nn.Conv2d(dim, dim, 1),  # Pointwise
            )
        else:
            self.spectral_enhance = None
            self.edge_preserve = None

        # ============================================================================
        # 4. 特征融合和输出
        # ============================================================================
        # 计算启用的分支数量
        num_branches = sum([self.enable_cross_window, self.enable_dual_attention,
                           self.enable_rs_enhancement, self.enable_identity])

        # 特征融合权重（可学习）
        if num_branches > 0:
            self.fusion_weights = nn.Parameter(torch.ones(num_branches) / num_branches)
        else:
            self.fusion_weights = None

        # 最终投影（轻量级）
        self.proj = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.GELU(),
            nn.Linear(dim // reduction, dim)
        )

        # Alpha参数（从0开始，安全初始化）
        self.alpha = nn.Parameter(torch.zeros(1))

        # 初始化
        self._init_weights()

    def _init_weights(self):
        """权重初始化"""
        # 参数使用默认初始化
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)



    def forward(self, x, x_size):
        """
        前向传播（轻量级实现）

        Args:
            x: [B, N, C]
            x_size: (H, W)

        Returns:
            enhanced_x: [B, N, C]
        """
        B, N, C = x.shape
        H, W = x_size

        # 保存输入用于残差连接
        identity = x

        # Reshape to 2D for conv operations
        x_2d = x.transpose(1, 2).contiguous().view(B, C, H, W)  # [B, C, H, W]

        # 收集启用的分支特征
        branch_features = []

        # ============================================================================
        # 分支1：轻量级跨窗口信息交换（from HAT思想）
        # ============================================================================
        if self.enable_cross_window and self.cross_window_exchange is not None:
            cross_window_out = self.cross_window_exchange(x_2d)  # [B, C, H, W]
            branch1 = cross_window_out.contiguous().view(B, C, -1).transpose(1, 2)  # [B, N, C]
            branch_features.append(branch1)

        # ============================================================================
        # 分支2：高效双重注意力（from DAT思想）
        # ============================================================================
        if self.enable_dual_attention and self.channel_attn is not None and self.spatial_attn is not None:
            # 2.1 通道注意力
            channel_attn_weight = self.channel_attn(x_2d)  # [B, C, 1, 1]
            channel_enhanced = x_2d * channel_attn_weight  # [B, C, H, W]

            # 2.2 空间注意力
            spatial_attn_weight = self.spatial_attn(channel_enhanced)  # [B, 1, H, W]
            dual_attn_out = channel_enhanced * spatial_attn_weight  # [B, C, H, W]

            # 转换回1D格式
            branch2 = dual_attn_out.contiguous().view(B, C, -1).transpose(1, 2)  # [B, N, C]
            branch_features.append(branch2)

        # ============================================================================
        # 分支3：遥感特征增强（原创）
        # ============================================================================
        if self.enable_rs_enhancement and self.spectral_enhance is not None and self.edge_preserve is not None:
            # 3.1 光谱特征增强
            spectral_enhanced = self.spectral_enhance(x_2d)  # [B, C, H, W]

            # 3.2 边缘保持
            edge_preserved = self.edge_preserve(spectral_enhanced)  # [B, C, H, W]

            # 转换回1D格式
            branch3 = edge_preserved.contiguous().view(B, C, -1).transpose(1, 2)  # [B, N, C]
            branch_features.append(branch3)

        # ============================================================================
        # 分支4：原始特征（保持稳定性）
        # ============================================================================
        if self.enable_identity:
            branch_features.append(identity)  # [B, N, C]

        # ============================================================================
        # 特征融合
        # ============================================================================
        if not branch_features:
            # 如果没有启用任何分支，直接返回输入
            return identity

        if len(branch_features) == 1:
            # 如果只有一个分支，直接使用
            fused_features = branch_features[0]
        else:
            # 多分支融合
            if self.fusion_weights is not None:
                # 归一化融合权重
                fusion_weights = torch.softmax(self.fusion_weights, dim=0)

                # 加权融合所有分支
                fused_features = sum(w * feat for w, feat in zip(fusion_weights, branch_features))
            else:
                # 平均融合
                fused_features = sum(branch_features) / len(branch_features)

        # 最终投影
        enhanced_features = self.proj(fused_features)  # [B, N, C]

        # 残差连接（Alpha从0开始，安全初始化）
        output = identity + enhanced_features * self.alpha

        return output


class AttentiveLayer(nn.Module):
    def __init__(self,
                 dim,
                 d_state,
                 input_resolution,
                 num_heads,
                 window_size,
                 shift_size,
                 inner_rank,
                 num_tokens,
                 convffn_kernel_size,
                 mlp_ratio,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 is_last=False,
                 layer_idx=0,  # 新增：层索引
                 use_boundary_enhance=False,  # 新增：是否使用边界增强
                 enable_dynamic_prompt=True,  # 新增：是否启用动态提示
                 # MWBE分支控制参数
                 mwbe_enable_cross_window=True,
                 mwbe_enable_dual_attention=True,
                 mwbe_enable_rs_enhancement=True,
                 mwbe_enable_identity=True):
        super().__init__()

        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.convffn_kernel_size = convffn_kernel_size
        self.num_tokens = num_tokens
        self.softmax = nn.Softmax(dim=-1)
        self.lrelu = nn.LeakyReLU()
        self.sigmoid = nn.Sigmoid()
        self.is_last = is_last
        self.inner_rank = inner_rank
        self.layer_idx = layer_idx
        self.use_boundary_enhance = use_boundary_enhance

        self.norm1 = norm_layer(dim) #定义四个 LayerNorm，用于不同子层的归一化（前归一化结构）
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)
        self.norm4 = norm_layer(dim)

        layer_scale = 1e-4
        self.scale1 = nn.Parameter(layer_scale * torch.ones(dim), requires_grad=True)
        self.scale2 = nn.Parameter(layer_scale * torch.ones(dim), requires_grad=True) #定义可学习的缩放参数，对残差输出进行调节，稳定训练。

        self.wqkv = nn.Linear(dim, 3 * dim, bias=qkv_bias) #一个线性层，把输入投影成 Query/Key/Value 三份。

        self.win_mhsa = WindowAttention(
            self.dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
        ) #定义基于窗口的多头自注意力模块

        self.assm = ASSM(
            self.dim,
            d_state,
            input_resolution=input_resolution,
            num_tokens=num_tokens,
            inner_rank=inner_rank,
            mlp_ratio=mlp_ratio,
            enable_dynamic_prompt=enable_dynamic_prompt
        ) #定义 Attentive State Space 模块 (ASSM)，用 Mamba 结构捕捉长程依赖。

        mlp_hidden_dim = int(dim * self.mlp_ratio)

        self.convffn1 = ConvFFN(in_features=dim, hidden_features=mlp_hidden_dim, kernel_size=convffn_kernel_size, )
        self.convffn2 = ConvFFN(in_features=dim, hidden_features=mlp_hidden_dim, kernel_size=convffn_kernel_size, ) #两个卷积前馈网络，用于在注意力和 Mamba 之后做非线性增强。

        self.embeddingA = nn.Embedding(self.inner_rank, d_state) #定义一个嵌入矩阵，作为 ASSM 的 token embedding，提供可学习的查询空间。
        self.embeddingA.weight.data.uniform_(-1 / self.inner_rank, 1 / self.inner_rank)

        # 新增：先进遥感边界增强（如果启用）
        if use_boundary_enhance:
            self.boundary_enhance = AdvancedRemoteSensingBoundaryEnhancement(
                dim=dim,
                window_size=window_size,
                reduction=8,
                enable_cross_window=mwbe_enable_cross_window,
                enable_dual_attention=mwbe_enable_dual_attention,
                enable_rs_enhancement=mwbe_enable_rs_enhancement,
                enable_identity=mwbe_enable_identity
            )

    def forward(self, x, x_size, params):
        h, w = x_size
        b, n, c = x.shape
        c3 = 3 * c

        # part1: Window-MHSA + 极简边界增强
        shortcut = x
        x = self.norm1(x)
        qkv = self.wqkv(x)
        qkv = qkv.reshape(b, h, w, c3) #归一化后投影成 qkv，并 reshape 成图像形式
        if self.shift_size > 0: #如果是奇数层，使用 shift window trick（平移窗口），并配合注意力 mask；否则不平移。
            shifted_qkv = torch.roll(qkv, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = params['attn_mask']
        else:
            shifted_qkv = qkv
            attn_mask = None
        x_windows = window_partition(shifted_qkv, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c3) #把特征划分成小窗口，每个窗口内计算注意力。
        attn_windows = self.win_mhsa(x_windows, rpi=params['rpi_sa'], mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c) #在窗口内执行多头注意力，并 reshape 回图像块。
        shifted_x = window_reverse(attn_windows, self.window_size, h, w)  # b h' w' c 把窗口特征还原成整幅图像；如果之前有 shift，这里再 shift 回去。
        if self.shift_size > 0:
            attn_x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_x = shifted_x
        x_win = attn_x.view(b, n, c) + shortcut

        # 新增：极简窗口边界增强（如果启用）
        if self.use_boundary_enhance:
            x_win = self.boundary_enhance(x_win, x_size)

        x_win = self.convffn1(self.norm2(x_win), x_size) + x_win
        x = shortcut * self.scale1 + x_win

        # part2: Attentive State Space
        shortcut = x
        x_aca = self.assm(self.norm3(x), x_size, self.embeddingA) + x
        x = x_aca + self.convffn2(self.norm4(x_aca), x_size)
        x = shortcut * self.scale2 + x #输入归一化后送入 ASSM，捕捉长程依赖；再通过 ConvFFN；加上残差与缩放，得到最终输出。

        return x


class BasicBlock(nn.Module):
    """ A basic ASSB for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        idx (int): Block index.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        num_tokens (int): Token number for each token dictionary.
        convffn_kernel_size (int): Convolutional kernel size for ConvFFN.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        boundary_enhance_layers (list, optional): List of layer indices to apply boundary enhancement. Default: [0]
    """

    def __init__(self,
                 dim,
                 d_state,
                 input_resolution,
                 idx,
                 depth,
                 num_heads,
                 window_size,
                 inner_rank,
                 num_tokens,
                 convffn_kernel_size,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 boundary_enhance_layers=None,  # 新增参数
                 enable_dynamic_prompt=True,  # 新增参数
                 # MWBE分支控制参数
                 mwbe_enable_cross_window=True,
                 mwbe_enable_dual_attention=True,
                 mwbe_enable_rs_enhancement=True,
                 mwbe_enable_identity=True):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.idx = idx

        # 默认只在第一层添加边界增强
        if boundary_enhance_layers is None:
            boundary_enhance_layers = [0]

        self.layers = nn.ModuleList()
        for i in range(depth):
            # 判断当前层是否需要边界增强
            use_boundary_enhance = i in boundary_enhance_layers

            self.layers.append(
                AttentiveLayer(
                    dim=dim,
                    d_state=d_state,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    inner_rank=inner_rank,
                    num_tokens=num_tokens,
                    convffn_kernel_size=convffn_kernel_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    is_last=i == depth - 1,
                    layer_idx=i,  # 新增
                    use_boundary_enhance=use_boundary_enhance,  # 新增
                    enable_dynamic_prompt=enable_dynamic_prompt,  # 新增
                    # MWBE分支控制参数
                    mwbe_enable_cross_window=mwbe_enable_cross_window,
                    mwbe_enable_dual_attention=mwbe_enable_dual_attention,
                    mwbe_enable_rs_enhancement=mwbe_enable_rs_enhancement,
                    mwbe_enable_identity=mwbe_enable_identity,
                )
            )

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size, params):
        b, n, c = x.shape
        for layer in self.layers:
            x = layer(x, x_size, params)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}'


class ASSB(nn.Module):
    def __init__(self,
                 dim,
                 d_state,
                 idx,
                 input_resolution,
                 depth,
                 num_heads,
                 window_size,
                 inner_rank,
                 num_tokens,
                 convffn_kernel_size,
                 mlp_ratio,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 img_size=224,
                 patch_size=4,
                 resi_connection='1conv',
                 boundary_enhance_layers=None,  # 新增参数
                 enable_dynamic_prompt=True,  # 新增参数
                 # MWBE分支控制参数
                 mwbe_enable_cross_window=True,
                 mwbe_enable_dual_attention=True,
                 mwbe_enable_rs_enhancement=True,
                 mwbe_enable_identity=True):
        super(ASSB, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth  # 添加depth属性

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None) #PatchEmbed：把 [B, C, H, W] 转换成 [B, H*W, C] 的 token 表示。

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None) #把 token [B, H*W, C] 还原成 [B, C, H, W]。

        self.residual_group = BasicBlock(
            dim=dim,
            d_state=d_state,
            input_resolution=input_resolution,
            idx=idx,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            num_tokens=num_tokens,
            inner_rank=inner_rank,
            convffn_kernel_size=convffn_kernel_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            downsample=downsample,
            use_checkpoint=use_checkpoint,
            boundary_enhance_layers=boundary_enhance_layers,  # 新增
            enable_dynamic_prompt=enable_dynamic_prompt,  # 新增
            # MWBE分支控制参数
            mwbe_enable_cross_window=mwbe_enable_cross_window,
            mwbe_enable_dual_attention=mwbe_enable_dual_attention,
            mwbe_enable_rs_enhancement=mwbe_enable_rs_enhancement,
            mwbe_enable_identity=mwbe_enable_identity,
        )

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv': #用 3 层卷积（含激活），减少参数同时保持性能。
            # to save parameters and memory
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1))

    def forward(self, x, x_size, params):
        return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size, params), x_size))) + x


class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # b Ph*Pw c
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self, input_resolution=None):
        flops = 0
        h, w = self.img_size if input_resolution is None else input_resolution
        if self.norm is not None:
            flops += h * w * self.embed_dim
        return flops


class PatchUnEmbed(nn.Module):
    r""" Image to Patch Unembedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.embed_dim, x_size[0], x_size[1])  # b Ph*Pw c
        return x

    def flops(self, input_resolution=None):
        flops = 0
        return flops


# ============================================================================
# 失败的改进记录
# ============================================================================
# 1. SSAE（频谱-空间自适应增强）- 失败
#    - 参数：588K (2.36%)
#    - 原因：设计过于复杂，两个子模块串联导致特征退化
#    - 结果：PSNR下降
#
# 2. AFC（自适应特征校准）- 失败
#    - 参数：249.7K (1.00%)
#    - 原因：虽然借鉴SENet，但可能在ASSB输出添加破坏了特征流
#    - 结果：PSNR下降0.001
#
# 失败教训：
# - 不要在主干输出添加额外模块（即使参数很少）
# - 预训练模型已经很优秀，外部添加容易破坏特征分布
# - 需要更加保守的改进策略
# ============================================================================


class Upsample(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        self.scale = scale
        self.num_feat = num_feat
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)

    def flops(self, input_resolution):
        flops = 0
        x, y = input_resolution
        if (self.scale & (self.scale - 1)) == 0:
            flops += self.num_feat * 4 * self.num_feat * 9 * x * y * int(math.log(self.scale, 2))
        else:
            flops += self.num_feat * 9 * self.num_feat * 9 * x * y
        return flops


class UpsampleOneStep(nn.Sequential):
    """UpsampleOneStep module (the difference with Upsample is that it always only has 1conv + 1pixelshuffle)
       Used in lightweight SR to save parameters.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.

    """

    def __init__(self, scale, num_feat, num_out_ch, input_resolution=None):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)

    def flops(self, input_resolution):
        flops = 0
        h, w = self.patches_resolution if input_resolution is None else input_resolution
        flops = h * w * self.num_feat * 3 * 9
        return flops
    

class RSFAM(nn.Module):
    """
    Remote-sensing Triple Frequency-Aware Modulation (R3FAM)
    -------------------------------------------------------
    三分支频率感知模块：
      1. 高频分支 (Laplacian Edge)
      2. 中频分支 (Dilated Conv)
      3. 低频分支 (AvgPool Smooth)
    + 通道调制 + 空间注意力 + 门控融合
    -------------------------------------------------------
    """

    def __init__(self, channels,
                 enable_high_freq=True,
                 enable_mid_freq=True,
                 enable_low_freq=True,
                 enable_gating=True):
        super().__init__()
        self.channels = channels

        # 消融实验开关
        self.enable_high_freq = enable_high_freq
        self.enable_mid_freq = enable_mid_freq
        self.enable_low_freq = enable_low_freq
        self.enable_gating = enable_gating

        # 固定 Laplacian 高通核
        if self.enable_high_freq:
            kernel = torch.tensor([[0, -1, 0],
                                   [-1, 4, -1],
                                   [0, -1, 0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            self.register_buffer('laplacian_kernel', kernel)
        else:
            self.laplacian_kernel = None

        # ---------------- 高频分支 ----------------
        if self.enable_high_freq:
            self.high_branch = nn.Sequential(
                nn.Conv2d(channels, channels, 1),
                nn.GELU(),
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
            )
        else:
            self.high_branch = None

        # ---------------- 中频分支 ----------------
        if self.enable_mid_freq:
            self.mid_branch = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=2, dilation=2),
                nn.GELU(),
                nn.Conv2d(channels, channels, 1)
            )
        else:
            self.mid_branch = None

        # ---------------- 低频分支 ----------------
        if self.enable_low_freq:
            self.low_branch = nn.Sequential(
                nn.AvgPool2d(3, stride=1, padding=1),
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.GELU()
            )
        else:
            self.low_branch = None

        # 计算启用的分支数量
        num_branches = sum([self.enable_high_freq, self.enable_mid_freq, self.enable_low_freq])

        # ---------------- 多尺度融合 ----------------
        if num_branches > 1:
            self.fusion = nn.Sequential(
                nn.Conv2d(channels * num_branches, channels, 1),
                nn.GELU()
            )
        else:
            self.fusion = nn.Identity()

        # ---------------- 通道注意力 ----------------
        self.channel_mod = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1),
            nn.GELU(),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )

        # ---------------- 空间注意力 ----------------
        self.spatial_att = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, 1, 3, padding=1),
            nn.Sigmoid()
        )

        # ---------------- 门控融合 ----------------
        if self.enable_gating and num_branches > 1:
            self.gate = nn.Sequential(
                nn.Conv2d(channels * num_branches, channels, 1),
                nn.Sigmoid()
            )
        else:
            self.gate = None

        # ---------------- 可学习权重 ----------------
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape

        # 收集启用的分支特征
        branch_features = []

        # 高频分支
        if self.enable_high_freq and self.high_branch is not None:
            kernel = self.laplacian_kernel.to(x.device)
            hp = F.conv2d(x, kernel.expand(C, 1, 3, 3), padding=1, groups=C)
            hp = self.high_branch(hp)
            branch_features.append(hp)

        # 中频分支
        if self.enable_mid_freq and self.mid_branch is not None:
            mp = self.mid_branch(x)
            branch_features.append(mp)

        # 低频分支
        if self.enable_low_freq and self.low_branch is not None:
            lp = self.low_branch(x)
            branch_features.append(lp)

        # 如果没有启用任何分支，直接返回输入
        if not branch_features:
            return x

        # 单分支情况
        if len(branch_features) == 1:
            fused = branch_features[0]
        else:
            # 多分支融合
            cat = torch.cat(branch_features, dim=1)
            fused = self.fusion(cat)

        # 通道注意力
        w_c = self.channel_mod(fused)
        fused = fused * w_c

        # 空间注意力
        w_s = self.spatial_att(fused)
        fused = fused * w_s

        # 门控融合（仅在启用门控且有多个分支时使用）
        if self.enable_gating and self.gate is not None and len(branch_features) > 1:
            gate_mask = self.gate(cat)
            avg_features = sum(branch_features) / len(branch_features)
            gated = fused * gate_mask + avg_features * (1 - gate_mask)
        else:
            gated = fused

        # 残差融合
        out = x + self.alpha * gated
        return out


@ARCH_REGISTRY.register()
class MambaIRv2Enhanced(nn.Module):
    def __init__(self,
                 img_size=64,
                 patch_size=1,
                 in_chans=3,
                 embed_dim=48,
                 d_state=8,
                 depths=(6, 6, 6, 6,),
                 num_heads=(4, 4, 4, 4,),
                 window_size=16,
                 inner_rank=32,
                 num_tokens=64,
                 convffn_kernel_size=5,
                 mlp_ratio=2.,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 ape=False,
                 patch_norm=True,
                 use_checkpoint=False,
                 upscale=2,
                 img_range=1.,
                 upsampler='',
                 resi_connection='1conv',
                 # 新增消融实验开关
                 enable_dynamic_prompt=True,
                 enable_rsfam=True,
                 # RSFAM分支控制开关
                 rsfam_enable_high_freq=True,
                 rsfam_enable_mid_freq=True,
                 rsfam_enable_low_freq=True,
                 rsfam_enable_gating=True,
                 # MWBE分支控制开关
                 mwbe_enable_cross_window=True,
                 mwbe_enable_dual_attention=True,
                 mwbe_enable_rs_enhancement=True,
                 mwbe_enable_identity=True,
                 **kwargs):
        super().__init__()
        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.num_feat = num_feat  # 保存num_feat属性
        self.img_range = img_range
        self.d_state = d_state  # 保存d_state属性
        self.num_tokens = num_tokens  # 保存num_tokens属性

        # 保存消融实验开关
        self.enable_dynamic_prompt = enable_dynamic_prompt
        self.enable_rsfam = enable_rsfam

        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler

        # ------------------------- 1, shallow feature extraction ------------------------- #
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # ------------------------- 2, deep feature extraction ------------------------- #
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio
        self.window_size = window_size

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # merge non-overlapping patches into image
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        # relative position index
        relative_position_index_SA = self.calculate_rpi_sa()
        self.register_buffer('relative_position_index_SA', relative_position_index_SA)

        # 新增：获取边界增强配置
        self.use_boundary_enhance = kwargs.get('use_boundary_enhance', False)
        self.boundary_enhance_layers = kwargs.get('boundary_enhance_layers', [0])  # 默认只在每个ASSB的第1层

        if self.use_boundary_enhance:
            print(f"✓ 启用极简窗口边界增强（Ultra-Lightweight）")
            print(f"  - 深度可分离卷积（参数极少）")
            print(f"  - Alpha从0开始（安全初始化）")
            print(f"  - 增强层：每个ASSB的第{self.boundary_enhance_layers}层")

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = ASSB(
                dim=embed_dim,
                d_state=d_state,
                idx=i_layer,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                inner_rank=inner_rank,
                num_tokens=num_tokens,
                convffn_kernel_size=convffn_kernel_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                img_size=img_size,
                patch_size=patch_size,
                resi_connection=resi_connection,
                boundary_enhance_layers=self.boundary_enhance_layers if self.use_boundary_enhance else None,  # 新增
                enable_dynamic_prompt=self.enable_dynamic_prompt,  # 新增
                # MWBE分支控制参数
                mwbe_enable_cross_window=mwbe_enable_cross_window,
                mwbe_enable_dual_attention=mwbe_enable_dual_attention,
                mwbe_enable_rs_enhancement=mwbe_enable_rs_enhancement,
                mwbe_enable_identity=mwbe_enable_identity,
            )
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)

        # build the last conv layer in deep feature extraction
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))
        # 条件初始化RSFAM
        if self.enable_rsfam:
            self.rsfam = RSFAM(embed_dim,
                               enable_high_freq=rsfam_enable_high_freq,
                               enable_mid_freq=rsfam_enable_mid_freq,
                               enable_low_freq=rsfam_enable_low_freq,
                               enable_gating=rsfam_enable_gating)
        else:
            self.rsfam = None

        # ------------------------- 3, high quality image reconstruction ------------------------- #
        if self.upsampler == 'pixelshuffle':
            # for classical SR
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR (to save parameters)
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch,
                                            (patches_resolution[0], patches_resolution[1]))
        elif self.upsampler == 'nearest+conv':
            # for real-world SR (less artifacts)
            assert self.upscale == 4, 'only support x4 now.'
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            # for image denoising and JPEG compression artifact reduction
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        # ------------------------- 4, 后处理已移除（公平对比）------------------------- #
        # 所有SOTA模型（SwinIR, HAT, DAT等）都没有后处理模块
        # 为了公平对比，我们移除了后处理模块
        # 创新点集中在主干内部：动态Prompt + 窗口边界增强 + 频谱-空间自适应增强

        # 保留freeze_backbone属性（用于兼容性）
        self.freeze_backbone = kwargs.get('freeze_backbone', False)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x, params):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed

        for layer in self.layers:
            x = layer(x, x_size, params)

        x = self.norm(x)  # b seq_len c
        x = self.patch_unembed(x, x_size)

        return x

    def calculate_rpi_sa(self):
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        return relative_position_index

    def calculate_mask(self, x_size):
        h, w = x_size
        img_mask = torch.zeros((1, h, w, 1))  # 1 h w 1
        h_slices = (slice(0, -self.window_size), slice(-self.window_size,
                                                       -(self.window_size // 2)), slice(-(self.window_size // 2), None))
        w_slices = (slice(0, -self.window_size), slice(-self.window_size,
                                                       -(self.window_size // 2)), slice(-(self.window_size // 2), None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # nw, window_size, window_size, 1
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    def forward(self, x):
        # padding
        h_ori, w_ori = x.size()[-2], x.size()[-1]
        mod = self.window_size
        h_pad = ((h_ori + mod - 1) // mod) * mod - h_ori
        w_pad = ((w_ori + mod - 1) // mod) * mod - w_ori
        h, w = h_ori + h_pad, w_ori + w_pad
        x = torch.cat([x, torch.flip(x, [2])], 2)[:, :, :h, :]
        x = torch.cat([x, torch.flip(x, [3])], 3)[:, :, :, :w]

        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        attn_mask = self.calculate_mask([h, w]).to(x.device)
        params = {'attn_mask': attn_mask, 'rpi_sa': self.relative_position_index_SA}

        if self.upsampler == 'pixelshuffle':
            # for classical SR
            if self.freeze_backbone:
                # Backbone冻结模式：不计算梯度
                with torch.no_grad():
                    x = self.conv_first(x)
                    x = self.conv_after_body(self.forward_features(x, params)) + x
                    x = self.conv_before_upsample(x)
                    output = self.conv_last(self.upsample(x))
            else:
                # 正常模式
                x = self.conv_first(x)
                x = self.conv_after_body(self.forward_features(x, params)) + x
                x = self.conv_before_upsample(x)
                x = self.conv_last(self.upsample(x))

        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR
            if self.freeze_backbone:
                with torch.no_grad():
                    x = self.conv_first(x)
                    x = self.conv_after_body(self.forward_features(x, params)) + x
                    output = self.upsample(x)
            else:
                x = self.conv_first(x)
                x = self.conv_after_body(self.forward_features(x, params)) + x
                x = self.upsample(x)

        elif self.upsampler == 'nearest+conv':
            # for real-world SR
            if self.freeze_backbone:
                with torch.no_grad():
                    x = self.conv_first(x)
                    x = self.conv_after_body(self.forward_features(x, params)) + x
                    x = self.conv_before_upsample(x)
                    x = self.lrelu(self.conv_up1(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
                    x = self.lrelu(self.conv_up2(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
                    output = self.conv_last(self.lrelu(self.conv_hr(x)))
            else:
                x = self.conv_first(x)
                x = self.conv_after_body(self.forward_features(x, params)) + x
                x = self.conv_before_upsample(x)
                x = self.lrelu(self.conv_up1(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
                x = self.lrelu(self.conv_up2(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
                x = self.conv_last(self.lrelu(self.conv_hr(x)))

        else:
            # for image denoising and JPEG compression artifact reduction
            x_first = self.conv_first(x)
            res = self.conv_after_body(self.forward_features(x_first, params)) + x_first
            # 条件使用RSFAM
            if self.enable_rsfam and self.rsfam is not None:
                res = self.rsfam(res)

            x = x + self.conv_last(res)

        x = x / self.img_range + self.mean
        x = x[..., :h_ori * self.upscale, :w_ori * self.upscale]
        return x

    def flops(self, input_resolution=None):
        """
        计算模型的FLOPs (Floating Point Operations)

        Args:
            input_resolution (tuple): 输入分辨率 (H, W)，如果为None则使用默认的img_size

        Returns:
            int: 总FLOPs数量
        """
        if input_resolution is None:
            h, w = self.img_size, self.img_size
        else:
            h, w = input_resolution

        flops = 0

        # 1. conv_first: 3 -> embed_dim, kernel_size=3
        flops += h * w * 3 * self.embed_dim * 3 * 3

        # 2. patch_embed
        flops += self.patch_embed.flops((h, w))

        # 3. layers (ASSB blocks)
        for layer in self.layers:
            # 每个ASSB的FLOPs计算
            # 简化计算：主要是注意力和MLP的计算量
            layer_h, layer_w = h, w
            layer_flops = 0

            # 每个AttentiveLayer的近似FLOPs
            for _ in range(layer.depth):
                # Self-attention: Q, K, V projections
                layer_flops += layer_h * layer_w * self.embed_dim * self.embed_dim * 3
                # Attention computation: Q@K and Attn@V
                layer_flops += layer_h * layer_w * self.embed_dim * (layer_h * layer_w) * 2
                # MLP: 两个线性层
                mlp_hidden = int(self.embed_dim * self.mlp_ratio)
                layer_flops += layer_h * layer_w * self.embed_dim * mlp_hidden * 2
                # ConvFFN: 卷积前馈网络
                layer_flops += layer_h * layer_w * self.embed_dim * mlp_hidden * 5 * 5  # kernel_size=5
                layer_flops += layer_h * layer_w * mlp_hidden * self.embed_dim * 5 * 5

                # ASSM (Mamba部分) - 简化计算
                # 状态空间模型的计算量主要在线性投影和选择性扫描
                hidden_dim = int(self.embed_dim * self.mlp_ratio)
                layer_flops += layer_h * layer_w * self.embed_dim * hidden_dim  # in_proj
                layer_flops += layer_h * layer_w * hidden_dim * self.embed_dim  # out_proj
                # 选择性扫描的计算量（简化）
                layer_flops += layer_h * layer_w * hidden_dim * self.d_state * 4  # 状态更新

                # Dynamic Prompt相关计算 - 检查是否启用
                # 通过检查forward方法中是否使用dynamic_weight_gen来判断是否启用
                if self._is_dynamic_prompt_enabled():
                    layer_flops += self.embed_dim * (self.num_tokens // 4) * 1 * 1  # dynamic_weight_gen第一层
                    layer_flops += (self.num_tokens // 4) * self.num_tokens * 1 * 1  # dynamic_weight_gen第二层
                    layer_flops += self.embed_dim * 1 * 1  # spectral_attention简化
                    layer_flops += layer_h * layer_w * self.num_tokens * self.d_state  # routing和prompt计算

            flops += layer_flops

        # 4. norm
        flops += h * w * self.embed_dim

        # 5. conv_after_body: embed_dim -> embed_dim, kernel_size=3
        flops += h * w * self.embed_dim * self.embed_dim * 3 * 3

        # 6. RSFAM - 检查是否启用
        if self._is_rsfam_enabled():
            # 三分支处理 + 融合
            flops += h * w * self.embed_dim * self.embed_dim * 3 * 3 * 3  # 三个分支
            flops += h * w * self.embed_dim * self.embed_dim * 3 * 3  # 融合

        # 7. conv_before_upsample: embed_dim -> num_feat, kernel_size=3
        flops += h * w * self.embed_dim * self.num_feat * 3 * 3

        # 8. upsample
        if hasattr(self, 'upsample') and hasattr(self.upsample, 'flops'):
            flops += self.upsample.flops((h, w))
        else:
            # 简化的上采样计算
            flops += h * w * self.num_feat * (self.upscale ** 2) * 3 * 3 * 3

        # 9. conv_last: num_feat -> 3, kernel_size=3
        flops += (h * self.upscale) * (w * self.upscale) * self.num_feat * 3 * 3 * 3

        return flops

    def _is_dynamic_prompt_enabled(self):
        """检查Dynamic Prompt是否启用"""
        return self.enable_dynamic_prompt

    def _is_rsfam_enabled(self):
        """检查RSFAM是否启用"""
        return self.enable_rsfam



if __name__ == '__main__':
    upscale = 4
    model = MambaIRv2Enhanced(
        upscale=2,
        img_size=64,
        embed_dim=48,
        d_state=8,
        depths=[5, 5, 5, 5],
        num_heads=[4, 4, 4, 4],
        window_size=16,
        inner_rank=32,
        num_tokens=64,
        convffn_kernel_size=5,
        img_range=1.,
        mlp_ratio=1.,
        upsampler='pixelshuffledirect').cuda()

    # Model Size
    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameter: %.3fM" % (total / 1e6))
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(trainable_num)

    # Test
    _input = torch.randn([2, 3, 64, 64]).cuda()
    output = model(_input).cuda()
    print(output.shape)

