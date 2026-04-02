import argparse  # 解析命令行参数。
import copy  # 深拷贝模型，用于 EMA 模型快照。
import math  # 数学函数，用于时间嵌入与余弦调度。
import os  # 文件与目录操作。
import random  # Python 随机数，用于复现实验。
from dataclasses import dataclass  # 轻量级配置容器。

import torch  # 核心张量、自动求导与 CUDA 后端。
import torch.nn as nn  # 神经网络模块。
import torch.nn.functional as F  # 函数式操作（如 pad、loss）。
from torch.utils.data import DataLoader  # 批量数据迭代器。
from torchvision import datasets, transforms  # MNIST 数据集与预处理。
from torchvision.utils import save_image, make_grid  # 保存网格图与图像张量。
from tqdm import tqdm  # 训练/采样进度条。



def set_seed(seed: int) -> None:
    # 在 CPU/CUDA 上尽量保证实验可复现。
    random.seed(seed)  # 设置 Python 随机种子。
    torch.manual_seed(seed)  # 设置 CPU 端 torch 随机种子。
    torch.cuda.manual_seed_all(seed)  # 设置所有可见 CUDA 设备随机种子。


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()  # 初始化基类 nn.Module。
        self.dim = dim  # 最终嵌入维度。

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # 使用 Transformer 风格正弦位置编码表示扩散时间步 t。
        half_dim = self.dim // 2  # 一半给 sin，一半给 cos。
        scale = math.log(10000) / max(half_dim - 1, 1)  # 频率间隔缩放。
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -scale)  # 频率向量。
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)  # 将 t 与所有频率广播相乘。
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)  # [B, dim] 时间编码。
        if self.dim % 2 == 1:  # 若 dim 为奇数，右侧补一维。
            emb = F.pad(emb, (0, 1))
        return emb  # 返回时间步嵌入。


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()  # 初始化模块。
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)  # 第一层 3x3 卷积。
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)  # 第二层 3x3 卷积。
        self.norm1 = nn.GroupNorm(8, out_ch)  # conv1 后归一化。
        self.norm2 = nn.GroupNorm(8, out_ch)  # conv2 后归一化。
        self.time_proj = nn.Linear(time_dim, out_ch)  # 将时间嵌入投影到通道维。
        self.act = nn.SiLU()  # 激活函数。

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # 在第一层卷积后，将时间信息作为通道偏置注入特征图。
        h = self.conv1(x)  # 卷积提取特征。
        h = self.norm1(h)  # 归一化稳定训练。
        h = self.act(h)  # 激活。

        t = self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)  # [B, C] -> [B, C, 1, 1]。
        h = h + t  # 将时间偏置加到空间特征。

        h = self.conv2(h)  # 第二层卷积细化。
        h = self.norm2(h)  # 第二次归一化。
        h = self.act(h)  # 第二次激活。
        return h  # 返回变换后的特征图。


class TinyUNet(nn.Module):
    def __init__(self, in_ch: int = 1, base_ch: int = 64, time_dim: int = 128):
        super().__init__()  # 初始化模块树。
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),  # 编码标量时间步 t。
            nn.Linear(time_dim, time_dim),  # 线性变换混合时间特征。
            nn.SiLU(),  # 非线性。
            nn.Linear(time_dim, time_dim),  # 最终时间嵌入投影。
        )

        self.down1 = ConvBlock(in_ch, base_ch, time_dim)  # 编码器第 1 层。
        self.pool1 = nn.MaxPool2d(2)  # 下采样 2 倍。
        self.down2 = ConvBlock(base_ch, base_ch * 2, time_dim)  # 编码器第 2 层。
        self.pool2 = nn.MaxPool2d(2)  # 下采样 2 倍。

        self.mid = ConvBlock(base_ch * 2, base_ch * 2, time_dim)  # 瓶颈层。

        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, kernel_size=2, stride=2)  # 上采样。
        self.dec2 = ConvBlock(base_ch * 4, base_ch, time_dim)  # 与 skip 拼接后解码。

        self.up1 = nn.ConvTranspose2d(base_ch, base_ch, kernel_size=2, stride=2)  # 上采样。
        self.dec1 = ConvBlock(base_ch * 2, base_ch, time_dim)  # 与 skip 拼接后解码。

        self.out = nn.Conv2d(base_ch, in_ch, kernel_size=1)  # 预测每个像素的噪声。

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # 预测 epsilon_theta(x_t, t)：即当前时间步对应的噪声。
        t_emb = self.time_mlp(t)  # 构建时间条件向量。

        x1 = self.down1(x, t_emb)  # 编码器第 1 层特征。
        x2 = self.down2(self.pool1(x1), t_emb)  # 编码器第 2 层特征。

        xm = self.mid(self.pool2(x2), t_emb)  # 瓶颈特征。

        xu2 = self.up2(xm)  # 从瓶颈上采样。
        xu2 = torch.cat([xu2, x2], dim=1)  # 与对应 skip 特征拼接。
        xu2 = self.dec2(xu2, t_emb)  # 解码阶段 2。

        xu1 = self.up1(xu2)  # 上采样到接近输入分辨率。
        xu1 = torch.cat([xu1, x1], dim=1)  # 最后一次 skip 拼接。
        xu1 = self.dec1(xu1, t_emb)  # 解码阶段 1。

        return self.out(xu1)  # 返回噪声预测结果。


@dataclass
class DiffusionConfig:
    timesteps: int = 1000  # 扩散总步数 T。
    beta_start: float = 1e-4  # 线性调度起始 beta（线性时生效）。
    beta_end: float = 2e-2  # 线性调度结束 beta（线性时生效）。
    schedule: str = "cosine"  # 噪声调度类型。
    variance_type: str = "beta"  # 反向采样方差类型。


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay  # 指数滑动平均衰减系数。
        self.shadow = {
            name: p.detach().clone()  # 克隆参数并断开梯度图。
            for name, p in model.named_parameters()  # 遍历模型参数。
            if p.requires_grad  # 仅保留可训练参数。
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        # 对可训练参数做指数滑动平均，通常可让采样更稳定。
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if p.requires_grad:
                p.data.copy_(self.shadow[name].data)  # 用 EMA 权重覆盖当前模型参数。


class DDPM:
    def __init__(self, config: DiffusionConfig, device: torch.device):
        self.config = config  # 保存扩散超参数。
        self.device = device  # 计算设备。

        self.betas = self._build_betas(config, device)  # beta_t 序列。
        self.alphas = 1.0 - self.betas  # alpha_t = 1 - beta_t。
        self.alpha_hat = torch.cumprod(self.alphas, dim=0)  # 累乘得到 alpha_bar_t。
        self.alpha_hat_prev = F.pad(self.alpha_hat[:-1], (1, 0), value=1.0)  # alpha_bar_{t-1}。

        self.sqrt_alpha_hat = torch.sqrt(self.alpha_hat)  # sqrt(alpha_bar_t)。
        self.sqrt_one_minus_alpha_hat = torch.sqrt(1.0 - self.alpha_hat)  # sqrt(1-alpha_bar_t)。
        self.sqrt_recip_alpha = torch.sqrt(1.0 / self.alphas)  # sqrt(1/alpha_t)。
        self.sqrt_recip_alpha_hat = torch.sqrt(1.0 / self.alpha_hat)  # sqrt(1/alpha_bar_t)。
        self.sqrt_recipm1_alpha_hat = torch.sqrt(1.0 / self.alpha_hat - 1.0)  # sqrt(1/alpha_bar_t - 1)。
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alpha_hat_prev) / (1.0 - self.alpha_hat)  # posterior 均值中 x0 系数。
        self.posterior_mean_coef2 = (1.0 - self.alpha_hat_prev) * torch.sqrt(self.alphas) / (1.0 - self.alpha_hat)  # posterior 均值中 xt 系数。
        # 同时支持两种方差设置，兼容旧 checkpoint。
        posterior_var = self.betas * (1.0 - self.alpha_hat_prev) / (1.0 - self.alpha_hat)
        if config.variance_type == "posterior":
            self.posterior_var = posterior_var
        else:
            self.posterior_var = self.betas

    @staticmethod
    def _build_betas(config: DiffusionConfig, device: torch.device) -> torch.Tensor:
        if config.schedule == "linear":  # 经典线性 beta 调度。
            return torch.linspace(config.beta_start, config.beta_end, config.timesteps, device=device)

        # Improved DDPM (Nichol & Dhariwal, 2021) 的余弦调度。
        s = 0.008  # 余弦调度中使用的小偏移量。
        t = torch.linspace(0, config.timesteps, config.timesteps + 1, device=device)  # 0..T 的网格点。
        f_t = torch.cos(((t / config.timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2  # 余弦曲线。
        alpha_hat = f_t / f_t[0]  # 归一化到 alpha_bar_0 = 1。
        betas = 1.0 - (alpha_hat[1:] / alpha_hat[:-1])  # 将 alpha_bar 转换为 beta_t。
        return betas.clamp(1e-4, 0.999)  # 裁剪到数值稳定范围。

    def sample_timesteps(self, batch_size: int) -> torch.Tensor:
        return torch.randint(0, self.config.timesteps, (batch_size,), device=self.device)  # 均匀采样时间步 t。

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if noise is None:  # 可选传入固定噪声，便于可视化。
            noise = torch.randn_like(x_start)  # 采样高斯噪声 eps。

        # 前向过程：q(x_t|x_0)=sqrt(alpha_bar_t)*x_0 + sqrt(1-alpha_bar_t)*eps。
        sqrt_alpha_hat_t = self.sqrt_alpha_hat[t].view(-1, 1, 1, 1)  # 每个样本广播对应标量。
        sqrt_one_minus_alpha_hat_t = self.sqrt_one_minus_alpha_hat[t].view(-1, 1, 1, 1)  # 每个样本广播对应标量。
        x_t = sqrt_alpha_hat_t * x_start + sqrt_one_minus_alpha_hat_t * noise  # 闭式构造 x_t。
        return x_t, noise  # 返回加噪样本与目标噪声。

    @torch.no_grad()
    def p_sample(self, model: nn.Module, x: torch.Tensor, t: int) -> torch.Tensor:
        # 反向过程单步更新：使用模型预测噪声进行去噪。
        t_batch = torch.full((x.size(0),), t, device=self.device, dtype=torch.long)  # 将标量 t 扩展到 batch。
        pred_noise = model(x, t_batch)  # 预测 epsilon_theta(x_t, t)。

        # 由噪声预测反推出 x0，并裁剪到训练归一化范围。
        x0_pred = self.sqrt_recip_alpha_hat[t] * x - self.sqrt_recipm1_alpha_hat[t] * pred_noise  # 重建 x0。
        x0_pred = x0_pred.clamp(-1.0, 1.0)  # 保持在归一化图像范围。

        mean = self.posterior_mean_coef1[t] * x0_pred + self.posterior_mean_coef2[t] * x  # posterior 均值。

        if t > 0:  # t>0 时，从 N(mean, var) 采样。
            noise = torch.randn_like(x)  # 新采样高斯噪声。
            return mean + torch.sqrt(self.posterior_var[t]) * noise  # 随机反向一步。
        return mean  # t=0 时返回确定性均值。

    @torch.no_grad()
    def sample(self, model: nn.Module, n: int, image_size: int, channels: int = 1) -> torch.Tensor:
        # 从高斯噪声开始，迭代反向去噪得到 x_0。
        model.eval()  # 推理模式，关闭 dropout/bn 随机性。
        x = torch.randn(n, channels, image_size, image_size, device=self.device)  # 初始化 x_T。

        for t in tqdm(reversed(range(self.config.timesteps)), total=self.config.timesteps, desc="Sampling"):
            x = self.p_sample(model, x, t)  # 执行一次反向去噪步骤。

        return x.clamp(-1, 1)  # 裁剪到归一化图像范围。

    @torch.no_grad()
    def sample_with_trajectory(
        self,
        model: nn.Module,
        image_size: int,
        channels: int = 1,
        vis_steps: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 保存反向过程中的中间状态，便于可视化。
        model.eval()  # 推理模式。
        x = torch.randn(1, channels, image_size, image_size, device=self.device)  # 从单张噪声图开始。

        vis_steps = max(2, vis_steps)  # 至少保留两个状态。
        capture_ts = torch.linspace(self.config.timesteps - 1, 0, vis_steps, device=self.device).long().tolist()  # 需抓取的 t。
        capture_set = set(capture_ts)  # 用集合做 O(1) 查询。
        frames = []  # 存放中间 x_t。

        for t in tqdm(reversed(range(self.config.timesteps)), total=self.config.timesteps, desc="Sampling+Trajectory"):
            if t in capture_set:  # 在从 t 到 t-1 前保存状态。
                frames.append(x.clone())
            x = self.p_sample(model, x, t)  # 反向更新。

        frames.append(x.clone())  # 补上最终 x_0。
        return x.clamp(-1, 1), torch.cat(frames, dim=0).clamp(-1, 1)  # 返回样本与轨迹。



def get_data_loader(batch_size: int, image_size: int, num_workers: int) -> DataLoader:
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),  # 强制目标分辨率。
        transforms.ToTensor(),  # PIL -> tensor，范围 [0,1]。
        transforms.Normalize((0.5,), (0.5,)),  # [0,1] -> [-1,1]。
    ])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)  # 使用训练集。
    # CUDA 下 pin_memory 可加速主机到显存的数据拷贝。
    pin_memory = torch.cuda.is_available()
    persistent_workers = num_workers > 0  # 多进程 worker 在 epoch 间保持常驻。
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )



def save_sample_images(images: torch.Tensor, save_path: str, nrow: int = 8) -> None:
    # 将训练范围 [-1,1] 转为可保存图像的 [0,1]。
    images = (images + 1.0) / 2.0
    grid = make_grid(images, nrow=nrow)  # 将 batch 排成网格图。
    save_image(grid, save_path)  # 写入磁盘（PNG/JPG）。


@torch.no_grad()
def save_noising_trajectory(diffusion: DDPM, x0: torch.Tensor, save_path: str, steps: int = 10) -> None:
    # 在多个 t 上可视化前向加噪过程，并复用同一份噪声便于对比。
    steps = max(2, steps)  # 至少两个可视化节点。
    device = x0.device  # 与输入保持同设备。
    noise = torch.randn_like(x0)  # 固定噪声，轨迹更平滑可比。

    t_values = torch.linspace(0, diffusion.config.timesteps - 1, steps, device=device).long()  # 选取的 t 值。
    frames = [x0]  # 第一帧是干净图像。
    for t in t_values:
        xt, _ = diffusion.q_sample(x0, t.view(1), noise=noise)  # 生成该 t 对应的 x_t。
        frames.append(xt)  # 加入轨迹序列。

    frames = torch.cat(frames, dim=0)
    frames = (frames + 1.0) / 2.0
    save_image(frames, save_path, nrow=frames.size(0))


def save_denoising_trajectory(frames: torch.Tensor, save_path: str) -> None:
    # frames 顺序是从高噪声状态到低噪声状态。
    frames = (frames + 1.0) / 2.0  # 转为 [0,1]。
    save_image(frames, save_path, nrow=frames.size(0))  # 每个时间步按一行保存。



def train(args: argparse.Namespace) -> None:
    os.makedirs(args.save_dir, exist_ok=True)  # 确保输出目录存在。
    set_seed(args.seed)  # 固定随机种子。

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))  # 自动选择设备。
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # 固定输入尺寸时可提升卷积速度。
    print(f"Using device: {device}")  # 打印当前设备。

    model = TinyUNet(in_ch=1, base_ch=args.base_ch, time_dim=args.time_dim).to(device)  # 主训练模型。
    ema_model = copy.deepcopy(model).to(device)  # EMA 模型副本，用于更稳定采样。
    ema = EMA(model, decay=args.ema_decay)  # EMA 跟踪器。

    diffusion = DDPM(
        DiffusionConfig(timesteps=args.timesteps, schedule=args.schedule, variance_type=args.variance_type),
        device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)  # 优化器。
    # AMP 在较新的 NVIDIA GPU 上可显著提速并省显存。
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))

    loader = get_data_loader(args.batch_size, args.image_size, args.num_workers)  # 数据迭代器。

    if args.noise_vis_steps > 0:
        x_vis, _ = next(iter(loader))  # 取一个 batch。
        x_vis = x_vis[:1].to(device)  # 只取第一张图。
        noise_vis_path = os.path.join(args.save_dir, "noise_trajectory.png")  # 输出路径。
        save_noising_trajectory(diffusion, x_vis, noise_vis_path, steps=args.noise_vis_steps)  # 保存前向轨迹图。
        print(f"Saved noising trajectory: {noise_vis_path}")  # 打印路径。

    global_step = 0  # 全局优化步计数器。
    for epoch in range(1, args.epochs + 1):
        model.train()  # 训练模式。
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")  # 当前 epoch 进度条。

        for x0, _ in pbar:
            x0 = x0.to(device, non_blocking=(device.type == "cuda"))  # 数据搬运到设备。
            t = diffusion.sample_timesteps(x0.size(0))  # 为每个样本随机抽取时间步。
            x_t, noise = diffusion.q_sample(x0, t)  # 构造加噪输入与目标噪声。

            with torch.amp.autocast(device_type="cuda", enabled=(args.amp and device.type == "cuda")):
                pred_noise = model(x_t, t)
                loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad(set_to_none=True)  # 清空梯度。
            scaler.scale(loss).backward()  # AMP 缩放后反向传播。
            scaler.step(optimizer)  # 执行参数更新。
            scaler.update()  # 更新缩放因子。
            ema.update(model)  # 更新 EMA 权重。

            global_step += 1  # 全局步数加一。
            pbar.set_postfix(loss=f"{loss.item():.4f}")  # 展示当前 loss。

            if global_step % args.sample_every == 0:
                # 用 EMA 权重做中间采样，通常更平滑。
                ema.copy_to(ema_model)  # 将 EMA 参数同步给 EMA 模型。
                samples = diffusion.sample(ema_model, n=args.num_sample_images, image_size=args.image_size, channels=1)  # 预览采样。
                sample_path = os.path.join(args.save_dir, f"sample_step_{global_step}.png")  # 输出路径。
                save_sample_images(samples, sample_path)  # 保存预览网格。

        ema.copy_to(ema_model)  # 保存前刷新 EMA 快照。
        ckpt_path = os.path.join(args.save_dir, f"ddpm_epoch_{epoch}.pt")  # checkpoint 路径。
        torch.save({
            "model": model.state_dict(),  # 原始模型参数。
            "ema_model": ema_model.state_dict(),  # EMA 参数。
            "args": vars(args),  # 命令行/配置快照。
            "epoch": epoch,  # 当前 epoch。
        }, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")  # 打印保存路径。


@torch.no_grad()
def sample_only(args: argparse.Namespace) -> None:
    if not args.ckpt:  # 采样必须提供已训练 checkpoint。
        raise ValueError("Sampling mode requires --ckpt checkpoint path")

    os.makedirs(args.save_dir, exist_ok=True)  # 确保输出目录存在。
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))  # 选择设备。
    state = torch.load(args.ckpt, map_location=device)  # 读取 checkpoint 字典。

    # 默认复用训练时参数，避免命令行参数与 checkpoint 错配。
    run_timesteps = args.timesteps  # 默认使用命令行 timesteps。
    run_schedule = args.schedule  # 默认调度类型。
    run_variance_type = args.variance_type  # 默认方差类型。
    if (not args.ignore_ckpt_config) and ("args" in state):
        ckpt_args = state["args"]  # 读取训练时保存的参数。
        run_timesteps = int(ckpt_args.get("timesteps", run_timesteps))  # 继承训练时 timesteps。
        # 老版本 checkpoint 默认使用 linear + beta。
        run_schedule = str(ckpt_args.get("schedule", "linear"))
        run_variance_type = str(ckpt_args.get("variance_type", "beta"))

    run_base_ch = args.base_ch  # 默认 UNet 宽度。
    run_time_dim = args.time_dim  # 默认时间嵌入维度。
    if ("args" in state) and (not args.ignore_ckpt_config):
        ckpt_args = state["args"]  # 从 checkpoint 中读取网络结构参数。
        run_base_ch = int(ckpt_args.get("base_ch", run_base_ch))  # 继承 base_ch。
        run_time_dim = int(ckpt_args.get("time_dim", run_time_dim))  # 继承 time_dim。

    model = TinyUNet(in_ch=1, base_ch=run_base_ch, time_dim=run_time_dim).to(device)  # 构建匹配结构的 UNet。

    # 短训练时 EMA 可能滞后，用原始权重有时更好。
    if (not args.use_raw_model) and ("ema_model" in state):  # 默认优先用 EMA。
        model.load_state_dict(state["ema_model"])  # 加载 EMA 权重。
    else:
        model.load_state_dict(state["model"])  # 加载原始训练权重。

    diffusion = DDPM(
        DiffusionConfig(timesteps=run_timesteps, schedule=run_schedule, variance_type=run_variance_type),
        device,
    )
    if args.denoise_vis_steps > 0:  # 可选同时导出去噪轨迹。
        # 先生成一条反向轨迹，再按需补齐剩余样本。
        first_sample, trajectory = diffusion.sample_with_trajectory(
            model,
            image_size=args.image_size,
            channels=1,
            vis_steps=args.denoise_vis_steps,
        )
        denoise_path = os.path.join(args.save_dir, args.denoise_vis_name)  # 轨迹输出路径。
        save_denoising_trajectory(trajectory, denoise_path)  # 保存轨迹图。
        print(f"Saved denoising trajectory: {denoise_path}")  # 打印路径。

        if args.num_sample_images > 1:  # 如果用户需要多张样本。
            rest = diffusion.sample(model, n=args.num_sample_images - 1, image_size=args.image_size, channels=1)  # 生成剩余样本。
            samples = torch.cat([first_sample, rest], dim=0)  # 将轨迹样本放在第一张。
        else:
            samples = first_sample  # 仅使用轨迹样本。
    else:
        samples = diffusion.sample(model, n=args.num_sample_images, image_size=args.image_size, channels=1)  # 常规采样。

    out_path = os.path.join(args.save_dir, args.sample_name)  # 网格图输出路径。
    save_sample_images(samples, out_path)  # 保存样本网格图。
    print(f"Saved samples to: {out_path}")  # 打印路径。


@torch.no_grad()
def visualize_noising_only(args: argparse.Namespace) -> None:
    # 数据驱动前向加噪演示：选一张真实图像 x0 展示不同 t 的 x_t。
    os.makedirs(args.save_dir, exist_ok=True)  # 确保输出目录存在。
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))  # 选择设备。
    diffusion = DDPM(
        DiffusionConfig(timesteps=args.timesteps, schedule=args.schedule, variance_type=args.variance_type),
        device,
    )
    loader = get_data_loader(batch_size=1, image_size=args.image_size, num_workers=args.num_workers)  # 单样本加载器。
    x0, _ = next(iter(loader))  # 取一张干净样本。
    x0 = x0.to(device)  # 搬运到目标设备。

    out_path = os.path.join(args.save_dir, args.noise_vis_name)  # 输出文件路径。
    save_noising_trajectory(diffusion, x0[:1], out_path, steps=args.noise_vis_steps)  # 保存前向过程图。
    print(f"Saved noising trajectory: {out_path}")  # 打印路径。


@torch.no_grad()
def visualize_denoising_only(args: argparse.Namespace) -> None:
    # 模型驱动反向演示：从随机噪声开始展示去噪轨迹。
    if not args.ckpt:  # 此模式必须提供训练权重。
        raise ValueError("Denoising visualization requires --ckpt checkpoint path")

    os.makedirs(args.save_dir, exist_ok=True)  # 确保输出目录存在。
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))  # 选择设备。
    state = torch.load(args.ckpt, map_location=device)  # 加载 checkpoint。

    run_timesteps = args.timesteps  # 默认扩散步数。
    run_schedule = args.schedule  # 默认调度类型。
    run_variance_type = args.variance_type  # 默认方差类型。
    if (not args.ignore_ckpt_config) and ("args" in state):
        ckpt_args = state["args"]  # 读取 checkpoint 中的训练参数。
        run_timesteps = int(ckpt_args.get("timesteps", run_timesteps))  # 继承 timesteps。
        # 老版本 checkpoint 默认 linear + beta。
        run_schedule = str(ckpt_args.get("schedule", "linear"))
        run_variance_type = str(ckpt_args.get("variance_type", "beta"))

    run_base_ch = args.base_ch  # 默认 base channels。
    run_time_dim = args.time_dim  # 默认时间嵌入维度。
    if ("args" in state) and (not args.ignore_ckpt_config):
        ckpt_args = state["args"]  # 读取网络结构参数。
        run_base_ch = int(ckpt_args.get("base_ch", run_base_ch))  # 继承 base_ch。
        run_time_dim = int(ckpt_args.get("time_dim", run_time_dim))  # 继承 time_dim。

    model = TinyUNet(in_ch=1, base_ch=run_base_ch, time_dim=run_time_dim).to(device)  # 构建兼容结构模型。

    if (not args.use_raw_model) and ("ema_model" in state):  # 默认使用 EMA 权重。
        model.load_state_dict(state["ema_model"])  # 加载 EMA 权重。
    else:
        model.load_state_dict(state["model"])  # 加载原始权重。

    diffusion = DDPM(
        DiffusionConfig(timesteps=run_timesteps, schedule=run_schedule, variance_type=run_variance_type),
        device,
    )
    _, trajectory = diffusion.sample_with_trajectory(  # 生成反向过程轨迹。
        model,
        image_size=args.image_size,
        channels=1,
        vis_steps=args.denoise_vis_steps,
    )
    out_path = os.path.join(args.save_dir, args.denoise_vis_name)  # 输出路径。
    save_denoising_trajectory(trajectory, out_path)  # 保存轨迹图。
    print(f"Saved denoising trajectory: {out_path}")  # 打印路径。



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal DDPM demo with MNIST")  # 命令行解析器。
    parser.add_argument("--mode", type=str, choices=["train", "sample", "visualize-noise", "visualize-denoise"], default="train")  # 运行模式。
    parser.add_argument("--epochs", type=int, default=5)  # 训练轮数。
    parser.add_argument("--batch-size", type=int, default=256)  # 批大小。
    parser.add_argument("--lr", type=float, default=2e-4)  # 学习率。
    parser.add_argument("--timesteps", type=int, default=300)  # 扩散总步数 T。
    parser.add_argument("--schedule", type=str, choices=["linear", "cosine"], default="cosine")  # 噪声调度。
    parser.add_argument("--variance-type", type=str, choices=["beta", "posterior"], default="beta")  # 反向方差类型。
    parser.add_argument("--image-size", type=int, default=28)  # 图像分辨率。
    parser.add_argument("--base-ch", type=int, default=64)  # UNet 基础通道数。
    parser.add_argument("--time-dim", type=int, default=128)  # 时间嵌入维度。
    parser.add_argument("--num-workers", type=int, default=4)  # DataLoader 进程数。
    parser.add_argument("--sample-every", type=int, default=400)  # 训练中间采样频率。
    parser.add_argument("--num-sample-images", type=int, default=32)  # 采样图片数量。
    parser.add_argument("--save-dir", type=str, default="outputs")  # 输出目录。
    parser.add_argument("--seed", type=int, default=42)  # 随机种子。
    parser.add_argument("--device", type=str, default="")  # 可选手动指定设备。
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision on CUDA")  # AMP 开关。
    parser.add_argument("--ema-decay", type=float, default=0.9999)  # EMA 衰减系数。
    parser.add_argument("--noise-vis-steps", type=int, default=10)  # 前向轨迹可视化步数。
    parser.add_argument("--noise-vis-name", type=str, default="noise_trajectory.png")  # 前向轨迹文件名。
    parser.add_argument("--denoise-vis-steps", type=int, default=10)  # 反向轨迹可视化步数。
    parser.add_argument("--denoise-vis-name", type=str, default="denoise_trajectory.png")  # 反向轨迹文件名。

    parser.add_argument("--ckpt", type=str, default="")  # 推理时 checkpoint 路径。
    parser.add_argument("--ignore-ckpt-config", action="store_true", help="Force using CLI diffusion params instead of checkpoint params")  # 忽略 checkpoint 内扩散参数。
    parser.add_argument("--use-raw-model", action="store_true", help="Use raw model weights instead of EMA weights for sampling")  # 跳过 EMA。
    parser.add_argument("--sample-name", type=str, default="sample_from_ckpt.png")  # 样本网格文件名。
    return parser  # 返回配置好的解析器。


if __name__ == "__main__":
    args = build_parser().parse_args()  # 解析命令行参数。
    if args.mode == "train":  # 训练分支。
        if args.device == "":  # 用户未手动指定设备时。
            args.amp = True  # 自动路径默认开启 AMP。
        train(args)  # 进入训练流程。
    elif args.mode == "sample":  # 采样分支。
        sample_only(args)  # 执行反向采样。
    elif args.mode == "visualize-noise":  # 前向加噪可视化分支。
        visualize_noising_only(args)  # 保存 q(x_t|x_0) 轨迹图。
    else:  # visualize-denoise 分支。
        visualize_denoising_only(args)  # 保存反向去噪轨迹图。
