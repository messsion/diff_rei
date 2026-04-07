import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from diffusers import UNet2DModel, DDPMScheduler
import argparse

from rei.rei import REI
from physics.ct import CT
from transforms.rotate import Rotate


def MNISTData(mode='train', batch_size=64, shuffle=True):
    # 将 MNIST 填补到 32x32
    transform_data = transforms.Compose([
        transforms.Pad(2),
        transforms.ToTensor()
    ])
    is_train = True if mode == 'train' else False
    dataset = datasets.MNIST(root='./dataset', train=is_train, transform=transform_data, download=True)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ==========================================
    # 1. 准备先验模型 (Diffusion Prior)
    # ==========================================
    print("正在加载预训练扩散模型作为先验...")
    # 这里直接加载你在服务器训好的完美模型！
    diffusion_prior = UNet2DModel.from_pretrained("./mnist_ddpm_pretrained").to(device)
    diffusion_prior.eval()  # 开启评估模式
    for param in diffusion_prior.parameters():
        param.requires_grad = False  # 完全冻结扩散模型的参数

    diffusion_scheduler = DDPMScheduler(num_train_timesteps=1000)

    # ==========================================
    # 2. 准备物理正向问题 (CT 稀疏角度)
    # ==========================================
    # 设置 10 个 views（极具挑战性的稀疏重构任务）
    n_views = 10
    noise_model = {'noise_type': 'mpg', 'sigma': 30, 'gamma': 1}
    physics = CT(img_width=32, radon_view=n_views, circle=False, device=device, I0=1e5, noise_model=noise_model)

    # ==========================================
    # 3. 准备 REI 网络配置
    # ==========================================
    dataloader = MNISTData(mode='train', batch_size=64, shuffle=True)
    transform = Rotate(n_trans=2, random_rotate=True)

    # 初始化 REI
    rei = REI(in_channels=1, out_channels=1, img_width=32, img_height=32, dtype=torch.float, device=device)

    # 【这里是最关键的超参数调优】
    # alpha_diff 不要调得过高，否则会覆盖物理保真度。0.1 是个不错的起点。
    alpha = {'req': 1e3, 'sure': 1e-5, 'diff': 0.1}
    lr = {'G': 5e-4, 'WD': 1e-8}

    print("🚀 开始训练 Diff-REI ...")

    # 提供一个空的 args 以兼容原有接口
    parser = argparse.ArgumentParser()
    args, _ = parser.parse_known_args()

    rei.train_rei(
        dataloader=dataloader, physics=physics, transform=transform,
        epochs=300, lr=lr, alpha=alpha, ckp_interval=50,
        schedule=[100, 200], pretrained=None, lr_cos=False,
        save_ckp=True, tau=10, report_psnr=True, args=args,
        diffusion_prior=diffusion_prior, diffusion_scheduler=diffusion_scheduler
    )


if __name__ == '__main__':
    main()