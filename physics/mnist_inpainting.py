import torch
import torch.nn as nn
import numpy as np

class MNISTInpainting(nn.Module):
    """MNIST图像修复物理模型
    
    实现随机掩码的图像修复任务
    """
    def __init__(self, img_height=32, img_width=32, mask_rate=0.5, device='cuda', noise_model=None):
        super(MNISTInpainting, self).__init__()
        self.name = 'mnist_inpainting'
        self.img_height = img_height
        self.img_width = img_width
        self.mask_rate = mask_rate
        self.device = device
        self.noise_model = noise_model if noise_model is not None else {'noise_type': 'g', 'sigma': 0.01, 'gamma': 0}
        
        # 创建随机掩码
        self.mask = self._create_mask()
        
    def _create_mask(self):
        """创建随机掩码"""
        mask = torch.ones(1, 1, self.img_height, self.img_width, device=self.device)
        num_pixels = int(self.img_height * self.img_width * self.mask_rate)
        indices = torch.randperm(self.img_height * self.img_width, device=self.device)[:num_pixels]
        mask.view(-1)[indices] = 0
        return mask
    
    def A(self, x, add_noise=True):
        """前向操作：应用掩码并添加噪声"""
        # 应用掩码
        y = x * self.mask
        
        # 添加噪声
        if add_noise:
            noise_type = self.noise_model['noise_type']
            if noise_type == 'g':  # 高斯噪声
                sigma = self.noise_model['sigma']
                y = y + sigma * torch.randn_like(y)
            elif noise_type == 'p':  # 泊松噪声
                gamma = self.noise_model['gamma']
                y = torch.poisson(y * gamma) / gamma
        
        return y
    
    def A_dagger(self, y):
        """反向操作：直接返回输入（零填充）"""
        return y
    
    def forward(self, x, add_noise=True):
        """前向传播"""
        return self.A(x, add_noise)
