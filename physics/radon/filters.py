import torch
from torch import nn
import torch.nn.functional as F
import torch.fft  # 引入现代的 fft 模块

from .utils import PI, fftfreq


class AbstractFilter(nn.Module):
    def __init__(self):
        super(AbstractFilter, self).__init__()

    def forward(self, x):
        input_size = x.shape[2]
        projection_size_padded = \
            max(64, int(2 ** (2 * torch.tensor(input_size)).float().log2().ceil()))
        pad_width = projection_size_padded - input_size
        padded_tensor = F.pad(x, (0, 0, 0, pad_width))
        f = self._get_fourier_filter(padded_tensor.shape[2]).to(x.device)
        fourier_filter = self.create_filter(f)
        fourier_filter = fourier_filter.unsqueeze(-2)

        # ----------------------------------------------------
        # 现代 PyTorch FFT 替换 torch.rfft
        # ----------------------------------------------------
        padded_tensor_t = padded_tensor.transpose(2, 3)
        # 1. 计算全量一维 FFT
        fft_complex = torch.fft.fft(padded_tensor_t, dim=-1)
        # 2. 将复数张量转为分离的 (real, imag) 维度，形状兼容老代码
        fft_tensor = torch.view_as_real(fft_complex)

        # 频域滤波
        projection = fft_tensor.transpose(2, 3) * fourier_filter

        # ----------------------------------------------------
        # 现代 PyTorch IFFT 替换 torch.irfft
        # ----------------------------------------------------
        proj_t = projection.transpose(2, 3).contiguous()
        # 1. 将带 (real, imag) 维度的张量转回复数张量
        proj_complex = torch.view_as_complex(proj_t)
        # 2. 计算 IFFT 并只取实部
        ifft_tensor = torch.fft.ifft(proj_complex, dim=-1).real

        return ifft_tensor.transpose(2, 3)[:, :, :input_size, :]

    def _get_fourier_filter(self, size):
        n = torch.cat([
            torch.arange(1, size / 2 + 1, 2),
            torch.arange(size / 2 - 1, 0, -2)
        ])

        f = torch.zeros(size)
        f[0] = 0.25
        f[1::2] = -1 / (PI * n) ** 2

        # 现代写法
        f_complex = torch.fft.fft(f, dim=-1)
        fourier_filter = torch.view_as_real(f_complex)

        fourier_filter[:, 1] = fourier_filter[:, 0]

        return 2 * fourier_filter

    def create_filter(self, f):
        raise NotImplementedError


class RampFilter(AbstractFilter):
    def __init__(self):
        super(RampFilter, self).__init__()

    def create_filter(self, f):
        return f


class HannFilter(AbstractFilter):
    def __init__(self):
        super(HannFilter, self).__init__()

    def create_filter(self, f):
        n = torch.arange(0, f.shape[0])
        hann = 0.5 - 0.5 * (2.0 * PI * n / (f.shape[0] - 1)).cos()
        return f * hann.roll(hann.shape[0] // 2, 0).unsqueeze(-1)


class LearnableFilter(AbstractFilter):
    def __init__(self, filter_size):
        super(LearnableFilter, self).__init__()
        self.filter = nn.Parameter(2 * fftfreq(filter_size).abs().view(-1, 1))

    def forward(self, x):
        fourier_filter = self.filter.unsqueeze(-1).repeat(1, 1, 2).to(x.device)

        # 现代写法
        x_t = x.transpose(2, 3)
        fft_complex = torch.fft.fft(x_t, dim=-1)
        fft_tensor = torch.view_as_real(fft_complex)

        projection = fft_tensor.transpose(2, 3) * fourier_filter

        proj_t = projection.transpose(2, 3).contiguous()
        proj_complex = torch.view_as_complex(proj_t)
        ifft_tensor = torch.fft.ifft(proj_complex, dim=-1).real

        return ifft_tensor.transpose(2, 3)