import torch
import numpy as np
import random
import torchvision.transforms.functional as TF


class Rotate():
    def __init__(self, n_trans, random_rotate=False):
        self.n_trans = n_trans
        self.random_rotate = random_rotate

    def apply(self, x):
        return rotate_pytorch(x, self.n_trans, self.random_rotate)


def rotate_pytorch(data, n_trans=5, random_rotate=False):
    if random_rotate:
        theta_list = random.sample(list(np.arange(1, 360)), n_trans)
    else:
        theta_list = np.arange(10, 360, int(360 / n_trans))

    out = []
    for theta in theta_list:
        if theta == 0:
            out.append(data)
        else:
            # TF.rotate 接受的角度参数就是度数 (degrees)，完美替代 kornia
            # 默认超出边界的部分会填充为 0
            rotated_data = TF.rotate(data, float(theta))
            out.append(rotated_data)

    return torch.cat(out, dim=0)