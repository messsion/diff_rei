import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader

def MNISTData(mode='train', batch_size=1, shuffle=True):
    """MNIST数据集加载器
    
    Args:
        mode: 'train' 或 'test'
        batch_size: 批处理大小
        shuffle: 是否打乱数据
    
    Returns:
        dataloader: 数据加载器
    """
    # 数据变换
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor()
    ])
    
    # 加载MNIST数据集
    dataloader = DataLoader(
        datasets.MNIST(
            root='./dataset/', 
            train=(mode == 'train'), 
            download=False, 
            transform=transform
        ), 
        batch_size=batch_size, 
        shuffle=shuffle
    )
    
    return dataloader