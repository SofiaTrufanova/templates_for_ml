import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from typing import Tuple, Optional, Callable


def get_custom_loaders(
    train_dataset: torch.utils.data.Dataset,
    val_dataset: torch.utils.data.Dataset,
    batch_size: int = 128,
    num_workers: int = 2,
    shuffle_train: bool = True,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Универсальная функция для создания DataLoader'ов из готовых датасетов.
    """
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=shuffle_train,
        num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    return train_loader, val_loader

def get_imagefolder_loaders(
    train_root: str,
    val_root: str,
    batch_size: int = 128,
    num_workers: int = 2,
    img_size: Tuple[int, int] = (224, 224),
    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> Tuple[DataLoader, DataLoader]:
    """
    Загрузчики для данных в формате ImageFolder (папки с изображениями).
    """
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(img_size[0]),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=normalize_mean, std=normalize_std)
    ])
    val_transform = transforms.Compose([
        transforms.Resize(int(img_size[0] * 1.14)),
        transforms.CenterCrop(img_size[0]),
        transforms.ToTensor(),
        transforms.Normalize(mean=normalize_mean, std=normalize_std)
    ])

    train_dataset = datasets.ImageFolder(root=train_root, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=val_root, transform=val_transform)

    return get_custom_loaders(train_dataset, val_dataset, batch_size, num_workers)
