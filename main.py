
from noise_dataset import NoiseDataset
import torch
from torch.utils.data import DataLoader, random_split


if __name__ == '__main__':
    dataset = NoiseDataset(dataset='ethz/food101', clean='images/', noisy='noise_images/')
    generator = torch.Generator().manual_seed(42)
    train, val, test = random_split(dataset, [70, 10, 20], generator=generator)
    train_loader = DataLoader(train, batch_size=8, shuffle=True)
    val_loader = DataLoader(val, batch_size=5, shuffle=False)
    test_loader = DataLoader(test, batch_size=5, shuffle=False)