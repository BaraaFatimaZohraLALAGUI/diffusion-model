import os
from noise_dataset import NoiseDataset
import torch
from torch.utils.data import DataLoader, random_split
from noise_denoise import DenoiseModel
from plot import plot_sample

if __name__ == '__main__':
    dataset = NoiseDataset(dataset='ethz/food101', clean='images/', noisy='noise_images/')
    generator = torch.Generator().manual_seed(42)
    train, val, test = random_split(dataset, [70, 10, 20], generator=generator)
    train_loader = DataLoader(train, batch_size=7, shuffle=True)
    val_loader = DataLoader(val, batch_size=5, shuffle=False)
    test_loader = DataLoader(test, batch_size=5, shuffle=False)

    denoise_model = DenoiseModel(layers_num=5)
    denoise_model.train_model(train_loader, epochs=10, val_loader=val_loader)
    os.makedirs('models', exist_ok=True)
    torch.save(denoise_model.state_dict(), 'models/denoise_model.pth')

    denoise_model.eval()
    criteria = torch.nn.MSELoss()
    test_loss = 0.0
    noisy_images= []
    clean_images= []
    denoised_images= []
    with torch.no_grad():
        for clean_imgs, noisy_imgs in test_loader:
            denoised_imgs, _ = denoise_model(noisy_imgs)
            test_loss += criteria(denoised_imgs, clean_imgs).item()
            noisy_images.append(noisy_imgs)
            clean_images.append(clean_imgs)
            denoised_images.append(denoised_imgs)
    print(f'Test Loss: {test_loss / len(test_loader)}')
    plot_sample(torch.cat(noisy_images, dim=0), torch.cat(denoised_images, dim=0), torch.cat(clean_images, dim=0), num_samples=5)