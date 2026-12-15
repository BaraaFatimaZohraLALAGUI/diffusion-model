import cv2
import numpy as np
import torch 

def gaussian_noise(img, mean, sd, gamma=1.0):
    gauss = np.random.normal(mean, sd, img.shape).astype(np.float32)
    gauss = gauss * gamma
    noisy_img = cv2.add(img.astype(np.float32), gauss)
    return np.clip(noisy_img, 0, 255).astype(np.uint8)

def noise(image_path, noising_times, output_dir='noise_images'):
    image = cv2.imread(image_path)
    noised_images_paths = []
    for i in range(noising_times):
        noised_image = gaussian_noise(image, mean=0, sd=100, gamma=1.0)
        noised_image_path = f'{output_dir}/noised_{i:02d}_{image_path.split("/")[-1]}'
        cv2.imwrite(noised_image_path, noised_image.astype(np.uint8))
        noised_images_paths.append(noised_image_path)
        image = noised_image
    return noised_images_paths


class DenoiseModel(torch.nn.Module):
    def __init__(self, layers_num = 5):
        super().__init__()
        layers = [torch.nn.Conv2d(3, 64, kernel_size = 3, padding = 1), torch.nn.ReLU()]
        for _ in range(layers_num):
            layers.append(torch.nn.Conv2d(64, 64, kernel_size = 3, padding = 1))
            layers.append(torch.nn.BatchNorm2d(64))
            layers.append(torch.nn.ReLU(inplace= True))
        layers.append(torch.nn.Conv2d(64, 3, kernel_size = 3, padding = 1))
        self.model = torch.nn.Sequential(*layers)

    def forward(self, x):
        noise_estimated = self.model(x)
        denoised_image = x - noise_estimated
        return denoised_image, noise_estimated

    def train_model(self, train_loader, epochs, device=None, val_loader=None):
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(device)

        optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        criteria = torch.nn.MSELoss()

        for epoch in range(epochs):
            self.train()
            total_loss = 0.0
            for batch_idx, (clean_imgs, noisy_imgs) in enumerate(train_loader):
                noisy_imgs, clean_imgs = noisy_imgs.to(device), clean_imgs.to(device)
                denoised_images, _ = self(noisy_imgs)
                loss = criteria(denoised_images, clean_imgs)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_train_loss = total_loss / len(train_loader)

            if val_loader is not None:
                self.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for clean_imgs, noisy_imgs in val_loader:
                        noisy_imgs, clean_imgs = noisy_imgs.to(device), clean_imgs.to(device)
                        denoised_images, _ = self(noisy_imgs)
                        val_loss += criteria(denoised_images, clean_imgs).item()
                avg_val_loss = val_loss / len(val_loader)
                print(f"Epoch [{epoch + 1}/{epochs}] | Train Loss: {avg_train_loss:.5f} | Val Loss: {avg_val_loss:.5f}")
            else:
                print(f"Epoch [{epoch + 1}/{epochs}] | Train Loss: {avg_train_loss:.5f}")
