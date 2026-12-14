import os
from datasets import load_dataset
from noise_denoise import noise
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms 
from PIL import Image

def noising_dataset(dataset = None, noising_times = 1, clean_images = 'images/',noisy_images = 'noise_images/'):
    dataset = load_dataset(dataset, split='validation', streaming = True )

    os.makedirs(clean_images, exist_ok=True)
    os.makedirs(noisy_images, exist_ok=True)

    for i,sample in enumerate(dataset.take(100)):
        img = sample['image'].convert('RGB').resize((256, 256))
        image_path = f'{clean_images}/{i:03d}.jpg'
        img.save(image_path)
        noise(image_path, noising_times, output_dir=noisy_images)

class NoiseDataset(Dataset):
    def __init__(self, dataset=None,clean = 'images/', noisy = 'noise_images/', transform = None):

        if dataset and (not os.path.exists(clean) or not os.path.exists(noisy)):
            noising_dataset(dataset, noising_times=1, clean_images=clean, noisy_images=noisy)

        self.clean = sorted(os.listdir(clean))
        self.noisy = sorted(os.listdir(noisy))
        self.transform = transform or transforms.ToTensor()
        self.pairs = [(os.path.join(clean, f), os.path.join(noisy, f'noised_00_{f}')) for f in self.clean if f.endswith('.jpg')]

    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        clean_path, noisy_path = self.pairs[idx]
        return self.transform(Image.open(clean_path).convert('RGB')), self.transform(Image.open(noisy_path).convert('RGB'))

