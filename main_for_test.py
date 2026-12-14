from noise_denoise import noise
import os
from noise_dataset import noising_dataset

if __name__ == '__main__':
    # images_dir = 'images/'
    # os.makedirs('noise_images', exist_ok=True)

    # for img_path in os.listdir(images_dir):
    #     if img_path.lower().endswith('jpg'):
    #         image = os.path.join(images_dir, img_path)
    #         noise(image, noising_times=5, output_dir='noise_images')

    noising_dataset()