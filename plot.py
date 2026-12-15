import matplotlib.pyplot as plt

def plot_sample(noisy_imgs, denoised_imgs, clean_imgs, num_samples):
   num_samples = min(num_samples, len(noisy_imgs))
   fig, axes = plt.subplots(num_samples, 3, figsize=(12, num_samples * 3), squeeze=False)
   for i in range(num_samples):
      axes[i,0].imshow(noisy_imgs[i].clamp(0,1).permute(1,2,0).numpy())
      axes[i,0].set_title('Noisy')
      axes[i,0].axis('off')

      axes[i,1].imshow(denoised_imgs[i].clamp(0,1).permute(1,2,0).numpy())
      axes[i,1].set_title('Denoised')
      axes[i,1].axis('off')

      axes[i,2].imshow(clean_imgs[i].clamp(0,1).permute(1,2,0).numpy())
      axes[i,2].set_title('Clean')
      axes[i,2].axis('off')

   fig_path = 'denoising_results.png'
   plt.tight_layout()
   plt.savefig(fig_path)
   plt.close(fig)

