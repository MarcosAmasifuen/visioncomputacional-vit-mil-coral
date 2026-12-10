import random
from typing import List
from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import functional as F


class SequenceTransform:
    """
    Aumento temporalmente coherente. Devuelve tensores en rango [0, 1] para que el modelo
    Dual-Stream aplique en GPU la normalización exacta de Swin3D (ImageNet) y CLIP (OpenAI).
    """

    def __init__(self, img_size: int = 224, is_train: bool = True):
        self.img_size = img_size
        self.is_train = is_train

    def __call__(self, frames_rgb: List) -> torch.Tensor:
        pil_frames = [
            f if isinstance(f, Image.Image) else Image.fromarray(f)
            for f in frames_rgb
        ]

        if self.is_train:
            crop_i, crop_j, crop_h, crop_w = transforms.RandomResizedCrop.get_params(
                pil_frames[0], scale=(0.86, 1.0), ratio=(0.90, 1.10)
            )
            do_flip = random.random() < 0.5
            do_gray = random.random() < 0.10
            brightness_factor = random.uniform(0.80, 1.20)
            contrast_factor = random.uniform(0.80, 1.20)
            saturation_factor = random.uniform(0.85, 1.15)

        tensors = []
        for img in pil_frames:
            if self.is_train:
                img = F.resized_crop(
                    img, crop_i, crop_j, crop_h, crop_w, [self.img_size, self.img_size]
                )
                if do_flip:
                    img = F.hflip(img)
                img = F.adjust_brightness(img, brightness_factor)
                img = F.adjust_contrast(img, contrast_factor)
                img = F.adjust_saturation(img, saturation_factor)
                if do_gray:
                    img = F.rgb_to_grayscale(img, num_output_channels=3)
            else:
                if img.size != (self.img_size, self.img_size):
                    img = F.resize(img, [self.img_size, self.img_size])

            tensors.append(F.to_tensor(img))

        return torch.stack(tensors, dim=0)


def get_val_frame_transform(img_size: int = 224):
    def _transform(frame_rgb):
        img = frame_rgb if isinstance(frame_rgb, Image.Image) else Image.fromarray(frame_rgb)
        if img.size != (img_size, img_size):
            img = F.resize(img, [img_size, img_size])
        return F.to_tensor(img)

    return _transform