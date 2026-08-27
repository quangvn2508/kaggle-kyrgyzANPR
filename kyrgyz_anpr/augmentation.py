import random

from PIL import Image, ImageEnhance


class VisionAugmentation:
    """Simple, typical image augmentation pipeline for vision models."""

    def __init__(
        self,
        p=0.5,
        rotation_degrees=10,
        brightness=0.1,
        contrast=0.1,
        saturation=0.1,
        flip_left_right=False,
    ):
        self.p = p
        self.rotation_degrees = rotation_degrees
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.flip_left_right = flip_left_right

    def __call__(self, image):
        if self.flip_left_right and random.random() < self.p:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)

        if random.random() < self.p:
            angle = random.uniform(-self.rotation_degrees, self.rotation_degrees)
            image = image.rotate(angle, resample=Image.BILINEAR, expand=False)

        if random.random() < self.p:
            image = ImageEnhance.Brightness(image).enhance(
                random.uniform(1 - self.brightness, 1 + self.brightness)
            )
        if random.random() < self.p:
            image = ImageEnhance.Contrast(image).enhance(
                random.uniform(1 - self.contrast, 1 + self.contrast)
            )
        if random.random() < self.p:
            image = ImageEnhance.Color(image).enhance(
                random.uniform(1 - self.saturation, 1 + self.saturation)
            )

        return image
