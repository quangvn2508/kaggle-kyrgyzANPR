from PIL import Image

from kyrgyz_anpr.augmentation import VisionAugmentation


def test_vision_augmentation_returns_image():
    image = Image.new("RGB", (16, 16), color=(10, 20, 30))

    transformed = VisionAugmentation(p=1.0, rotation_degrees=0)(image)

    assert isinstance(transformed, Image.Image)
    assert transformed.size == image.size
