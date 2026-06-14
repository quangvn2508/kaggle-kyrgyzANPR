import timm
import torch
from torch import nn


class BackboneTemplate:
    @classmethod
    def create(cls, pretrained=False, **kwargs):
        raise NotImplementedError("create() must be implemented by subclasses")

    def resize_config(self):
        return None

class Resnet18(BackboneTemplate):
    @classmethod
    def create(cls, pretrained=False, **kwargs):
        return timm.create_model("resnet18", pretrained=pretrained, **kwargs)


class VitTiny(BackboneTemplate):
    @classmethod
    def create(cls, pretrained=False, **kwargs):
        return timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=pretrained,
            dynamic_img_size=True,
            **kwargs,
        )

    def resize_config(self):
        return {"patch_size": 16, "mode": "bilinear"}


def get_model_template(model_name) -> BackboneTemplate:
    """Return the concrete preprocessing config for a supported model."""
    if model_name == "resnet18":
        return Resnet18()
    elif model_name == "vit_tiny_patch16_224":
        return VitTiny()
    else:
        raise ValueError(
            f"Unsupported model_name: {model_name}. "
            f"Choose one of: {', '.join(VisionBackbone.DEFAULT_MODELS)}"
        )


class VisionBackbone(nn.Module):
    """Minimal timm-backed vision backbone for common CNN/Transformer models."""

    DEFAULT_MODELS = ("resnet18", "vit_tiny_patch16_224")

    def __init__(
        self,
        model_name="resnet18",
        pretrained=False,
        in_chans=3,
        img_size=None,
        features_only=False,
    ):
        super().__init__()
        if model_name not in self.DEFAULT_MODELS:
            raise ValueError(
                "Unsupported model_name. Choose one of: "
                + ", ".join(self.DEFAULT_MODELS)
            )

        self.model_name = model_name
        if model_name == "resnet18":
            self.backbone = Resnet18.create(
                pretrained=pretrained,
                in_chans=in_chans,
                img_size=img_size,
                num_classes=0,
                features_only=features_only,
            )
        elif model_name == "vit_tiny_patch16_224":
            self.backbone = VitTiny.create(
                pretrained=pretrained,
                in_chans=in_chans,
                img_size=img_size,
                num_classes=0,
                features_only=features_only,
            )


    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            raise TypeError("Expected x to be a torch.Tensor")
        return self.backbone(x)

    @classmethod
    def available_models(cls):
        return list(cls.DEFAULT_MODELS)

