import timm
import torch
from torch import nn

from .charset import TOKENS


class BackboneTemplate:
    @classmethod
    def create(cls, pretrained=False, **kwargs):
        raise NotImplementedError("create() must be implemented by subclasses")

class Resnet18(BackboneTemplate):
    @classmethod
    def create(cls, pretrained=False, **kwargs):
        return timm.create_model("resnet18", pretrained=pretrained, **kwargs)


class Resnet50(BackboneTemplate):
    @classmethod
    def create(cls, pretrained=False, **kwargs):
        return timm.create_model("resnet50", pretrained=pretrained, **kwargs)


class VitTiny(BackboneTemplate):
    @classmethod
    def create(cls, pretrained=False, **kwargs):
        return timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=pretrained,
            dynamic_img_size=True,
            **kwargs,
        )


def get_model_template(model_name) -> BackboneTemplate:
    """Return the concrete preprocessing config for a supported model."""
    if model_name == "resnet18":
        return Resnet18()
    elif model_name == "resnet50":
        return Resnet50()
    elif model_name == "vit_tiny_patch16_224":
        return VitTiny()
    else:
        raise ValueError(
            f"Unsupported model_name: {model_name}. "
            f"Choose one of: {', '.join(VisionBackbone.DEFAULT_MODELS)}"
        )


class VisionBackbone(nn.Module):
    """Minimal timm-backed vision backbone for common CNN/Transformer models."""

    DEFAULT_MODELS = ("resnet18", "resnet50", "vit_tiny_patch16_224")

    def __init__(
        self,
        model_name="resnet18",
        pretrained=False,
        in_chans=3,
        features_only=False,
    ):
        super().__init__()
        if model_name not in self.DEFAULT_MODELS:
            raise ValueError(
                "Unsupported model_name. Choose one of: "
                + ", ".join(self.DEFAULT_MODELS)
            )

        self.model_name = model_name
        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

        if model_name == "resnet18":
            self.backbone = Resnet18.create(
                pretrained=pretrained,
                in_chans=in_chans,
                num_classes=0,
                features_only=features_only,
            )
        elif model_name == "resnet50":
            self.backbone = Resnet50.create(
                pretrained=pretrained,
                in_chans=in_chans,
                num_classes=0,
                features_only=features_only,
            )
        elif model_name == "vit_tiny_patch16_224":
            self.backbone = VitTiny.create(
                pretrained=pretrained,
                in_chans=in_chans,
                num_classes=0,
                features_only=features_only,
            )

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            raise TypeError("Expected x to be a torch.Tensor")
        x = x.float()
        x = (x - self.image_mean.to(x.device)) / self.image_std.to(x.device)
        return self.backbone(x)

    @classmethod
    def available_models(cls):
        return list(cls.DEFAULT_MODELS)


class OCRModel(nn.Module):
    """OCR model: backbone -> BiLSTM -> Linear (per-timestep character predictions).

    Outputs per-character predictions suitable for CTC loss training.
    Output shape: (batch, seq_len, num_classes) where seq_len is the spatial
    sequence length derived from the feature map.
    """

    def __init__(
        self,
        model_name="resnet18",
        pretrained=False,
        in_chans=3,
        img_size=(64, 288),
        hidden_size=64,
        num_classes=None,
    ):
        super().__init__()
        self.img_size = img_size
        self.hidden_size = hidden_size
        self.model_name = model_name
        if num_classes is None:
            num_classes = len(TOKENS) + 1
        self.num_classes = num_classes

        self.backbone = VisionBackbone(
            model_name=model_name,
            pretrained=pretrained,
            in_chans=in_chans,
            features_only=True,
        )

        self.feature_dim = None
        self._infer_feature_dim(img_size)

        self.bilstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            bidirectional=True,
            batch_first=True,
        )
        # Linear layer applied to each timestep
        self.linear = nn.Linear(hidden_size * 2, num_classes)

    def _infer_feature_dim(self, img_size):
        h, w = img_size
        sample = torch.randn(1, 3, h, w)
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            with torch.no_grad():
                features = self._sequence_features(self.backbone(sample))
        finally:
            self.backbone.train(was_training)

        if features.ndim != 4:
            raise ValueError("Expected a spatial feature map from the backbone")

        self.feature_dim = features.shape[1]

    @staticmethod
    def _sequence_features(features):
        if isinstance(features, (list, tuple)):
            spatial_features = [feature for feature in features if feature.ndim == 4]
            if not spatial_features:
                raise ValueError("Expected spatial feature maps from the backbone")
            spatial_features.sort(key=lambda feature: feature.shape[-1], reverse=True)
            return spatial_features[min(1, len(spatial_features) - 1)]
        return features

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            raise TypeError("Expected x to be a torch.Tensor")

        features = self.backbone(x)
        features = self._sequence_features(features)

        # Use image width as the CTC time axis and aggregate the feature-map height.
        sequence = features.mean(dim=2).permute(0, 2, 1)  # (batch, seq_len, feature_dim)

        # BiLSTM processes the sequence
        lstm_out, _ = self.bilstm(sequence)  # (batch, seq_len, hidden_size * 2)

        # Apply linear layer to each timestep for per-character predictions
        logits = self.linear(lstm_out)  # (batch, seq_len, num_classes)
        return logits
