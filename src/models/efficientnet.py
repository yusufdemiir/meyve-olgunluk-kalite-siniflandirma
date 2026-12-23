"""EfficientNet-B0 construction and verified checkpoint reconstruction."""

import json
from pathlib import Path

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.common.artifacts import validate_checkpoint_file, validate_checkpoint_metadata
from src.common.constants import REFERENCE_ARCHITECTURE, get_num_classes
from src.data.k1.dataset import LetterboxRGB


def preprocessing_config(size: int) -> dict:
    return {
        "resize": "letterbox", "size": [size, size], "interpolation": "bilinear",
        "color": "RGB", "fill": [128, 128, 128], "pixel_scale": 255,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    }


def make_preprocessing(config: dict) -> LetterboxRGB:
    size = config["size"]
    if config != preprocessing_config(size[0]) or size[0] <= 0:
        raise ValueError("Unsupported EfficientNet preprocessing")
    return LetterboxRGB(
        size=tuple(size), fill=tuple(config["fill"]),
        mean=tuple(config["mean"]), std=tuple(config["std"]),
    )


def create_model(task: str, *, pretrained: bool = True) -> nn.Module:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, get_num_classes(task))
    return model


def freeze_early_features(model: nn.Module, trainable_blocks: int = 1) -> None:
    """Train the last feature blocks and classifier; freeze the preceding ones."""
    if type(trainable_blocks) is not int or not 1 <= trainable_blocks <= len(model.features):
        raise ValueError("Invalid number of trainable feature blocks")
    model.features.requires_grad_(False)
    model.features[-trainable_blocks:].requires_grad_(True)


def enter_pilot_train_mode(model: nn.Module, trainable_blocks: int = 1) -> None:
    model.train()
    # Keep frozen BatchNorm running statistics unchanged as well as parameters.
    model.features[:-trainable_blocks].eval()


def load_checkpoint(run_dir: Path) -> tuple[nn.Module, dict]:
    metadata = json.loads((run_dir / "checkpoint/metadata.json").read_text())
    validate_checkpoint_metadata(metadata, expected_architecture=REFERENCE_ARCHITECTURE)
    make_preprocessing(metadata["preprocessing_config"])
    if metadata["input_resolution"] != metadata["preprocessing_config"]["size"]:
        raise ValueError("Checkpoint preprocessing and resolution disagree")
    path = validate_checkpoint_file(metadata, run_dir)
    model = create_model(metadata["task"], pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Unexpected checkpoint tensor keys")
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or (
            tensor.shape != expected[key].shape or tensor.dtype != expected[key].dtype
        ):
            raise ValueError(f"Unexpected checkpoint tensor: {key}")
    model.load_state_dict(state, strict=True)
    return model.eval(), metadata
