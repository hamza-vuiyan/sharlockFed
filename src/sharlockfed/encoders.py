"""Frozen MedCLIP-ResNet50 image encoder and Bio_ClinicalBERT text encoder.

MedCLIP 0.0.3 hardcodes CUDA moves in encode_text/forward and its processor depends
on removed transformers APIs, so the exact architectures are reconstructed here
and loaded from the verified frozen state_dict. No training, no substitution.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import (
    BIO_CLINICALBERT_NAME,
    MEDCLIP_CHECKPOINT,
    MEDCLIP_SHA256,
    PRETRAINED_DIR,
    TEXT_MAX_LENGTH,
    sha256_file,
    source_medclip_candidate,
)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        out = self.relu(out)
        return out


class ResNet50Backbone(nn.Module):
    """torchvision ResNet50 layout, with the MedCLIP 512-d projection fc."""

    def __init__(self, projection_dim: int = 512):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * Bottleneck.expansion, projection_dim, bias=False)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * Bottleneck.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * Bottleneck.expansion),
            )
        layers = [Bottleneck(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class MedCLIPVisionEncoder(nn.Module):
    """Key layout matches medclip 0.0.3 MedCLIPVisionModel."""

    def __init__(self):
        super().__init__()
        self.model = ResNet50Backbone(projection_dim=512)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.shape[1] == 1:
            pixel_values = pixel_values.repeat((1, 3, 1, 1))
        return self.model(pixel_values)


class MedCLIPTextEncoder(nn.Module):
    """medclip 0.0.3 MedCLIPTextModel: Bio_ClinicalBERT + 768->512 projection."""

    def __init__(self, bert_config: Any):
        super().__init__()
        from transformers import BertModel

        self.model = BertModel(bert_config)
        self.projection_head = nn.Linear(bert_config.hidden_size, 512, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = output.hidden_states
        selected = torch.stack([hidden[1], hidden[2], hidden[-1]])
        embed = selected.permute(1, 0, 2, 3).mean(2).mean(1)
        return self.projection_head(embed)


def ensure_frozen_checkpoint() -> dict[str, Any]:
    """Copy verified checkpoint into work root if needed; verify SHA-256 after copy."""
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    target = MEDCLIP_CHECKPOINT
    source = None

    if target.is_file():
        target_hash = sha256_file(target)
        if target_hash != MEDCLIP_SHA256:
            raise RuntimeError(
                f"Frozen MedCLIP checkpoint hash mismatch at {target}: "
                f"got {target_hash}, expected {MEDCLIP_SHA256}. STOP."
            )
        return {"path": str(target), "sha256": target_hash, "source": "existing", "copied": False}

    candidate = source_medclip_candidate()
    if candidate is None:
        raise RuntimeError(
            "Frozen MedCLIP checkpoint not found. Place it at "
            f"{target} or set SHARLOCK_MEDCLIP_SRC. STOP."
        )
    source_hash = sha256_file(candidate)
    if source_hash != MEDCLIP_SHA256:
        raise RuntimeError(
            f"Source MedCLIP checkpoint hash mismatch at {candidate}: "
            f"got {source_hash}, expected {MEDCLIP_SHA256}. STOP."
        )
    source = candidate
    tmp = target.with_name(target.name + ".tmp")
    shutil.copy2(source, tmp)
    tmp.replace(target)
    target_hash = sha256_file(target)
    if target_hash != MEDCLIP_SHA256:
        raise RuntimeError(
            f"Post-copy MedCLIP checkpoint hash mismatch at {target}: "
            f"got {target_hash}, expected {MEDCLIP_SHA256}. STOP."
        )
    return {
        "path": str(target),
        "sha256": target_hash,
        "source": str(source),
        "copied": True,
    }


def _load_state_dict(device: torch.device) -> dict[str, torch.Tensor]:
    ensure_frozen_checkpoint()
    state = torch.load(MEDCLIP_CHECKPOINT, map_location=device, weights_only=True)
    if not isinstance(state, dict):
        raise RuntimeError("Frozen MedCLIP checkpoint did not load as a state_dict. STOP.")
    return state


def load_image_encoder(device: torch.device) -> tuple[MedCLIPVisionEncoder, dict[str, Any]]:
    info = ensure_frozen_checkpoint()
    state = _load_state_dict(device)
    vision_state = {
        key[len("vision_model."):]: value
        for key, value in state.items()
        if key.startswith("vision_model.")
    }
    model = MedCLIPVisionEncoder()
    missing, unexpected = model.load_state_dict(vision_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"MedCLIP vision state_dict mismatch. missing={missing[:5]} "
            f"unexpected={unexpected[:5]}. STOP."
        )
    model.to(device).eval().requires_grad_(False)
    return model, info


def _load_bio_clinicalbert_config_and_tokenizer():
    from transformers import AutoTokenizer, BertConfig

    try:
        config = BertConfig.from_pretrained(BIO_CLINICALBERT_NAME, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(BIO_CLINICALBERT_NAME, local_files_only=True)
    except OSError:
        config = BertConfig.from_pretrained(BIO_CLINICALBERT_NAME)
        tokenizer = AutoTokenizer.from_pretrained(BIO_CLINICALBERT_NAME)
    tokenizer.model_max_length = TEXT_MAX_LENGTH
    return config, tokenizer


def load_text_encoder(device: torch.device) -> tuple[MedCLIPTextEncoder, Any, dict[str, Any]]:
    info = ensure_frozen_checkpoint()
    state = _load_state_dict(device)
    config, tokenizer = _load_bio_clinicalbert_config_and_tokenizer()
    model = MedCLIPTextEncoder(config)
    text_state = {}
    for key, value in state.items():
        if not key.startswith("text_model."):
            continue
        name = key[len("text_model."):]
        if name == "model.embeddings.position_ids":
            continue
        text_state[name] = value
    missing, unexpected = model.load_state_dict(text_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"MedCLIP text state_dict mismatch. missing={missing[:5]} "
            f"unexpected={unexpected[:5]}. STOP."
        )
    model.to(device).eval().requires_grad_(False)
    return model, tokenizer, info
