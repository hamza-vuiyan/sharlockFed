#!/usr/bin/env python3
"""Shared frozen-CheXbert inference utilities.

Matches the labeler in ``scripts/build_iu_master_pool.py``:
- 13 conditions use a 4-class head, No Finding uses a 2-class head.
- Decision rule: argmax over head logits.
- Mapping: 0 Blank -> empty/null; 1 Positive -> 1.0; 2 Negative -> 0.0;
  3 Uncertain -> -1.0 (No Finding: 0 -> empty/null, 1 -> 1.0).

Device selection is automatic (CUDA if available, else CPU). Mixed precision
is enabled only when the selected device is CUDA. Checkpoints are loaded with
map_location="cpu" before moving the model to the selected device.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

CONDITIONS = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
]

CONDITION_TO_LABEL_COLUMN = {
    "Enlarged Cardiomediastinum": "label_enlarged_cardiomediastinum",
    "Cardiomegaly": "label_cardiomegaly",
    "Lung Opacity": "label_lung_opacity",
    "Lung Lesion": "label_lung_lesion",
    "Edema": "label_edema",
    "Consolidation": "label_consolidation",
    "Pneumonia": "label_pneumonia",
    "Atelectasis": "label_atelectasis",
    "Pneumothorax": "label_pneumothorax",
    "Pleural Effusion": "label_pleural_effusion",
    "Pleural Other": "label_pleural_other",
    "Fracture": "label_fracture",
    "Support Devices": "label_support_devices",
    "No Finding": "label_no_finding",
}

# Order used by the IU all-14 manifest, kept for consistency.
ALL14_LABEL_COLUMNS = [
    "label_atelectasis",
    "label_cardiomegaly",
    "label_consolidation",
    "label_edema",
    "label_pleural_effusion",
    "label_enlarged_cardiomediastinum",
    "label_lung_opacity",
    "label_lung_lesion",
    "label_pneumonia",
    "label_pneumothorax",
    "label_pleural_other",
    "label_fracture",
    "label_support_devices",
    "label_no_finding",
]

CLASS_TO_VALUE_4 = {0: None, 1: 1.0, 2: 0.0, 3: -1.0}
CLASS_TO_VALUE_2 = {0: None, 1: 1.0}


def preprocess_text(text):
    text = (text or "").strip()
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def format_label(value):
    return "" if value is None else f"{value:.1f}"


def select_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(checkpoint_path, tokenizer_dir):
    """Load the frozen CheXbert checkpoint on an automatically selected device."""
    import torch
    import torch.nn as nn
    from transformers import BertConfig, BertModel, BertTokenizer

    class BertLabeler(nn.Module):
        def __init__(self, p=0.1):
            super().__init__()
            config = BertConfig.from_pretrained(str(tokenizer_dir))
            self.bert = BertModel(config)
            self.dropout = nn.Dropout(p)
            hidden_size = config.hidden_size
            self.linear_heads = nn.ModuleList(
                [nn.Linear(hidden_size, 4, bias=True) for _ in range(13)]
            )
            self.linear_heads.append(nn.Linear(hidden_size, 2, bias=True))

        def forward(self, source_padded, attention_mask):
            final_hidden = self.bert(
                input_ids=source_padded, attention_mask=attention_mask
            )[0]
            cls_hidden = final_hidden[:, 0, :]
            cls_hidden = self.dropout(cls_hidden)
            return [head(cls_hidden) for head in self.linear_heads]

    device = select_device()
    model = BertLabeler()
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False
    )
    state = checkpoint.get("model_state_dict", checkpoint)
    cleaned = {}
    for key, value in state.items():
        cleaned[key[7:] if key.startswith("module.") else key] = value
    model.load_state_dict(cleaned, strict=True)
    model.to(device)
    model.eval()
    tokenizer = BertTokenizer(vocab=str(Path(tokenizer_dir) / "vocab.txt"))
    return model, tokenizer, device


def tokenize_texts(texts, tokenizer):
    encoded = []
    for text in texts:
        clean = preprocess_text(text)
        tokens = tokenizer.tokenize(clean)
        if not tokens:
            ids = [tokenizer.cls_token_id, tokenizer.sep_token_id]
        else:
            ids = tokenizer.convert_tokens_to_ids(
                [tokenizer.cls_token] + tokens + [tokenizer.sep_token]
            )
            if len(ids) > 512:
                ids = ids[:511] + [tokenizer.sep_token_id]
        encoded.append(ids)
    return encoded


class TokenizedTextDataset:
    """Lightweight Dataset wrapper so DataLoader/num_workers are honored."""

    def __init__(self, encoded):
        self.encoded = encoded

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, index):
        return self.encoded[index]


def make_collate_fn(pad_id):
    def collate(batch):
        import torch

        max_len = max(len(seq) for seq in batch)
        input_ids = torch.full(
            (len(batch), max_len), pad_id, dtype=torch.long
        )
        attention_mask = torch.zeros(
            (len(batch), max_len), dtype=torch.long
        )
        for i, seq in enumerate(batch):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, : len(seq)] = 1
        return input_ids, attention_mask

    return collate


def label_texts(
    texts,
    model,
    tokenizer,
    device,
    batch_size=16,
    num_workers=0,
    amp=True,
    progress=True,
):
    """Predict 14 CheXbert labels for texts; returns (records, elapsed_sec)."""
    import torch
    from torch.utils.data import DataLoader

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")

    encoded = tokenize_texts(texts, tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    dataset = TokenizedTextDataset(encoded)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=make_collate_fn(pad_id),
        pin_memory=(device.type == "cuda"),
    )

    # Mixed precision is only ever enabled on CUDA.
    amp_enabled = bool(amp) and device.type == "cuda"
    all_preds = []
    total_batches = (len(encoded) + batch_size - 1) // batch_size
    started = time.monotonic()
    with torch.no_grad():
        for batch_idx, (input_ids, attention_mask) in enumerate(loader):
            input_ids = input_ids.to(device, non_blocking=(device.type == "cuda"))
            attention_mask = attention_mask.to(
                device, non_blocking=(device.type == "cuda")
            )
            if amp_enabled:
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    outputs = model(input_ids, attention_mask)
            else:
                outputs = model(input_ids, attention_mask)
            preds = [out.argmax(dim=1).tolist() for out in outputs]
            for row_idx in range(input_ids.shape[0]):
                record = {}
                for j, cond in enumerate(CONDITIONS):
                    cls_idx = preds[j][row_idx]
                    mapping = (
                        CLASS_TO_VALUE_2 if cond == "No Finding" else CLASS_TO_VALUE_4
                    )
                    record[cond] = mapping[int(cls_idx)]
                all_preds.append(record)
            if progress and ((batch_idx + 1) % 25 == 0 or batch_idx + 1 == total_batches):
                done = min((batch_idx + 1) * batch_size, len(encoded))
                print(
                    f"Labeling batch {batch_idx + 1}/{total_batches} "
                    f"({done}/{len(encoded)} reports)",
                    flush=True,
                )
    elapsed = time.monotonic() - started
    return all_preds, elapsed
