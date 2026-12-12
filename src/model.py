from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

from .dataset import IGNORE_INDEX

BASE_MODEL_NAME = "indobenchmark/indobert-base-p1"


@dataclass
class JointOutput:
    loss: torch.Tensor | None
    intent_logits: torch.Tensor
    slot_logits: torch.Tensor
    intent_loss: torch.Tensor | None = None
    slot_loss: torch.Tensor | None = None


class JointIndoBERT(nn.Module):
    """Shared IndoBERT encoder + 2 head klasifikasi (Intent & BIO Slot)."""

    def __init__(
        self,
        model_name: str = BASE_MODEL_NAME,
        num_intents: int = 12,
        num_tags: int = 11,
        dropout: float = 0.3,
        slot_loss_weight: float = 1.0,
        label_smoothing: float = 0.1,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = getattr(self.config, "hidden_size", None) or self.config.d_model

        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden, num_intents)
        self.slot_head = nn.Linear(hidden, num_tags)
        self.slot_loss_weight = slot_loss_weight

        self._intent_loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self._slot_loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

        if freeze_encoder:
            self.freeze_encoder()

    def freeze_encoder(self) -> None:
        """Freeze seluruh bobot IndoBERT (skenario Baseline)."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def parameter_stats(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        slot_labels: torch.Tensor | None = None,
        intent_labels: torch.Tensor | None = None,
        **_: object,
    ) -> JointOutput:
        hidden = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        hidden = self.dropout(hidden)

        intent_logits = self.intent_head(hidden[:, 0])  # posisi token [CLS]
        slot_logits = self.slot_head(hidden)            # setiap token di kalimat

        loss = intent_loss = slot_loss = None
        
        if intent_labels is not None and slot_labels is not None:
            intent_loss = self._intent_loss_fn(intent_logits, intent_labels)
            slot_loss = self._slot_loss_fn(
                slot_logits.view(-1, slot_logits.size(-1)),
                slot_labels.view(-1),
            )
            loss = intent_loss + self.slot_loss_weight * slot_loss

        return JointOutput(
            loss=loss,
            intent_logits=intent_logits,
            slot_logits=slot_logits,
            intent_loss=intent_loss,
            slot_loss=slot_loss,
        )