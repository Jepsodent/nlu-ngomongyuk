from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100


@dataclass(frozen=True)
class LabelSet:
    intents: list[str]
    bio_tags: list[str]

    @classmethod
    def from_file(cls, path: Path | str) -> "LabelSet":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        data = raw.get("labels", raw)
        return cls(intents=list(data["intents"]), bio_tags=list(data["bio_tags"]))

    def save(self, path: Path | str) -> None:
        Path(path).write_text(
            json.dumps(
                {"intents": self.intents, "bio_tags": self.bio_tags},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @property
    def intent_to_id(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.intents)}

    @property
    def tag_to_id(self) -> dict[str, int]:
        return {tag: i for i, tag in enumerate(self.bio_tags)}

    @property
    def id_to_intent(self) -> dict[int, str]:
        return dict(enumerate(self.intents))

    @property
    def id_to_tag(self) -> dict[int, str]:
        return dict(enumerate(self.bio_tags))

    @property
    def num_intents(self) -> int:
        return len(self.intents)

    @property
    def num_tags(self) -> int:
        return len(self.bio_tags)


@dataclass
class Example:
    text: str
    tokens: list[str]
    intent: str
    tags: list[str]
    structure_id: str = ""


def read_jsonl(path: Path | str) -> list[Example]:
    rows: list[Example] = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if len(row["tokens"]) != len(row["tags"]):
                raise ValueError(f"Panjang token & tag beda di: {row['text']!r}")
            rows.append(
                Example(
                    text=row["text"],
                    tokens=row["tokens"],
                    intent=row["intent"],
                    tags=row["tags"],
                    structure_id=row.get("structure_id", ""),
                )
            )
    return rows


class JointDataset(Dataset):
    def __init__(
        self,
        examples: list[Example],
        tokenizer,
        labels: LabelSet,
        max_length: int = 64,
    ) -> None:
        self.examples = examples
        self.labels = labels
        self.max_length = max_length

        intent_to_id = labels.intent_to_id
        tag_to_id = labels.tag_to_id
        self._items: list[dict] = []
        self._word_ids: list[list[int | None]] = []

        for idx, ex in enumerate(examples):
            encoded = tokenizer(
                ex.tokens,
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
            )
            word_ids = encoded.word_ids()
            slot_labels: list[int] = []
            prev_word = None
            for word_id in word_ids:
                if word_id is None or word_id == prev_word:
                    slot_labels.append(IGNORE_INDEX)
                else:
                    slot_labels.append(tag_to_id[ex.tags[word_id]])
                prev_word = word_id

            self._items.append(
                {
                    "input_ids": encoded["input_ids"],
                    "attention_mask": encoded["attention_mask"],
                    "slot_labels": slot_labels,
                    "intent_label": intent_to_id[ex.intent],
                    "index": idx,
                }
            )
            self._word_ids.append(word_ids)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict:
        return self._items[idx]

    def word_ids_for(self, idx: int) -> list[int | None]:
        return self._word_ids[idx]


# padding by dataloader batch terpanjang, 0 biar dihiraukan
@dataclass
class Collator:
    pad_token_id: int = 0

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        width = max(len(b["input_ids"]) for b in batch)
        input_ids, attention, slots = [], [], []
        for b in batch:
            pad = width - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [self.pad_token_id] * pad)
            attention.append(b["attention_mask"] + [0] * pad)
            slots.append(b["slot_labels"] + [IGNORE_INDEX] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "slot_labels": torch.tensor(slots, dtype=torch.long),
            "intent_labels": torch.tensor([b["intent_label"] for b in batch], dtype=torch.long),
            "index": torch.tensor([b["index"] for b in batch], dtype=torch.long),
        }