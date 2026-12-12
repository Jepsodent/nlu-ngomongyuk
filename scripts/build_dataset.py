from __future__ import annotations
import argparse
import json
import random
import re
import unicodedata
from collections import Counter
from dataclasses import asdict , dataclass
from pathlib import Path



#1. Kontrak LABEL
INTENTS: list[str] = [
    "greeting",
    "query_menu",
    "recommendation",
    "add_order",
    "remove_item",
    "update_quantity",
    "update_note",
    "order_summary",
    "confirm_order",
    "cancel_order",
    "repeat",
    "other",
]

SLOT_TYPES: list[str] = [
    "menu",
    "quantity",
    "variant",
    "menu_number",
    "menu_ref",
]

# 11 tag: ["O", "B-menu", "I-menu", "B-quantity", "I-quantity", ...] sesuai slot 
BIO_TAGS: list[str] = ["O"] + [
    f"{prefix}-{slot}" for slot in SLOT_TYPES for prefix in ("B", "I")
]
# 2. NORMALISASI & TOKENISASI

#pisahin kata dan tanda baca 
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

def normalize_text(text:str) -> str: 
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip().lower()

def tokenize(text: str) -> list[str]: 
    return _TOKEN_RE.findall(normalize_text(text))

#3. Dict Pengisi SLOT & Kalimat 
#Selain 5 menu utama dari menu.json, kita tambahin menu umum biar pas train slot head belajar dari konteks kalimat bukan 5 menu doang. 

EXTRA_TRAIN_MENUS: tuple[str, ...] = (
    "nasi goreng",
    "mie goreng",
    "kentang goreng",
    "ayam bakar",
    "sosis goreng",
    "chicken nugget",
    "burger ayam",
    "roti bakar",
    "pisang goreng",
    "kopi susu",
    "kopi hitam",
    "jus jeruk",
    "jus alpukat",
    "lemon tea",
    "teh tarik",
    "es jeruk",
    "es krim cokelat",
    "es kopi",
    "kentang keju",
    "mie ayam",
)

#15 menu yang bakal dipake buat uji robustness 
OOV_TEST_MENUS: tuple[str, ...] = (
    "sate ayam",
    "bakso urat",
    "soto betawi",
    "matcha latte",
    "seblak ceker",
    "martabak manis",
    "nasi uduk",
    "dimsum udang",
    "es cincau",
    "bubur ayam",
    "spaghetti bolognese",
    "tahu crispy",
    "milkshake stroberi",
    "cireng bumbu",
    "rawon daging",
)

QUANTITIES: tuple[str, ...] = (
    "satu", "dua", "tiga", "empat", "lima", "enam",
    "1", "2", "3", "4", "5", "sepasang", "dobel",
)

VARIANTS_GENERAL: tuple[str, ...] = (
    "pedas", "original", "tanpa es", "less sugar", "tanpa gula",
    "hangat", "dingin", "extra saus", "tanpa tulang", "extra keju",
    "tanpa acar", "tanpa saus", "manis", "segar", "seger", "tidak pedas",
)

# Khusus untuk intent 'recommendation' ("menu yang {variant} apa?")
TASTE_VARIANTS: tuple[str, ...] = (
    "manis", "pedas", "segar", "seger", "dingin", "hangat", "original",
)

#untuk daftar menu/ rekomendasi (aman buat add order & query menu) intent
REF_PHRASES_MENU: tuple[str, ...] = (
    "yang pertama", "yang kedua", "yang ketiga",
    "yang terakhir", "yang tadi", "yang barusan",
)

#Buat update quantity, update note, sama remove item intent
REF_PHRASES_CART: tuple[str, ...] = REF_PHRASES_MENU + (
    "pesanan pertama", "pesanan terakhir", "item pertama", "item terakhir",
)

#  kalimat yang bukan slot (dilabelin "O"), termasuk string kosong ""
POLITE_WORDS: tuple[str, ...] = ("", "", "tolong", "permisi", "maaf")
ADDR_WORDS: tuple[str, ...] = ("", "", "mbak", "mas", "kak")
TAIL_WORDS: tuple[str, ...] = ("", "", "ya", "dong", "aja", "deh", "nih")

@dataclass
class DatasetRow: 
    text: str
    tokens: list[str]
    intent: str
    tags: list[str]
    structure_id: str
    split: str

_NUM_WORDS: dict[int, str] = {
    1: "satu", 2: "dua", 3: "tiga", 4: "empat", 5: "lima",
    6: "enam", 7: "tujuh", 8: "delapan", 9: "sembilan", 10: "sepuluh",
    11: "sebelas", 12: "dua belas", 13: "tiga belas", 14: "empat belas",
    15: "lima belas", 16: "enam belas",
}


#buat surfaces dan numbers: 
# surfaces =[
    # gabungan nama menu + aliases cth: 
    # "ayam crispy", "crispy", "krispi", "ayam krispi", "ayam goreng", "ayam",
# ]
# numbers = [
#      buat bikin {num}
#     "nomor 1", "nomor satu",    
#     "nomer 1", "nomer satu",
#     "no 1",    "no satu",
# ]
def load_menu_surfaces(menu_path: Path) -> tuple[list[str], list[str]]: 
    # ambil smua nama + alias 5 menu aplikasi dan bentuk slot {num}
    raw=  json.loads(menu_path.read_text(encoding="utf-8"))
    surfaces: list[str] = []
    numbers: list[str] = []

    for item in raw["items"]: 
        surfaces.append(normalize_text(item["name"]))
        for alias in item.get("aliases", []): 
            surfaces.append(normalize_text(alias)) 
    # buat num  dataset (langsung aja 1-16 gausah cek menu.json lagi (max 16) -> generate 1-16 biar datanya robust)

    for num in range(1,17): 
        word = _NUM_WORDS[num]
        for prefix in ("nomor", "nomer", "no"):
            numbers.append(f"{prefix} {num}")
            numbers.append(f"{prefix} {word}")
    return list(dict.fromkeys(surfaces)), numbers

# baca structure.json fungsinya cm klmpkin structure per intent sama ngitung yg di verified brp sama notes nya brp
def load_structures(path: Path) -> tuple[dict[str, list[dict]], dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    by_intent: dict[str, list[dict]] = {intent: [] for intent in INTENTS}
    verified, noted = 0, 0

    for intent, rows in raw.get("intents", raw).items():
        if intent not in by_intent:
            raise ValueError(f"Intent tidak dikenal di {path.name}: {intent}")
        by_intent[intent] = rows
        verified += sum(1 for r in rows if r.get("verified"))
        noted += sum(1 for r in rows if str(r.get("review_note", "")).strip())

    audit = {
        "file_loaded": path.name,
        "total_structures": sum(len(v) for v in by_intent.values()),
        "verified_structures": verified,
        "structures_with_review_notes": noted,
    }
    return by_intent, audit

# group split per structure id -> trian/test/val (9:3:3)
def split_structures(
    by_intent: dict[str, list[dict]], seed: int = 42
) -> dict[str, dict[str, list[dict]]]:
    rng = random.Random(seed)
    splits: dict[str, dict[str, list[dict]]] = {"train": {}, "val": {}, "test": {}}

    for intent in INTENTS:
        structs = list(by_intent[intent])

        # Cek apakah semua struktur sudah punya key "split" yang valid
        has_manual_split = True
        for s in structs:
            if s.get("split") not in ("train", "val", "test"):
                has_manual_split = False
                break

        if has_manual_split:
            splits["train"][intent] = []
            splits["val"][intent] = []
            splits["test"][intent] = []
            for s in structs:
                splits[s["split"]][intent].append(s)
            continue

        # Kalau belum ada "split" manual, acak 9 : 3 : 3
        rng.shuffle(structs)
        n_val = max(2, round(len(structs) * 0.20))
        n_test = max(2, round(len(structs) * 0.20))
        n_train = len(structs) - n_val - n_test

        splits["train"][intent] = structs[:n_train]
        splits["val"][intent] = structs[n_train : n_train + n_val]
        splits["test"][intent] = structs[n_train + n_val :]

    return splits


# 5. RENDER KALIMAT & AUTO-BIO TAGGING
_CHOICE_RE = re.compile(r"\[([^\[\]]+)\]")
_SLOT_RE = re.compile(r"\{(\w+)\}")
_SLOT_MAP = {
    "menu": "menu",
    "qty": "quantity",
    "variant": "variant",
    "num": "menu_number",
    "ref": "menu_ref",
}


def fill_slot(
    name: str,
    intent: str,
    after: str,
    app_menus: list[str],
    extra_menus: list[str],
    numbers: list[str],
    rng: random.Random,
) -> str:
    if name == "menu":
        if app_menus and (not extra_menus or rng.random() < 0.6):
            return rng.choice(app_menus)
        return rng.choice(extra_menus)
    if name == "qty":
        return rng.choice(QUANTITIES)
    if name == "variant":
        return rng.choice(TASTE_VARIANTS if intent == "recommendation" else VARIANTS_GENERAL)
    if name == "num":
        return rng.choice(numbers)
    if name == "ref":
        pool = REF_PHRASES_MENU if intent in ("add_order", "query_menu") else REF_PHRASES_CART
        if after.lstrip().startswith("tadi"):
            pool = tuple(p for p in pool if "tadi" not in p and "barusan" not in p)
        return rng.choice(pool)
    if name in ("polite", "addr", "tail"):
        return rng.choice({"polite": POLITE_WORDS, "addr": ADDR_WORDS, "tail": TAIL_WORDS}[name])
    raise ValueError(f"Placeholder tidak dikenal: {{{name}}}")


def render_bio(
    pattern: str,
    intent: str,
    app_menus: list[str],
    extra_menus: list[str],
    numbers: list[str],
    rng: random.Random,
) -> tuple[list[str], list[str]]:
    text = _CHOICE_RE.sub(lambda m: rng.choice(m.group(1).split("|")), pattern)
    chunks: list[tuple[str, str | None]] = []
    pos = 0
    for m in _SLOT_RE.finditer(text):
        if text[pos : m.start()].strip():
            chunks.append((text[pos : m.start()], None))
        val = fill_slot(m.group(1), intent, text[m.end() :], app_menus, extra_menus, numbers, rng)
        if val.strip():
            chunks.append((val, _SLOT_MAP.get(m.group(1))))
        pos = m.end()
    if text[pos:].strip():
        chunks.append((text[pos:], None))

    tokens, tags = [], []
    for chunk, slot in chunks:
        words = tokenize(chunk)
        if not words:
            continue
        tokens.extend(words)
        tags.extend(
            ["O"] * len(words)
            if slot is None
            else [f"B-{slot}"] + [f"I-{slot}"] * (len(words) - 1)
        )
    return tokens, tags



# 6. GENERATE KALIMAT UNIK & UJI ROBUSTNESS
_SLANG_O_MAP: dict[str, tuple[str, ...]] = {
    "saya": ("gw", "gue"),
    "aku": ("gw", "gue"),
    "nggak": ("ga", "gak"),
    "tidak": ("ga", "gak"),
    "pesan": ("pesen", "order"),
    "kalau": ("kalo",),
    "pakai": ("pake",),
    "sama": ("ama",),
    "mau": ("pengen",),
    "mbak": ("mba",),
    "mas": ("bang", "bro"),
    "batal": ("cancel",),
    "batalin": ("cancel",),
    "ulang": ("ulangi", "repeat"),
    "tolong": ("please",),
}

_SLANG_SLOT_MAP: dict[str, tuple[str, ...]] = {
    "tanpa": ("no",),
    "pedas": ("pedes", "spicy"),
    "satu": ("1", "one"),
    "dua": ("2", "two"),
    "tiga": ("3", "three"),
    "empat": ("4", "four"),
    "lima": ("5", "five"),
}

#Generate kalimat unik per split based structure id masing"
def build_split_rows(
    split_name: str,
    intent_structs: dict[str, list[dict]],
    app_menus: list[str],
    extra_menus: list[str],
    numbers: list[str],
    per_structure: int,
    seen_texts: set[str],
    rng: random.Random,
) -> list[DatasetRow]:
    rows: list[DatasetRow] = []
    for intent, structs in intent_structs.items():
        for st in structs:
            added, attempts = 0, 0
            max_attempts = per_structure * 20
            while added < per_structure and attempts < max_attempts:
                attempts += 1
                tokens, tags = render_bio(
                    st["pattern"], intent, app_menus, extra_menus, numbers, rng
                )
                text = " ".join(tokens)
                if not tokens or text in seen_texts:
                    continue
                seen_texts.add(text)
                rows.append(
                    DatasetRow(
                        text=text,
                        tokens=tokens,
                        intent=intent,
                        tags=tags,
                        structure_id=st["structure_id"],
                        split=split_name,
                    )
                )
                added += 1
    rng.shuffle(rows)
    return rows

# Set Robustness 1: struktur test + menu baru yang belum pernah dilihat waktu train (yg di tes cuma menu baru jadi intent yg ga ada menu di skip )
def build_oov_rows(
    test_structs: dict[str, list[dict]],
    numbers: list[str],
    per_structure: int,
    seen_texts: set[str],
    rng: random.Random,
) -> list[DatasetRow]:
    menu_only = {
        intent: [st for st in structs if "{menu}" in st["pattern"]]
        for intent, structs in test_structs.items()
    }
    return build_split_rows(
        "test_oov_menu", menu_only, [], list(OOV_TEST_MENUS), numbers, per_structure, seen_texts, rng
    )

# Set Robustness 2: kalimat test diubah ke ragam slang/singkatan/campur inggris (1-to-1 token).
def build_slang_rows(
    test_rows: list[DatasetRow], limit: int, rng: random.Random
) -> list[DatasetRow]:
    rows: list[DatasetRow] = []
    for r in test_rows:
        new_tokens, changed = [], False
        for tok, tag in zip(r.tokens, r.tags):
            if tag == "O" and tok in _SLANG_O_MAP and rng.random() < 0.7:
                new_tokens.append(rng.choice(_SLANG_O_MAP[tok]))
                changed = True
            elif (
                tag in ("B-quantity", "B-variant", "I-variant")
                and tok in _SLANG_SLOT_MAP
                and rng.random() < 0.6
            ):
                new_tokens.append(rng.choice(_SLANG_SLOT_MAP[tok]))
                changed = True
            else:
                new_tokens.append(tok)
        if changed:
            rows.append(
                DatasetRow(
                    text=" ".join(new_tokens),
                    tokens=new_tokens,
                    intent=r.intent,
                    tags=list(r.tags),
                    structure_id=r.structure_id,
                    split="test_slang",
                )
            )
        if len(rows) >= limit:
            break
    return rows

#7. Save dataset & STATISTIK ANTI-LEAKAGE (buat laporan bab 2)
def write_jsonl(path: Path, rows: list[DatasetRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


def build_stats(parts: dict[str, list[DatasetRow]], audit: dict) -> dict:
    train_structs = {r.structure_id for r in parts["train"]}
    val_structs = {r.structure_id for r in parts["val"]}
    test_structs = {r.structure_id for r in parts["test"]}
    train_texts = {r.text for r in parts["train"]}

    return {
        "counts": {name: len(rows) for name, rows in parts.items()},
        "leakage_check": {
            "structure_overlap_train_val": len(train_structs & val_structs),
            "structure_overlap_train_test": len(train_structs & test_structs),
            "structure_overlap_val_test": len(val_structs & test_structs),
            "text_overlap_train_val": sum(1 for r in parts["val"] if r.text in train_texts),
            "text_overlap_train_test": sum(1 for r in parts["test"] if r.text in train_texts),
        },
        "intent_distribution": {
            name: dict(Counter(r.intent for r in rows).most_common())
            for name, rows in parts.items()
        },
        "slot_distribution": {
            name: dict(
                Counter(t[2:] for r in rows for t in r.tags if t.startswith("B-")).most_common()
            )
            for name, rows in parts.items()
        },
        "labels": {"intents": INTENTS, "slot_types": SLOT_TYPES, "bio_tags": BIO_TAGS},
        "audit": audit,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Generate NLU dataset anti-leakage")
    p.add_argument("--structures", type=Path, default=Path("data/structures.json"))
    p.add_argument("--menu", type=Path, default=Path("data/menu.json"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-per-struct", type=int, default=35)
    p.add_argument("--eval-per-struct", type=int, default=30)
    p.add_argument("--oov-per-struct", type=int, default=12)
    p.add_argument("--slang-limit", type=int, default=150)
    args = p.parse_args()

    rng = random.Random(args.seed)
    app_menus, numbers = load_menu_surfaces(args.menu)
    by_intent, audit = load_structures(args.structures)
    splits = split_structures(by_intent, seed=args.seed)

    seen_texts: set[str] = set()
    parts: dict[str, list[DatasetRow]] = {
        "train": build_split_rows(
            "train", splits["train"], app_menus, list(EXTRA_TRAIN_MENUS), numbers, args.train_per_struct, seen_texts, rng
        ),
        "val": build_split_rows(
            "val", splits["val"], app_menus, list(EXTRA_TRAIN_MENUS), numbers, args.eval_per_struct, seen_texts, rng
        ),
        "test": build_split_rows(
            "test", splits["test"], app_menus, list(EXTRA_TRAIN_MENUS), numbers, args.eval_per_struct, seen_texts, rng
        ),
    }
    parts["test_oov_menu"] = build_oov_rows(
        splits["test"], numbers, args.oov_per_struct, seen_texts, rng
    )
    parts["test_slang"] = build_slang_rows(parts["test"], args.slang_limit, rng)

    for name, rows in parts.items():
        write_jsonl(args.out / f"{name}.jsonl", rows)

    stats = build_stats(parts, audit)
    (args.out / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Selesai generate dataset:", stats["counts"])
    print("Leakage check (harus 0 semua):", stats["leakage_check"])


if __name__ == "__main__":
    main()