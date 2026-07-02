"""Construye datasets SFT y DPO a partir de las 127 preguntas del excel
(Corpus_preguntas_sociologia_antropologia.xlsx, hoja "Preguntas") y los
mezcla con los datasets semilla curados a mano (datasets/*_seed.jsonl).

Correcciones metodológicas respecto a la versión anterior:

1. **Holdout de evaluación**: se reservan N preguntas del excel (default 30,
   estratificadas por área) que NUNCA entran a train/val. Quedan en
   datasets/eval_holdout.jsonl para medir generalización real con
   evaluate_model.py --holdout_file.
2. **Deduplicación fuzzy**: se eliminan duplicados exactos y casi-duplicados
   (difflib ratio > 0.85 sobre pregunta normalizada) dentro del excel, entre
   excel y semilla, y entre train y val. El holdout solo admite preguntas sin
   parecido con la semilla (que ya se entrena).
3. **DPO sin plantillas**: este script ya no inventa respuestas rechazadas.
   Escribe datasets/dpo_pending.jsonl (prompt + chosen) y el script
   generate_rejected_with_base.py genera las rejected reales con el modelo
   base (respuestas genéricas auténticas, no 5 frases recicladas).

Uso:
    python build_dataset_from_excel.py [--holdout_size 30]

Salida:
    datasets/sft_train.jsonl, datasets/sft_val.jsonl
    datasets/dpo_pending_train.jsonl, datasets/dpo_pending_val.jsonl
    datasets/eval_holdout.jsonl
"""
import argparse
import difflib
import json
import random
import re
import unicodedata
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
EXCEL_PATH = ROOT.parent / "Corpus_preguntas_sociologia_antropologia.xlsx"
DATASETS_DIR = ROOT / "datasets"

SYSTEM_PROMPT = (
    "Eres un asistente experto en sociología y antropología latinoamericanas, "
    "formado en el corpus de pensamiento crítico, decolonial, de género y de "
    "memoria histórica de la región. Respondes con precisión conceptual, "
    "citando autores y evitando generalizaciones eurocéntricas cuando no "
    "correspondan."
)

FUZZY_THRESHOLD = 0.85


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_dup(question: str, pool_norm: list[str]) -> bool:
    qn = normalize(question)
    for other in pool_norm:
        if qn == other:
            return True
        if difflib.SequenceMatcher(None, qn, other).ratio() > FUZZY_THRESHOLD:
            return True
    return False


def load_excel_rows():
    wb = openpyxl.load_workbook(EXCEL_PATH, data_only=True)
    ws = wb["Preguntas"]
    rows = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row or not row[3]:
            continue
        area, subtema, doc, pregunta, respuesta, nivel, tipo = row[:7]
        rows.append(
            {
                "area": area,
                "subtema": subtema,
                "documento": doc,
                "pregunta": pregunta.strip(),
                "respuesta": respuesta.strip(),
                "nivel": nivel,
                "tipo": tipo,
            }
        )
    return rows


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, items):
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def seed_question(item):
    if "messages" in item:
        return item["messages"][1]["content"]
    return item["prompt"][1]["content"]


def to_sft_example(row):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["pregunta"]},
            {"role": "assistant", "content": row["respuesta"]},
        ]
    }


def to_dpo_pending(row):
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["pregunta"]},
        ],
        "chosen": [{"role": "assistant", "content": row["respuesta"]}],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout_size", type=int, default=30)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = load_excel_rows()
    print(f"Filas leídas del excel: {len(rows)}")

    # Semilla curada a mano (fuente de verdad: *_seed.jsonl).
    sft_seed_train = read_jsonl(DATASETS_DIR / "sft_train_seed.jsonl")
    sft_seed_val = read_jsonl(DATASETS_DIR / "sft_val_seed.jsonl")
    dpo_seed_train = read_jsonl(DATASETS_DIR / "dpo_train_seed.jsonl")
    dpo_seed_val = read_jsonl(DATASETS_DIR / "dpo_val_seed.jsonl")
    seed_norm = [
        normalize(seed_question(x))
        for x in sft_seed_train + sft_seed_val + dpo_seed_train + dpo_seed_val
    ]

    # 1) dedup interno del excel
    deduped, seen_norm = [], []
    for r in rows:
        if is_dup(r["pregunta"], seen_norm):
            continue
        deduped.append(r)
        seen_norm.append(normalize(r["pregunta"]))
    print(f"Tras dedup interno: {len(deduped)}")

    # 2) holdout estratificado por área, solo preguntas sin parecido con la
    #    semilla (la semilla se entrena: una pregunta similar contaminaría la
    #    evaluación).
    candidates = [r for r in deduped if not is_dup(r["pregunta"], seed_norm)]
    by_area = {}
    for r in candidates:
        by_area.setdefault(r["area"], []).append(r)
    total_cand = len(candidates)
    holdout = []
    for area, items in by_area.items():
        k = max(1, round(args.holdout_size * len(items) / total_cand))
        holdout.extend(rng.sample(items, min(k, len(items))))
    holdout = holdout[: args.holdout_size]
    holdout_ids = {id(r) for r in holdout}
    print(f"Holdout de evaluación: {len(holdout)} "
          f"({sum(1 for r in holdout if r['area'].startswith('Socio'))} sociología)")

    # 3) resto del excel, sin near-dups contra la semilla (van a train/val)
    trainable = [
        r for r in deduped
        if id(r) not in holdout_ids and not is_dup(r["pregunta"], seed_norm)
    ]
    dropped = len(deduped) - len(holdout) - len(trainable)
    print(f"Excel entrenable: {len(trainable)} (descartados por parecido con semilla: {dropped})")

    # 4) split train/val y dedup val-vs-train
    rng.shuffle(trainable)
    n_val = max(1, round(len(trainable) * args.val_ratio))
    excel_val, excel_train = trainable[:n_val], trainable[n_val:]
    train_norm = [normalize(r["pregunta"]) for r in excel_train] + seed_norm
    excel_val = [r for r in excel_val if not is_dup(r["pregunta"], train_norm)]

    # 5) salida SFT
    write_jsonl(DATASETS_DIR / "sft_train.jsonl",
                sft_seed_train + [to_sft_example(r) for r in excel_train])
    write_jsonl(DATASETS_DIR / "sft_val.jsonl",
                sft_seed_val + [to_sft_example(r) for r in excel_val])

    # 6) salida DPO pendiente de rejected (los genera el modelo base)
    write_jsonl(DATASETS_DIR / "dpo_pending_train.jsonl",
                [to_dpo_pending(r) for r in excel_train])
    write_jsonl(DATASETS_DIR / "dpo_pending_val.jsonl",
                [to_dpo_pending(r) for r in excel_val])

    # 7) holdout con metadatos completos
    write_jsonl(DATASETS_DIR / "eval_holdout.jsonl", holdout)

    print(f"sft_train: {len(sft_seed_train) + len(excel_train)}  "
          f"sft_val: {len(sft_seed_val) + len(excel_val)}")
    print(f"dpo_pending_train: {len(excel_train)}  dpo_pending_val: {len(excel_val)}")
    print("Siguiente paso: python generate_rejected_with_base.py")


if __name__ == "__main__":
    main()
