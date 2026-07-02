# -*- coding: utf-8 -*-
"""Genera las respuestas "rejected" del dataset DPO usando el MODELO BASE
(sin afinar): su respuesta genérica real es exactamente el comportamiento que
DPO debe desincentivar, a diferencia de plantillas sintéticas recicladas que
hacen la tarea trivialmente separable (rewards/accuracies 100% en <1 epoch).

Lee datasets/dpo_pending_{train,val}.jsonl (prompt + chosen, generados por
build_dataset_from_excel.py), genera rejected con el base, y escribe los
datasets DPO finales mezclando con la semilla curada (*_seed.jsonl).

Uso:
    python generate_rejected_with_base.py --model_id google/gemma-3-1b-it

En una RTX 3050 4GB tarda ~10-15s por pregunta (~25 min para ~120 pares).
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "datasets"

# Sin el system prompt experto: queremos la respuesta genérica que daría el
# base "en frío", que es lo que el modelo alineado debe superar.
EVAL_SYSTEM = "Eres un asistente útil."


def load_base(model_id, use_qlora=True):
    bnb = None
    if use_qlora:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        attn_implementation="eager",
    )
    model.eval()
    return model


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, items):
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def generate_rejected(model, tokenizer, question, max_new_tokens):
    messages = [
        {"role": "system", "content": EVAL_SYSTEM},
        {"role": "user", "content": question},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def process(split, model, tokenizer, max_new_tokens):
    pending = read_jsonl(DATASETS_DIR / f"dpo_pending_{split}.jsonl")
    seed = read_jsonl(DATASETS_DIR / f"dpo_{split}_seed.jsonl")
    out_path = DATASETS_DIR / f"dpo_{split}.jsonl"

    done = []
    for i, item in enumerate(pending, 1):
        question = item["prompt"][1]["content"]
        rejected = generate_rejected(model, tokenizer, question, max_new_tokens)
        if not rejected:
            print(f"[WARN] rejected vacío, salto: {question[:60]}")
            continue
        done.append({
            "prompt": item["prompt"],
            "chosen": item["chosen"],
            "rejected": [{"role": "assistant", "content": rejected}],
        })
        print(f"[{split} {i}/{len(pending)}] {question[:55]:55s} -> {len(rejected)} chars")

    write_jsonl(out_path, seed + done)
    print(f"{out_path.name}: {len(seed)} semilla + {len(done)} generados = {len(seed) + len(done)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="google/gemma-3-1b-it")
    ap.add_argument("--max_new_tokens", type=int, default=220)
    ap.add_argument("--no_qlora", action="store_true")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = load_base(args.model_id, use_qlora=not args.no_qlora)

    process("train", model, tokenizer, args.max_new_tokens)
    process("val", model, tokenizer, args.max_new_tokens)


if __name__ == "__main__":
    main()
