# -*- coding: utf-8 -*-
"""
Evalúa un modelo (base, SFT o DPO) contra el corpus de 127 preguntas de
Corpus_preguntas_sociologia_antropologia.xlsx, generando un CSV con las
respuestas del modelo junto a la respuesta de referencia para revisión
manual o para pasarlo por un LLM-juez.

Uso:
    python evaluate_model.py \
        --model_id google/gemma-3-1b-it \
        --adapter outputs/dpo-gemma3 \
        --questions ../Corpus_preguntas_sociologia_antropologia.xlsx \
        --out resultados_eval.csv
"""
import argparse
import csv
import torch
import openpyxl
from transformers import AutoTokenizer, BitsAndBytesConfig


def load_model_for_eval(model_id, adapter, use_qlora=True):
    bnb_config = None
    if use_qlora:
        bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    common = dict(quantization_config=bnb_config, torch_dtype=torch.bfloat16, device_map={"": 0} if torch.cuda.is_available() else "cpu")
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_id, **common)
    except Exception:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **common)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="google/gemma-3-1b-it")
    ap.add_argument("--adapter", default=None, help="Carpeta del adapter LoRA (SFT o DPO); omitir para modelo base")
    ap.add_argument("--questions", default="../Corpus_preguntas_sociologia_antropologia.xlsx")
    ap.add_argument("--out", default="resultados_eval.csv")
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--limit", type=int, default=None, help="Evaluar solo las primeras N preguntas (pruebas rápidas)")
    ap.add_argument("--holdout_file", default=None,
                     help="JSONL con el holdout (datasets/eval_holdout.jsonl); evalúa SOLO esas "
                          "preguntas, que nunca entraron a train/val — mide generalización real")
    ap.add_argument("--no_qlora", action="store_true", help="Desactiva 4-bit (requiere más VRAM)")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = load_model_for_eval(args.model_id, args.adapter, use_qlora=not args.no_qlora)

    wb = openpyxl.load_workbook(args.questions)
    ws = wb["Preguntas"]
    rows = list(ws.iter_rows(min_row=2, values_only=True))
    if args.holdout_file:
        import json
        with open(args.holdout_file, encoding="utf-8") as hf:
            holdout_qs = {json.loads(l)["pregunta"].strip() for l in hf if l.strip()}
        rows = [r for r in rows if r[3] and r[3].strip() in holdout_qs]
        print(f"Filtrado a holdout: {len(rows)} preguntas")
    if args.limit:
        rows = rows[: args.limit]

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["area", "subtema", "documento_fuente", "pregunta",
                          "respuesta_referencia", "nivel", "tipo", "respuesta_modelo"])
        for area, subtema, fuente, pregunta, referencia, nivel, tipo in rows:
            messages = [
                {"role": "system", "content": "Eres un asistente experto en sociología y antropología latinoamericanas."},
                {"role": "user", "content": pregunta},
            ]
            inputs = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
            ).to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            respuesta = tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            writer.writerow([area, subtema, fuente, pregunta, referencia, nivel, tipo, respuesta])
            print(f"[OK] {subtema[:40]:40s} -> {len(respuesta)} caracteres generados")

    print(f"\nResultados guardados en {args.out}. Revísalos manualmente o pásalos por un LLM-juez "
          "comparando 'respuesta_modelo' contra 'respuesta_referencia'.")


if __name__ == "__main__":
    main()
