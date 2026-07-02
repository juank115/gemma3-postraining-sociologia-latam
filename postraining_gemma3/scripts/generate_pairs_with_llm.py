# -*- coding: utf-8 -*-
"""
Plantilla para escalar el dataset SFT/DPO usando un LLM externo (ej. Claude)
como "generador" a partir de los fragmentos extraídos por extract_corpus_chunks.py.

Requiere: pip install anthropic
Requiere variable de entorno ANTHROPIC_API_KEY.

Uso:
    python generate_pairs_with_llm.py --chunks chunks.jsonl --n_per_chunk 2 \
        --out_sft datasets/sft_train_extra.jsonl \
        --out_dpo datasets/dpo_train_extra.jsonl

Este script es una PLANTILLA: revisa y ajusta el prompt según la calidad que
obtengas; siempre conviene una revisión humana de una muestra antes de usar
los datos generados para entrenar.
"""
import argparse
import json
import os
import re
import time


def parse_llm_json(raw: str):
    """El modelo puede envolver el JSON en ```json ...``` o añadir texto
    alrededor; extrae la primera lista JSON válida."""
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if fence:
        raw = fence.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("["), raw.rfind("]")
        if start != -1 and end > start:
            return json.loads(raw[start:end + 1])
        raise

SYSTEM_PROMPT = (
    "Eres un asistente experto en sociología y antropología latinoamericanas."
)

GEN_PROMPT_TEMPLATE = """A partir del siguiente fragmento de un documento académico
("{documento}"), genera {n} pares de instrucción-respuesta en español para
entrenar un modelo de lenguaje en sociología/antropología latinoamericana.

Para cada par, genera también una "respuesta rechazada": una respuesta
plausible pero genérica, superficial o eurocéntrica que un modelo NO afinado
en este corpus podría dar (sin citar autores ni conceptos específicos del
fragmento).

Devuelve SOLO un JSON con una lista de objetos con las claves:
"instruccion", "respuesta_buena", "respuesta_rechazada".

Fragmento:
\"\"\"
{texto}
\"\"\"
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--n_per_chunk", type=int, default=2)
    ap.add_argument("--out_sft", default="datasets/sft_train_extra.jsonl")
    ap.add_argument("--out_dpo", default="datasets/dpo_train_extra.jsonl")
    ap.add_argument("--model", default="claude-sonnet-5")
    ap.add_argument("--limit_chunks", type=int, default=None,
                     help="Útil para probar con pocos fragmentos antes de correr todo")
    args = ap.parse_args()

    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    chunks = [json.loads(l) for l in open(args.chunks, encoding="utf-8")]
    if args.limit_chunks:
        chunks = chunks[: args.limit_chunks]

    sft_out = open(args.out_sft, "w", encoding="utf-8")
    dpo_out = open(args.out_dpo, "w", encoding="utf-8")

    for c in chunks:
        prompt = GEN_PROMPT_TEMPLATE.format(
            documento=c["documento"], n=args.n_per_chunk, texto=c["texto"]
        )
        pairs = None
        for attempt in range(3):
            try:
                resp = client.messages.create(
                    model=args.model,
                    max_tokens=2000,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": prompt}],
                )
                pairs = parse_llm_json(resp.content[0].text)
                break
            except anthropic.RateLimitError:
                wait = 15 * (attempt + 1)
                print(f"[INFO] Rate limit, espero {wait}s...")
                time.sleep(wait)
            except Exception as e:
                print(f"[WARN] Intento {attempt + 1} falló para {c['documento']} "
                      f"chunk {c['chunk_id']}: {e}")
        if not pairs:
            continue

        for p in pairs:
            sft_out.write(json.dumps({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": p["instruccion"]},
                    {"role": "assistant", "content": p["respuesta_buena"]},
                ]
            }, ensure_ascii=False) + "\n")
            dpo_out.write(json.dumps({
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": p["instruccion"]},
                ],
                "chosen": [{"role": "assistant", "content": p["respuesta_buena"]}],
                "rejected": [{"role": "assistant", "content": p["respuesta_rechazada"]}],
            }, ensure_ascii=False) + "\n")

    sft_out.close()
    dpo_out.close()
    print("Listo. Revisa una muestra de los archivos generados antes de mezclarlos con el set semilla.")


if __name__ == "__main__":
    main()
