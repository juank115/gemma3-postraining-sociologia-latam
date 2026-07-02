# -*- coding: utf-8 -*-
"""
Extrae y trocea (chunking) el texto completo de los 54 PDF de "Docs IA" para
poder generar, a mayor escala, más pares de entrenamiento SFT/DPO (por ejemplo
usando un LLM -Claude, GPT, o el propio modelo- para generar preguntas y
respuestas por cada fragmento).

Uso:
    python extract_corpus_chunks.py --pdf_dir "Docs IA" --out chunks.jsonl

Cada línea de salida: {"documento": <nombre_pdf>, "chunk_id": <int>, "texto": <str>}
"""
import argparse
import json
import subprocess
import re
from pathlib import Path


def pdf_to_text(pdf_path: Path) -> str:
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            capture_output=True, text=True, timeout=120,
        )
        return result.stdout
    except Exception as e:
        print(f"[WARN] No se pudo extraer texto de {pdf_path.name}: {e}")
        return ""


def chunk_text(text: str, max_chars: int = 2500, overlap: int = 200):
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0 or end == len(text):
            break
    return [c for c in chunks if len(c.strip()) > 300]  # descarta fragmentos muy cortos (portadas, etc.)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf_dir", required=True, help="Carpeta con los PDF (ej. 'Docs IA')")
    ap.add_argument("--out", default="chunks.jsonl")
    ap.add_argument("--max_chars", type=int, default=2500)
    ap.add_argument("--overlap", type=int, default=200)
    args = ap.parse_args()

    pdf_dir = Path(args.pdf_dir)
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    print(f"Encontrados {len(pdfs)} PDF en {pdf_dir}")

    total_chunks = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for pdf in pdfs:
            text = pdf_to_text(pdf)
            if not text.strip():
                print(f"[INFO] Sin texto extraíble (probablemente escaneado sin OCR): {pdf.name}")
                continue
            chunks = chunk_text(text, args.max_chars, args.overlap)
            for i, chunk in enumerate(chunks):
                f.write(json.dumps({"documento": pdf.name, "chunk_id": i, "texto": chunk}, ensure_ascii=False) + "\n")
                total_chunks += 1
            print(f"{pdf.name}: {len(chunks)} fragmentos")

    print(f"\nTotal de fragmentos escritos en {args.out}: {total_chunks}")
    print("Siguiente paso sugerido: usar estos fragmentos como contexto para que un LLM "
          "genere pares instrucción/respuesta (SFT) y chosen/rejected (DPO) adicionales, "
          "ver 'generate_pairs_with_llm.py' (plantilla) en este mismo directorio.")


if __name__ == "__main__":
    main()
