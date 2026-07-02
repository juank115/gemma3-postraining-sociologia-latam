# Post-training de Gemma 3 (SFT + DPO) — Sociología y antropología latinoamericanas

Post-entrenamiento de `google/gemma-3-1b-it` con **SFT** (fine-tuning
supervisado) y **DPO** (Direct Preference Optimization) sobre un corpus de
sociología y antropología latinoamericanas (teoría decolonial, feminismos,
memoria histórica del conflicto armado, campesinado, migración, desigualdad),
entrenado localmente con QLoRA 4-bit en una GPU de 4GB (RTX 3050 laptop).

## Contenido

| Ruta | Qué es |
|---|---|
| `Corpus_preguntas_sociologia_antropologia.xlsx` | Corpus de 127 preguntas con respuestas de referencia, por área/subtema/nivel |
| `postraining_gemma3/datasets/` | Datasets SFT y DPO (semilla curada + derivados del excel, con dedup y holdout) |
| `postraining_gemma3/datasets/eval_holdout.jsonl` | 30 preguntas reservadas SOLO para evaluación (nunca entrenadas) |
| `postraining_gemma3/scripts/` | Pipeline completo: construcción de datasets, entrenamiento SFT/DPO, evaluación |
| `postraining_gemma3/outputs/sft-gemma3-1b/` | Adapter LoRA resultante del SFT |
| `postraining_gemma3/outputs/dpo-gemma3-1b/` | Adapter LoRA final (SFT + DPO) |
| `postraining_gemma3/outputs/eval_holdout_*.csv` | Respuestas de base/SFT/DPO sobre el holdout, para comparación |

## Resultados (holdout de 30 preguntas nunca vistas)

- **SFT**: eval_loss 1.73 — el modelo adopta registro académico directo,
  sin relleno conversacional.
- **DPO**: eval_loss 0.42, margen chosen/rejected 0.70 — los rejected se
  generaron con el modelo base (respuestas genéricas reales, recortadas a
  longitud comparable para evitar sesgo de longitud), no con plantillas.
- Cualitativo: el modelo base divaga y alucina citas; SFT/DPO responden
  directo y sin inventar fuentes, aunque con 1B de parámetros y ~120
  ejemplos el contenido específico sigue limitado. Para mejorar contenido:
  escalar el dataset con los 54 PDF del corpus documental y/o modelo más
  grande (ver README de scripts).

## Uso

Documentación completa del pipeline, hiperparámetros y notas de
Windows/GPUs de 4GB en [`postraining_gemma3/scripts/README.md`](postraining_gemma3/scripts/README.md).

```bash
cd postraining_gemma3/scripts
pip install -r requirements.txt
python build_dataset_from_excel.py        # datasets con dedup + holdout
python generate_rejected_with_base.py     # rejected reales con el modelo base
python train_sft.py --model_id google/gemma-3-1b-it ...
python train_dpo.py --model_id google/gemma-3-1b-it --sft_adapter ...
python evaluate_model.py --holdout_file ../datasets/eval_holdout.jsonl ...
```

Requiere aceptar la licencia de Gemma en Hugging Face y estar logueado
(`huggingface-cli login`).
