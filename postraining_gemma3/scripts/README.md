# Post-training (SFT + DPO) — Gemma 3 sobre corpus de sociología y antropología latinoamericana

Este pipeline usa como base documental los 54 PDF de la carpeta **"Docs IA"**
(crónicas de Indias, teoría decolonial, feminismos latinoamericanos, memoria
histórica del conflicto armado, campesinado, migración, desigualdad,
educación, ciencia-tecnología-sociedad, entre otros) para:

1. Afinar un modelo **Gemma 3** con **SFT** (fine-tuning supervisado).
2. Alinear preferencias con **DPO** (Direct Preference Optimization) partiendo del modelo SFT.
3. Evaluar el resultado con el corpus de 127 preguntas ya entregado
   (`Corpus_preguntas_sociologia_antropologia.xlsx`).

## 0. Estado actual de los datos (importante)

Los datasets de `datasets/` se construyen con dos fuentes:

1. **Semilla curada a mano** (`*_seed.jsonl`): 36 train + 3 val por etapa,
   con rejected escritos manualmente (sutiles y específicos).
2. **Excel de 127 preguntas**, procesado por `build_dataset_from_excel.py`:
   - Deduplicación fuzzy (interna, contra la semilla, y val-vs-train).
   - **Holdout de evaluación**: 30 preguntas estratificadas por área quedan
     en `eval_holdout.jsonl` y NUNCA entran a train/val — son la única
     medida honesta de generalización, porque el resto del excel se entrena.
   - Los rejected del DPO NO son plantillas sintéticas: los genera el
     **modelo base** con `generate_rejected_with_base.py`. Su respuesta
     genérica real es exactamente lo que DPO debe desincentivar; con
     plantillas recicladas la tarea es trivialmente separable
     (rewards/accuracies llega a 100% en menos de 1 epoch y el margen no
     significa nada).

| Archivo | Ítems | Uso |
|---|---|---|
| `sft_train.jsonl` / `sft_val.jsonl` | ~113 / ~11 | Fine-tuning supervisado (formato chat) |
| `dpo_train.jsonl` / `dpo_val.jsonl` | ~113 / ~11 | Preferencias chosen/rejected |
| `eval_holdout.jsonl` | 30 | Solo evaluación (nunca entrenar con esto) |

Reconstrucción de los datasets:

```bash
python build_dataset_from_excel.py       # dedup + holdout + SFT + DPO pendiente
python generate_rejected_with_base.py    # rejected reales con el base (GPU, ~25 min)
```

**~120 ejemplos por etapa siguen siendo pocos.** Para un post-training serio
se recomienda escalar a al menos **300-1000+ ejemplos por etapa**. Para eso:

1. Corre `extract_corpus_chunks.py` sobre la carpeta "Docs IA" completa para
   trocear los 54 PDF en fragmentos de texto (~2500 caracteres c/u).
   Requiere el binario `pdftotext` (poppler) instalado y en el PATH.
   - Nota: unos 10 PDF son escaneados sin capa de texto (ej. "Cristóbal
     Colón", "Operación Cóndor", "Tupac Amaru", "trochas y fusiles") y no
     producirán fragmentos sin pasarlos antes por OCR.
2. Usa `generate_pairs_with_llm.py` (plantilla con Claude, adaptable a otro
   LLM) para generar automáticamente más pares instrucción/respuesta y
   chosen/rejected a partir de esos fragmentos.
3. **Revisa manualmente una muestra** de lo generado antes de mezclarlo con
   el set semilla — la calidad del post-training depende directamente de la
   calidad y precisión conceptual de los datos.
4. Concatena los `.jsonl` semilla con los generados y vuelve a separar
   train/val (90/10 es razonable), sin tocar el holdout.

## 1. Instalación

```bash
pip install -r requirements.txt
```

Requiere una GPU con al menos ~16GB de VRAM para `gemma-3-4b-it` en QLoRA
(4-bit). Para `gemma-3-1b-it` alcanza con GPUs más modestas (ej. T4 de Colab)
e incluso corre en modo `--no_qlora` (bf16 completo, ~2-4GB VRAM) dado su
tamaño reducido. Para `gemma-3-12b-it` o `27b-it` se recomienda 24-48GB de VRAM.

`gemma-3-1b-it` es un modelo **gated**: necesitás aceptar la licencia en
huggingface.co/google/gemma-3-1b-it y estar logueado localmente
(`huggingface-cli login` o `huggingface_hub.login(token=...)`) antes de correr
cualquiera de estos scripts.

## 2. Etapa 1 — SFT

```bash
python train_sft.py \
    --model_id google/gemma-3-1b-it \
    --train_file datasets/sft_train.jsonl \
    --val_file datasets/sft_val.jsonl \
    --output_dir outputs/sft-gemma3 \
    --epochs 3 --lr 2e-4 --batch_size 2 --grad_accum 8 --no_qlora
```

Esto produce un **adapter LoRA** en `outputs/sft-gemma3` (no un modelo
completo — se combina con el modelo base en tiempo de inferencia).

## 3. Etapa 2 — DPO (parte del resultado de SFT)

```bash
python train_dpo.py \
    --model_id google/gemma-3-1b-it \
    --sft_adapter outputs/sft-gemma3 \
    --train_file datasets/dpo_train.jsonl \
    --val_file datasets/dpo_val.jsonl \
    --output_dir outputs/dpo-gemma3 \
    --epochs 2 --lr 5e-6 --beta 0.1 --no_qlora
```

`beta` controla qué tan fuerte se penaliza alejarse del modelo SFT de
referencia; valores típicos: 0.1–0.5. Si el modelo se vuelve inestable o
"olvida" lo aprendido en SFT, sube `beta`; si las preferencias no se
reflejan lo suficiente, bájalo.

## 4. Evaluación con el holdout de 30 preguntas

**Importante:** como la mayoría del excel ahora se usa para entrenar, evaluar
con las 127 preguntas completas mide memorización, no generalización. Usa
siempre `--holdout_file` para la comparación honesta:

```bash
python evaluate_model.py \
    --model_id google/gemma-3-1b-it \
    --adapter outputs/dpo-gemma3 \
    --questions ../Corpus_preguntas_sociologia_antropologia.xlsx \
    --holdout_file datasets/eval_holdout.jsonl \
    --out resultados_eval_dpo.csv
```

Repite lo mismo con `--adapter outputs/sft-gemma3` y sin `--adapter` (modelo
base) para comparar las tres etapas (base vs. SFT vs. SFT+DPO) y así medir
si el post-training realmente mejora el desempeño en sociología/antropología.

Sugerencia de rúbrica de calificación (columna a añadir manualmente o con un
LLM-juez sobre `resultados_eval_*.csv`):
- **0** — no responde o alucina información no sustentada.
- **1** — responde de forma genérica/eurocéntrica, sin los conceptos o
  autores clave del corpus.
- **2** — cubre parcialmente los puntos clave de la "respuesta de referencia".
- **3** — cubre todos los puntos clave con precisión conceptual y cita
  correctamente autores/documentos.

## 5. Recomendaciones de infraestructura

- **RunPod**: una GPU A10/A6000 (24GB) o L40S es suficiente para `gemma-3-4b-it`
  con QLoRA + LoRA r=16. Para `12b` o `27b`, usar A100/H100 (40-80GB).
- **Colab Pro**: alcanza para `gemma-3-1b-it` o `4b-it` en QLoRA con GPU A100
  (si está disponible en tu plan) o T4/L4 para el 1B.
- Guarda checkpoints (`save_strategy="epoch"`) por si la sesión se corta.

## 6. Orden recomendado de todo el proceso

1. `build_dataset_from_excel.py` → dedup + holdout + datasets desde el excel.
2. `generate_rejected_with_base.py` → rejected reales del DPO con el base.
3. (Opcional, para escalar) `extract_corpus_chunks.py` +
   `generate_pairs_with_llm.py` → más pares desde los 54 PDF (revisar muestra).
4. `train_sft.py` → obtener adapter SFT.
5. `train_dpo.py` → obtener adapter DPO a partir del SFT.
6. `evaluate_model.py --holdout_file datasets/eval_holdout.jsonl`
   (base / SFT / DPO) → comparar generalización en las 30 preguntas nunca vistas.
7. Ajustar hiperparámetros (lr, epochs, beta, tamaño de dataset) según los
   resultados y repetir.

## 7. Notas específicas de Windows / GPUs de 4GB (RTX 3050 laptop)

Aprendidas corriendo este pipeline localmente:

- `device_map` debe ser `{"": 0}` (todo en GPU): con `"auto"` transformers
  reparte capas a CPU y bitsandbytes 4-bit falla con "Some modules are
  dispatched on the CPU".
- `train_sft.py` fija `loss_type="nll"`: el default de trl (`chunked_nll`)
  recasta el lm_head completo (vocab ~262k de Gemma 3) a fp32 por chunk y
  hace OOM en 4GB.
- Exporta `HF_HUB_DISABLE_XET=1` si la descarga de pesos crashea con
  `memory allocation failed` (hf_xet consume mucha RAM).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` NO está soportado en
  Windows (segfault) — no usarlo.
- `gemma-3-4b-it` no es viable con 4GB VRAM + 8GB RAM; `gemma-3-1b-it` corre
  bien (SFT ~7 min y DPO ~11 min con ~120 ejemplos, QLoRA 4-bit).
