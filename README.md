# Post-training de Gemma 3 (SFT + DPO) para Sociología y Antropología Latinoamericanas

![Modelo](https://img.shields.io/badge/modelo-gemma--3--1b--it-blue)
![Método](https://img.shields.io/badge/m%C3%A9todo-QLoRA%204--bit-green)
![Etapas](https://img.shields.io/badge/etapas-SFT%20%2B%20DPO-orange)
![Hardware](https://img.shields.io/badge/GPU-RTX%203050%204GB-lightgrey)
![Idioma](https://img.shields.io/badge/idioma-espa%C3%B1ol-yellow)

Pipeline completo y reproducible de **post-entrenamiento** de
[`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it) para el
dominio de la sociología y la antropología latinoamericanas: teoría
decolonial, feminismos latinoamericanos, memoria histórica del conflicto
armado colombiano, campesinado, migración y desigualdad.

El proyecto demuestra que un ciclo completo de alineación en dos etapas —
**SFT** (Supervised Fine-Tuning) seguido de **DPO** (Direct Preference
Optimization) — puede ejecutarse íntegramente en hardware de consumo
(GPU portátil de 4 GB de VRAM) usando cuantización de 4 bits (QLoRA) y
adapters LoRA.

---

## Tabla de contenidos

1. [Arquitectura del pipeline](#arquitectura-del-pipeline)
2. [Estructura del repositorio](#estructura-del-repositorio)
3. [Metodología](#metodología)
4. [Resultados](#resultados)
5. [Reproducción](#reproducción)
6. [Limitaciones y trabajo futuro](#limitaciones-y-trabajo-futuro)
7. [Notas para hardware limitado](#notas-para-hardware-limitado)

---

## Arquitectura del pipeline

```
Corpus_preguntas (127)          Semilla curada a mano (39)
        │                                │
        ▼                                │
build_dataset_from_excel.py              │
  ├─ dedup fuzzy (interno / semilla / val-vs-train)
  ├─ holdout: 30 preguntas SOLO evaluación
  └─ split 90/10 ────────────────────────┤
        │                                │
        ▼                                ▼
generate_rejected_with_base.py    datasets SFT / DPO finales
  (rejected = respuestas reales          │
   del modelo base, no plantillas)       │
                                         ▼
                              train_sft.py  ──►  adapter SFT
                                         │
                                         ▼
                              train_dpo.py  ──►  adapter DPO (final)
                                         │
                                         ▼
                    evaluate_model.py --holdout_file
                    (base vs SFT vs DPO en 30 preguntas nunca vistas)
```

## Estructura del repositorio

| Ruta | Descripción |
|---|---|
| `Corpus_preguntas_sociologia_antropologia.xlsx` | Corpus de 127 preguntas con respuesta de referencia, área, subtema, documento fuente, nivel y tipo |
| `postraining_gemma3/datasets/*_seed.jsonl` | Datasets semilla curados a mano (36 train + 3 val por etapa) |
| `postraining_gemma3/datasets/sft_*.jsonl` | Dataset SFT final (113 train / 11 val, formato chat) |
| `postraining_gemma3/datasets/dpo_*.jsonl` | Dataset DPO final (113 train / 11 val, chosen/rejected) |
| `postraining_gemma3/datasets/eval_holdout.jsonl` | **30 preguntas reservadas exclusivamente para evaluación** — nunca entrenadas |
| `postraining_gemma3/scripts/` | Pipeline completo (construcción de datos, entrenamiento, evaluación) + [README técnico](postraining_gemma3/scripts/README.md) |
| `postraining_gemma3/outputs/sft-gemma3-1b/` | Adapter LoRA de la etapa SFT |
| `postraining_gemma3/outputs/dpo-gemma3-1b/` | Adapter LoRA final (SFT + DPO) |
| `postraining_gemma3/outputs/eval_holdout_*.csv` | Respuestas de base / SFT / DPO sobre el holdout, con referencia para revisión o LLM-juez |

## Metodología

### Datos

- **Fuente principal**: corpus de 127 preguntas con respuestas de referencia
  redactadas a partir de 54 documentos académicos (Quijano, Wallerstein,
  Molano, Gargallo, informes del CNMH, entre otros).
- **Deduplicación fuzzy** (`difflib`, umbral 0.85 sobre texto normalizado):
  interna, contra la semilla curada, y entre particiones train/val.
- **Holdout honesto**: 30 preguntas estratificadas por área se apartan antes
  de cualquier entrenamiento. Son la única medida de generalización — evaluar
  con preguntas entrenadas mediría memorización.

### SFT

QLoRA 4-bit (nf4, doble cuantización) + LoRA `r=16, α=32` sobre todas las
proyecciones de atención y MLP. 3 epochs, lr 2e-4 (cosine), batch efectivo 16.

### DPO

Parte del adapter SFT como política inicial y referencia. `β=0.1`, 2 epochs,
lr 5e-6. Dos decisiones metodológicas clave:

1. **Rejected reales, no sintéticos**: las respuestas rechazadas las genera
   el **modelo base** (temperatura 0.7, sin system prompt de experto). Su
   salida genérica real es exactamente el comportamiento que DPO debe
   desincentivar. Con plantillas recicladas la tarea se vuelve trivialmente
   separable (rewards/accuracies satura en <1 epoch) y el margen aprendido
   no significa nada.
2. **Balance de longitud**: los rejected se recortan en frontera de oración
   a longitud comparable al chosen (mediana 272 vs 297 caracteres), evitando
   que el modelo aprenda el atajo "respuesta larga = mala".

## Resultados

### Métricas de entrenamiento

| Etapa | eval_loss | Métrica adicional |
|---|---|---|
| SFT | 1.84 → **1.73** | token accuracy 0.69 |
| DPO | 0.44 → **0.42** | margen chosen/rejected **0.70**, creciente y sin saturación temprana |

### Evaluación en holdout (30 preguntas nunca vistas)

| Modelo | Longitud mediana | Comportamiento observado |
|---|---|---|
| Base | 1299 chars | Relleno conversacional ("¡Excelente pregunta!"), divagación, **alucinación de fuentes** (títulos de libros inexistentes) |
| SFT | 272 chars | Respuesta directa en registro académico, sin relleno ni citas inventadas |
| SFT + DPO | 283 chars | Igual que SFT con articulación conceptual algo más rica |

**Lectura honesta**: el post-training transformó de forma medible el
*comportamiento* (formato, registro, honestidad sobre fuentes), que es lo
esperable con ~120 ejemplos sobre un modelo de 1B parámetros. La
*profundidad de contenido* específico del corpus sigue limitada — ver
[limitaciones](#limitaciones-y-trabajo-futuro). Los CSV de
`outputs/eval_holdout_*.csv` permiten verificar cada respuesta contra su
referencia.

## Reproducción

Requisitos: Python 3.11+, GPU CUDA con ≥4 GB de VRAM, cuenta de Hugging Face
con la [licencia de Gemma aceptada](https://huggingface.co/google/gemma-3-1b-it)
y sesión iniciada (`huggingface-cli login`).

```bash
cd postraining_gemma3/scripts
pip install -r requirements.txt

# 1. Datasets: dedup + holdout + particiones desde el excel
python build_dataset_from_excel.py

# 2. Rejected del DPO con el modelo base (~40 min en RTX 3050)
python generate_rejected_with_base.py --model_id google/gemma-3-1b-it

# 3. SFT (~7 min en RTX 3050)
python train_sft.py --model_id google/gemma-3-1b-it \
    --train_file ../datasets/sft_train.jsonl --val_file ../datasets/sft_val.jsonl \
    --output_dir ../outputs/sft-gemma3-1b \
    --epochs 3 --lr 2e-4 --batch_size 2 --grad_accum 8 --max_seq_length 1024

# 4. DPO desde el adapter SFT (~5 min en RTX 3050)
python train_dpo.py --model_id google/gemma-3-1b-it \
    --sft_adapter ../outputs/sft-gemma3-1b \
    --train_file ../datasets/dpo_train.jsonl --val_file ../datasets/dpo_val.jsonl \
    --output_dir ../outputs/dpo-gemma3-1b \
    --epochs 2 --lr 5e-6 --beta 0.1 --batch_size 1 --grad_accum 8 --max_length 384

# 5. Evaluación comparativa sobre el holdout (repetir sin --adapter y con cada adapter)
python evaluate_model.py --model_id google/gemma-3-1b-it \
    --adapter ../outputs/dpo-gemma3-1b \
    --questions ../../Corpus_preguntas_sociologia_antropologia.xlsx \
    --holdout_file ../datasets/eval_holdout.jsonl \
    --out ../outputs/eval_holdout_dpo.csv
```

Para usar el modelo final en inferencia:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("google/gemma-3-1b-it", device_map={"": 0})
model = PeftModel.from_pretrained(base, "postraining_gemma3/outputs/dpo-gemma3-1b")
tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-it")
```

## Limitaciones y trabajo futuro

- **Escala de datos**: ~120 ejemplos por etapa alcanzan para moldear
  comportamiento, no para inyectar conocimiento profundo. El camino de
  escalado está implementado: `extract_corpus_chunks.py` trocea los 54 PDF
  del corpus documental y `generate_pairs_with_llm.py` genera pares
  adicionales con un LLM (objetivo: 300–1000+ pares revisados).
- **Escala de modelo**: 1B de parámetros es el techo de una GPU de 4 GB.
  Los mismos scripts funcionan sin cambios con `gemma-3-4b-it` o superior
  en una GPU de 16–24 GB (RunPod, Colab Pro).
- **Evaluación**: la comparación actual es cualitativa + métricas de
  entrenamiento. Siguiente paso natural: LLM-juez con rúbrica de 0–3 sobre
  los CSV del holdout (rúbrica incluida en el README técnico).
- **Val pequeño**: 11 ejemplos de validación hacen ruidosas las métricas
  por-epoch; el holdout de 30 es la señal fiable.

## Notas para hardware limitado

Documentadas en detalle en el [README técnico](postraining_gemma3/scripts/README.md),
aprendidas ejecutando este pipeline en Windows con RTX 3050 (4 GB) y 8 GB de RAM:

- `device_map={"": 0}` obligatorio con bitsandbytes 4-bit (con `"auto"`,
  transformers reparte capas a CPU y el entrenamiento falla).
- `loss_type="nll"` en SFT: el default de TRL (`chunked_nll`) recasta el
  `lm_head` completo (vocabulario de ~262k de Gemma 3) a fp32 y hace OOM
  en GPUs pequeñas.
- `HF_HUB_DISABLE_XET=1` si la descarga de pesos falla por RAM.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` no está soportado en
  Windows (segfault).

## Modelo y licencias

Los adapters derivan de Gemma 3 y quedan sujetos a los
[términos de uso de Gemma](https://ai.google.dev/gemma/terms). El corpus de
preguntas y los scripts se publican con fines académicos y de investigación.
