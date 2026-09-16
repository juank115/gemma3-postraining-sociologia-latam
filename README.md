# Gemma 3 afinado en sociología y antropología latinoamericanas (SFT + DPO)

![Modelo](https://img.shields.io/badge/modelo-gemma--3--1b--it-blue)
![Método](https://img.shields.io/badge/m%C3%A9todo-QLoRA%204--bit-green)
![Etapas](https://img.shields.io/badge/etapas-SFT%20%2B%20DPO-orange)
![Hardware](https://img.shields.io/badge/GPU-RTX%203050%204GB-lightgrey)

Post-entrenamiento de [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it)
en dos etapas (fine-tuning supervisado y luego Direct Preference Optimization)
sobre un corpus de sociología y antropología latinoamericanas: teoría
decolonial, feminismos, memoria histórica del conflicto armado colombiano,
campesinado, migración, desigualdad.

Todo el entrenamiento corrió en una laptop con RTX 3050 de 4 GB de VRAM y
8 GB de RAM, con cuantización de 4 bits (QLoRA) y adapters LoRA. No hace
falta una GPU de datacenter para correr un ciclo completo de alineación;
la memoria queda un poco corta ,sin embargo con el tiempo suficiente se puede realizar .

## Qué hay en el repo

| Ruta | Qué es |
|---|---|
| `Corpus_preguntas_sociologia_antropologia.xlsx` | 127 preguntas con respuesta de referencia, área, subtema, documento fuente, nivel y tipo |
| `postraining_gemma3/datasets/*_seed.jsonl` | Datasets semilla escritos a mano (36 train + 3 val por etapa) |
| `postraining_gemma3/datasets/sft_*.jsonl` | Dataset SFT final: 113 train / 11 val, formato chat |
| `postraining_gemma3/datasets/dpo_*.jsonl` | Dataset DPO final: 113 train / 11 val, pares chosen/rejected |
| `postraining_gemma3/datasets/eval_holdout.jsonl` | 30 preguntas que nunca se entrenaron. Sirven solo para evaluar |
| `postraining_gemma3/scripts/` | Pipeline completo, con [README técnico](postraining_gemma3/scripts/README.md) |
| `postraining_gemma3/outputs/sft-gemma3-1b/` | Adapter LoRA de la etapa SFT |
| `postraining_gemma3/outputs/dpo-gemma3-1b/` | Adapter LoRA final (SFT + DPO) |
| `postraining_gemma3/outputs/eval_holdout_*.csv` | Respuestas de base, SFT y DPO sobre el holdout, junto a la referencia |

## Cómo se construyeron los datos

El excel de 127 preguntas era originalmente un corpus de evaluación. Usarlo
entero para entrenar y después evaluar con las mismas preguntas mide
memorización, no aprendizaje. Para evitar eso, `build_dataset_from_excel.py`
hace tres cosas antes de armar los datasets:

1. Deduplica con `difflib` (umbral 0.85 sobre texto normalizado): dentro del
   excel, contra la semilla escrita a mano, y entre train y val.
2. Aparta 30 preguntas estratificadas por área en `eval_holdout.jsonl`.
   Esas no entran a ningún split de entrenamiento y son la única medida de
   generalización que este repo se toma en serio.
3. Reparte el resto 90/10 en train/val y lo mezcla con la semilla.

Para el DPO hizo falta una segunda decisión. La primera versión de los pares
usaba respuestas rechazadas escritas con plantillas ("es un fenómeno
universal de las sociedades modernas..."), y el entrenamiento las separó al
100% de accuracy antes de terminar la primera epoch: la tarea era trivial y
el margen aprendido no decía nada. La versión actual genera los rejected con
el propio modelo base (`generate_rejected_with_base.py`, temperatura 0.7,
sin system prompt de experto), porque su salida genérica real es el
comportamiento que DPO tiene que desincentivar. Los rejected además se
recortan en frontera de oración a una longitud comparable al chosen
(mediana 272 vs 297 caracteres); sin ese recorte el modelo puede aprender
el atajo de que la respuesta larga es la mala, y de paso la secuencia
extra provocaba OOM en 4 GB.

## Entrenamiento

- **SFT**: QLoRA 4-bit (nf4, doble cuantización), LoRA r=16 α=32 sobre las
  proyecciones de atención y MLP. 3 epochs, lr 2e-4 con cosine, batch
  efectivo 16. eval_loss 1.84 → 1.73.
- **DPO**: parte del adapter SFT como política y referencia. β=0.1,
  2 epochs, lr 5e-6. eval_loss 0.44 → 0.42, margen chosen/rejected 0.70,
  creciendo de forma gradual entre epochs en lugar de saturar de entrada.

## Qué mejoró y qué no

Sobre las 30 preguntas del holdout, el modelo base contesta con relleno
("¡Excelente pregunta! La relación entre...") y se inventa fuentes: en una
respuesta citó un libro de Alfredo Molano que no existe. Las versiones SFT
y DPO contestan directo, en registro académico, sin citas inventadas. La
respuesta mediana pasó de 1299 a ~280 caracteres.

Lo que no cambió: la profundidad. Con 1B de parámetros y ~120 ejemplos, el
modelo aprende el formato y la disposición, pero se queda corto en el
contenido específico. En la pregunta sobre Wallerstein responde que "el
pensamiento occidental dominó la ciencia", que va en la dirección correcta,
pero no llega al argumento de la referencia (las disciplinas nacieron
dentro del sistema universitario del sistema-mundo con centro en Europa).
Los CSV de `outputs/` están ahí para que cualquiera compare respuesta por
respuesta en lugar de confiar en este resumen.

## Reproducir

Hace falta Python 3.11+, una GPU CUDA con 4 GB o más, y una cuenta de
Hugging Face con la [licencia de Gemma aceptada](https://huggingface.co/google/gemma-3-1b-it)
y sesión iniciada (`huggingface-cli login`).

```bash
cd postraining_gemma3/scripts
pip install -r requirements.txt

# 1. Datasets: dedup + holdout + splits desde el excel
python build_dataset_from_excel.py

# 2. Rejected del DPO con el modelo base (~40 min en la 3050)
python generate_rejected_with_base.py --model_id google/gemma-3-1b-it

# 3. SFT (~7 min)
python train_sft.py --model_id google/gemma-3-1b-it \
    --train_file ../datasets/sft_train.jsonl --val_file ../datasets/sft_val.jsonl \
    --output_dir ../outputs/sft-gemma3-1b \
    --epochs 3 --lr 2e-4 --batch_size 2 --grad_accum 8 --max_seq_length 1024

# 4. DPO desde el adapter SFT (~5 min)
python train_dpo.py --model_id google/gemma-3-1b-it \
    --sft_adapter ../outputs/sft-gemma3-1b \
    --train_file ../datasets/dpo_train.jsonl --val_file ../datasets/dpo_val.jsonl \
    --output_dir ../outputs/dpo-gemma3-1b \
    --epochs 2 --lr 5e-6 --beta 0.1 --batch_size 1 --grad_accum 8 --max_length 384

# 5. Evaluación sobre el holdout (repetir sin --adapter y con cada adapter)
python evaluate_model.py --model_id google/gemma-3-1b-it \
    --adapter ../outputs/dpo-gemma3-1b \
    --questions ../../Corpus_preguntas_sociologia_antropologia.xlsx \
    --holdout_file ../datasets/eval_holdout.jsonl \
    --out ../outputs/eval_holdout_dpo.csv
```

Para inferencia con el modelo final:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("google/gemma-3-1b-it", device_map={"": 0})
model = PeftModel.from_pretrained(base, "postraining_gemma3/outputs/dpo-gemma3-1b")
tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-it")
```

## Si vas a correr esto en una GPU chica

Estas cuatro cosas costaron horas de diagnóstico; el detalle está en el
[README técnico](postraining_gemma3/scripts/README.md):

- Con bitsandbytes en 4 bits, `device_map` tiene que ser `{"": 0}`. Con
  `"auto"`, transformers manda capas a CPU y el entrenamiento revienta con
  "Some modules are dispatched on the CPU".
- En SFT hay que fijar `loss_type="nll"`. El default de TRL (`chunked_nll`)
  recasta el `lm_head` entero a fp32 por chunk, y con el vocabulario de
  ~262k tokens de Gemma 3 eso solo ya no cabe en 4 GB.
- Si la descarga de pesos muere con `memory allocation failed`, exporta
  `HF_HUB_DISABLE_XET=1`. El backend xet consume más RAM de la que una
  máquina de 8 GB tiene libre.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` no funciona en Windows:
  segfault directo.

## Pendiente

- Escalar los datos. Los scripts ya existen: `extract_corpus_chunks.py`
  trocea los 54 PDF del corpus documental y `generate_pairs_with_llm.py`
  genera pares nuevos con un LLM. El objetivo razonable es llegar a
  300-1000 pares revisados por etapa.
- Modelo más grande. Los mismos scripts corren sin cambios con
  `gemma-3-4b-it` en una GPU de 16-24 GB; en 4 GB lo intenté y no hay forma.
- Un LLM-juez con la rúbrica de 0-3 del README técnico sobre los CSV del
  holdout, para tener un número comparable en vez de lectura cualitativa.

## Licencias

Los adapters derivan de Gemma 3 y quedan sujetos a los
[términos de uso de Gemma](https://ai.google.dev/gemma/terms). El corpus de
preguntas y los scripts se publican con fines académicos y de investigación.
