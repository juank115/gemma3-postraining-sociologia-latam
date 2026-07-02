# -*- coding: utf-8 -*-
"""
SFT (Supervised Fine-Tuning) de Gemma 3 con QLoRA sobre el corpus de
sociología/antropología latinoamericana (Docs IA).

Uso (en una máquina con GPU, ej. RunPod / Colab Pro):
    pip install -r requirements.txt
    python train_sft.py \
        --model_id google/gemma-3-1b-it \
        --train_file datasets/sft_train.jsonl \
        --val_file datasets/sft_val.jsonl \
        --output_dir outputs/sft-gemma3

Notas:
- Usa QLoRA (4-bit) por defecto para poder entrenar en una sola GPU de 16-24GB.
- Para gemma-3-1b-it (solo texto) usa AutoModelForCausalLM.
- Para gemma-3-4b/12b/27b-it (multimodales) usa AutoModelForImageTextToText;
  el script detecta automáticamente cuál cargar.
- El adapter LoRA resultante se usa luego como punto de partida para DPO
  (ver train_dpo.py).
"""
import argparse
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig


def load_model(model_id: str, use_qlora: bool):
    bnb_config = None
    if use_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    common_kwargs = dict(
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        attn_implementation="eager",  # más estable para Gemma 3
    )

    try:
        # Modelos de texto puro (ej. gemma-3-1b-it)
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_id, **common_kwargs)
        print("Cargado con AutoModelForCausalLM (texto puro).")
    except Exception as e:
        # Modelos multimodales (gemma-3-4b/12b/27b-it) exponen su backbone de
        # texto pero se cargan con la clase condicional de generación.
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **common_kwargs)
        print("Cargado con AutoModelForImageTextToText (multimodal).", e)

    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="google/gemma-3-1b-it")
    ap.add_argument("--train_file", default="datasets/sft_train.jsonl")
    ap.add_argument("--val_file", default="datasets/sft_val.jsonl")
    ap.add_argument("--output_dir", default="outputs/sft-gemma3")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_seq_length", type=int, default=1024)
    ap.add_argument("--no_qlora", action="store_true", help="Desactiva 4-bit (requiere más VRAM)")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_model(args.model_id, use_qlora=not args.no_qlora)

    dataset = load_dataset("json", data_files={"train": args.train_file, "validation": args.val_file})

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        use_cpu=not torch.cuda.is_available(),
        max_length=args.max_seq_length,
        packing=False,
        gradient_checkpointing=True,
        report_to="none",
        dataset_text_field=None,  # usamos formato de mensajes (chat)
        # "chunked_nll" (default de trl) recasta el lm_head completo (vocab
        # gigante de Gemma 3, ~262k) a fp32 en cada chunk, lo que en GPUs
        # chicas pesa más que el forward estándar. "nll" evita ese pico.
        loss_type="nll",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Adapter SFT guardado en {args.output_dir}")


if __name__ == "__main__":
    main()
