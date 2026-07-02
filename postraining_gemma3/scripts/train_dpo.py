# -*- coding: utf-8 -*-
"""
DPO (Direct Preference Optimization) de Gemma 3 partiendo del adapter SFT,
sobre el corpus de preferencias sociología/antropología (Docs IA).

Ejecutar DESPUÉS de train_sft.py.

Uso:
    python train_dpo.py \
        --model_id google/gemma-3-1b-it \
        --sft_adapter outputs/sft-gemma3 \
        --train_file datasets/dpo_train.jsonl \
        --val_file datasets/dpo_val.jsonl \
        --output_dir outputs/dpo-gemma3
"""
import argparse
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from trl import DPOTrainer, DPOConfig


def load_base_model(model_id: str, use_qlora: bool):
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
        attn_implementation="eager",
    )
    try:
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(model_id, **common_kwargs)
    except Exception:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(model_id, **common_kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="google/gemma-3-1b-it")
    ap.add_argument("--sft_adapter", default="outputs/sft-gemma3",
                     help="Carpeta con el adapter LoRA resultante de train_sft.py")
    ap.add_argument("--train_file", default="datasets/dpo_train.jsonl")
    ap.add_argument("--val_file", default="datasets/dpo_val.jsonl")
    ap.add_argument("--output_dir", default="outputs/dpo-gemma3")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.1, help="Temperatura de preferencia de DPO")
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--no_qlora", action="store_true")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = load_base_model(args.model_id, use_qlora=not args.no_qlora)

    # Cargar el adapter SFT como punto de partida entrenable para DPO.
    model = PeftModel.from_pretrained(base_model, args.sft_adapter, is_trainable=True)

    dataset = load_dataset("json", data_files={"train": args.train_file, "validation": args.val_file})

    dpo_config = DPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        use_cpu=not torch.cuda.is_available(),
        beta=args.beta,
        max_length=args.max_length,
        gradient_checkpointing=True,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Adapter DPO guardado en {args.output_dir}")


if __name__ == "__main__":
    main()
