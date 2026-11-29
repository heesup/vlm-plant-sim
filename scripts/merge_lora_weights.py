import os
import argparse
from pathlib import Path
from unsloth import FastLanguageModel, FastVisionModel
import torch
from transformers import AutoTokenizer

def merge_and_save(checkpoint_dir: str, output_dir: str, model_type: str, quantize: bool = False, load_in_4bit: bool = True):
    """
    Loads a LoRA checkpoint, merges it with the base model.
    To get high-quality FP8, load_in_4bit should be False (requires ~80GB VRAM for 27B model).
    """
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    print(f"\n1. Loading checkpoint from: {checkpoint_dir}")
    print(f"Model Type: {model_type.upper()}")
    print(f"Load in 4-bit: {load_in_4bit}")

    # Load the model
    if model_type == "vision":
        model, tokenizer = FastVisionModel.from_pretrained(
            str(checkpoint_path),
            load_in_4bit=load_in_4bit,
        )
    else:
        model, tokenizer = FastLanguageModel.from_pretrained(
            str(checkpoint_path),
            load_in_4bit=load_in_4bit,
        )

    if quantize:
        print(f"\n2. Merging and Quantizing to FP8 (Native Unsloth) at: {output_dir}")
        # To avoid inheriting 4-bit metadata, we ensure the save method knows we want FP8
        model.save_pretrained_merged(
            output_dir, 
            tokenizer, 
            save_method="fp8"
        )
        print(f"\nSuccess! Merged FP8 model saved to: {output_dir}")
    else:
        print(f"\n2. Merging and saving BF16 weights to: {output_dir}")
        model.save_pretrained_merged(
            output_dir, 
            tokenizer, 
            save_method="merged_16bit"
        )
        print(f"\nSuccess! Merged BF16 model saved to: {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Merge Unsloth LoRA checkpoints into a full model (BF16 or FP8).")
    parser.add_argument(
        "--checkpoint", 
        type=str, 
        required=True, 
        help="Path to the LoRA checkpoint folder"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        required=True, 
        help="Path where the merged model will be saved"
    )
    parser.add_argument(
        "--type", 
        type=str, 
        choices=["vision", "text"], 
        default="vision",
        help="Type of model to load"
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="If set, will use Unsloth's native method to export directly to FP8."
    )
    parser.add_argument(
        "--no_4bit",
        dest="load_in_4bit",
        action="store_false",
        help="Disable 4-bit loading. Required for high-quality FP8 conversion (requires high VRAM)."
    )
    parser.set_defaults(load_in_4bit=True)

    args = parser.parse_args()
    
    # Ensure output parent directory exists
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    merge_and_save(
        args.checkpoint, 
        args.output, 
        args.type, 
        quantize=args.quantize, 
        load_in_4bit=args.load_in_4bit
    )

if __name__ == "__main__":
    main()

"""
USAGE EXAMPLES:

1. Low-VRAM Merge (into 4-bit essentially):
python scripts/merge_lora_weights.py --checkpoint ... --output ...

2. High-Quality FP8 Merge (Run this on H100):
python scripts/merge_lora_weights.py \
    --checkpoint models/finetune_qwen/checkpoint-150 \
    --output models/qwen3.5_27b_merged_fp8 \
    --quantize \
    --no_4bit \
    --type vision
"""