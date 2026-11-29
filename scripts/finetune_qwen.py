import os
# Prevent Unsloth from timing out on restricted network compute nodes
os.environ["UNSLOTH_USE_MODELSCOPE"] = "1"

import sys
import re
import json
import csv
import random
import argparse
import inspect
from pathlib import Path
from typing import List, Dict, Any

import unsloth
from unsloth import FastLanguageModel, FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
from PIL import Image
import torch
from datasets import Dataset, DatasetDict
from transformers import EarlyStoppingCallback
from trl import SFTTrainer, SFTConfig
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.ollama_batch_inference import (
    prepare_phenotyping_prompt,
    generate_reasoning_for_params,
    clean_json_fields,
    generate_messages_for_method,
)


DAP_VALUES = [10, 28, 30, 49, 50, 70, 87, 90, 110]

def format_messages_for_unsloth(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert standard message dicts (with optional image_path) into Unsloth-compatible vision-text lists."""
    formatted = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        img_path = msg.get("image_path")

        if img_path:
            # Multi-modal content list
            formatted_content = [
                {"type": "image", "image": str(img_path)},
                {"type": "text", "text": content},
            ]
        else:
            # Standard text-only turn
            if isinstance(content, str):
                formatted_content = [{"type": "text", "text": content}]
            else:
                formatted_content = content
        
        formatted.append({"role": role, "content": formatted_content})
    return formatted


def get_image_size(image_path: Path):
    with Image.open(image_path) as img:
        return img.size


def build_user_text(instruction: str, metadata: dict) -> str:
    return (
        f"{instruction}\n\n"
        "Additional context:\n"
        f"{json.dumps(metadata, indent=2)}\n\n"
        "Return only a JSON object in a fenced markdown code block."
    )


def load_and_format_data(data_dir: Path, pipeline: str, debug: bool = False):
    all_examples = {dap: [] for dap in DAP_VALUES}

    # Data discovery logic: find all parameter files as the anchor
    param_files = list(data_dir.glob("*_params.json"))
    if not param_files:
        print(f"No parameter files found in {data_dir}")
        return {}

    for param_path in tqdm(param_files):
        base_name = param_path.name.replace("_params.json", "")
        # Robust pattern matching for dap_DAP_plot_BED_ROW_...
        match = re.search(r"dap_(\d+)_plot_(\d+)_", base_name)
        if not match:
            continue

        dap_val = int(match.group(1))
        plot_x = int(match.group(2)) # Represents the Bed number

        # Try multiple image extensions, prioritizing .png for the real dataset
        img_path = None
        for ext in [".png", ".jpeg", ".jpg"]:
            test_path = data_dir / f"{base_name}{ext}"
            if test_path.exists():
                img_path = test_path
                break
        
        if not img_path:
            continue

        with open(param_path, "r", encoding="utf-8") as f:
            try:
                gt_data = json.load(f)
                gt_data = clean_json_fields(gt_data)
            except json.JSONDecodeError:
                print(f"Error parsing JSON: {param_path}")
                continue

        # Check if chlorophyll_content is present for stratified splitting
        has_chl = False
        if "plant_properties" in gt_data and "leaf_optics" in gt_data["plant_properties"]:
            if "chlorophyll_content" in gt_data["plant_properties"]["leaf_optics"]:
                has_chl = True

        reasoning = generate_reasoning_for_params(gt_data)
        target_dict = {"reasoning": reasoning}
        target_dict.update(gt_data)
        target_json_str = json.dumps(target_dict, indent=2)

        try:
            image_width, image_height = get_image_size(img_path)
            
            # --- Multi-image Sequence Construction (3-shot) ---
            # To teach the model In-context Learning, we pick 2 random neighbor images 
            # from the same DAP/Plot pool to serve as 'Examples' before the target one.
            potential_neighbors = [p for p in param_files if p != param_path]
            neighbors = random.sample(potential_neighbors, k=min(2, len(potential_neighbors)))
            
            # Construct historical examples
            combined_messages = []
            for n_path in neighbors:
                with open(n_path, "r") as f:
                    n_gt = clean_json_fields(json.load(f))
                n_img = n_path.with_suffix(".jpeg") if n_path.with_suffix(".jpeg").exists() else n_path.with_suffix(".png")
                
                combined_messages.append({"role": "user", "content": "Example reference image:", "image_path": n_img})
                combined_messages.append({"role": "assistant", "content": "```json\n" + json.dumps(n_gt, indent=2) + "\n```"})

            # Append Final Target Query
            inference_messages, _ = generate_messages_for_method(
                method_num=1,
                image_path=img_path,
                metadata={
                    "plot_width": gt_data["field"]["layout"]["plot_size_x"],
                    "plot_height": gt_data["field"]["layout"]["plot_size_y"],
                    "image_width": image_width,
                    "image_height": image_height,
                },
                dataset_dir=data_dir
            )
            
            # Merge context: [Examples] + [Target Prompt]
            # Since generate_messages_for_method returns [User(Prompt), Assistant(OK), User(Target)]
            # We prepend our examples to match the conversational history
            final_messages = combined_messages + inference_messages
            
            # Append the actual ground truth as the final assistant response (Wait, only this turn will be trained!)
            final_messages.append({
                "role": "assistant",
                "content": "```json\n" + target_json_str + "\n```"
            })

            if pipeline == "vision":
                messages = format_messages_for_unsloth(final_messages)
            else:
                messages = final_messages
        except Exception as exc:
            print(f"Error building prompt for {base_name}: {exc}")
            continue

        if dap_val in all_examples:
            all_examples[dap_val].append({
                "messages": messages, 
                "plot_x": plot_x, 
                "has_chl": has_chl,
                "stem": base_name
            })

        if debug:
            total_loaded = sum(len(exs) for exs in all_examples.values())
            if total_loaded >= 5:
                print("Debug mode: stopping after loading 5 examples.")
                break

    return all_examples


def create_stratified_dataset(all_examples, log_path: Path = None, move_sparse_test_chl: bool = False):
    # Flatten all examples into a single list
    flat_examples = []
    for examples in all_examples.values():
        flat_examples.extend(examples)

    if not flat_examples:
        return DatasetDict({"train": Dataset.from_list([]), "val": Dataset.from_list([]), "test": Dataset.from_list([])})

    # 1. Determine Bed threshold (Default first 20% beds for test)
    max_bed = max([ex["plot_x"] for ex in flat_examples])
    if max_bed == 40:
        bed_threshold = 8
    else:
        bed_threshold = max(1, int(max_bed * 0.2))

    print(f"Dataset Split Strategy: Max Bed={max_bed}, Bed Threshold={bed_threshold}")

    # Initial split based on bed number
    test_pool = [ex for ex in flat_examples if ex["plot_x"] <= bed_threshold]
    train_val_pool = [ex for ex in flat_examples if ex["plot_x"] > bed_threshold]

    # Check if ANY data is missing chlorophyll
    any_missing_chl = any(not ex.get("has_chl", False) for ex in flat_examples)

    if any_missing_chl and move_sparse_test_chl:
        print("Detected samples without chlorophyll. Applying 50% move logic for test-set Chl samples.")
        # Identify Chl samples within the TEST beds
        test_chl_samples = sorted([ex for ex in test_pool if ex.get("has_chl", False)], key=lambda x: x["stem"])
        
        # Move the latter 50% of these to training pool
        split_idx = len(test_chl_samples) // 2
        to_keep_in_test = test_chl_samples[:split_idx]
        to_move_to_train = test_chl_samples[split_idx:]

        print(f"Moving {len(to_move_to_train)} Chl samples from Test beds to Training pool.")

        # Re-construct test_pool: Remove moved samples
        moved_stems = set(ex["stem"] for ex in to_move_to_train)
        test_pool = [ex for ex in test_pool if ex["stem"] not in moved_stems]
        
        # Add moved samples to train_val_pool
        train_val_pool.extend(to_move_to_train)
    elif any_missing_chl:
        # Bed holdout policy.
        #
        # On the synthetic dataset every sample carries a chlorophyll value, so the
        # branch above never triggers and beds 1-8 are strictly held out as the test
        # set regardless of this flag.
        #
        # On sparse-chlorophyll real datasets the branch does trigger, and moving 50%
        # of the chlorophyll-bearing samples out of the test beds breaks the bed-level
        # holdout (the test set then contains samples that were seen during training).
        # Strict bed holdout is therefore the default here; the old behaviour is only
        # reproduced when --move-sparse-test-chl is passed explicitly.
        print(
            "Detected samples without chlorophyll. Keeping strict bed holdout "
            "(pass --move-sparse-test-chl to move 50% of test-bed Chl samples into training)."
        )
    else:
        print("All data contains chlorophyll. Keeping standard 20% bed-based split.")

    # Final split: train/val from the pool (80/20 random)
    random.shuffle(train_val_pool)
    split_idx_final = int(len(train_val_pool) * 0.8)
    train_data = train_val_pool[:split_idx_final]
    val_data = train_val_pool[split_idx_final:]
    test_data = test_pool

    # Log the split mapping to a CSV file
    if log_path:
        print(f"Logging dataset split to: {log_path}")
        with open(log_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["stem", "bed", "has_chl", "split"])
            writer.writeheader()
            for ex in test_data:
                writer.writerow({"stem": ex["stem"], "bed": ex["plot_x"], "has_chl": ex["has_chl"], "split": "test"})
            for ex in train_data:
                writer.writerow({"stem": ex["stem"], "bed": ex["plot_x"], "has_chl": ex["has_chl"], "split": "train"})
            for ex in val_data:
                writer.writerow({"stem": ex["stem"], "bed": ex["plot_x"], "has_chl": ex["has_chl"], "split": "val"})

    # Cleanup internal keys
    def cleanup(data_list):
        for ex in data_list:
            if "has_chl" in ex: del ex["has_chl"]
            if "plot_x" in ex: del ex["plot_x"]
            if "stem" in ex: del ex["stem"]
    
    cleanup(train_data)
    cleanup(val_data)
    cleanup(test_data)

    print(f"Final Count -> Training: {len(train_data)}, Validation: {len(val_data)}, Testing: {len(test_data)}")

    return DatasetDict({
        "train": Dataset.from_list(train_data),
        "val": Dataset.from_list(val_data),
        "test": Dataset.from_list(test_data),
    })


def formatting_prompts_func(examples, tokenizer):
    texts = []
    for messages in examples["messages"]:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append(text)
    return texts


def resolve_default_model_name(model_version: str, model_size: str) -> str:
    if model_version == "qwen3":
        return f"unsloth/Qwen3-VL-{model_size}-Instruct-unsloth-bnb-4bit"
    return f"unsloth/Qwen3.5-{model_size}"


def parse_args():
    parser = argparse.ArgumentParser(description="Unified Qwen3 / Qwen3.5 finetuning")
    parser.add_argument("--model_version", type=str, choices=["qwen3", "qwen3.5"], default="qwen3.5")
    parser.add_argument("--model_size", type=str, default="4B", help="Example: 4B, 8B, 27B, 32B")
    parser.add_argument("--model_name", type=str, default=None, help="Optional full HF model ID override")
    parser.add_argument("--pipeline", type=str, choices=["vision", "text"], default="vision")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to training raw data folder")
    parser.add_argument("--processed_data_dir", type=str, default=None, help="Optional dataset cache folder")
    parser.add_argument("--output_dir", type=str, default=None, help="Optional output model folder")

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--debug", action="store_true")

    parser.add_argument("--finetune_type", type=str, default="all", choices=["all", "vision", "text", "mlp"])
    parser.add_argument(
        "--move-sparse-test-chl",
        action="store_true",
        default=False,
        help=(
            "When the dataset has samples without chlorophyll, move 50%% of the "
            "chlorophyll-bearing samples out of the held-out test beds into the "
            "training pool. Off by default so the bed-level holdout stays strict."
        ),
    )
    parser.add_argument("--load_in_4bit", action="store_true", help="Mainly relevant for text pipeline")
    parser.add_argument(
        "--resume_local_only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When resuming from checkpoint, first try local cache/offline model loading.",
    )
    return parser.parse_args()


def get_vision_toggles(finetune_type: str):
    if finetune_type == "all":
        return True, True, True, True, "all"
    if finetune_type == "vision":
        return True, False, True, True, "vision"
    if finetune_type == "text":
        return False, True, True, True, "text"
    return True, True, False, True, "mlp"


def build_compatible_sft_config(args, output_dir: Path, pipeline: str):
    """Build SFTConfig kwargs that are compatible across TRL versions."""
    common_kwargs = {
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": 4,
        "warmup_steps": 10,
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "fp16": not torch.cuda.is_bf16_supported(),
        "bf16": torch.cuda.is_bf16_supported(),
        "logging_steps": 10,
        "eval_steps": 50,
        "save_steps": 50,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "lr_scheduler_type": "linear",
        "seed": 42,
        "output_dir": str(output_dir),
        "report_to": "none",
    }

    if pipeline == "vision":
        common_kwargs["remove_unused_columns"] = False
    else:
        common_kwargs["remove_unused_columns"] = True

    sft_params = set(inspect.signature(SFTConfig).parameters.keys())

    compatible_kwargs = {k: v for k, v in common_kwargs.items() if k in sft_params}

    # Different TRL/Transformers versions use different names.
    if "eval_strategy" in sft_params:
        compatible_kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in sft_params:
        compatible_kwargs["evaluation_strategy"] = "steps"

    if "save_strategy" in sft_params:
        compatible_kwargs["save_strategy"] = "steps"

    # max_seq_length exists in some SFTConfig versions but not all.
    if "max_seq_length" in sft_params:
        compatible_kwargs["max_seq_length"] = args.max_seq_length

    # Newer SFTConfig supports these, but they are unnecessary in older releases.
    if pipeline == "vision":
        if "dataset_text_field" in sft_params:
            compatible_kwargs["dataset_text_field"] = ""
        if "dataset_kwargs" in sft_params:
            compatible_kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}

    return SFTConfig(**compatible_kwargs)


def main():
    args = parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")

    model_name = args.model_name or resolve_default_model_name(args.model_version, args.model_size)
    safe_version = args.model_version.replace(".", "_")
    safe_size = args.model_size.lower().replace(".", "p")

    processed_data_dir = (
        Path(args.processed_data_dir)
        if args.processed_data_dir
        else PROJECT_ROOT / f"data/processed/finetune_qwen_{safe_version}_{args.pipeline}_{safe_size}"
    )

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else PROJECT_ROOT / f"models/finetune_qwen_{safe_version}_{safe_size}_{args.pipeline}_{args.finetune_type}"
    )

    checkpoints = [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")] if output_dir.exists() else []
    resume = True if checkpoints else False

    local_only_resume = resume and args.resume_local_only
    set_hf_hub_offline = False
    set_transformers_offline = False
    if local_only_resume:
        if "HF_HUB_OFFLINE" not in os.environ:
            os.environ["HF_HUB_OFFLINE"] = "1"
            set_hf_hub_offline = True
        if "TRANSFORMERS_OFFLINE" not in os.environ:
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            set_transformers_offline = True
        print("Resume detected: using local cache/offline mode for model loading first.")

    print(f"\n1. Initializing model for {model_name} ({args.model_version}, {args.pipeline})...")

    if args.pipeline == "vision":
        finetune_vision, finetune_language, finetune_attention, finetune_mlp, _ = get_vision_toggles(args.finetune_type)

        vision_kwargs = {
            "load_in_4bit": True,
            "max_seq_length": args.max_seq_length,
            "use_gradient_checkpointing": "unsloth",
        }
        if local_only_resume:
            vision_kwargs["local_files_only"] = True

        try:
            model, tokenizer = FastVisionModel.from_pretrained(model_name, **vision_kwargs)
        except Exception as exc:
            if not local_only_resume:
                raise
            print(f"Local cache/offline load failed during resume: {exc}")
            print("Falling back to online model loading...")
            if set_hf_hub_offline:
                os.environ.pop("HF_HUB_OFFLINE", None)
            if set_transformers_offline:
                os.environ.pop("TRANSFORMERS_OFFLINE", None)
            vision_kwargs.pop("local_files_only", None)
            model, tokenizer = FastVisionModel.from_pretrained(model_name, **vision_kwargs)

        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=finetune_vision,
            finetune_language_layers=finetune_language,
            finetune_attention_modules=finetune_attention,
            finetune_mlp_modules=finetune_mlp,
            r=16,
            lora_alpha=16,
            lora_dropout=0,
            bias="none",
            random_state=42,
            use_rslora=False,
            loftq_config=None,
        )
        FastVisionModel.for_training(model)
    else:
        if args.load_in_4bit:
            print("Warning: QLoRA 4-bit enabled; for Qwen3.5, 16-bit LoRA is generally recommended.")

        text_kwargs = {
            "model_name": model_name,
            "max_seq_length": args.max_seq_length,
            "load_in_4bit": args.load_in_4bit,
            "load_in_16bit": not args.load_in_4bit,
            "full_finetuning": False,
        }
        if local_only_resume:
            text_kwargs["local_files_only"] = True

        try:
            model, tokenizer = FastLanguageModel.from_pretrained(**text_kwargs)
        except Exception as exc:
            if not local_only_resume:
                raise
            print(f"Local cache/offline load failed during resume: {exc}")
            print("Falling back to online model loading...")
            if set_hf_hub_offline:
                os.environ.pop("HF_HUB_OFFLINE", None)
            if set_transformers_offline:
                os.environ.pop("TRANSFORMERS_OFFLINE", None)
            text_kwargs.pop("local_files_only", None)
            model, tokenizer = FastLanguageModel.from_pretrained(**text_kwargs)

        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=16,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
            max_seq_length=args.max_seq_length,
        )

    print("\n2. Loading and formatting dataset...")
    if processed_data_dir.exists() and not args.debug:
        print(f"Loading pre-generated cached dataset from: {processed_data_dir}")
        dataset = DatasetDict.load_from_disk(str(processed_data_dir))
    else:
        random.seed(42)
        all_examples = load_and_format_data(data_dir, pipeline=args.pipeline, debug=args.debug)
        total_loaded = sum(len(exs) for exs in all_examples.values())
        if total_loaded == 0:
            print("Dataset is empty. Exiting.")
            return
        processed_data_dir.mkdir(parents=True, exist_ok=True)
        dataset = create_stratified_dataset(
            all_examples,
            log_path=processed_data_dir / "dataset_split.csv",
            move_sparse_test_chl=args.move_sparse_test_chl,
        )
        if not args.debug:
            print(f"Saving formatted dataset to: {processed_data_dir}")
            dataset.save_to_disk(str(processed_data_dir))

    print("\n3. Setting up SFTTrainer...")
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print("\n[DEBUG] Sample training example (first item in 'train' split):")
        sample_messages = dataset["train"][0].get("messages", [])
        for msg in sample_messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            print(f"--- ROLE: {role} ---")
            if isinstance(content, list):
                for item in content:
                    if item.get("type") == "image":
                        print(f"[IMAGE]: {item.get('image')}")
                    else:
                        print(item.get("text", ""))
            else:
                print(content)
        print("-" * 80)

    output_dir.mkdir(parents=True, exist_ok=True)

    trainer_kwargs = {
        "model": model,
        "tokenizer": tokenizer,
        "train_dataset": dataset["train"],
        "eval_dataset": dataset["val"],
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=4)],
        "args": build_compatible_sft_config(args, output_dir, args.pipeline),
    }

    if args.pipeline == "vision":
        trainer_kwargs["data_collator"] = UnslothVisionDataCollator(
            model, 
            tokenizer,
            train_on_responses_only = True,
            instruction_part = "<|im_start|>user\n",
            response_part = "<|im_start|>assistant\n",
        )
    else:
        trainer_kwargs["formatting_func"] = lambda examples: formatting_prompts_func(examples, tokenizer)

    trainer = SFTTrainer(**trainer_kwargs)

    print("\n4. Starting training...")
    if resume:
        print(f"Resuming from checkpoint in {output_dir}")
    else:
        print(f"Starting fresh training in {output_dir}")

    trainer.train(resume_from_checkpoint=resume)

    if trainer.accelerator.is_main_process:
        print("\n5. Saving fully merged 16-bit model...")
        model.save_pretrained_merged(str(output_dir), tokenizer, save_method="merged_16bit")
        print(f"Model saved as merged_16bit to: {output_dir}")
    else:
        print("Waiting for main process to finish saving...")

    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
