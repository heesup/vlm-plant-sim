import os

import sys
import re
import json
import csv
import random
import argparse
import inspect
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import unsloth
from unsloth import FastModel, FastVisionModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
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
            formatted_content = [
                {"type": "image", "image": str(img_path)},
                {"type": "text", "text": content},
            ]
        else:
            if isinstance(content, str):
                formatted_content = [{"type": "text", "text": content}]
            else:
                formatted_content = content

        formatted.append({"role": role, "content": formatted_content})
    return formatted


def get_image_size(image_path: Path):
    with Image.open(image_path) as img:
        return img.size


def load_and_format_data(data_dir: Path, pipeline: str, debug: bool = False):
    all_examples = {dap: [] for dap in DAP_VALUES}

    param_files = list(data_dir.glob("*_params.json"))
    if not param_files:
        print(f"No parameter files found in {data_dir}")
        return {}

    for param_path in tqdm(param_files):
        base_name = param_path.name.replace("_params.json", "")
        match = re.search(r"dap_(\d+)_plot_(\d+)_", base_name)
        if not match:
            continue

        dap_val = int(match.group(1))
        plot_x = int(match.group(2))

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
            inference_messages, _ = generate_messages_for_method(
                method_num=1,
                image_path=img_path,
                metadata={
                    "plot_width": gt_data["field"]["layout"]["plot_size_x"],
                    "plot_height": gt_data["field"]["layout"]["plot_size_y"],
                    "image_width": image_width,
                    "image_height": image_height,
                },
                dataset_dir=data_dir,
            )

            inference_messages.append({
                "role": "assistant",
                "content": "```json\n" + target_json_str + "\n```",
            })

            if pipeline == "vision":
                messages = format_messages_for_unsloth(inference_messages)
            else:
                messages = inference_messages
        except Exception as exc:
            print(f"Error building prompt for {base_name}: {exc}")
            continue

        if dap_val in all_examples:
            all_examples[dap_val].append({
                "messages": messages,
                "plot_x": plot_x,
                "has_chl": has_chl,
                "stem": base_name,
            })

        if debug:
            total_loaded = sum(len(exs) for exs in all_examples.values())
            if total_loaded >= 5:
                print("Debug mode: stopping after loading 5 examples.")
                break

    return all_examples


def create_stratified_dataset(all_examples, log_path: Path = None, move_sparse_test_chl: bool = False):
    flat_examples = []
    for examples in all_examples.values():
        flat_examples.extend(examples)

    if not flat_examples:
        return DatasetDict({"train": Dataset.from_list([]), "val": Dataset.from_list([]), "test": Dataset.from_list([])})

    max_bed = max([ex["plot_x"] for ex in flat_examples])
    if max_bed == 40:
        bed_threshold = 8
    else:
        bed_threshold = max(1, int(max_bed * 0.2))

    print(f"Dataset Split Strategy: Max Bed={max_bed}, Bed Threshold={bed_threshold}")

    test_pool = [ex for ex in flat_examples if ex["plot_x"] <= bed_threshold]
    train_val_pool = [ex for ex in flat_examples if ex["plot_x"] > bed_threshold]

    any_missing_chl = any(not ex.get("has_chl", False) for ex in flat_examples)

    # Bed holdout policy.
    #
    # On the synthetic dataset every sample carries a chlorophyll value, so the
    # "any_missing_chl" branch below never triggers and beds 1-8 are strictly held
    # out as the test set regardless of this flag.
    #
    # On sparse-chlorophyll real datasets the branch does trigger, and moving 50%
    # of the chlorophyll-bearing samples out of the test beds breaks the bed-level
    # holdout (the test set then contains samples that were seen during training).
    # Strict bed holdout is therefore the default here; the old behaviour is only
    # reproduced when --move-sparse-test-chl is passed explicitly.
    if any_missing_chl and move_sparse_test_chl:
        print("Detected samples without chlorophyll. Applying 50% move logic for test-set Chl samples.")
        test_chl_samples = sorted([ex for ex in test_pool if ex.get("has_chl", False)], key=lambda x: x["stem"])

        split_idx = len(test_chl_samples) // 2
        to_move_to_train = test_chl_samples[split_idx:]

        print(f"Moving {len(to_move_to_train)} Chl samples from Test beds to Training pool.")

        moved_stems = set(ex["stem"] for ex in to_move_to_train)
        test_pool = [ex for ex in test_pool if ex["stem"] not in moved_stems]
        train_val_pool.extend(to_move_to_train)
    elif any_missing_chl:
        print(
            "Detected samples without chlorophyll. Keeping strict bed holdout "
            "(pass --move-sparse-test-chl to move 50% of test-bed Chl samples into training)."
        )
    else:
        print("All data contains chlorophyll. Keeping standard 20% bed-based split.")

    random.shuffle(train_val_pool)
    split_idx_final = int(len(train_val_pool) * 0.8)
    train_data = train_val_pool[:split_idx_final]
    val_data = train_val_pool[split_idx_final:]
    test_data = test_pool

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

    def cleanup(data_list):
        for ex in data_list:
            if "has_chl" in ex:
                del ex["has_chl"]
            if "plot_x" in ex:
                del ex["plot_x"]
            if "stem" in ex:
                del ex["stem"]

    cleanup(train_data)
    cleanup(val_data)
    cleanup(test_data)

    print(f"Final Count -> Training: {len(train_data)}, Validation: {len(val_data)}, Testing: {len(test_data)}")

    return DatasetDict({
        "train": Dataset.from_list(train_data),
        "val": Dataset.from_list(val_data),
        "test": Dataset.from_list(test_data),
    })


def formatting_prompts_func(examples, tokenizer, enable_thinking: bool):
    texts = []
    for messages in examples["messages"]:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )
        texts.append(text.removeprefix("<bos>"))
    return texts


def resolve_default_model_name(model_size: str) -> str:
    normalized = model_size.strip().upper().replace(" ", "")

    if normalized in {"E2B", "E4B"}:
        return f"unsloth/gemma-4-{normalized}-it"
    if normalized in {"26B-A4B", "26BA4B", "26B"}:
        return "unsloth/gemma-4-26B-A4B-it"
    if normalized == "31B":
        return "unsloth/gemma-4-31B-it"

    return f"unsloth/gemma-4-{model_size}-it"


def resolve_default_chat_template(model_size: str, pipeline: str) -> str:
    normalized = model_size.strip().upper().replace(" ", "")
    if pipeline == "vision":
        return "gemma-4-thinking"
    if normalized in {"26B-A4B", "26BA4B", "26B", "31B"}:
        return "gemma-4-thinking"
    return "gemma-4"


def parse_args():
    parser = argparse.ArgumentParser(description="Gemma 4 finetuning (text or multimodal vision)")
    parser.add_argument("--model_size", type=str, default="E4B", help="Example: E2B, E4B, 26B-A4B, 31B")
    parser.add_argument("--model_name", type=str, default=None, help="Optional full HF model ID override")
    parser.add_argument("--pipeline", type=str, choices=["vision", "text"], default="vision")
    parser.add_argument("--chat_template", type=str, default=None, help="Defaults to gemma-4 or gemma-4-thinking")
    parser.add_argument("--enable_thinking", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--data_dir", type=str, required=True, help="Path to training raw data folder")
    parser.add_argument("--processed_data_dir", type=str, default=None, help="Optional dataset cache folder")
    parser.add_argument("--output_dir", type=str, default=None, help="Optional output model folder")

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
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
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--resume_local_only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--responses_only", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def get_vision_toggles(finetune_type: str):
    if finetune_type == "all":
        return True, True, True, True
    if finetune_type == "vision":
        return True, False, True, True
    if finetune_type == "text":
        return False, True, True, True
    return True, True, False, True


def build_compatible_sft_config(args, output_dir: Path, pipeline: str):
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

    common_kwargs["remove_unused_columns"] = pipeline != "vision"

    sft_params = set(inspect.signature(SFTConfig).parameters.keys())
    compatible_kwargs = {k: v for k, v in common_kwargs.items() if k in sft_params}

    if "eval_strategy" in sft_params:
        compatible_kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in sft_params:
        compatible_kwargs["evaluation_strategy"] = "steps"

    if "save_strategy" in sft_params:
        compatible_kwargs["save_strategy"] = "steps"

    if "max_seq_length" in sft_params:
        compatible_kwargs["max_seq_length"] = args.max_seq_length
    if "max_length" in sft_params:
        compatible_kwargs["max_length"] = args.max_seq_length

    if pipeline == "vision":
        if "dataset_text_field" in sft_params:
            compatible_kwargs["dataset_text_field"] = ""
        if "dataset_kwargs" in sft_params:
            compatible_kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}

    return SFTConfig(**compatible_kwargs)


def _attach_gemma_chat_template(tokenizer_or_processor, chat_template: str):
    try:
        return get_chat_template(tokenizer_or_processor, chat_template=chat_template)
    except Exception as exc:
        print(f"Warning: could not apply chat template '{chat_template}': {exc}")
        return tokenizer_or_processor


def _set_resume_offline_env(local_only_resume: bool) -> Tuple[bool, bool]:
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
    return set_hf_hub_offline, set_transformers_offline


def _unset_resume_offline_env(set_hf_hub_offline: bool, set_transformers_offline: bool) -> None:
    if set_hf_hub_offline:
        os.environ.pop("HF_HUB_OFFLINE", None)
    if set_transformers_offline:
        os.environ.pop("TRANSFORMERS_OFFLINE", None)


def _load_pretrained_hf_then_modelscope(loader_fn, loader_kwargs: Dict[str, Any], load_label: str):
    """Try Hugging Face first, then retry with ModelScope if HF path fails."""
    original_modelscope = os.environ.get("UNSLOTH_USE_MODELSCOPE")
    try:
        # Prefer standard Hugging Face flow first.
        os.environ.pop("UNSLOTH_USE_MODELSCOPE", None)
        print(f"Attempting {load_label} via Hugging Face...")
        return loader_fn(**loader_kwargs)
    except Exception as hf_exc:
        print(f"Hugging Face load failed for {load_label}: {hf_exc}")
        print(f"Retrying {load_label} via ModelScope fallback...")
        os.environ["UNSLOTH_USE_MODELSCOPE"] = "1"
        try:
            return loader_fn(**loader_kwargs)
        except Exception as ms_exc:
            raise RuntimeError(
                f"Both Hugging Face and ModelScope failed for {load_label}. "
                f"HF error: {hf_exc} | ModelScope error: {ms_exc}"
            ) from ms_exc
    finally:
        if original_modelscope is None:
            os.environ.pop("UNSLOTH_USE_MODELSCOPE", None)
        else:
            os.environ["UNSLOTH_USE_MODELSCOPE"] = original_modelscope


def main():
    args = parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")

    model_name = args.model_name or resolve_default_model_name(args.model_size)
    chat_template = args.chat_template or resolve_default_chat_template(args.model_size, args.pipeline)
    safe_size = args.model_size.lower().replace(".", "p").replace("-", "_")

    processed_data_dir = (
        Path(args.processed_data_dir)
        if args.processed_data_dir
        else PROJECT_ROOT / f"data/processed/finetune_gemma4_{args.pipeline}_{safe_size}"
    )

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else PROJECT_ROOT / f"models/finetune_gemma4_{safe_size}_{args.pipeline}_{args.finetune_type}"
    )

    checkpoints = [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")] if output_dir.exists() else []
    resume = bool(checkpoints)

    local_only_resume = resume and args.resume_local_only
    set_hf_hub_offline, set_transformers_offline = _set_resume_offline_env(local_only_resume)

    print(f"\n1. Initializing model for {model_name} (pipeline={args.pipeline})...")

    if args.pipeline == "vision":
        finetune_vision, finetune_language, finetune_attention, finetune_mlp = get_vision_toggles(args.finetune_type)

        vision_kwargs = {
            "model_name": model_name,
            "load_in_4bit": args.load_in_4bit,
            "max_seq_length": args.max_seq_length,
            "use_gradient_checkpointing": "unsloth",
        }
        if local_only_resume:
            vision_kwargs["local_files_only"] = True

        try:
            model, tokenizer = _load_pretrained_hf_then_modelscope(
                FastVisionModel.from_pretrained,
                vision_kwargs,
                f"vision model '{model_name}' (local/offline)",
            )
        except Exception as exc:
            if not local_only_resume:
                raise
            print(f"Local cache/offline load failed during resume: {exc}")
            print("Falling back to online model loading...")
            _unset_resume_offline_env(set_hf_hub_offline, set_transformers_offline)
            vision_kwargs.pop("local_files_only", None)
            model, tokenizer = _load_pretrained_hf_then_modelscope(
                FastVisionModel.from_pretrained,
                vision_kwargs,
                f"vision model '{model_name}' (online)",
            )

        tokenizer = _attach_gemma_chat_template(tokenizer, chat_template)

        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=finetune_vision,
            finetune_language_layers=finetune_language,
            finetune_attention_modules=finetune_attention,
            finetune_mlp_modules=finetune_mlp,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0,
            bias="none",
            random_state=42,
            use_rslora=False,
            loftq_config=None,
            target_modules="all-linear",
        )
        FastVisionModel.for_training(model)
    else:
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
            model, tokenizer = _load_pretrained_hf_then_modelscope(
                FastModel.from_pretrained,
                text_kwargs,
                f"text model '{model_name}' (local/offline)",
            )
        except Exception as exc:
            if not local_only_resume:
                raise
            print(f"Local cache/offline load failed during resume: {exc}")
            print("Falling back to online model loading...")
            _unset_resume_offline_env(set_hf_hub_offline, set_transformers_offline)
            text_kwargs.pop("local_files_only", None)
            model, tokenizer = _load_pretrained_hf_then_modelscope(
                FastModel.from_pretrained,
                text_kwargs,
                f"text model '{model_name}' (online)",
            )

        tokenizer = _attach_gemma_chat_template(tokenizer, chat_template)

        model = FastModel.get_peft_model(
            model,
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0,
            bias="none",
            random_state=42,
            use_gradient_checkpointing="unsloth",
            max_seq_length=args.max_seq_length,
            target_modules="all-linear",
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
        trainer_kwargs["data_collator"] = UnslothVisionDataCollator(model, tokenizer)
    else:
        trainer_kwargs["formatting_func"] = lambda examples: formatting_prompts_func(examples, tokenizer, args.enable_thinking)

    trainer = SFTTrainer(**trainer_kwargs)

    if args.pipeline == "text" and args.responses_only:
        # Gemma-4 chat templates use user/model turn separators.
        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|turn>user\n",
            response_part="<|turn>model\n",
        )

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
