#!/usr/bin/env python3
"""Stage inference-only LoRA adapters and upload them to Hugging Face Hub.

Publishes the fine-tuned Gemma 4 31B and Qwen3.5 27B LoRA adapters evaluated in
arXiv:2603.08930v2 without training state artifacts (optimizer/scheduler/RNG) or
local machine paths.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
STAGE_ROOT_DEFAULT = WORKSPACE_ROOT / "data/processed/hf_lora_stage"

INFERENCE_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "tokenizer.model",
)

FORBIDDEN_SUBSTRINGS = ("/home/lion397",)


@dataclass(frozen=True)
class AdapterSpec:
    key: str
    repo_id: str
    checkpoint_dir: Path
    base_model_id: str
    display_name: str
    quantization_note: str
    max_seq_length: int


ADAPTER_SPECS: tuple[AdapterSpec, ...] = (
    AdapterSpec(
        key="gemma4-31b",
        repo_id="heesup/gemma4-31b-vlm-plant-sim-lora",
        checkpoint_dir=WORKSPACE_ROOT
        / "models/gemma4_31b-finetuned_syn_3epochs/checkpoint-336",
        base_model_id="unsloth/gemma-4-31B-it-unsloth-bnb-4bit",
        display_name="Gemma 4 31B LoRA (VLM Plant Sim)",
        quantization_note="4-bit QLoRA (`load_in_4bit=True`) trained with Unsloth",
        max_seq_length=8192,
    ),
    AdapterSpec(
        key="qwen3.5-27b",
        repo_id="heesup/qwen3.5-27b-vlm-plant-sim-lora",
        checkpoint_dir=WORKSPACE_ROOT
        / "models/qwen3.5_27b-finetuned_syn_updated/checkpoint-168",
        base_model_id="unsloth/Qwen3.5-27B",
        display_name="Qwen3.5 27B LoRA (VLM Plant Sim)",
        quantization_note="LoRA (`bf16`) trained with Unsloth",
        max_seq_length=32768,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage-root",
        type=Path,
        default=STAGE_ROOT_DEFAULT,
        help="Local directory used to stage sanitized adapter folders.",
    )
    parser.add_argument(
        "--only",
        choices=[spec.key for spec in ADAPTER_SPECS],
        default=None,
        help="Optional adapter key to stage/upload individually.",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Stage and validate locally without pushing to Hugging Face Hub.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create target repos as private if they do not exist yet.",
    )
    return parser.parse_args()


def build_model_card(spec: AdapterSpec, lora_r: int, lora_alpha: int) -> str:
    return f"""---
base_model: {spec.base_model_id}
library_name: peft
license: apache-2.0
datasets:
- heesup/vlm-plant-sim
language:
- en
tags:
- lora
- peft
- unsloth
- vlm
- plant-simulation
- helios
- fspm
- agriculture
---

# {spec.display_name}

LoRA adapter weights for generating [Helios 3D](https://github.com/PlantSimulationLab/Helios) plant simulation JSON configurations from cowpea plot imagery, from the paper:

**Using Vision Language Foundation Models to Generate Plant Simulation Configurations via In-Context Learning** (arXiv:2603.08930v2)

| | |
|---|---|
| **Paper** | [arXiv:2603.08930](https://arxiv.org/abs/2603.08930) · [PDF](https://arxiv.org/pdf/2603.08930) · DOI [10.48550/arXiv.2603.08930](https://doi.org/10.48550/arXiv.2603.08930) |
| **Base Model** | [`{spec.base_model_id}`](https://huggingface.co/{spec.base_model_id}) |
| **Dataset** | [`heesup/vlm-plant-sim`](https://huggingface.co/datasets/heesup/vlm-plant-sim) |
| **Code** | [github.com/heesup/vlm-plant-sim](https://github.com/heesup/vlm-plant-sim) |

## Training Details
- **Training Split:** Synthetic cowpea plots from beds 9–40 (80% train / 20% validation; beds 1–8 strictly held out for testing).
- **Method:** Supervised fine-tuning (`vision` pipeline, `finetune_type=all`, 3 epochs, learning rate `2e-4`, linear schedule, AdamW 8-bit, {spec.quantization_note}).
- **LoRA Configuration:** `r={lora_r}`, `lora_alpha={lora_alpha}`, `lora_dropout=0`, `bias="none"`, `task_type="CAUSAL_LM"`, `max_seq_length={spec.max_seq_length}`.
- **Checkpoint:** `{spec.checkpoint_dir.name}` (best validation loss checkpoint; inference-only files staged without optimizer/scheduler states).

## Usage

### With `peft` + `transformers`
```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoProcessor

model = AutoPeftModelForCausalLM.from_pretrained(
    "{spec.repo_id}",
    device_map="auto",
)
processor = AutoProcessor.from_pretrained("{spec.repo_id}")
```

### Merging for vLLM Inference
Use `scripts/merge_lora_weights.py` in [`github.com/heesup/vlm-plant-sim`](https://github.com/heesup/vlm-plant-sim) or `model.merge_and_unload()` to export a standalone checkpoint for vLLM serving.

## Citation
```bibtex
@article{{yun2026image2plant,
  title={{Using Vision Language Foundation Models to Generate Plant Simulation Configurations via In-Context Learning}},
  author={{Yun, Heesup and Uyehara, Isaac Kazuo and Ranario, Earl and Lundqvist, Lars and Diepenbrock, Christine H. and Bailey, Brian N. and Earles, J. Mason}},
  journal={{arXiv preprint arXiv:2603.08930}},
  year={{2026}},
  eprint={{2603.08930}},
  archivePrefix={{arXiv}},
  primaryClass={{cs.CV}},
  doi={{10.48550/arXiv.2603.08930}},
  url={{https://arxiv.org/abs/2603.08930}}
}}
```
"""


def assert_clean_stage(stage_dir: Path) -> None:
    for p in stage_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix in {".safetensors", ".model"}:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for forbidden in FORBIDDEN_SUBSTRINGS:
            if forbidden in text:
                raise ValueError(f"Forbidden path '{forbidden}' found in staged file: {p}")


def stage_adapter(spec: AdapterSpec, stage_root: Path) -> Path:
    if not spec.checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {spec.checkpoint_dir}")

    stage_dir = stage_root / spec.repo_id.split("/")[-1]
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for filename in INFERENCE_FILES:
        src = spec.checkpoint_dir / filename
        if src.is_file():
            shutil.copy2(src, stage_dir / filename)
            copied.append(filename)

    if "adapter_model.safetensors" not in copied or "adapter_config.json" not in copied:
        raise FileNotFoundError(
            f"Missing required adapter files in {spec.checkpoint_dir}: copied={copied}"
        )

    config_path = stage_dir / "adapter_config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = spec.base_model_id
    config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    model_card = build_model_card(
        spec=spec,
        lora_r=int(cfg.get("r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
    )
    (stage_dir / "README.md").write_text(model_card, encoding="utf-8")

    assert_clean_stage(stage_dir)
    print(f"[stage] {spec.key} -> {stage_dir} ({len(copied) + 1} files)")
    return stage_dir


def main() -> None:
    args = parse_args()
    specs = [s for s in ADAPTER_SPECS if args.only is None or s.key == args.only]
    api = HfApi() if not args.skip_upload else None

    for spec in specs:
        stage_dir = stage_adapter(spec, args.stage_root.resolve())
        if args.skip_upload:
            continue
        assert api is not None
        api.create_repo(
            repo_id=spec.repo_id,
            repo_type="model",
            private=args.private,
            exist_ok=True,
        )
        commit_info = api.upload_folder(
            repo_id=spec.repo_id,
            repo_type="model",
            folder_path=stage_dir,
            commit_message=f"Publish inference-only LoRA adapter ({spec.checkpoint_dir.name}) for arXiv:2603.08930v2",
        )
        print(f"[upload] {spec.repo_id}: {commit_info.commit_url}")


if __name__ == "__main__":
    main()
