# Image2PlantArchitecture v2

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![arXiv](https://img.shields.io/badge/arXiv-2603.08930-b31b1b.svg)](https://arxiv.org/abs/2603.08930)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-vlm--plant--sim-yellow.svg)](https://huggingface.co/datasets/heesup/vlm-plant-sim)
[![Gemma 4 31B LoRA](https://img.shields.io/badge/%F0%9F%93%8D%20LoRA-Gemma%204%2031B-orange.svg)](https://huggingface.co/heesup/gemma4-31b-vlm-plant-sim-lora)
[![Qwen3.5 27B LoRA](https://img.shields.io/badge/%F0%9F%93%8D%20LoRA-Qwen3.5%2027B-orange.svg)](https://huggingface.co/heesup/qwen3.5-27b-vlm-plant-sim-lora)

**Using Vision Language Foundation Models to Generate Plant Simulation Configurations via In-Context Learning**

## 📄 Paper

| | |
|---|---|
| **Title** | Using Vision Language Foundation Models to Generate Plant Simulation Configurations via In-Context Learning |
| **Authors** | Heesup Yun, Isaac Kazuo Uyehara, Earl Ranario, Lars Lundqvist, Christine H. Diepenbrock, Brian N. Bailey, J. Mason Earles (University of California, Davis) |
| **arXiv** | [2603.08930](https://arxiv.org/abs/2603.08930) · [PDF](https://arxiv.org/pdf/2603.08930) · DOI [10.48550/arXiv.2603.08930](https://doi.org/10.48550/arXiv.2603.08930) |
| **Category** | cs.CV (cross-list: cs.AI) |
| **Versions** | [v1](https://arxiv.org/abs/2603.08930v1) (2026-03-09) · [v2](https://arxiv.org/abs/2603.08930v2) (2026-09-22, current) |
| **Dataset** | [huggingface.co/datasets/heesup/vlm-plant-sim](https://huggingface.co/datasets/heesup/vlm-plant-sim) |
| **Code** | [github.com/heesup/vlm-plant-sim](https://github.com/heesup/vlm-plant-sim) |
| **LoRA Weights** | [heesup/gemma4-31b-vlm-plant-sim-lora](https://huggingface.co/heesup/gemma4-31b-vlm-plant-sim-lora) · [heesup/qwen3.5-27b-vlm-plant-sim-lora](https://huggingface.co/heesup/qwen3.5-27b-vlm-plant-sim-lora) |

A benchmark and open-source pipeline for evaluating whether vision-language models (VLMs) can
generate plant simulation configurations directly from imagery via in-context learning. For cowpea
plot reconstruction, the VLM must emit a structured JSON configuration that carries field, plant,
environment and camera information. The study covers six open-source VLMs from the Gemma 4 and
Qwen3.5 families, five in-context learning methods, a real drone-orthophoto test set, LoRA
fine-tuning of the two largest models, and a DINOv3 linear-probe baseline. VLMs can produce valid
JSON and coarse parameter estimates, but error metrics often remain worse than simple
prior-based baselines when pretrained knowledge dominates weak visual evidence.

## Citation

If you use this work, please cite:

```bibtex
@article{yun2026image2plant,
  title={Using Vision Language Foundation Models to Generate Plant Simulation Configurations via In-Context Learning},
  author={Yun, Heesup and Uyehara, Isaac Kazuo and Ranario, Earl and Lundqvist, Lars and Diepenbrock, Christine H. and Bailey, Brian N. and Earles, J. Mason},
  journal={arXiv preprint arXiv:2603.08930},
  year={2026},
  eprint={2603.08930},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  doi={10.48550/arXiv.2603.08930},
  url={https://arxiv.org/abs/2603.08930}
}
```

## Overview

This repository contains the benchmark, the Helios-based plant simulator used to render the
synthetic data, and the inference/evaluation pipeline behind **arXiv:2603.08930v2**. The task is
end-to-end *image-to-simulation*: a VLM sees a drone orthophoto patch of a cowpea plot and must
produce the JSON configuration that reproduces that plot in a functional-structural plant model
(FSPM).

### Key Features

- **Image-to-JSON simulation generation**: generate Helios plant simulator configurations from
  plot imagery, not only perceptual labels.
- **Six open-source VLMs**: Gemma 4 (`2B`, `4B`, `31B`) and Qwen3.5 (`4B`, `9B`, `27B`), served
  locally with vLLM (32K context, temperature 0 for deterministic generation).
- **Five in-context learning methods (M1–M5)**: from format-restriction-only prompts to
  few-shot image–JSON pairs plus grounding hints.
- **Two benchmarks**: 2,800 synthetic cowpea plots with exact JSON ground truth, and 560 real
  drone orthophoto plots with field-collected ground truth (sim-to-real evaluation).
- **Baselines**: median guess (`B_med`), random guess (`B_rnd`), and a DINOv3
  (`vitl16-pretrain-sat493m`, satellite-pretrained) linear-probe baseline with 1024-d
  embeddings.
- **LoRA fine-tuning** of Gemma 4 `31B` and Qwen3.5 `27B` (`r=16`, `lora_alpha=16`, Unsloth),
  with the released adapters published on Hugging Face.
- **Statistical analysis**: Kruskal–Wallis H-test with pairwise Mann–Whitney U tests and
  Bonferroni correction, 95% confidence intervals, compact letter displays.
- **Reproducible simulator**: the Helios-based C++ renderer is vendored in `simulator/` and builds
  against the public Helios engine.

### Benchmark at a Glance

| Family / model | Sizes evaluated | Role in the study |
|---|---|---|
| Gemma 4 | 2B, 4B, 31B | In-context evaluation (M1–M5); 31B also LoRA fine-tuned |
| Qwen3.5 | 4B, 9B, 27B | In-context evaluation (M1–M5); 27B also LoRA fine-tuned |
| DINOv3 (satellite) | ViT-L/16, 1024-d embeddings | Few-shot linear probe (min-norm least squares) |

## 📦 Dataset & Model Artifacts (Hugging Face)

### Dataset: [`heesup/vlm-plant-sim`](https://huggingface.co/datasets/heesup/vlm-plant-sim)

| Split | Size | Contents |
|---|---|---|
| `synthetic` | 2,800 | Helios 3D cowpea plot simulations — 560 plots across 40 beds × 14 tiers × 5 DAPs (10, 30, 50, 70, 90). Radiometric JPEGs in `data/synthetic/`, 6-class organ-level YOLO boxes (`internode`, `petiole`, `leaf`, `floral_bud`, `flower`, `pod`) and COCO segmentation masks in `data/synthetic/annotations/`, scene/camera/params JSONs in `data/synthetic/metadata/`, plant XMLs in `data/synthetic/xml/`. |
| `real` | 560 | 2025 Davis cowpea drone orthophoto patches in `data/real/` — beds 1–8 × 14 tiers × 5 DAPs (10, 28, 49, 70, 87). Includes 1,120 field ground-truth `*_params.json` configurations for beds 1–16 in `data/real/metadata/` (beds 1–8 linked in `manifests/real.*`), the sanitized 3-shot `data/real/golden_fewshot_set.json` (DAP 10, 49, 87), and `data/real/field_sources/` with `Davis_2025_Chlorophyll_scaled.csv`, `interpolated_ch_real_ortho_2025.csv`, `Plot-Boundary-WGS84.geojson` and `template.json`. |
| `real_dap10_boxes` | 224 | Annotated DAP 10 LabelMe plant bounding boxes in `data/initial_plant/` (plots 1–16). |
| `twin` | 5 frames | 2023 T4 rover cowpea frames with their refined digital twins in `data/twin/`. |

Manifests (`manifests/synthetic.csv`, `manifests/synthetic.jsonl`, `manifests/real.csv`,
`manifests/real.jsonl`, `manifests/initial_plant.csv`, `manifests/initial_plant.jsonl`) and
`summary.json` describe the package.

### Published LoRA adapters

| Adapter | Base model | LoRA config | Use |
|---|---|---|---|
| [`heesup/gemma4-31b-vlm-plant-sim-lora`](https://huggingface.co/heesup/gemma4-31b-vlm-plant-sim-lora) | `unsloth/gemma-4-31B-it-unsloth-bnb-4bit` | `r=16`, `lora_alpha=16`, `lora_dropout=0`, `task_type=CAUSAL_LM` | 4-bit QLoRA adapter for Gemma 4 31B, trained with Unsloth |
| [`heesup/qwen3.5-27b-vlm-plant-sim-lora`](https://huggingface.co/heesup/qwen3.5-27b-vlm-plant-sim-lora) | `unsloth/Qwen3.5-27B` | `r=16`, `lora_alpha=16`, `lora_dropout=0`, `task_type=CAUSAL_LM` | bf16 LoRA adapter for Qwen3.5 27B, trained with Unsloth |

Both repos are inference-only (adapter weights plus tokenizer/processor files). Merge them with
`scripts/merge_lora_weights.py` to obtain a standalone checkpoint for vLLM serving.

## 🧪 Methodology

### Benchmark Data

**Real drone orthophoto dataset (2025, Davis, CA).** Cowpea (*Vigna unguiculata* (L.) Walp.)
breeding trial with 40 beds and 14 tiers, 1.5 m × 3.0 m plots and 1.5 m alleys, 60 genotypes
planted from beds 2 to 16 with three replicate blocks, planted 2025-05-27 and harvested
2025-10-09. Imagery was collected with an ArduPilot platform carrying an iPhone 13 Pro flown at
10 m above ground level in 20-minute missions with 80% side and 70% frontal overlap, on DAP 10,
28, 49, 70 and 87. Orthophotos were processed with OpenDroneMap (GeoTIFF), plot boundaries were
annotated in QGIS, and plant counts/locations were annotated manually at 10 DAP in LabelMe (COCO
JSON). Sun elevation and azimuth were computed with `pvlib` from the plot coordinates and the
capture timestamp. Chlorophyll content was measured three times per season in 24 of the 180
cowpea plots with an Apogee MC100 CCI meter, converted to µg/cm² with the empirical relation of
Parry et al. (2014), fitted to polynomial functions of DAP and resampled to the flight dates.

**Synthetic cowpea dataset.** Plant stand counts and locations were detected from the 10 DAP
orthophotos of 560 plots (Excess Green vegetation index segmentation + OpenCV blob detection,
centers refined to the blob center of gravity, positions converted to meters with the image
center at (0,0)). Growth simulations were then run from 0 DAP to 10, 30, 50, 70 and 90 DAP,
giving **2,800 synthetic cowpea plot simulations** exported as JSON ground truth and 381 × 1080
JPEG images.

**Simulator.** Renders are produced with the Helios 3D library: plants are initialized at the
detected locations and aged procedurally to the target DAP with phyllochron-controlled growth;
leaf and stem spectra come from the PROSPECT leaf optics model, flower and pod spectra from a
mixture of standard purple and yellow spectra; sun elevation and azimuth are sampled uniformly
over [0°, 90°] and [0°, 360°].

### In-Context Learning Methods (M1–M5)

| Method | Configuration | Context added to the prompt |
|---|---|---|
| **M1** | Zero-shot JSON generation | Role definition, task, goal and a JSON format restriction instruction (FRI) |
| **M2** | M1 + JSON schema | JSON schema with key names and variable types |
| **M3** | M2 + few-shot JSONs | Three JSON examples (synthetic: 10, 50, 90 DAP; real: 10, 49, 87 DAP) selected to maximize variance in plant count, sun elevation, sun azimuth and chlorophyll, each with a `reasoning` key |
| **M4** | M3 + few-shot images | The same three examples as image–JSON pairs, delivered as user/assistant chat turns |
| **M5** | M4 + grounding hints | Exact DAP, sun elevation/azimuth and relative plant locations; absolute plant locations and chlorophyll are withheld |

The `reasoning` key is treated as a prompting aid for step-by-step decomposition, not as a
validated explanation of model reasoning, and it is excluded from the evaluation metrics. In M5
the model must read DAP and sun angles from the hint text, convert relative plant locations to
absolute locations, and still estimate chlorophyll from the image alone.

### JSON Configuration Schema

Six top-level fields, matching the simulator parameter template:

| Key | Content |
|---|---|
| `seed` | Random seed controlling procedural plant generation and parameter sampling |
| `metadata` | `year`, `location`, `plant_type`, `dap` |
| `environment` | Soil spectral categories, specular reflection coefficients, sun elevation and azimuth in degrees |
| `field` | Plot size, number of beds, nested plot keys with bed/row IDs and plant locations (x, y) |
| `plant_properties` | Chlorophyll and other leaf-optics parameters that set leaf color spectrum |
| `camera` | Sensor and camera positioning: shutter speed, ISO, resolution, model, camera height, look-at vector |

### Evaluation Metrics

**JSON integrity**

- *JSON syntax error rate* — percentage of responses that cannot be parsed into a valid JSON
  dictionary.
- *JSON key-missing rate* — missing keys relative to the number of expected keys (including
  nested properties) in the ground-truth schema, over successfully parsed responses.

**Geometric**

- *DAP MAE* (days) and *plant count MAE* (plants).
- *Plant location Chamfer distance* — `d_CD(S1, S2) = d(S1, S2) + d(S2, S1)`, with `d(P, Q)` the
  average nearest-neighbor distance from set `P` to `Q`.

**Lighting and biophysical**

- *Sun elevation MAE* (degrees), *sun azimuth MAE* (degrees).
- *Chlorophyll MAE* (µg/cm²).

**Fine-tuning and few-shot analyses** additionally report Pearson's correlation coefficient `r`,
MAE, and symmetric mean absolute percentage error (sMAPE).

### Baselines and Statistics

- **`B_med`** (median guess): each parameter is predicted with the median of its valid range, then
  MAE is computed against the ground truth — performance without any image understanding.
- **`B_rnd`** (random guess): Monte Carlo estimate from 1,000 draws per parameter distribution.
  For plant locations, MAE is replaced by Chamfer distance: the median plant count defines the
  number of K-means clusters over pooled ground-truth locations (cluster-center CD for `B_med`),
  and random x/y coordinates within the plot bounds for `B_rnd`.
- **`DINOv3-sat` linear probe**: a minimum-norm least-squares fit of the 1024-d DINOv3 satellite
  embeddings from `N = 3` few-shot images to `K = 5` targets (DAP, plant count, sun elevation, sun
  azimuth, chlorophyll), solved with the Moore–Penrose pseudo-inverse.
- **Statistics**: differences between models within the same in-context setting are assessed with
  the Kruskal–Wallis H-test followed by pairwise Mann–Whitney U tests with Bonferroni correction
  (compact letter display, p < 0.05). Confidence intervals are 95%: Bernoulli for the JSON
  integrity rates, normal for continuous metrics.

### Fine-Tuning Setup

The largest model of each family was fine-tuned on synthetic image–JSON pairs with
parameter-efficient LoRA (`r=16`, `α=16`): approximately 124M trainable parameters for Qwen3.5 27B
and 133M for Gemma 4 31B, using the Unsloth library. Data from beds 9 to 40 of the synthetic
dataset were split 80/20 for training and validation; beds 1–8 were reserved for the benchmark.
Each model was trained for 5 epochs with an effective batch size of 32 across 4 NVIDIA H100 GPUs
for about 10 hours per model (note: the default settings in `scripts/finetune_gemma4.py` and
`scripts/finetune_qwen.py` use `--epochs 3` — matching the published 3-epoch Hugging Face LoRA
adapters — and `finetune_gemma4.py` uses per-device batch size 1 × gradient accumulation 4,
giving effective batch size 16 across 4 GPUs).

## 📊 Key Results (arXiv v2)

### Synthetic Benchmark (2,800 Plots)

- **JSON integrity.** The maximum syntax error rate was 3.76% (Qwen3.5 4B, M3); Gemma 4 2B
  reached 2.68% at M2. The maximum key-missing rate was 1.13% (Gemma 4 2B, M1) and 0.12%
  (Qwen3.5 9B, M1). For every model, adding the JSON schema (M2–M4) reduced the key-missing rate
  to 0.0%.
- **DAP.** Gemma 4 models achieved lower DAP MAE than Qwen3.5 for M1, M2 and M4 at all sizes;
  Qwen3.5 9B was worst with 34.29–38.68 days MAE across M1–M5. With grounding hints (M5) all
  models' DAP MAE fell to near zero, except Gemma 4 31B at 1.47 days. Qwen3.5 4B and 9B stayed
  above `B_med`; Gemma 4 2B was close to `B_med`.
- **Plant count.** All models with M1–M4 were worse than `B_med`; only Gemma 4 31B and
  Qwen3.5 27B beat `B_rnd` under M1 and M2. Adding few-shot examples (M3, M4) unexpectedly
  *increased* plant-count MAE. With the grounding hint (M5) the error fell below 0.97 plants.
- **Plant location.** Gemma 4 2B and 4B were no better than `B_rnd` for any method; Gemma 4 31B
  had the lowest error for M1–M4, while Qwen3.5 27B was best under M5.
- **Sun elevation.** Gemma 4 4B and 31B stayed below `B_med` across all methods; small Qwen3.5
  models (4B, 9B) were above `B_med`/`B_rnd`, and only Qwen3.5 27B beat `B_med` in M4 and M5.
  Supplying sun elevation in the context removed the error, except for Gemma 4 2B at M5.
- **Sun azimuth.** Gemma 4 and Qwen3.5 behaved similarly for M1–M4; the M5 grounding hint
  reduced MAE below 17.96°, while few-shot JSON or image examples did not substantially help.
- **Chlorophyll.** Small models in both families never beat `B_med`. Gemma 4 MAE decreased with
  model size, while Qwen3.5 9B was worse than 4B in M3 and M4. Few-shot JSON and images lowered
  MAE for Qwen3.5 27B in M3 and M4; Gemma 4 31B was similar across methods. Since chlorophyll was
  not in the M5 hint, MAE did not drop substantially there (except Gemma 4 2B).
- **By growth stage** (grouped by DAP): Qwen3.5 27B peaked at 3.6% syntax error and Gemma 4 31B
  at 1.8%, with 0.0% key-missing errors for both across all methods. DAP MAE rose from DAP 10 to
  30, fell from 30 to 70, and rose again from 70 to 90. Plant-count MAE, plant-location
  Chamfer distance, sun-elevation MAE and chlorophyll MAE all increased with DAP; sun-azimuth MAE
  stayed similar across DAP.
- **Structural validity is not semantic fidelity.** Gemma 4 31B still produced 1.07% JSON syntax
  errors under M5, even though that configuration had the lowest errors and the best visual
  quality — structured output should be treated as a prerequisite for deployment, not as evidence
  of parameter accuracy.

### Table 2 — Effect of Synthetic Fine-Tuning (SynFT→SynDS / SynFT→RealDS)

Fine-tuned values are shown with the original model scores in parentheses.

| Parameter | Metric | Gemma 4 31B → SynDS | Gemma 4 31B → RealDS | Qwen3.5 27B → SynDS | Qwen3.5 27B → RealDS |
|---|---|---|---|---|---|
| DAP | r | 0.90 (0.90) | 0.90 (0.93) | 0.47 (0.82) | 0.54 (0.91) |
| DAP | MAE | 10.4 (11.4) | 10.8 (8.7) | 26.7 (14.4) | 22.2 (9.3) |
| DAP | sMAPE | 18.9% (27.5%) | 21.8% (23.3%) | 45.4% (28.3%) | 42.0% (20.8%) |
| Plant count | r | 0.43 (0.32) | 0.17 (0.20) | 0.25 (0.28) | 0.13 (0.20) |
| Plant count | MAE | 9.1 (10.0) | 2.8 (2.7) | 9.7 (16.0) | 2.9 (3.0) |
| Plant count | sMAPE | 43.3% (50.8%) | 20.8% (20.0%) | 48.6% (79.4%) | 21.3% (22.8%) |
| Sun elevation | r | 0.64 (0.54) | 0.33 (0.49) | 0.38 (0.55) | 0.04 (0.20) |
| Sun elevation | MAE | 21.1 (18.0) | 8.8 (7.4) | 27.9 (22.6) | 14.2 (10.6) |
| Sun elevation | sMAPE | 90.4% (53.0%) | 24.9% (16.0%) | 121.3% (86.3%) | 36.1% (21.7%) |
| Sun azimuth | r | 0.60 (0.56) | 0.24 (0.53) | 0.39 (0.57) | 0.01 (-0.15) |
| Sun azimuth | MAE | 63.2 (64.5) | 14.6 (8.6) | 82.8 (66.4) | 12.7 (14.5) |
| Sun azimuth | sMAPE | 59.9% (47.9%) | 13.2% (7.9%) | 51.4% (52.8%) | 11.1% (13.8%) |
| Chlorophyll | r | 0.77 (0.70) | 0.73 (0.81) | 0.61 (0.55) | 0.23 (0.73) |
| Chlorophyll | MAE | 4.3 (5.2) | 19.0 (11.8) | 6.5 (5.9) | 37.6 (10.9) |
| Chlorophyll | sMAPE | 32.1% (41.0%) | 37.0% (29.7%) | 50.3% (45.0%) | 65.8% (27.0%) |
| **Improvements / total** | | **12/15** | **1/15** | **4/15** | **5/15** |

Fine-tuning on synthetic data helped Gemma 4 31B modestly on the synthetic benchmark, but the
gains did not transfer to the real dataset. Qwen3.5 27B degraded in both domains, indicating that
synthetic supervision can overfit the training distribution and interfere with pre-existing
multimodal reasoning.

### Table 3 — Effect of Few-Shot Modality on the Real Dataset

`No FS` is the M2 setting, `Syn FS` / `Real FS` are M4 with synthetic or real few-shot examples;
the DINOv3 embedding-based linear model is the vision foundation model baseline.

| Parameter | Metric | Gemma 4 31B No FS (M2) | Gemma 4 31B Syn FS (M4) | Gemma 4 31B Real FS (M4) | Qwen3.5 27B No FS (M2) | Qwen3.5 27B Syn FS (M4) | Qwen3.5 27B Real FS (M4) | DINOv3 SAT Syn FS (M4) | DINOv3 SAT Real FS (M4) |
|---|---|---|---|---|---|---|---|---|---|
| DAP | r | 0.81 | 0.88 | 0.93 | 0.88 | 0.86 | 0.91 | 0.72 | 0.75 |
| DAP | MAE | 14.0 | 10.9 | 8.7 | 11.3 | 11.9 | 9.3 | 17.9 | 16.1 |
| DAP | sMAPE | 35.2% | 27.8% | 23.3% | 31.6% | 30.4% | 20.8% | 43.9% | 35.5% |
| Plant count | r | 0.20 | 0.10 | 0.20 | 0.09 | 0.14 | 0.20 | 0.04 | 0.01 |
| Plant count | MAE | 8.5 | 19.7 | 2.7 | 9.2 | 21.5 | 3.0 | 4.7 | 3.5 |
| Plant count | sMAPE | 42.0% | 73.1% | 20.0% | 44.8% | 53.2% | 22.8% | 30.0% | 27.2% |
| Sun elevation | r | 0.40 | 0.54 | 0.49 | -0.18 | 0.32 | 0.20 | 0.33 | 0.23 |
| Sun elevation | MAE | 10.9 | 13.0 | 7.4 | 13.3 | 17.4 | 10.6 | 20.6 | 7.6 |
| Sun elevation | sMAPE | 20.9% | 25.4% | 16.0% | 25.0% | 44.1% | 21.7% | 57.2% | 16.5% |
| Sun azimuth | r | 0.28 | 0.53 | 0.53 | 0.27 | 0.46 | -0.15 | 0.04 | 0.65 |
| Sun azimuth | MAE | 38.6 | 109.7 | 8.6 | 70.0 | 108.2 | 14.5 | 49.7 | 14.6 |
| Sun azimuth | sMAPE | 26.3% | 58.9% | 7.9% | 49.1% | 66.8% | 13.8% | 34.8% | 15.0% |
| Chlorophyll | r | 0.71 | 0.61 | 0.81 | 0.18 | 0.67 | 0.73 | -0.39 | 0.67 |
| Chlorophyll | MAE | 15.9 | 18.3 | 11.8 | 24.5 | 15.9 | 10.9 | 34.0 | 13.9 |
| Chlorophyll | sMAPE | 37.8% | 41.9% | 29.7% | 50.6% | 37.9% | 27.0% | 112.2% | 36.2% |
| **Average** | **r** | **0.48** | **0.53** | **0.59** | **0.25** | **0.49** | **0.38** | **0.15** | **0.46** |
| **Average** | **sMAPE** | **32.4%** | **45.4%** | **19.4%** | **40.2%** | **46.5%** | **21.2%** | **55.6%** | **26.1%** |

- Synthetic few-shot examples raised the average correlation of Gemma 4 31B from 0.48 to 0.53 and
  of Qwen3.5 27B from 0.25 to 0.49, but increased the average sMAPE (32.4% → 45.4% and
  40.2% → 46.5% respectively).
- Real few-shot examples improved the average sMAPE to 19.4% (Gemma 4 31B) and 21.2%
  (Qwen3.5 27B); Gemma 4 31B also reached the best overall result (r = 0.59, sMAPE = 19.4%).
- The DINOv3 linear probe estimated real-dataset DAP with r = 0.72 and MAE = 17.9 days using
  synthetic few-shot images, but showed low correlations for plant count (0.04), sun azimuth
  (0.04) and chlorophyll (-0.39). Fitting on real few-shot images raised its average correlation
  from 0.15 to 0.46 and lowered its average sMAPE from 55.6% to 26.1%.

### Visual Quality

Rendered plots show the model's residual errors directly: with M1–M4 the Gemma 4 31B model
estimated larger plants and brighter, yellower plants (chlorophyll and solar-position errors).
Few-shot examples removed the overestimated plants at 90 DAP for M1–M3 but did not lower the
average sMAPE substantially. On real images the model generally overestimated DAP, producing
bigger plants at 10 and 28 DAP; adding few-shot images (M4) improved the hallucinated plant
locations at 28 DAP. For one real example, adding context from M1 to M5 decreased the sMAPE to an
average of 21.6%.

### Discussion in One Paragraph

Additional context does not reliably improve in-context learning: in several configurations the
longer prompt *increased* error, because the models copied values or distributions from the prompt
instead of extracting evidence from the target image. Model size alone does not guarantee
accuracy (e.g. Qwen3.5 4B/9B occasionally had higher DAP MAE than smaller Gemma 4 models), and
synthetic fine-tuning alone is not sufficient to improve robustness — it can amplify the domain
gap or disrupt capabilities that support zero-shot inference. Prompt-domain alignment matters:
real few-shot examples outperform synthetic ones on the real dataset for both model families.

## 📁 Project Structure

```
Image2PlantArchitecture_v2/
├── simulator/                     # Vendored Helios-based cowpea simulator (C++ / CMake)
│   ├── README.md                  # Dependency, build and render documentation
│   ├── CMakeLists.txt             # Locates Helios + yaml-cpp, builds `main`
│   ├── main.cpp, main.h           # Entry point, Helios context setup
│   ├── field.cpp, field.h         # Field layout and plot handling
│   ├── utils.cpp, utils.h         # Parameter sampling and helpers
│   ├── params.json                # Default parameter template with sampling definitions
│   ├── configs/                   # Per-species templates (cowpea, bean, sorghum, soybean, tomato)
│   ├── generate_dataset.py        # ExG blob detection on drone imagery + Helios render per plant
│   ├── generate_merged_field_json.py
│   ├── run_isolated_field_sims.py # One Helios render per plot, in parallel
│   ├── stitch_field_renders.py    # Stitch per-plot renders into a field map
│   └── visualize_*.py             # Dataset / UTM / segmentation visualization helpers
│
├── scripts/
│   ├── generate_interpolated_cci.py   # Chlorophyll (CCI) interpolation to the flight dates
│   ├── construct_real_chl_dataset.py  # Real orthophoto patch + ground-truth dataset builder
│   ├── finetune_gemma4.py             # Gemma 4 LoRA fine-tuning (Unsloth)
│   ├── finetune_qwen.py               # Qwen3.5 LoRA fine-tuning (Unsloth)
│   ├── merge_lora_weights.py          # Merge a LoRA adapter into a standalone checkpoint
│   ├── vllm_batch_inference.py        # Asynchronous batch inference against a vLLM server
│   ├── ollama_batch_inference.py      # Ollama-based batch inference
│   ├── render_real_test_image.py      # Render predicted JSONs and assemble comparison figures
│   ├── visualize_parameters.py        # Web UI for parameter sweeps and manual renders
│   ├── parameter_sweep_batch.py       # Sequential / factorial parameter sweep generator
│   └── prompt_generation.py           # Prompt construction and JSON cleanup helpers
│
├── notebooks/
│   ├── calculate_evaluation_metrics_v2.py  # CLI evaluator: metrics, baselines, figures
│   ├── calculate_evaluation_metrics.py     # Notebook-oriented evaluation pipeline
│   └── ollama_in_context_learning.ipynb    # In-context learning experiments with Ollama
│
├── huggingface/
│   ├── prepare_hf_vlm_plant_sim.py   # Build the HF dataset package and its card
│   ├── upload_hf_vlm_plant_sim.py    # Upload the dataset package to the Hub
│   └── upload_lora_adapters.py       # Stage and upload the two LoRA adapter repos
│
├── envs/unsloth_env.yml                # Conda env `unsloth` (training)
├── envs/vllm_environment.yml           # Conda env `vllm-runtime` (vLLM inference)
├── envs/vllm-nightly-environment.yml   # Conda env `vllm-nightly` (nightly vLLM builds)
│
├── docs/
│   ├── setup/
│   │   ├── environment_setup.md       # Environment and submodule setup
│   │   ├── install_vllm_nightly.md    # vLLM nightly install and verification
│   │   └── ollama_guide.md            # Local Ollama serving guide
│   └── todo/parameter_sweep_setup.md  # Parameter sweep setup (SLURM)
│
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Python 3.10+ is required (`pyproject.toml` sets `requires-python = ">=3.10"`). Three conda
environments are provided:

```bash
# Training (LoRA fine-tuning with Unsloth) -> env name: unsloth
conda env create -f envs/unsloth_env.yml

# Inference (vLLM) -> env name: vllm-runtime
conda env create -f envs/vllm_environment.yml

# Inference with a nightly vLLM build -> env name: vllm-nightly
conda env create -f envs/vllm-nightly-environment.yml
```

Setup guides:

- [`docs/setup/environment_setup.md`](docs/setup/environment_setup.md) — environment setup, Git
  submodule workflow and Helios dependency notes.
- [`docs/setup/install_vllm_nightly.md`](docs/setup/install_vllm_nightly.md) — installing vLLM
  nightly with `uv`, fixing the `nvJitLink` CUDA symbol error, and verification.
- [`docs/setup/ollama_guide.md`](docs/setup/ollama_guide.md) — running multimodal models locally
  with Ollama for the in-context learning notebooks.

## 🛠️ Simulator Build (`simulator/`)

The simulator sources are vendored in `simulator/`; only the Helios engine and yaml-cpp are
external. Clone the public Helios repository into `simulator/third_party/Helios`:

```bash
# Public fork used for the paper's renders (tracks upstream plus the XML-reload fidelity fixes)
git clone https://github.com/heesup/Helios.git simulator/third_party/Helios
git -C simulator/third_party/Helios checkout a7f059db7015ff52da8fe1d55577e63e07347fd4

# Plain upstream also works
# git clone https://github.com/PlantSimulationLab/Helios.git simulator/third_party/Helios
```

yaml-cpp is optional: if `simulator/third_party/yaml-cpp` is absent, CMake downloads yaml-cpp
0.7.0 with `FetchContent` at configure time.

```bash
cmake -S simulator -B simulator/build_release -DCMAKE_BUILD_TYPE=Release
cmake --build simulator/build_release -j
```

The executable is `simulator/build_release/main`. Requirements: a C++17 compiler, CMake ≥ 3.15,
OpenMP, and a CUDA toolkit with a CUDA-capable GPU (the radiation plugin uses OptiX). On macOS,
install Vulkan/MoltenVK first. Full build, render and troubleshooting instructions are in
[`simulator/README.md`](simulator/README.md), including the `main` command-line reference.

## ▶️ Running the Pipeline

### 1. Chlorophyll interpolation

`scripts/generate_interpolated_cci.py` fits the field chlorophyll series and resamples it to the
drone flight dates (DAP 10, 28, 49, 70, 87), writing
`interpolated_ch_real_ortho_2025.csv`.

```bash
# Default: 3rd-order polynomial through (0, CHL_MIN) - reproduces the published CSV
python scripts/generate_interpolated_cci.py

# Alternative fit
python scripts/generate_interpolated_cci.py --method sigmoid
```

### 2. Fine-tuning

```bash
# Gemma 4 31B
python scripts/finetune_gemma4.py \
    --data_dir <synthetic image dir> \
    --model_size 31B \
    --epochs 5

# Qwen3.5 27B
python scripts/finetune_qwen.py \
    --data_dir <synthetic image dir> \
    --model_version qwen3.5 \
    --model_size 27B \
    --epochs 5
```

Both scripts default to `r=16` / `lora_alpha=16` (`--lora_rank`, `--lora_alpha`) and hold out
**beds 1–8** as the benchmark test beds, training on beds 9–40. `--move-sparse-test-chl` is an
explicit opt-in that moves half of the chlorophyll-bearing samples out of the held-out test beds;
it is off by default so the bed-level holdout stays strict.

### 3. Batch inference (vLLM)

```bash
# Terminal 1: vLLM server
mamba run -n vllm-runtime python -m vllm.entrypoints.openai.api_server \
    --model unsloth/gemma-4-31B-it-unsloth-bnb-4bit \
    --port 8000 --max-model-len 32768

# Terminal 2: batch inference
python scripts/vllm_batch_inference.py \
    --model unsloth/gemma-4-31B-it-unsloth-bnb-4bit \
    --vllm-url http://localhost:8000 \
    --dataset-type synthetic_plot \
    --dataset-dir <image dir> \
    --method 1 2 3 4 5 \
    --output-dir notebooks/evaluation_results/<run> \
    --concurrency 32
```

`--fewshot-dir` selects the few-shot example source (a `golden_fewshot_set.json` in that folder is
used directly), `--processing-dap` filters the evaluated DAPs, and `--ablation-no-image` runs the
image-free (blind) baseline.

### 4. Evaluation and baselines

```bash
python notebooks/calculate_evaluation_metrics_v2.py \
    --syn-fewshot-syn-image-dir notebooks/evaluation_results/<run>/syn_fewshot_syn_image \
    --real-fewshot-real-image-dir notebooks/evaluation_results/<run>/real_fewshot_real_image \
    --output-dir notebooks/evaluation_results/<run>/figures
```

The evaluator produces the JSON integrity, geometric, lighting/biophysical metrics, the median and
random baselines, and the DINOv3 linear-probe baseline. DINOv3 is loaded either from a local
checkout (`DINOV3_REPO_DIR`, default `models/dinov3`) or from the official
`facebook/dinov3-vitl16-pretrain-sat493m` weights.

### 5. Rendering and visualization

```bash
# Render predicted configurations and assemble ground-truth vs. M1–M5 comparison figures
python scripts/render_real_test_image.py \
    --bed 1 --tier 10 --daps 10 28 49 70 87 \
    --input-dir notebooks/evaluation_results/<run>/real_fewshot_real_image/gemma4_31b \
    --output-dir notebooks/evaluation_results/<run>/figures/rendering_test

# Interactive parameter UI (cached sweep outputs + manual renders)
python scripts/visualize_parameters.py --host 0.0.0.0 --port 7071

# Sequential or factorial parameter sweeps
python scripts/parameter_sweep_batch.py --output-dir <dir> --sweep-mode factorial \
    --parameters DAP,Sun_Elevation,Sun_Azimuth,Chlorophyll,Leaf_Pitch --num-samples 5
```

The sweep setup (including the 3125-task factorial runs on SLURM) is documented in
`docs/todo/parameter_sweep_setup.md` (in the private development repository).

## Related Work & References

### Agricultural VLM Benchmarks

- **AgEval** (Arshad et al., 2025): Plant disease identification and quantification.
- **AgroBench** (Shinoda et al., 2025): Expert-annotated multiple-choice QA benchmark for seven
  agricultural tasks.
- **AgriGPT-VL** (Yang et al., 2025): Trained on Agri-3M-VL, evaluated on AgriBench-VL-4K.
- **AgroGPT** (Awais et al., 2025): Multi-turn multimodal dialogue for agricultural concepts.

This work is the first to apply VLMs to end-to-end 3D plant simulation configuration generation for
digital twins.

### Key Dependencies

- **[Helios 3D](https://github.com/PlantSimulationLab/Helios)**: 3D plant and environmental
  biophysical modeling framework (Bailey, 2019).
- **[Unsloth](https://github.com/unslothai/unsloth)**: Fast, memory-efficient LLM/VLM fine-tuning.
- **[vLLM](https://github.com/vllm-project/vllm)**: High-throughput, memory-efficient LLM inference
  engine (Kwon et al., 2023).
- **Gemma 4** (Google DeepMind, 2026) and **Qwen3.5** (QwenTeam, 2026): open-source multimodal model
  families.
- **[DINOv3](https://doi.org/10.48550/arXiv.2508.10104)**: Vision foundation model with a
  satellite-pretrained variant used as the linear-probe baseline.
- **[Ollama](https://ollama.com/)**: Local multimodal model serving (alternative to vLLM).
- **OpenDroneMap**, **QGIS**, **pvlib**, **LabelMe**: Drone imagery processing, plot boundary
  annotation, solar geometry and plant annotation.

### Structured Output Generation Literature

- **Structured decoding**: grammar-constrained decoding (Geng et al., 2023), XGrammar
  (Dong et al., 2024).
- **Document generation**: Pix2Struct (Lee et al., 2022), DePlot (Liu et al., 2023a), MatCha
  (Liu et al., 2023b).
- **Format restriction impact**: forcing structured output can harm complex reasoning tasks
  (Tam et al., 2024) and can induce hallucinated objects (Iwanowski & Gahbler, 2025).

## Discussion & Future Directions

### Key Findings

1. **Contextual bias**: longer prompts sometimes *increase* error, because models fall back on
   prompt priors instead of extracting visual evidence.
2. **Non-linear scaling**: model size alone does not guarantee accuracy on zero-shot and few-shot
   agricultural tasks.
3. **Grounding information**: supplying DAP, sun angles and relative plant locations removes the
   corresponding errors almost entirely.
4. **Domain-aligned few-shot examples** matter more than more context: real few-shot examples beat
   synthetic ones on the real dataset.
5. **Synthetic fine-tuning** does not transfer reliably and can degrade performance.
6. **Sim-to-real gap**: real images remain harder; fine-tuned gains on synthetic data did not carry
   over.

### Limitations

- Performance is inconsistent across model families and often below simple prior-based baselines
  for key geometric and biophysical parameters.
- Chlorophyll estimation stays above the `B_med` baseline for the smaller models.
- Synthetic fine-tuning can amplify the domain gap or disrupt zero-shot inference capabilities.
- The benchmark covers one crop (cowpea) and RGB imagery only.

### Future Research Directions

1. **Stronger visual grounding** techniques to reduce contextual bias.
2. **Domain-invariant fine-tuning** strategies that avoid catastrophic forgetting.
3. **Structured decoding** during generation to improve JSON reliability.
4. **Extended context**: larger token windows and more few-shot examples.
5. **Multi-species benchmarks** (wheat, maize, soybean) and multispectral imagery.
6. **Real-world deployment** studies within automated plant simulation pipelines.

## 🤝 Contributing

We welcome contributions. Areas for improvement include:

- [ ] Extending the benchmark to other crop species (wheat, soybean, maize).
- [ ] Improving chlorophyll and biophysical parameter estimation.
- [ ] Reducing the sim-to-real gap through domain adaptation.
- [ ] Integrating structured decoding methods.
- [ ] Multi-temporal analysis (time-series predictions).
- [ ] Integration with other FSPMs (e.g. OpenAlea, GroIMP).

Please open an issue or pull request if you'd like to contribute!

## 📧 Contact

**Authors:**
- Heesup Yun - hspyun@ucdavis.edu
- Isaac Kazuo Uyehara - ikuyehara@ucdavis.edu
- Earl Ranario - ewranario@ucdavis.edu
- Lars Lundqvist - llund@ucdavis.edu
- Christine H. Diepenbrock - chdiepenbrock@ucdavis.edu
- Brian N. Bailey - bnbailey@ucdavis.edu
- J. Mason Earles - jmearles@ucdavis.edu

**Institution:** University of California, Davis

## 📜 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgements

This work was supported, in whole or in part, by the Bill & Melinda Gates Foundation (INV-0028630).
We thank the Helios, Unsloth, vLLM, Gemma and Qwen teams for their open-source contributions.

---

**Last Updated:** November 2026
