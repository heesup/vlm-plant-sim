#!/usr/bin/env python3
"""
Calculate estimated LLM API costs from evaluation results.
This script counts tokens from generated responses in markdown files.

Markdown file structure (HELIOS_20260215 format):
  ## Prompt
  ```
  <prompt text>
  ```

  ## Raw Response
  ```
  <raw model output, may contain nested ```json ... ``` blocks>
  ```
"""

import os
import json
import re
from pathlib import Path
from collections import defaultdict

# ---------------------------------------------------------------------------
# Tokenizer – prefer tiktoken, fall back to word-count estimation
# ---------------------------------------------------------------------------
try:
    import tiktoken
    _encoding = tiktoken.get_encoding("cl100k_base")
    print("Using tiktoken (cl100k_base) for token counting.")
except ImportError:
    _encoding = None
    print("tiktoken not installed – falling back to word-count estimation.")
except Exception as e:
    _encoding = None
    print(f"Warning: Could not load tiktoken encoding: {e}")
    print("Falling back to word-count estimation.")


def count_tokens(text: str) -> int:
    """Count tokens in text using tiktoken or fallback to word-count estimation."""
    if _encoding is not None:
        return len(_encoding.encode(text))
    # Rough estimation: 1 token ≈ 0.75 words
    return int(len(text.split()) / 0.75)


# ---------------------------------------------------------------------------
# Markdown parsing
# ---------------------------------------------------------------------------

def _extract_fenced_block(content: str, header: str) -> str:
    """
    Extract the text inside the first fenced code block (``` ... ```) that
    follows *header* (a markdown heading such as '## Prompt').

    Returns the inner text stripped of leading/trailing whitespace,
    or an empty string if the block is not found.
    """
    # Match the header, optional whitespace, then an opening fence
    pattern = re.compile(
        rf'{re.escape(header)}\s*\n```[^\n]*\n(.*?)^```',
        re.DOTALL | re.MULTILINE,
    )
    m = pattern.search(content)
    if m:
        return m.group(1).strip()
    return ""


def extract_response_from_md(md_file_path: str) -> tuple[str, str, dict]:
    """
    Parse a HELIOS evaluation markdown file.

    Returns
    -------
    prompt_text : str
        Full prompt text (input tokens).
    response_text : str
        Raw model response text (output tokens).
    metadata : dict
        Parsed metadata (method, config, inference_time, success).
    """
    with open(md_file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    metadata: dict = {}

    # --- Method name from filename ---
    filename = os.path.basename(md_file_path)
    method_match = re.search(r'(Method\d+_[^.]+)', filename)
    if method_match:
        metadata['method'] = method_match.group(1)

    # --- Config ---
    config_match = re.search(r'\*\*Config\*\*:\s*({[^}]*})', content)
    if config_match:
        try:
            metadata['config'] = json.loads(config_match.group(1).replace("'", '"'))
        except Exception:
            metadata['config'] = {}
    else:
        metadata['config'] = {}

    # --- Inference time ---
    time_match = re.search(r'\*\*Inference Time\*\*:\s*([\d.]+)s', content)
    if time_match:
        metadata['inference_time'] = float(time_match.group(1))

    # --- Success flag ---
    success_match = re.search(r'\*\*Success\*\*:\s*(\w+)', content)
    if success_match:
        metadata['success'] = success_match.group(1).lower() == 'true'

    # --- Prompt text (## Prompt section) ---
    prompt_text = _extract_fenced_block(content, '## Prompt')

    # --- Raw response text (## Raw Response section) ---
    # The raw response block may itself contain nested ```json ... ``` fences.
    # We grab everything between the outer opening ``` and the final closing ```.
    raw_response = _extract_fenced_block(content, '## Raw Response')

    # If the inner content starts with a nested ```json fence, strip it so we
    # count only the actual JSON/text, not the fence markers.
    nested_json = re.match(r'^```[^\n]*\n(.*?)```\s*$', raw_response, re.DOTALL)
    if nested_json:
        raw_response = nested_json.group(1).strip()

    # Fallback: look for any ```json block anywhere in the file
    if not raw_response:
        json_match = re.search(r'```json\s*\n(.+?)\n```', content, re.DOTALL)
        if json_match:
            raw_response = json_match.group(1).strip()

    return prompt_text, raw_response, metadata


# ---------------------------------------------------------------------------
# Image-token estimation
# ---------------------------------------------------------------------------

# Typical vision model token costs (high-detail mode):
#   GPT-4 Vision / GPT-4o: ~765 tokens per image
_TOKENS_PER_IMAGE = 765
_NUM_FEWSHOT_IMAGES = 4  # assumed number of few-shot example images


def count_image_tokens(method: str, config: dict) -> int:
    """
    Estimate image tokens for a given method.

    All methods receive one main image.
    Methods that include few-shot images (Method4_+FewshotImages,
    Method5_+Grounding, or config flag add_fewshot_images=True) also
    receive additional example images.
    """
    # Main query image (all methods)
    image_tokens = _TOKENS_PER_IMAGE

    # Few-shot image methods – detect by method name OR config flag
    uses_fewshot_images = (
        'FewshotImages' in method
        or 'Grounding' in method
        or config.get('add_fewshot_images', False)
    )
    if uses_fewshot_images:
        image_tokens += _NUM_FEWSHOT_IMAGES * _TOKENS_PER_IMAGE

    return image_tokens


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyze_evaluation_results(results_dir: str) -> None:
    """Analyze all evaluation results and calculate token usage and costs."""

    results_path = Path(results_dir)

    # Nested dict: model → method → stats
    stats = defaultdict(lambda: defaultdict(lambda: {
        'total_input_text_tokens': 0,   # prompt text tokens
        'total_output_tokens': 0,        # response text tokens
        'total_image_tokens': 0,         # image input tokens
        'total_input_tokens': 0,         # image + prompt text tokens
        'num_files': 0,
        'num_success': 0,
        'total_inference_time': 0.0,
    }))

    # Pricing (per 1M tokens) – adjust as needed
    pricing = {
        'gpt-4o': {
            'input': 2.50,
            'output': 10.00,
        },
        'gpt-4-vision': {
            'input': 10.00,
            'output': 30.00,
        },
        'claude-3.5-sonnet': {
            'input': 3.00,
            'output': 15.00,
        },
        'gemini-1.5-pro': {
            'input': 1.25,
            'output': 5.00,
        },
    }

    # Process each model directory
    for model_dir in sorted(results_path.iterdir()):
        if not model_dir.is_dir():
            continue

        model_name = model_dir.name
        print(f"\nProcessing model: {model_name}")

        md_files = [
            f for f in model_dir.glob("*.md")
            if 'comparison' not in f.name.lower()
        ]

        for md_file in sorted(md_files):
            try:
                prompt_text, response_text, metadata = extract_response_from_md(str(md_file))
                method = metadata.get('method', 'Unknown')
                config = metadata.get('config', {})

                # Token counts
                prompt_tokens = count_tokens(prompt_text)
                response_tokens = count_tokens(response_text)
                image_tokens = count_image_tokens(method, config)
                total_input = prompt_tokens + image_tokens

                s = stats[model_name][method]
                s['total_input_text_tokens'] += prompt_tokens
                s['total_output_tokens'] += response_tokens
                s['total_image_tokens'] += image_tokens
                s['total_input_tokens'] += total_input
                s['num_files'] += 1
                if metadata.get('success', True):
                    s['num_success'] += 1
                if 'inference_time' in metadata:
                    s['total_inference_time'] += metadata['inference_time']

            except Exception as e:
                print(f"  Error processing {md_file.name}: {e}")

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("TOKEN USAGE AND COST ESTIMATION SUMMARY")
    print("=" * 80)

    total_cost_by_pricing: dict[str, float] = defaultdict(float)

    for model_name in sorted(stats.keys()):
        print(f"\n{'=' * 80}")
        print(f"Model: {model_name}")
        print(f"{'=' * 80}")

        model_input_text = 0
        model_output = 0
        model_image = 0
        model_input_total = 0

        for method in sorted(stats[model_name].keys()):
            s = stats[model_name][method]
            n = s['num_files']
            avg_time = (
                s['total_inference_time'] / n if n > 0 else 0.0
            )

            print(f"\n  Method: {method}")
            print(f"    Files processed : {n}  (success: {s['num_success']})")
            print(f"    Input text tokens (prompt)  : {s['total_input_text_tokens']:>12,}")
            print(f"    Input image tokens          : {s['total_image_tokens']:>12,}")
            print(f"    Total input tokens          : {s['total_input_tokens']:>12,}")
            print(f"    Output tokens (response)    : {s['total_output_tokens']:>12,}")
            if avg_time > 0:
                print(f"    Avg inference time          : {avg_time:.2f}s")

            model_input_text += s['total_input_text_tokens']
            model_output += s['total_output_tokens']
            model_image += s['total_image_tokens']
            model_input_total += s['total_input_tokens']

        print(f"\n  {'─' * 76}")
        print(f"  Model Total:")
        print(f"    Input text tokens (prompt)  : {model_input_text:>12,}")
        print(f"    Input image tokens          : {model_image:>12,}")
        print(f"    Total input tokens          : {model_input_total:>12,}")
        print(f"    Output tokens (response)    : {model_output:>12,}")

        print(f"\n  Estimated Costs (commercial API pricing):")
        for pricing_model, rates in pricing.items():
            input_cost = (model_input_total / 1_000_000) * rates['input']
            output_cost = (model_output / 1_000_000) * rates['output']
            total_cost = input_cost + output_cost
            print(f"    {pricing_model}:")
            print(f"      Input  cost: ${input_cost:>10,.4f}")
            print(f"      Output cost: ${output_cost:>10,.4f}")
            print(f"      Total  cost: ${total_cost:>10,.4f}")
            total_cost_by_pricing[pricing_model] += total_cost

    # Grand total
    print(f"\n{'=' * 80}")
    print("GRAND TOTAL ACROSS ALL MODELS")
    print(f"{'=' * 80}")
    for pricing_model in sorted(total_cost_by_pricing.keys()):
        print(f"  {pricing_model}: ${total_cost_by_pricing[pricing_model]:,.4f}")

    # ------------------------------------------------------------------
    # Save JSON results
    # ------------------------------------------------------------------
    output_file = results_path / "token_cost_analysis.json"

    stats_dict = {
        model: {method: dict(ms) for method, ms in model_stats.items()}
        for model, model_stats in stats.items()
    }

    results_data = {
        'statistics': stats_dict,
        'total_costs': dict(total_cost_by_pricing),
        'pricing_info': pricing,
        'notes': {
            'image_tokens': (
                f'Main image: {_TOKENS_PER_IMAGE} tokens; '
                f'Few-shot images (Method4/Method5): {_NUM_FEWSHOT_IMAGES} × {_TOKENS_PER_IMAGE} tokens'
            ),
            'input_tokens': 'input = prompt text tokens + image tokens',
            'output_tokens': 'output = raw model response tokens',
            'pricing': 'Costs are estimates based on commercial API pricing',
            'tokenizer': (
                'cl100k_base (GPT-4 tokenizer via tiktoken)'
                if _encoding is not None
                else 'word-count estimation (tiktoken not installed)'
            ),
        },
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=2)

    print(f"\n{'=' * 80}")
    print(f"Detailed results saved to: {output_file}")
    print(f"{'=' * 80}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results_dir = "notebooks/evaluation_results/HELIOS_20260215"

    if not os.path.exists(results_dir):
        print(f"Error: Results directory not found: {results_dir}")
        exit(1)

    analyze_evaluation_results(results_dir)
