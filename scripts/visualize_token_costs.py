#!/usr/bin/env python3
"""
Create visualizations for token cost analysis.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load the analysis results
results_file = Path(__file__).parent.parent / 'notebooks' / 'evaluation_results' / 'token_cost_analysis.json'

with open(results_file, 'r') as f:
    data = json.load(f)

stats = data['statistics']
total_costs = data['total_costs']

# Create output directory
output_dir = Path(__file__).parent.parent / 'notebooks' / 'evaluation_results'
output_dir.mkdir(exist_ok=True)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F']

# Figure 1: Total Cost Comparison by API Provider
fig, ax = plt.subplots(figsize=(12, 6))
api_providers = list(total_costs.keys())
costs = list(total_costs.values())

bars = ax.bar(api_providers, costs, color=colors[:len(api_providers)])
ax.set_ylabel('Total Cost (USD)', fontsize=12, fontweight='bold')
ax.set_title('Estimated Total API Costs Across All Models', fontsize=14, fontweight='bold')
ax.set_ylim(0, max(costs) * 1.1)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'${height:.2f}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig(output_dir / 'cost_comparison_by_api.png', dpi=300, bbox_inches='tight')
print(f"Saved: {output_dir / 'cost_comparison_by_api.png'}")

# Figure 2: Token Usage by Model
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

models = []
text_tokens = []
image_tokens = []

for model_name, model_stats in stats.items():
    total_text = sum(method['total_text_tokens'] for method in model_stats.values())
    total_image = sum(method['total_image_tokens'] for method in model_stats.values())
    models.append(model_name.replace('_', '\n'))
    text_tokens.append(total_text / 1_000_000)  # Convert to millions
    image_tokens.append(total_image / 1_000_000)

x = np.arange(len(models))
width = 0.35

bars1 = ax1.bar(x - width/2, text_tokens, width, label='Text (Output)', color=colors[0])
bars2 = ax1.bar(x + width/2, image_tokens, width, label='Image (Input)', color=colors[1])

ax1.set_ylabel('Tokens (Millions)', fontsize=12, fontweight='bold')
ax1.set_title('Token Usage by Model', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(models)
ax1.legend()

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}M',
                ha='center', va='bottom', fontsize=9)

# Token ratio pie chart
total_text = sum(text_tokens)
total_image = sum(image_tokens)
ax2.pie([total_text, total_image], 
        labels=['Text Tokens (Output)', 'Image Tokens (Input)'],
        autopct='%1.1f%%',
        colors=[colors[0], colors[1]],
        startangle=90,
        textprops={'fontsize': 11, 'fontweight': 'bold'})
ax2.set_title('Overall Token Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / 'token_usage_by_model.png', dpi=300, bbox_inches='tight')
print(f"Saved: {output_dir / 'token_usage_by_model.png'}")

# Figure 3: Cost by Model and API Provider
fig, ax = plt.subplots(figsize=(14, 8))

models_list = list(stats.keys())
api_list = ['gpt-4o', 'claude-3.5-sonnet', 'gemini-1.5-pro']  # Focus on realistic options
pricing = data['pricing_info']

x = np.arange(len(models_list))
width = 0.25

for i, api in enumerate(api_list):
    costs_per_model = []
    for model_name in models_list:
        model_stats = stats[model_name]
        total_text = sum(method['total_text_tokens'] for method in model_stats.values())
        total_image = sum(method['total_image_tokens'] for method in model_stats.values())
        
        input_cost = (total_image / 1_000_000) * pricing[api]['input']
        output_cost = (total_text / 1_000_000) * pricing[api]['output']
        total_cost = input_cost + output_cost
        costs_per_model.append(total_cost)
    
    bars = ax.bar(x + i*width, costs_per_model, width, label=api, color=colors[i])
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'${height:.1f}',
                ha='center', va='bottom', fontsize=8, rotation=0)

ax.set_ylabel('Cost (USD)', fontsize=12, fontweight='bold')
ax.set_title('Estimated Cost by Model and API Provider', fontsize=14, fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels([m.replace('_', '\n') for m in models_list])
ax.legend(fontsize=10)
ax.set_ylim(0, max(max(costs_per_model) for _ in api_list) * 1.15)

plt.tight_layout()
plt.savefig(output_dir / 'cost_by_model_and_api.png', dpi=300, bbox_inches='tight')
print(f"Saved: {output_dir / 'cost_by_model_and_api.png'}")

# Figure 4: Method Comparison (using gemma3_12b as example)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

example_model = 'gemma3_12b'
methods = []
text_tok = []
image_tok = []
avg_times = []

for method_name, method_stats in sorted(stats[example_model].items()):
    methods.append(method_name.replace('Method', 'M').replace('_', '\n'))
    text_tok.append(method_stats['total_text_tokens'] / 1_000)
    image_tok.append(method_stats['total_image_tokens'] / 1_000)
    
    if method_stats['num_files'] > 0:
        avg_time = method_stats['total_inference_time'] / method_stats['num_files']
        avg_times.append(avg_time)
    else:
        avg_times.append(0)

x = np.arange(len(methods))
width = 0.35

# Token comparison
bars1 = ax1.bar(x - width/2, text_tok, width, label='Text Tokens', color=colors[0])
bars2 = ax1.bar(x + width/2, image_tok, width, label='Image Tokens', color=colors[1])

ax1.set_ylabel('Tokens (Thousands)', fontsize=12, fontweight='bold')
ax1.set_title(f'Token Usage by Method ({example_model})', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=9)
ax1.legend()

# Inference time
bars = ax2.bar(range(len(methods)), avg_times, color=colors[2])
ax2.set_ylabel('Average Inference Time (seconds)', fontsize=12, fontweight='bold')
ax2.set_title(f'Average Inference Time by Method ({example_model})', fontsize=14, fontweight='bold')
ax2.set_xticks(range(len(methods)))
ax2.set_xticklabels(methods, fontsize=9)

for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1f}s',
            ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(output_dir / 'method_comparison.png', dpi=300, bbox_inches='tight')
print(f"Saved: {output_dir / 'method_comparison.png'}")

# Figure 5: Cost breakdown by method (all models combined)
fig, ax = plt.subplots(figsize=(12, 8))

# Aggregate by method across all models
method_totals = {}
for model_stats in stats.values():
    for method_name, method_stats in model_stats.items():
        if method_name not in method_totals:
            method_totals[method_name] = {'text': 0, 'image': 0}
        method_totals[method_name]['text'] += method_stats['total_text_tokens']
        method_totals[method_name]['image'] += method_stats['total_image_tokens']

methods = list(method_totals.keys())
gpt4o_costs = []
claude_costs = []
gemini_costs = []

for method in methods:
    text_tokens = method_totals[method]['text']
    image_tokens = method_totals[method]['image']
    
    # GPT-4o
    cost = (image_tokens / 1_000_000) * 2.5 + (text_tokens / 1_000_000) * 10
    gpt4o_costs.append(cost)
    
    # Claude
    cost = (image_tokens / 1_000_000) * 3.0 + (text_tokens / 1_000_000) * 15
    claude_costs.append(cost)
    
    # Gemini
    cost = (image_tokens / 1_000_000) * 1.25 + (text_tokens / 1_000_000) * 5
    gemini_costs.append(cost)

x = np.arange(len(methods))
width = 0.25

bars1 = ax.bar(x - width, gpt4o_costs, width, label='GPT-4o', color=colors[0])
bars2 = ax.bar(x, claude_costs, width, label='Claude 3.5 Sonnet', color=colors[1])
bars3 = ax.bar(x + width, gemini_costs, width, label='Gemini 1.5 Pro', color=colors[2])

ax.set_ylabel('Cost (USD)', fontsize=12, fontweight='bold')
ax.set_title('Estimated Cost by Method (All Models Combined)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([m.replace('Method', 'M').replace('_', '\n') for m in methods], fontsize=9)
ax.legend()

# Add value labels
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'${height:.1f}',
                ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig(output_dir / 'cost_by_method.png', dpi=300, bbox_inches='tight')
print(f"Saved: {output_dir / 'cost_by_method.png'}")

print("\n✅ All visualizations created successfully!")
print(f"📁 Output directory: {output_dir}")
