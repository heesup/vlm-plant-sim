from pathlib import Path
import json

gt_dir = Path("evaluation_results/2025_Davis_temperature_0/syn_fewshot_syn_image")
golden = Path("../data/raw/2025_Davis/HELIOS_20260327/golden_fewshot_set.json")

print("Checking", golden)
if golden.exists():
    with open(golden) as f:
        d = json.load(f)
    g_stems = {Path(i['img_path']).stem for i in d}
else:
    g_stems = set()
print("Golden stems:", sorted(list(g_stems)))

gt_stems = {p.name.replace("_ground_truth.json", "") for p in gt_dir.rglob("*_ground_truth.json")}
print("Total GT stems:", len(gt_stems))

overlap = g_stems & gt_stems
print("Overlap:", len(overlap))
print(sorted(list(overlap)))
