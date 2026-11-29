from datasets import load_from_disk
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ds_path = str(PROJECT_ROOT / "data/processed/qwen3_vl_finetune_dataset")
ds = load_from_disk(ds_path)

# 첫번째 학습 데이터에서 어시스턴트(모델)가 뱉어야 할 정답(Target) JSON 스니펫 추출
assistant_content = ds["train"][0]["messages"][1]["content"][0]["text"]
json_str = assistant_content.replace("```json\n", "").replace("\n```", "")
data = json.loads(json_str)

has_xml = False
for plot in data.get("field", {}).get("plots", []):
    for plant in plot.get("plants", []):
        if "xml" in plant:
            print(f"ERROR: Found xml tag in plant data: {plant['xml']}")
            has_xml = True

if not has_xml:
    print("✅ SUCCESS: No 'xml' tags found in the generated JSON targets!")
