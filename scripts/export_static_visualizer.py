import os
import json
import shutil
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
import zipfile
import re

# --- Configuration ---
DEFAULT_HF_USER = "lion397"
DEFAULT_HF_REPO = "helios-parameter-sweep"
IMAGE_QUALITY = 72
DATA_DIR = Path("data/raw/parameter_sweep_output")
EXPORT_DIR = Path("export_static")

def canonicalize_name(name: str) -> str:
    """Matches the name cleaning in visualize_parameters.py."""
    return (
        name.replace("_", " ")
        .replace("p00", ".0")
        .replace("p25", ".25")
        .replace("p50", ".5")
        .replace("p75", ".75")
    )

def parse_record_values(json_path: Path):
    """Extracts values from the task_*.json files with correct nested paths."""
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
        
        # Mapping for Helios nested structure
        res = {
            "DAP": data.get("metadata", {}).get("dap"),
            "Sun Elevation": data.get("environment", {}).get("sun", {}).get("elevation_degrees"),
            "Sun Azimuth": data.get("environment", {}).get("sun", {}).get("azimuth_degrees"),
            "Chlorophyll": data.get("plant_properties", {}).get("leaf_optics", {}).get("chlorophyll_content"),
            "Leaf Pitch": data.get("plant_properties", {}).get("architecture", {}).get("phytomer_parameters", {}).get("leaf_pitch"),
            "Leaf Layers": data.get("plant_properties", {}).get("leaf_optics", {}).get("number_layers"),
        }
        # Filter out None values
        return {k: float(v) for k, v in res.items() if v is not None}
    except Exception as e:
        print(f"Error parsing {json_path}: {e}")
        return None

def compute_step(vals_sorted_unique: list) -> float:
    """Compute minimum step between unique sorted values."""
    if len(vals_sorted_unique) < 2:
        return 1.0
    diffs = [vals_sorted_unique[i+1] - vals_sorted_unique[i] for i in range(len(vals_sorted_unique)-1)]
    return round(min(diffs), 6)

def export():
    parser = argparse.ArgumentParser(description="Export Helios Visualizer to Static Bundle")
    parser.add_argument("--hf-user", default=DEFAULT_HF_USER)
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    parser.add_argument("--quality", type=int, default=IMAGE_QUALITY)
    parser.add_argument("--output", type=Path, default=EXPORT_DIR)
    parser.add_argument("--zip-name", type=str, default="helios_explorer_static.zip",
                        help="Name for the output zip file")
    parser.add_argument("--include-images", action="store_true",
                        help="Bundle images into the zip (for self-contained offline demo; large file!)")
    parser.add_argument("--skip-images", action="store_true",
                        help="Skip image conversion (re-use existing export_static/images)")
    args = parser.parse_args()

    hf_base = f"https://huggingface.co/datasets/{args.hf_user}/{args.hf_repo}/resolve/main"
    
    output_dir = args.output
    images_out = output_dir / "images"
    embeddings_out = output_dir / "embeddings"
    
    if not args.skip_images:
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True)
        images_out.mkdir()
        embeddings_out.mkdir()
    else:
        print("Skipping image conversion (--skip-images). Re-using existing export_static/.")
        output_dir.mkdir(parents=True, exist_ok=True)
        images_out.mkdir(exist_ok=True)
        embeddings_out.mkdir(exist_ok=True)

    print(f"Scanning {DATA_DIR}...")
    json_files = sorted(DATA_DIR.glob("task_*.json"))
    records = []
    all_values = {}  # name -> list of values
    
    total = len(json_files)
    converted = 0
    skipped = 0

    for i, jf in enumerate(json_files):
        img_jf = jf.with_suffix(".jpeg")
        if not img_jf.exists():
            img_jf = DATA_DIR / (jf.stem + "_0000.jpeg")
        
        if not img_jf.exists():
            skipped += 1
            continue
            
        values = parse_record_values(jf)
        if not values or not values.get("DAP"):
            skipped += 1
            continue
            
        record_id = jf.stem.replace("task_", "")
        webp_name = f"{jf.stem}.webp"
        webp_out = images_out / webp_name
        
        records.append({
            "id": record_id,
            "name": canonicalize_name(jf.stem),
            "img": f"images/{webp_name}",
            "values": values
        })
        
        for k, v in values.items():
            if k not in all_values:
                all_values[k] = set()
            all_values[k].add(v)

        if not args.skip_images or not webp_out.exists():
            with Image.open(img_jf) as img:
                img.save(webp_out, "WEBP", quality=args.quality)
        
        converted += 1
        if (i + 1) % 250 == 0 or (i + 1) == total:
            print(f"  [{i+1}/{total}] processed ({converted} converted, {skipped} skipped)")

    print(f"\nTotal records: {len(records)} | Skipped: {skipped}")

    # Build specs with correct step and unique values
    specs = []
    for name, vals_set in all_values.items():
        if not vals_set:
            continue
        vals_sorted = sorted(vals_set)
        step = compute_step(vals_sorted)
        specs.append({
            "name": name,
            "min": vals_sorted[0],
            "max": vals_sorted[-1],
            "default": vals_sorted[len(vals_sorted) // 2],
            "step": step,
            "precision": 2,
            "unique_values": vals_sorted  # exact tick values for JS
        })

    # --- Process Embeddings (export .f32 files + build HF URL manifest) ---
    analysis_dir = DATA_DIR / "analysis"
    embeddings_manifest = {}  # key -> { f32_url, meta_url, n, d }
    if analysis_dir.exists():
        for npy_file in sorted(analysis_dir.glob("*.npy")):
            stem = npy_file.stem
            print(f"Exporting embedding: {npy_file.name}")
            f32_path = embeddings_out / (stem + ".f32")
            arr = np.load(npy_file)
            arr.astype(np.float32).tofile(f32_path)

            order = []
            manifest_file = npy_file.with_suffix(".jsonl")
            meta_path = embeddings_out / (stem + "_meta.json")
            if manifest_file.exists():
                with open(manifest_file, "r") as f:
                    for line in f:
                        try:
                            item = json.loads(line)
                            path = item.get("image_path") or item.get("path")
                            if path:
                                record_id = Path(path).stem.split("_0000")[0].replace("task_", "")
                                order.append(record_id)
                        except:
                            pass
            with open(meta_path, "w") as f:
                json.dump({"n": arr.shape[0], "d": arr.shape[1], "order": order}, f)

            # Register in manifest with HF CDN URLs
            embeddings_manifest[stem] = {
                "f32_url": f"{hf_base}/embeddings/{stem}.f32",
                "meta_url": f"{hf_base}/embeddings/{stem}_meta.json",
                "n": arr.shape[0],
                "d": arr.shape[1],
            }

    # Save manifest (including embedding CDN URLs)
    manifest = {
        "hf_base": hf_base,
        "specs": specs,
        "records": records,
        "embeddings": embeddings_manifest,  # served from HF CDN
    }
    manifest_path = output_dir / "data.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, separators=(',', ':'))  # minified for smaller file
    size_mb = manifest_path.stat().st_size / 1024 / 1024
    print(f"Saved data.json ({size_mb:.2f} MB, {len(records)} records, {len(embeddings_manifest)} embedding sets)")

    # Template processing
    template_path = Path("scripts/static_visualizer_template.html")
    if template_path.exists():
        with open(template_path, "r") as f:
            html = f.read()
        
        # Cleanup Jinja2 templating
        html = re.sub(r"window\.__INITIAL_STATE__ = {{ initial_state \| tojson }};", "window.__INITIAL_STATE__ = {};", html)
        html = re.sub(r"{{ initial_state\..*? }}", "...", html)
        html = re.sub(r"{%.*?%}", "", html, flags=re.DOTALL)
        
        # JS injection – overrides Flask API calls with static data
        injection = """
    // --- STATIC EXPORT OVERRIDES ---
    async function loadSpecs() {
      const resp = await fetch('./data.json');
      const data = await resp.json();
      window.__STATIC_DATA__ = data;
      appState.allSpecs = data.specs;
      appState.hfBase = data.hf_base;
      // All known parameter names in display order
      const PARAM_ORDER = ['DAP', 'Sun Elevation', 'Sun Azimuth', 'Chlorophyll', 'Leaf Pitch', 'Leaf Layers'];
      appState.activeParamNames = PARAM_ORDER.filter(n => data.specs.some(s => s.name === n));
      for (const s of data.specs) {
        appState.fixed[s.name] = !appState.activeParamNames.includes(s.name);
        appState.values[s.name] = s.default;
      }
      renderParameterPanels();
      syncControls(appState.values);
      refreshSaliencyParamOptions();
      refreshBivarParamOptions();
    }

    function getTicksForParam(paramName) {
      const spec = appState.allSpecs.find(s => s.name === paramName);
      if (!spec) return [];
      // Use pre-computed unique values from data.json if available
      if (spec.unique_values && spec.unique_values.length > 0) return spec.unique_values;
      // Fallback: linspace
      const n = Math.round((spec.max - spec.min) / (spec.step || 1)) + 1;
      return Array.from({length: n}, (_, i) => +(spec.min + i * spec.step).toFixed(4));
    }

    async function loadCache() {
      appState.cacheRecords = window.__STATIC_DATA__.records.map(r => ({
        ...r, image_url: `${window.__STATIC_DATA__.hf_base}/${r.img}`,
        summary: Object.entries(r.values).map(([k,v])=>`${k}:${v}`).join(', ')
      }));
      elements.cacheCount.textContent = appState.cacheRecords.length;
      buildCachedTicks(); buildCacheIndex(appState.cacheRecords); renderCacheGrid(appState.cacheRecords);
    }

    async function loadPreview() {
      let best = null, bestDist = Infinity;
      for (const r of appState.cacheRecords) {
        let dist = 0;
        for (const s of appState.allSpecs) {
          const d = (appState.values[s.name] - r.values[s.name]) / (s.max - s.min || 1);
          dist += d*d;
        }
        if (dist < bestDist) { bestDist = dist; best = r; }
      }
      if (best) {
        setPreviewImage(best.image_url, best.name);
        setActiveRecord(best.id);
        setStatus({ mode: 'static', best_record: best, message: `Match: ${best.name}`, render_path: best.img });
        renderTopInfo({ best_record: best });
      }
    }

    async function loadBivariateGrid() {
      const { bivarXParam: xP, bivarYParam: yP } = appState;
      if (!xP || !yP || xP === yP) return;
      const xVals = getTicksForParam(xP), yVals = getTicksForParam(yP);
      const rows = yVals.map(y => ({
        y, cells: xVals.map(x => {
          const target = { ...appState.values, [xP]: x, [yP]: y };
          let b = null, bd = Infinity;
          for (const r of appState.cacheRecords) {
            let d = 0;
            for (const s of appState.allSpecs) {
              if (s.name === xP || s.name === yP) continue;
              const dv = (target[s.name] - r.values[s.name]) / (s.max - s.min || 1);
              d += dv*dv;
            }
            if (d < bd) { bd = d; b = r; }
          }
          return b ? { record_id: b.id, name: b.name, image_url: b.image_url, distance: Math.sqrt(bd) } : null;
        })
      }));
      renderBivariateGrid({ x_param: xP, y_param: yP, x_values: xVals, y_values: yVals, rows });
    }
    document.getElementById('renderBtn').style.display = 'none';
    document.getElementById('refreshBtn').style.display = 'none';
        """
        html = html.replace("const appState = {", injection + "\n    const appState = {")
        
        html_out = output_dir / "index.html"
        with open(html_out, "w") as f:
            f.write(html)
        html_size = html_out.stat().st_size / 1024
        print(f"Saved index.html ({html_size:.1f} KB)")
    else:
        print(f"WARNING: Template not found at {template_path}. index.html not generated.")

    # --- Build ZIP ---
    zip_path = Path(args.zip_name)
    print(f"\nBuilding {zip_path}...")
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        # Core files — index.html + data.json only (everything else on HF CDN)
        if (output_dir / "index.html").exists():
            z.write(output_dir / "index.html", "index.html")
            print(f"  + index.html")
        if manifest_path.exists():
            z.write(manifest_path, "data.json")
            print(f"  + data.json")
        
        # Embeddings are served from HF CDN — NOT bundled in zip
        if embeddings_manifest:
            print(f"  (Embeddings not bundled — served from HF CDN)")
            for key, info in embeddings_manifest.items():
                print(f"    {key}: {info['f32_url']}")

        # Images (optional - only if --include-images)
        if args.include_images:
            print(f"  Bundling images (this may take a while)...")
            img_count = 0
            for img_file in sorted(images_out.iterdir()) if images_out.exists() else []:
                z.write(img_file, f"images/{img_file.name}")
                img_count += 1
                if img_count % 500 == 0:
                    print(f"    {img_count} images added...")
            print(f"  + images/ ({img_count} files)")
        else:
            print(f"  (Images not bundled — served from HuggingFace CDN: {hf_base})")
            print(f"  Use --include-images to bundle images for offline use.")
    
    zip_size = zip_path.stat().st_size / 1024 / 1024
    emb_total_mb = sum(
        (embeddings_out / f"{k}.f32").stat().st_size
        for k in embeddings_manifest
        if (embeddings_out / f"{k}.f32").exists()
    ) / 1024 / 1024
    img_total_mb = sum(f.stat().st_size for f in images_out.iterdir()) / 1024 / 1024 if images_out.exists() else 0

    print(f"\n✓ Export complete!")
    print(f"  ZIP (deploy):      {zip_path} ({zip_size:.2f} MB)")
    print(f"  Folder:            {output_dir}/")
    print(f"  Embeddings (HF):   {embeddings_out}/ ({emb_total_mb:.1f} MB total — upload to HF)")
    print(f"  Images (HF):       {images_out}/ ({img_total_mb:.1f} MB total — upload to HF)")
    print(f"\nDeploy instructions:")
    print(f"  1. Upload {images_out}/ + {embeddings_out}/ to HuggingFace dataset: {args.hf_user}/{args.hf_repo}")
    print(f"       huggingface-cli upload {args.hf_user}/{args.hf_repo} {images_out}/ images/ --repo-type dataset")
    print(f"       huggingface-cli upload {args.hf_user}/{args.hf_repo} {embeddings_out}/ embeddings/ --repo-type dataset")
    print(f"  2. Unzip {zip_path} into your Jekyll _includes or static/ folder")
    print(f"  3. Serve index.html from any static host (GitHub Pages, Netlify, etc.)")

if __name__ == "__main__":
    export()
