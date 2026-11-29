# Helios Plant Simulator

This directory holds the Helios-based plant simulator that produced the
synthetic cowpea (and bean / sorghum / soybean / tomato) training data of the
paper. It is a self-contained copy of the simulator sources; the only external
dependencies are the public [Helios](https://github.com/PlantSimulationLab/Helios)
engine and [yaml-cpp](https://github.com/jbeder/yaml-cpp).

## Contents

| Path | Purpose |
|------|---------|
| `main.cpp`, `main.h`, `field.cpp`, `field.h`, `utils.cpp`, `utils.h` | C++ simulator sources (Helios context setup, field layout, helpers). |
| `CMakeLists.txt` | Build script. Locates Helios and yaml-cpp and builds the `main` executable. |
| `params.json` | Default parameter template with sampling definitions. |
| `configs/params_*.json` | Per-species parameter templates (`cowpea`, `bean`, `sorghum`, `soybean`, `tomato`). |
| `data.yaml` | Canopy configuration consumed by the Helios canopy generator. |
| `generate_dataset.py` | ExG blob detection (+ optional SAM refinement) on real drone imagery, then a Helios render per detected plant. |
| `generate_merged_field_json.py` | Merges optimized per-plot parameters into one field-level parameter file and renders it. |
| `run_isolated_field_sims.py` | Runs one Helios render per plot, in parallel. |
| `stitch_field_renders.py` | Stitches the per-plot renders into a single field map. |
| `visualize_dataset.py`, `visualize_utm.py`, `visualize_cowpea_segmentation.py` | Visualization helpers. |

---

## 1. Getting the dependencies

### Helios

The simulator is built against the public Helios repository. The fork
`heesup/Helios` tracks `PlantSimulationLab/Helios` v1.3.82 plus two extra
commits that preserve XML-reload fidelity for the render pipeline. The plain
upstream `PlantSimulationLab/Helios` also works.

```bash
# From the repository root
git clone https://github.com/heesup/Helios.git simulator/third_party/Helios
git -C simulator/third_party/Helios checkout a7f059db7015ff52da8fe1d55577e63e07347fd4
```

To use the upstream engine instead:

```bash
git clone https://github.com/PlantSimulationLab/Helios.git simulator/third_party/Helios
```

`simulator/third_party/` is not tracked by this repository; clone it yourself.

### yaml-cpp

```bash
git clone --branch yaml-cpp-0.7.0 https://github.com/jbeder/yaml-cpp.git simulator/third_party/yaml-cpp
```

If no local yaml-cpp copy is found, CMake downloads yaml-cpp 0.7.0 with
`FetchContent` at configure time (this needs network access).

## 2. Building

```bash
cd simulator
cmake -S . -B build_release -DCMAKE_BUILD_TYPE=Release
cmake --build build_release -j
```

The executable is `build_release/main`.

CMake options:

| Option | Meaning |
|--------|---------|
| `-DHELIOS_DIR=/path/to/Helios` | Explicit Helios checkout. Skips auto-detection. |
| `-DYAML_CPP_DIR=/path/to/yaml-cpp` | Explicit yaml-cpp source tree. Skips auto-detection. |

Auto-detection order for Helios: `simulator/third_party/Helios`, then
`../Digital-Crops/libs/Helios` (only present in the internal monorepo
checkout). If neither exists, configuration stops with instructions.

Auto-detection order for yaml-cpp: `simulator/third_party/yaml-cpp`, then
`../Digital-Crops/libs/yaml-cpp`, then an installed `yaml-cpp` package, then
`FetchContent`.

Requirements: a C++17 compiler, CMake ≥ 3.15, OpenMP, and a CUDA toolkit plus a
CUDA-capable GPU (the radiation plugin uses OptiX). On macOS, install
Vulkan/MoltenVK first — see [Setting up Vulkan on macOS](#setting-up-vulkan-on-macos)
below.

## 3. Rendering

`main` resolves its parameter file relative to the working directory. The
per-species templates live in `configs/`, so running from the build directory
finds them automatically:

```bash
cd build_release

# Physics-based radiation render of a cowpea at DAP 10
./main --renderer radiation -n "cowpea" --dap 10

# OpenGL visualizer render only (fast)
./main --renderer vis -n "cowpea" --dap 10

# Use an explicit parameter file
./main --renderer radiation -f ../configs/params_cowpea.json -n "cowpea" --dap 10
```

The full command-line reference is in [Running `main`](#running-main) below.

## 4. ExG + blob detection on real imagery

`generate_dataset.py` detects plants in real drone orthomosaics (ExG blob
detection with optional SAM 2.1 refinement), writes one parameter JSON per
image, and then renders every image with the compiled simulator.

```bash
cd simulator
python generate_dataset.py
```

Configuration is done with environment variables:

| Variable | Default | Meaning |
|----------|---------|---------|
| `SIMULATOR_PARAMS_FILE` | `simulator/params_rover.json` | Parameter template that is copied and updated per image. |
| `SIMULATOR_AMIGA_DATASET` | `<repo>/data/raw/2025_Davis/real_data/2025-06-17/Amiga/RGB/AgRowStitch_v0` | Root folder of the `AgRowStitch_plot-*.jpg` imagery. |
| `HELIOS_BUILD_DIR` | `simulator/build_release` | Build directory that holds the `main` executable. |
| `SIMULATOR_SAM_MODEL` | `simulator/sam2.1_b.pt` | SAM 2.1 weights used for mask refinement. |

> **Note:** `generate_dataset.py` writes the parameter file in the *pre-2026*
> schema (`plots`, `ground`, `plantarchitecture`, `cameraproperties`), while the
> templates shipped here (`params.json`, `configs/params_*.json`) use the
> current schema (`field`, `camera`, `plant_properties`, `environment`).
> `SIMULATOR_PARAMS_FILE` must therefore point at a template in the schema that
> `generate_dataset.py` expects; the default file is not part of this
> directory.

The same environment variables are honored by `generate_merged_field_json.py`
(`SIMULATOR_OPTIMIZED_PARAMS_DIR`, `SIMULATOR_REAL_DATA_DIR`,
`SIMULATOR_PLOT_GEOJSON`), `run_isolated_field_sims.py`
(`SIMULATOR_OPTIMIZED_PARAMS_DIR`, `HELIOS_BUILD_DIR`),
`stitch_field_renders.py` (`SIMULATOR_REAL_DATA_DIR`,
`SIMULATOR_PLOT_GEOJSON`) and `visualize_dataset.py` /
`visualize_utm.py` (`SIMULATOR_ORTHO_TIF`, `SIMULATOR_ORTHO_DATA_DIR`,
`SIMULATOR_HELIOS_OUTPUT_DIR`, `SIMULATOR_INFERENCE_BASE`,
`SIMULATOR_GIF_OUTPUT_DIR`).

## 5. Ground mesh asset

The 3D soil ground is loaded from an OBJ mesh (`obj_file_path`, by default
`../../../obj/dirt_rocks.obj`, resolved relative to the runtime working
directory). That mesh is **not** part of this directory: place it on the path
given by `obj_file_path`, or point `obj_file_path` at your own copy. Renders
that set `ground.use_obj_ground` to `false` do not need it.

---

# Editing `params.json`

Compatible sampling types: constant, uniform, discrete and normal.

Here are the formats based on the sampling type:

- constant : `{ "sampling": "constant", "value": 50.0 }`
- uniform : `{ "sampling": "uniform", "min": 1.0, "max": 4.0 }`
- discrete : `{ "sampling": "discrete", "values": [2, 4, 6, 7, 8] }`
- normal : `{ "sampling": "normal", "mean": 5.0, "stddev": 1.5 }`

## How Sampling Works

The system automatically discovers and samples ALL parameters in `params.json` that have a `"sampling"` key. When sampling occurs:

1. The system recursively traverses the entire JSON structure
2. Any parameter with a `"sampling"` key gets a `"sampled"` value added
3. The sampled value is stored alongside the original parameter definition

**Example:**
```json
// Before sampling:
"camera_height": { "sampling": "uniform", "min": 1.0, "max": 2.0 }

// After sampling:
"camera_height": { "sampling": "uniform", "min": 1.0, "max": 2.0, "sampled": 1.47 }
```

## Adding New Parameters

Adding new parameters is extremely simple - **no code changes required!**

1. **Add the parameter to `params.json`** with a sampling configuration:
   ```json
   "new_parameter": { "sampling": "uniform", "min": 10, "max": 20 }
   ```

2. **Access it in your code** using the `["sampled"]` key:
   ```cpp
   float value = params["path"]["to"]["new_parameter"]["sampled"].get<float>();
   ```

That's it! The recursive sampling function automatically:
- Discovers your new parameter
- Applies the appropriate sampling method
- Adds the sampled value to the JSON
- Makes it available for use in your code

## Parameter Structure

Parameters are organized hierarchically in `params.json`:

- `seed` - Random seed used for parameter sampling.
- `metadata` - Field metadata (`year`, `location`, `plant_type`, `dap`).
- `environment` - `soil` and `sun` settings.
- `field` - `layout` and the `plots` list.
- `plant_properties` - `leaf_optics` and `architecture` settings.
- `camera` - `sensor` and `positioning` settings.

Each section can contain any number of parameters with sampling configurations.

## Output Files

For each rendered plot, the system generates:

- `<name>_params.json` - Full parameter file with both:
  - Original parameter definitions (sampling configuration)
  - Sampled values (the actual values used for that render)
- `<name>_vis.jpeg` - OpenGL visualizer render (when `--renderer vis` or `all`).
- `<name>_rad.jpeg` and the optional multispectral / thermal / depth / WUE maps (when `--renderer radiation` or `all`).

The original `params.json` configuration is also saved once as `original_params.json` for reference.

## Non-Sampled Parameters

Parameters without a `"sampling"` key (like file paths or constant strings) are kept as-is:

```json
"colorboard": "plugins/radiation/spectral_data/ColorCheckerPassportPhoto_spectrum.xml"
```

These values remain unchanged in the output files.

---

# Running `main`

The executable is named `main`. It is built in the `build_release/` directory and reads parameters from `params.json` (relative to the build directory by default).

## Basic Usage

```bash
./main [OPTIONS]
```

```bash
# Render a cowpea at DAP 10 using the default renderer (both visualizer and radiation)
./main -n "cowpea" --dap 10

# Render only the OpenGL visualizer image (fast)
./main --renderer vis -n "cowpea" --dap 10

# Render only the radiation camera image
./main --renderer radiation -n "cowpea" --dap 10

# Same with a 5 m camera height
./main --renderer vis -n "cowpea" --dap 10 --height 5
```

## Command-Line Options

All options listed below can be combined. When multiple options affect the same value, the later-applied option wins (see `--focus-plant` for an example).

### Renderer output

| Option | Default | Description |
|--------|---------|-------------|
| `--renderer MODE` | `all` | Select output renderer. One of `vis`, `radiation`, `all`, or `none`. |
| `--save-xml` | on | Save plant structure XML files. |
| `--no-save-xml` | — | Skip saving XML files. |

`--renderer` values:

- `vis` — Generate the OpenGL visualizer RGB image (`*_vis.jpeg`).
- `radiation` — Generate the physics-based radiation camera image (`*_rad.jpeg`), plus optional multispectral/thermal/depth/WUE maps.
- `all` — Generate both visualizer and radiation images (default).
- `none` — Skip all image generation. Useful with `--stats-only` or `--dry-run`.

### Boolean / on-off flags

| Option | Description |
|--------|-------------|
| `-d`, `--debug` | Enable debug logging. Prints detailed parameter lookup traces. |
| `-r`, `--rotation` | Enable rotation view. |
| `-g`, `--grow` | Enable grow mode. |
| `--stats-only` | Only output statistics; skip image generation. |
| `--gui` | Launch the interactive GUI mode (requires OpenGL/GLFW display). |
| `--dry-run` | Load and validate `params.json` without running generation. |
| `--focus-plant` | Auto-fit the horizontal FOV to the plant's actual XY bounding box plus a 5% margin. Affects whichever renderer is active. |

### Options that take `true`/`false` (or `1`/`0`)

| Option | Default | Description |
|--------|---------|-------------|
| `--calibrate-color true\|false` | `false` | Add a color calibration panel and auto-calibrate the output image. |
| `--multispectral true\|false` | `false` | Generate a multispectral (NIR) image (only with `--renderer radiation` or `all`). |
| `--temperature`, `--thermal` `true\|false` | `false` | Generate a temperature (LW) image (only with `--renderer radiation` or `all`). |
| `--depth` `true\|false` | `false` | Generate a depth map image (only with `--renderer radiation` or `all`). |
| `--wue`, `--run_wue` `true\|false` | `false` | Generate a Water-Use Efficiency (WUE) image (only with `--renderer radiation` or `all`). |

### Options that take a numeric / string argument

| Option | Argument | Description |
|--------|----------|-------------|
| `-h`, `--height` | `HEIGHT` | Override the camera height in meters. The default is read from `params.json` (`camera.positioning.camera_height`). |
| `--fov` | `DEGREES` | Override the horizontal FOV in degrees. By default the FOV is auto-calculated from the field size and camera height. |
| `--dap`, `--days` | `N` | Override DAP (days-after-planting) from `params.json` metadata. Useful for forcing a specific plant age. |
| `-s`, `--seed` | `N` | Set the random seed for reproducible sampling. |
| `-i`, `--iteration` | `N` | Set the number of iterations to run. |
| `-n`, `--name` | `NAME` | Set the output base name (default: `plot`). |
| `-o`, `--output` | `DIR` | Set the output directory. |
| `-f`, `--file` | `FILE` | Use a different parameter file instead of the default `params.json`. |
| `-t`, `--tile` | `FILE` | Set the tile file path. |

## Camera Control Deep Dive

Three mechanisms determine the final camera horizontal FOV (`HFOV`). They are applied in this order, so later steps override earlier ones:

1. **Field-based auto FOV** (default): `init_camera()` calculates `ground_x = plot_size_x * num_beds`, then computes the FOV that exactly covers the field at the current camera height.
2. **`--fov DEGREES`**: directly replaces the field-based HFOV.
3. **`--focus-plant`**: after plant aging, computes the plant's XY bounding box from all 3D vertices and recalculates HFOV with a 5% margin. This overrides `--fov` because it runs later.

Both options store the final value in `camera_setup.cam_prop.HFOV`, and both renderers use it:

- OpenGL visualizer:
  ```cpp
  vis.setCameraFieldOfView(HFOVtoVFOV(cam_prop.HFOV, aspect_ratio));
  ```
- Radiation camera: the radiation camera is registered with the same `cam_prop` *after* `--focus-plant` runs, so the focused FOV is applied to the physics-based render as well.

### Examples

```bash
# Default field-based FOV
./main --renderer vis -n "cowpea" --dap 10

# Manually set a 45-degree horizontal FOV
./main --renderer vis -n "cowpea" --dap 10 --fov 45
# [INFO] HFOV overridden by --fov flag: 45 degrees

# Auto-fit FOV to the plant bounding box (works for both renderers)
./main --renderer all -n "cowpea" --dap 10 --focus-plant
# [INFO] --focus-plant: plant XY span = 0.42 x 0.38 m, camera_height = 5 m, new HFOV = 5.1 deg

# Tight radiation-only close-up with focused FOV
./main --renderer radiation -n "cowpea" --dap 10 --height 1 --focus-plant
# [INFO] --focus-plant: plant XY span = 0.104 x 0.081 m, camera_height = 1 m, new HFOV = 5.96 deg
```

Because DAP changes plant size, `--focus-plant` keeps the plant filling the frame regardless of age or renderer. Use `--height` together with `--focus-plant` to also control perspective.

## Common Workflows

```bash
# Fast RGB-only visualizer render
./main --renderer vis -n "cowpea" --dap 10

# Physics-based radiation image only
./main --renderer radiation -n "cowpea" --dap 10

# Both images at once (default)
./main -n "cowpea" --dap 10

# High camera overview of a mature plant
./main --renderer vis -n "cowpea" --dap 61 --height 5

# Tight close-up with plant-centered framing
./main --renderer radiation -n "cowpea" --dap 61 --height 1 --focus-plant

# Reproducible render with a fixed seed
./main --renderer vis -n "cowpea" --dap 10 --seed 42

# No images, just validate JSON and print stats
./main --renderer none --dry-run -n "cowpea"
```

---

# Setting up Vulkan on macOS

macOS (Apple Silicon M1/M2/M3/M4 and Intel Mac) does not ship a native Vulkan driver. Helios's radiation plugin uses the Khronos **MoltenVK** runtime, which translates Vulkan API calls into Apple's Metal API.

## Option 1: Install via Homebrew (recommended)

Install the Vulkan loader, headers, and MoltenVK runtime:

```bash
brew install vulkan-headers vulkan-loader molten-vk vulkan-tools
```

Add environment variables to `~/.zshrc` so CMake and the loader can find the libraries. The example below assumes an Apple Silicon Mac with Homebrew in `/opt/homebrew`; Intel Mac users should use `/usr/local` instead.

```bash
# ~/.zshrc
export VULKAN_SDK=/opt/homebrew
export PATH=$VULKAN_SDK/bin:$PATH
export DYLD_LIBRARY_PATH=$VULKAN_SDK/lib:$DYLD_LIBRARY_PATH
export VK_ICD_FILENAMES=$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json
export VK_DRIVER_FILES=$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json
```

Apply the changes:

```bash
source ~/.zshrc
```

## Option 2: Install the official LunarG Vulkan SDK

1. Download the latest **Vulkan SDK for macOS** from the [LunarG download page](https://vulkan.lunarg.com/sdk/home).
2. Open the `.dmg` installer and follow the instructions.
3. After installation, the SDK is placed under `~/VulkanSDK/<version>/macOS`. Run the included `setup-env.sh` script before building, or export `VULKAN_SDK` to that path.

## Verify the installation

Check that Vulkan can see the Metal-backed GPU:

```bash
vulkaninfo --summary
```

Expected output (Apple Silicon example):

```text
Devices:
========
GPU0:
	apiVersion     = 1.2.0
	driverVersion  = 1.2.0
	vendorID       = 0x106b (Apple)
	deviceID       = 0x0000
	deviceType     = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
	deviceName     = Apple M1 / M2 / M3 / M4
	driverName     = MoltenVK
```

You can also run the rotating cube demo to confirm rendering works:

```bash
vkcube
```

## Build Helios with the Vulkan backend

Once Vulkan is installed, configure the project with the Vulkan backend forced on:

```bash
cd simulator/build_release
cmake -DFORCE_VULKAN_BACKEND=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5 ..
make -j4
```

Note: the radiation plugin auto-detects CUDA/OptiX on platforms that support it. On macOS, only the Vulkan backend is available, so `FORCE_VULKAN_BACKEND=ON` is the recommended way to ensure it is selected.
