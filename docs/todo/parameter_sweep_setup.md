# Parameter Sweep on SLURM

This guide is the single source of truth for running parameter sweeps with:
- scripts/parameter_sweep_batch.py
- slurm_scripts/generate_parameter_sweep_dataset.sh

## What this setup does

You can run two sweep styles:

1. Sequential sweep
- Sweeps each selected parameter independently.
- Task count: number_of_parameters × num_samples.
- Example with 5 params and 5 samples: 25 tasks.

2. Factorial sweep
- Sweeps all combinations of selected parameters.
- Task count: num_samples^(number_of_parameters).
- Example with 5 params and 5 samples: 5^5 = 3125 tasks.

In both modes, selected parameters are swept and all non-selected parameters stay at median baseline values.

## Quick start for 3125-task sweep

### 1) Dry run (generate job scripts only)

```bash
cd ~/codes/Image2PlantArchitecture_v2
./slurm_scripts/generate_parameter_sweep_dataset.sh \
  --num-jobs 20 \
  --dry-run
```

### 2) Submit jobs

```bash
./slurm_scripts/generate_parameter_sweep_dataset.sh \
  --num-jobs 20 \
  --submit
```

### 3) Monitor progress

```bash
squeue -u $USER
tail -f logs/sweep_batch_YYYYMMDD_HHMMSS/job_0_*.out
ls data/raw/parameter_sweep_output/ | wc -l
```

## Important configuration

Edit these values in slurm_scripts/generate_parameter_sweep_dataset.sh:

```bash
PARAMETERS="DAP,Sun_Elevation,Sun_Azimuth,Chlorophyll,Leaf_Pitch"
NUM_SAMPLES=5
SWEEP_MODE="factorial"      # sequential or factorial
RADIATION="true"            # true or false
NUM_JOBS=20
```

Note:
- The shell script currently uses SWEEP_MODE from config in the script file.
- It does not currently expose --sweep-mode as a CLI argument.

## Radiation behavior

You can control radiation in two places:

1. In the SLURM generator config:
- RADIATION="true" -> passes --radiation
- RADIATION="false" -> passes --no-radiation

2. In direct Python runs:
- Default is radiation enabled.
- Use --no-radiation to disable.

## Useful command examples

### A) 10-job factorial run

```bash
./slurm_scripts/generate_parameter_sweep_dataset.sh --num-jobs 10 --submit
```

### B) 40-job factorial run

```bash
./slurm_scripts/generate_parameter_sweep_dataset.sh --num-jobs 40 --submit
```

### C) Change parameter list and sample count

```bash
./slurm_scripts/generate_parameter_sweep_dataset.sh \
  --parameters "DAP,Sun_Elevation,Sun_Azimuth" \
  --num-samples 3 \
  --dry-run
```

## Direct Python usage

### Count tasks only

```bash
mamba run -n digital-crops python scripts/parameter_sweep_batch.py \
  --parameters "DAP,Sun_Elevation,Sun_Azimuth,Chlorophyll,Leaf_Pitch" \
  --num-samples 5 \
  --sweep-mode factorial \
  --output-dir ./data/raw/parameter_sweep_output \
  --count-only
```

### Linear slice of tasks

```bash
mamba run -n digital-crops python scripts/parameter_sweep_batch.py \
  --start 0 --end 100 \
  --parameters "DAP,Sun_Elevation,Sun_Azimuth,Chlorophyll,Leaf_Pitch" \
  --num-samples 5 \
  --sweep-mode factorial \
  --output-dir ./data/raw/parameter_sweep_output
```

### Round-robin split

```bash
mamba run -n digital-crops python scripts/parameter_sweep_batch.py \
  --job-id 0 --num-jobs 4 \
  --parameters "DAP,Sun_Elevation,Sun_Azimuth,Chlorophyll,Leaf_Pitch" \
  --num-samples 5 \
  --sweep-mode factorial \
  --output-dir ./data/raw/parameter_sweep_output
```

## File map

- Core script: scripts/parameter_sweep_batch.py
- SLURM generator: slurm_scripts/generate_parameter_sweep_dataset.sh
- Config JSON: Digital-Crops/projects/syntheticdata_generation/params.json
- Helios executable: Digital-Crops/projects/syntheticdata_generation/build_release/main
- Output folder: data/raw/parameter_sweep_output
- Logs: logs/sweep_batch_YYYYMMDD_HHMMSS

## Troubleshooting

1. Environment missing
```bash
mamba env list | grep digital-crops
```

2. Helios binary missing
```bash
ls -l Digital-Crops/projects/syntheticdata_generation/build_release/main
```

3. Job failures
```bash
cat logs/sweep_batch_*/job_*.err
```

4. Fewer images than expected
- Check failed jobs in logs.
- Re-run only failed task ranges by regenerating/submitting job scripts.
