# Environment and execution record

## Supported execution environment

The authoritative experiments run on NYU HPC Cloud Bursting through Open
OnDemand.

- Slurm account: `ds_ga_1008_002-2026fa`
- GPU partition: `c12m85-a100-1`
- GPU: NVIDIA A100 40 GB
- CPU scoring partition: `n2c48m24`
- Project path: `/scratch/mjb9467/project`
- Runtime path: `/scratch/mjb9467/fall26`
- Conda environment: `/scratch/mjb9467/miniforge3/envs/project`
- Dataset variable: `THE_WELL_DATA_DIR`
- Dataset used: `$THE_WELL_DATA_DIR/active_matter`

The representation-training path does not enable automatic mixed precision.
Unless a later run explicitly changes this, AMP status must be reported as
disabled.

## Installation

Minimum runtime dependencies are recorded in `requirements.txt`; the captured
`pip freeze` from the final environment is the authoritative exact package
record. On Burst:

```bash
source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
cd /scratch/mjb9467/project
python -m pip install -r requirements.txt
```

No pretrained weights or external datasets are required or permitted for the
reported JEPA experiments.

## Required environment setup

```bash
source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
```

The untracked `/scratch/mjb9467/env.sh` defines site-specific paths and must
not contain model weights, labels, or experimental logic.

## Capture the final environment

Run this once after the final method is frozen:

```bash
mkdir -p /scratch/mjb9467/fall26/environment

python --version \
  > /scratch/mjb9467/fall26/environment/python-version.txt

python -m pip freeze \
  > /scratch/mjb9467/fall26/environment/pip-freeze.txt

python - <<'PY' \
  > /scratch/mjb9467/fall26/environment/torch-environment.txt
import torch
print("torch", torch.__version__)
print("cuda_build", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
print("cudnn", torch.backends.cudnn.version())
print("amp_enabled_in_project", False)
PY

nvidia-smi -q \
  > /scratch/mjb9467/fall26/environment/nvidia-smi-q.txt

git rev-parse HEAD \
  > /scratch/mjb9467/fall26/environment/git-commit.txt

git status --short \
  > /scratch/mjb9467/fall26/environment/git-status.txt
```

Copy these files, the resolved Hydra configuration from the selected run
directory, and the relevant Slurm stdout/stderr into the final archive.

