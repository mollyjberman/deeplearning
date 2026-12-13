# Experiment Registry

Each serious experiment should have a small tracked YAML, JSON, or Markdown record containing:

- unique experiment name;
- hypothesis;
- method and ablation settings;
- seed;
- Git commit;
- resolved config path;
- Slurm job ID;
- GPU type and elapsed GPU hours;
- checkpoint and log locations under `/scratch`;
- status: planned, running, failed, completed, or promoted;
- validation metrics and diagnostic summary.

Raw logs and generated arrays are excluded from Git.
