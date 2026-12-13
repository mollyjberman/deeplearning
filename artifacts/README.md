# Artifact Registry

Large artifacts are intentionally excluded from Git. Store them under `/scratch/mjb9467/fall26` on NYU Burst.

For every promoted embedding or checkpoint, record a small manifest containing:

- method and seed;
- Git commit;
- resolved configuration;
- source checkpoint path and SHA-256;
- embedding path and SHA-256;
- official scorer SHA-256;
- validation or final-test receipt;
- creation date and Slurm job ID.

Do not commit checkpoints, datasets, raw embeddings, or logs to this directory.
