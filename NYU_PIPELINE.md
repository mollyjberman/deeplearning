# Local development and NYU Burst training

Edit and review the project locally. GitHub carries source changes to NYU
Burst; the large dataset and generated artifacts stay on NYU.

## Locations

- Local source: `/Users/molly/practice/deeplearning/project`
- GitHub: `mollyjberman/active-matter-representation-learning` (private)
- NYU source: `/scratch/mjb9467/project`
- NYU dataset: `/scratch/mjb9467/data/active_matter`
- NYU Conda environment: `/scratch/mjb9467/miniforge3/envs/project`
- NYU outputs: `/scratch/mjb9467/fall26`

## Local workflow

Changes made locally are committed and pushed to the GitHub remote named
`work`. Dataset files, logs, caches, embeddings, and checkpoints are ignored.

```bash
git status
git add PATHS_TO_COMMIT
git commit -m "Describe the change"
git push work main
```

## NYU Open OnDemand workflow

NYU does not currently expose this class's Burst login node through normal SSH;
the documented `ssh burst` route returns `No route to host`. Open an OOD
terminal or Code Server session and run:

```bash
cd /scratch/mjb9467/project
source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh

./scripts/ood_update.sh
./scripts/submit_train.sh
./scripts/training_status.sh
```

The first private-repository pull may request GitHub authentication. Authenticate
once in the OOD session and allow Git's credential helper to remember it if the
environment offers that option.

`jobs/train.slurm` requests one A100, activates the existing environment, reads
the existing dataset, and writes outputs beneath `/scratch/mjb9467/fall26`.

Do not run training on a login node or in a zero-GPU Jupyter session.
