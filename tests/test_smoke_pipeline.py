import csv
import json
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn

from physics_jepa.checkpointing import (
    atomic_save_checkpoint,
    build_training_checkpoint,
)


METHODS = {
    "prediction-only": "none",
    "vicreg": "vicreg",
    "legacy-sigreg": "legacy_sigreg",
    "corrected-sigreg": "sigreg",
    "hierarchical": "hierarchical_sigreg",
}


def test_smoke_subset_is_fixed_unique_and_small():
    root = Path(__file__).resolve().parents[1]
    subset = json.loads(
        (root / "configs/subsets/active_matter_smoke.json").read_text()
    )["subset_indices"]
    assert subset == list(range(64))
    assert len(subset) == len(set(subset))


def test_smoke_submission_covers_all_required_objectives():
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts/submit_smoke_matrix.sh").read_text()
    for method, loss in METHODS.items():
        assert f"submit {method} {loss}" in script
    assert "+dataset.subset_config_path=" in script
    assert "+train.steps=8" in script
    assert "train.target_global_batch_size=8" in script


def test_short_matrix_is_matched_and_not_a_smoke_subset():
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts/submit_short_matrix.sh").read_text()
    for method, loss in METHODS.items():
        assert f"submit {method} {loss}" in script
    assert "+train.steps=160" in script
    assert "+train.val_steps=20" in script
    assert "dataset.resolution=224" in script
    assert "subset_config_path" not in script
    assert "train.seed=42" in script


def test_short_evaluation_is_validation_only_and_dependency_driven():
    root = Path(__file__).resolve().parents[1]
    submit = (root / "scripts/submit_short_evaluations.sh").read_text()
    extract = (root / "jobs/extract_embeddings.slurm").read_text()
    score = (root / "jobs/score_short.slurm").read_text()
    assert '--dependency="afterok:$train_job_id"' in submit
    assert '--dependency="afterok:$dependency"' in submit
    assert "latest_valid_checkpoint" in extract
    assert "--device cuda" in extract
    assert 'export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"' in extract
    assert "python scripts/score_validation_only.py" in score
    assert "--test" not in score


def test_extraction_names_artifacts_by_explicit_seed():
    root = Path(__file__).resolve().parents[1]
    extract = (root / "jobs/extract_embeddings.slurm").read_text()
    assert "SEED=${5:-42}" in extract
    assert '${PREFIX}-${METHOD}-s${SEED}.npz' in extract


def test_generic_extraction_never_opens_the_test_split():
    root = Path(__file__).resolve().parents[1]
    extract = (root / "jobs/extract_embeddings.slurm").read_text()
    extractor = (root / "scripts/extract_embeddings.py").read_text()
    frozen_extract = (root / "jobs/extract_frozen_artifact.slurm").read_text()
    assert "--splits train val" in extract
    assert "--splits train val test" not in extract
    assert 'default=["train", "val"]' in extractor
    assert "--splits train val test" in frozen_extract


def test_every_slurm_job_requests_requeue():
    root = Path(__file__).resolve().parents[1]
    for path in (root / "jobs").glob("*.slurm"):
        assert "#SBATCH --requeue" in path.read_text(), path


def test_posthoc_noise_matrix_is_matched_and_validation_only():
    root = Path(__file__).resolve().parents[1]
    submit = (
        root / "scripts/submit_posthoc_noise_policy_matrix.sh"
    ).read_text()
    score = (root / "jobs/score_posthoc_noise_policy.slurm").read_text()

    assert 'for policy_spec in "clean 0 0" "ctx0p1-tgt0 0.1 0"' in submit
    assert "for method in site-vicreg vicreg hierarchical" in submit
    assert "train.noise_std=0" in submit
    assert '"train.context_noise_std=$context_std"' in submit
    assert '"train.target_noise_std=$target_std"' in submit
    assert "+train.steps=160" in submit
    assert "dataset.resolution=224" in submit
    assert "posthoc_not_selection" in submit
    assert "jobs/extract_embeddings.slurm" in submit
    assert 'dependency="afterok:$dependency"' in submit
    assert "EXPECTED_GIT_COMMIT" in submit
    assert "python scripts/score_validation_only.py" in score
    assert 'key.endswith("_test")' in score
    assert "score.py" not in score


def test_per_stream_noise_settings_are_wired_through_both_loaders():
    root = Path(__file__).resolve().parents[1]
    data_source = (root / "physics_jepa/data.py").read_text()
    assert data_source.count('cfg[stage].get("context_noise_std", None)') == 2
    assert data_source.count('cfg[stage].get("target_noise_std", None)') == 2
    assert data_source.count("context_noise_std=context_noise_std") >= 3
    assert data_source.count("target_noise_std=target_noise_std") >= 3


def test_expected_commit_guard_is_available_for_posthoc_jobs():
    root = Path(__file__).resolve().parents[1]
    for relative in ("jobs/train.slurm", "jobs/extract_embeddings.slurm"):
        assert "EXPECTED_GIT_COMMIT" in (root / relative).read_text()


def test_research_matrix_contains_five_controlled_variants():
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts/submit_research_matrix.sh").read_text()
    assert "submit slow-fast-01 slow_fast_svreg 1.0" in script
    assert "submit slow-fast-1 slow_fast_svreg 1.0" in script
    assert "submit flow-aligned flow_aligned 0.0" in script
    assert "submit innovation-noisy difference_innovation 1.0" in script
    assert "submit innovation-clean difference_innovation 0.0" in script
    assert "+train.steps=160" in script
    assert "dataset.resolution=224" in script
    assert "subset_config_path" not in script


def test_geometry_ablation_matrix_is_matched_and_excludes_existing_reference():
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts/submit_geometry_ablation_matrix.sh").read_text()
    expected = (
        "submit hier-global5 hierarchical_sigreg 5 1 1",
        "submit hier-global-only hierarchical_sigreg 1 0 0",
        "submit hier-global-local hierarchical_sigreg 1 1 0",
        "submit hier-global-dynamic hierarchical_sigreg 1 0 1",
        "submit hybrid-111 hierarchical_hybrid 1 1 1",
        "submit hybrid-global5 hierarchical_hybrid 5 1 1",
    )
    for command in expected:
        assert command in script
    assert "+train.steps=160" in script
    assert "dataset.resolution=224" in script
    assert "subset_config_path" not in script
    assert "submit hierarchical hierarchical_sigreg 1 1 1" not in script


def test_geometry_ablation_evaluation_is_complete_and_validation_only():
    root = Path(__file__).resolve().parents[1]
    submit = (
        root / "scripts/submit_geometry_ablation_evaluations.sh"
    ).read_text()
    score = (root / "jobs/score_geometry_ablation.slurm").read_text()
    diagnose = (root / "jobs/diagnose_geometry_ablation.slurm").read_text()
    assert '--dependency="afterok:$train_job_id"' in submit
    assert submit.count('--dependency="afterok:$dependency"') == 2
    assert "Expected six geometry ablation rows" in submit
    assert "Expected six geometry ablation artifacts" in score
    assert "python scripts/score_validation_only.py" in score
    assert "--test" not in score
    assert "scripts/compute_diagnostics.py" in diagnose
    assert "--split val" in diagnose
    assert "GEOMETRY_ABLATION_EVAL_MANIFEST" in score
    assert "GEOMETRY_ABLATION_EVAL_MANIFEST" in diagnose
    assert '"$artifact"' in diagnose
    assert '"$checkpoint"' in diagnose


def test_confirmation_evaluation_is_seed_safe_and_validation_only():
    root = Path(__file__).resolve().parents[1]
    submit = (root / "scripts/submit_confirmation_evaluations.sh").read_text()
    extract = (root / "jobs/extract_embeddings.slurm").read_text()
    score = (root / "jobs/score_confirmation.slurm").read_text()
    diagnose = (root / "jobs/diagnose_confirmation.slurm").read_text()
    assert 'confirmation "$seed"' in submit
    assert "Expected six confirmation rows" in submit
    assert submit.count('--dependency="afterok:$dependency"') == 2
    assert "SEED=${5:-42}" in extract
    assert "python scripts/score_validation_only.py" in score
    assert "--test" not in score
    assert "confirmation-${method}-s${seed}-val.json" in diagnose
    assert "--split val" in diagnose


def test_confirmation_training_uses_an_exact_global_step_budget():
    root = Path(__file__).resolve().parents[1]
    submit = (root / "scripts/submit_confirmation_matrix.sh").read_text()
    assert "train.num_epochs=4" in submit
    assert "+train.max_steps=5000" in submit
    assert "+train.steps=5000" not in submit


def test_site_vicreg_confirmation_uses_validation_only_extraction():
    root = Path(__file__).resolve().parents[1]
    submit = (root / "scripts/submit_site_vicreg_confirmation.sh").read_text()
    assert "jobs/extract_validation_embeddings.slurm" in submit
    assert "jobs/extract_embeddings.slurm" not in submit


def test_posthoc_site_only_comparator_is_matched_and_validation_only():
    root = Path(__file__).resolve().parents[1]
    submit = (root / "scripts/submit_posthoc_site_only_confirmation.sh").read_text()
    score = (root / "jobs/score_posthoc_site_only.slurm").read_text()

    assert "for seed in 42 43 44" in submit
    assert "train.global_coeff=0 train.local_coeff=0 train.dynamic_coeff=0" in submit
    assert "train.site_vicreg_coeff=1" in submit
    assert "train.sim_coeff=2" in submit
    assert "train.std_coeff=40 train.cov_coeff=2" in submit
    assert "train.num_local_samples=256" in submit
    assert "+train.max_steps=5000" in submit
    assert "+train.lr_scheduler_warmup_steps=100" in submit
    assert "jobs/extract_validation_embeddings.slurm" in submit
    assert "posthoc_not_selection" in submit
    assert "score_validation_only.py" in score
    assert 'key.endswith("_test")' in score
    assert "--test" not in score


def test_confirmation_continuations_resume_without_overwriting_source_runs():
    root = Path(__file__).resolve().parents[1]
    submit = (root / "scripts/submit_confirmation_continuations.sh").read_text()
    assert "TRAIN_RESUME_FROM=$checkpoint" in submit
    assert "confirmation-continuation-jobs.tsv" in submit
    assert "+train.max_steps=5000" in submit
    assert "Expected six confirmation rows" in submit


def test_research_evaluation_is_dependency_driven_and_validation_only():
    root = Path(__file__).resolve().parents[1]
    submit = (root / "scripts/submit_research_evaluations.sh").read_text()
    extract = (root / "jobs/extract_embeddings.slurm").read_text()
    score = (root / "jobs/score_research.slurm").read_text()
    assert '--dependency="afterok:$train_job_id"' in submit
    assert '--dependency="afterok:$dependency"' in submit
    assert "PREFIX=${4:-short}" in extract
    assert "research-*-s42.npz" in score
    assert "python scripts/score_validation_only.py" in score
    assert "--test" not in score


def test_slurm_job_launches_resolved_conda_python():
    root = Path(__file__).resolve().parents[1]
    script = (root / "jobs/train.slurm").read_text()
    assert "PYTHON_BIN=$(command -v python)" in script
    assert "export USER=${USER:-$(id -un)}" in script
    assert "export WANDB_MODE=${WANDB_MODE:-disabled}" in script
    assert '--gres=gpu:1 --export=ALL,USER="$USER"' in script
    assert '"$PYTHON_BIN" -m physics_jepa.train_jepa' in script


def test_requeue_smoke_targets_the_batch_step():
    root = Path(__file__).resolve().parents[1]
    submit = (root / "scripts/submit_requeue_smoke.sh").read_text()
    trigger = (root / "scripts/trigger_requeue_smoke.sh").read_text()
    assert "--job-name=requeue-smoke" in submit
    assert 'scancel --signal=USR1 --batch "$JOB_ID"' in trigger
    assert '"$STATE" != "RUNNING"' in trigger


def test_requeue_smoke_self_triggers_once_after_a_checkpoint():
    root = Path(__file__).resolve().parents[1]
    submit = (root / "scripts/submit_requeue_smoke.sh").read_text()
    job = (root / "jobs/train.slurm").read_text()
    assert "--export=ALL,REQUEUE_SMOKE_SELF_TRIGGER=1" in submit
    assert '"${REQUEUE_SMOKE_SELF_TRIGGER:-0}" == "1"' in job
    assert ".self-requeue-triggered" in job
    assert "-name 'checkpoint-*.pt'" in job
    assert 'scancel --signal=USR1 "${SLURM_JOB_ID}.0"' in job
    assert 'if [[ "$SELF_TRIGGER_ARMED" -eq 1' in job
    assert 'scontrol requeue "$SLURM_JOB_ID"' in job


def test_missing_factorial_launcher_submits_only_unobserved_cells():
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts" / "submit_missing_factorial.sh").read_text()
    assert "submit hier-local-only 1 0" in script
    assert "submit hier-local-dynamic 1 1" in script
    assert "dynamic-only" in script
    assert "submit hier-dynamic-only" not in script
    assert '--dependency="afterok:$train_id"' in script


def test_smoke_verifier_accepts_complete_finite_checkpoints(tmp_path):
    runtime = tmp_path / "fall26"
    manifest = runtime / "smoke-jobs.tsv"
    runtime.mkdir()
    rows = []
    for index, (method, loss_name) in enumerate(METHODS.items(), start=1):
        job_name = f"smoke-{method}"
        run_dir = runtime / "checkpoints" / f"{job_name}-{index}"
        model = nn.Linear(2, 2)
        loss = nn.Identity()
        optimizer = torch.optim.AdamW(model.parameters())
        checkpoint = build_training_checkpoint(
            model_components=[model],
            loss_module=loss,
            optimizer=optimizer,
            scheduler=None,
            epoch=1,
            batch_in_epoch=0,
            global_step=8,
            config={
                "model": {"loss": loss_name},
                "train": {"include_labels": False},
            },
            metadata={"git_commit": "abc123"},
        )
        atomic_save_checkpoint(checkpoint, run_dir / "checkpoint-000000008.pt")
        rows.append(
            {
                "method": method,
                "job_id": str(index),
                "job_name": job_name,
                "git_commit": "abc123",
            }
        )
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/verify_smoke_runs.py",
            "--manifest",
            str(manifest),
            "--runtime-dir",
            str(runtime),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    assert len(payload["results"]) == 5
    assert all(item["passed"] for item in payload["results"])
