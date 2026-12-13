import json
import subprocess
import sys

import numpy as np


def test_local_preflight_on_cpu(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "scripts/local_preflight.py",
            "--device",
            "cpu",
            "--steps",
            "1",
            "--output-dir",
            str(tmp_path),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    assert summary["status"] == "passed"
    assert summary["device"] == "cpu"
    assert summary["checkpoint_global_step"] == 1
    assert (tmp_path / "checkpoint.pt").is_file()
    artifact = np.load(tmp_path / "embeddings.npz")
    assert artifact["X_train"].shape == (2, 16)
