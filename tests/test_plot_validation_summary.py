import json

from scripts.plot_validation_summary import read_diagnostics, read_scores


def test_validation_plot_inputs_join_scores_and_diagnostics(tmp_path):
    score = tmp_path / "scores.txt"
    score.write_text(
        "MSE on val\n"
        "file F linear-alpha linear-zeta linear lambda knn-alpha knn-zeta knn k\n"
        "/tmp/short-hierarchical-s42.npz 4 0.0704 0.3861 0.2283 "
        "0.01 0.2597 0.7528 0.5063 20\n"
    )
    diagnostic_dir = tmp_path / "diagnostics"
    diagnostic_dir.mkdir()
    (diagnostic_dir / "hierarchical-val.json").write_text(
        json.dumps(
            {
                "summary": {
                    "participation_ratio": 1.032,
                    "effective_rank_rankme": 4.920,
                },
                "records": [{"method": "hierarchical"}],
            }
        )
    )

    scores = read_scores([score])
    diagnostics = read_diagnostics(diagnostic_dir)

    assert scores["hierarchical"]["linear_mean"] == 0.2283
    assert scores["hierarchical"]["knn_mean"] == 0.5063
    assert diagnostics["hierarchical"]["participation_ratio"] == 1.032

