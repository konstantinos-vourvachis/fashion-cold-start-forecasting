import json

import numpy as np


def test_end_to_end_smoke(cfg):
    from fcs.pipeline import run
    from fcs.reporting import make_reports

    res = run(cfg)
    comp = res["comparison"]
    assert len(comp) == 8 and comp["model"].is_unique
    assert np.isfinite(comp["wape"]).all()
    assert (comp["interval_coverage"].between(0, 1)).all()
    assert len(res["ablation"]) == 10
    m = make_reports(res)
    from fcs.config import resolve

    rep = resolve(cfg, "reports")
    for f in ["metrics.json", "model_comparison.csv", "forecast_predictions.csv", "embedding_ablation.csv", "run_manifest.json",
              "evaluation_report.md", "business_recommendations.md", "model_card.md"]:
        assert (rep / f).stat().st_size > 0, f
    assert json.loads((rep / "run_manifest.json").read_text())["sales_are_simulated"] is True
    assert (rep / "figures" / "model_comparison.png").exists()
    assert m["data_kind"].startswith("FULLY SYNTHETIC")
