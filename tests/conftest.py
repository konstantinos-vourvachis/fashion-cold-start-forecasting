import copy

import pytest

from fcs.config import load_config


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    c = load_config("configs/smoke.yaml")
    c = copy.deepcopy(c)
    base = tmp_path_factory.mktemp("fcs")
    c["paths"] = {k: str(base / k) for k in ("raw", "interim", "cache", "reports")}
    c["catalog"]["n_products"] = 700
    c["tuning"]["n_trials"] = 1
    c["mlp"] = {"epochs": 3, "patience": 2}
    c["mlflow"]["tracking_uri"] = f"sqlite:///{base}/mlflow.db"
    return c


@pytest.fixture(scope="session")
def data(cfg):
    from fcs.pipeline import prepare_data

    return prepare_data(cfg)
