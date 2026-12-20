"""Product catalogue acquisition, validation and cohort construction.

Real source: an open mirror of the Kaggle "Fashion Product Images (Small)" catalogue on the
Hugging Face Hub (revision pinned in the config). It contains NO sales; sales are simulated in
``simulate.py``. An offline procedural catalogue is provided for CI and demos.
"""
from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from fcs.config import resolve

log = logging.getLogger(__name__)
SEASON_ORDER = {"Spring": 1, "Summer": 2, "Fall": 3, "Winter": 4}
REQUIRED_COLS = ["product_id", "gender", "master_category", "article_type", "base_colour", "season", "year", "usage", "name"]
COLOUR_WORDS = None


def download_catalog(cfg: dict[str, Any]) -> list[Path]:
    """Download the pinned parquet shards of the catalogue (idempotent)."""
    from huggingface_hub import HfApi, hf_hub_download

    c = cfg["catalog"]
    out = resolve(cfg, "raw") / "catalog"
    out.mkdir(parents=True, exist_ok=True)
    files = [s.rfilename for s in HfApi().dataset_info(c["repo_id"], revision=c["revision"]).siblings
             if s.rfilename.endswith(".parquet")]
    paths = []
    for f in sorted(files):
        dst = out / Path(f).name
        if not dst.exists():
            log.info("downloading %s", f)
            p = hf_hub_download(c["repo_id"], f, repo_type="dataset", revision=c["revision"])
            dst.write_bytes(Path(p).read_bytes())
        paths.append(dst)
    return paths


def load_real_catalog(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[int, bytes]]:
    """Load metadata (and image bytes keyed by product id) from the downloaded shards."""
    shards = sorted((resolve(cfg, "raw") / "catalog").glob("*.parquet")) or download_catalog(cfg)
    frames = [pd.read_parquet(s) for s in shards]
    raw = pd.concat(frames, ignore_index=True)
    images = {int(i): d["bytes"] for i, d in zip(raw["id"], raw["image"], strict=True)}
    df = raw.rename(columns={"id": "product_id", "masterCategory": "master_category", "articleType": "article_type",
                             "baseColour": "base_colour", "productDisplayName": "name", "subCategory": "sub_category"})
    df = df.drop(columns=["image"])
    return df, images


def procedural_catalog(cfg: dict[str, Any], seed: int) -> tuple[pd.DataFrame, dict[int, bytes]]:
    """Fully synthetic catalogue with procedurally drawn garment silhouettes (offline, MIT-licensed by construction)."""
    rng = np.random.default_rng(seed)
    n = cfg["catalog"]["n_products"]
    types = {"Tshirts": ("Apparel", "tee"), "Shirts": ("Apparel", "tee"), "Jeans": ("Apparel", "tall"),
             "Dresses": ("Apparel", "tall"), "Casual Shoes": ("Footwear", "shoe"), "Sandals": ("Footwear", "shoe")}
    colours = {"Black": (20, 20, 20), "White": (240, 240, 240), "Navy Blue": (20, 30, 110), "Red": (200, 30, 40),
               "Green": (40, 140, 70), "Pink": (240, 150, 190), "Blue": (50, 100, 220), "Yellow": (240, 220, 60)}
    cohorts = [(2010, "Fall"), (2011, "Summer"), (2011, "Fall"), (2012, "Summer"), (2012, "Fall"), (2012, "Winter"),
               (2015, "Winter"), (2016, "Summer")]
    w = np.array([.06, .14, .2, .2, .12, .08, .1, .1])
    rows, images = [], {}
    for pid in range(n):
        at = rng.choice(list(types)); col = rng.choice(list(colours)); yr, se = cohorts[rng.choice(len(cohorts), p=w)]
        stripes = rng.random() < 0.35
        img = Image.new("RGB", (60, 80), (250, 250, 250)); d = ImageDraw.Draw(img); c = colours[col]
        kind = types[at][1]
        if kind == "tee":
            d.polygon([(10, 20), (22, 10), (38, 10), (50, 20), (44, 32), (40, 28), (40, 70), (20, 70), (20, 28), (16, 32)], fill=c)
        elif kind == "tall":
            d.polygon([(20, 8), (40, 8), (46, 72), (14, 72)], fill=c)
        else:
            d.polygon([(8, 50), (40, 40), (52, 52), (52, 62), (8, 62)], fill=c)
        if stripes:
            for y in range(14, 70, 8):
                d.line([(10, y), (50, y)], fill=(255 - c[0], 255 - c[1], 255 - c[2]), width=2)
        buf = io.BytesIO(); img.save(buf, format="PNG"); images[pid] = buf.getvalue()
        rows.append(dict(product_id=pid, gender=rng.choice(["Men", "Women"]), master_category=types[at][0],
                         sub_category="Synthetic", article_type=at, base_colour=col, season=se, year=float(yr),
                         usage=rng.choice(["Casual", "Formal", "Sports"]),
                         name=f"Demo {col} {'striped ' if stripes else ''}{at.lower()} {pid}"))
    return pd.DataFrame(rows), images


def validate_catalog(df: pd.DataFrame) -> dict[str, Any]:
    """Validate schema and basic integrity. Raises ``ValueError`` on hard failures; returns a report."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"catalogue missing columns: {missing}")
    if df["product_id"].duplicated().any():
        raise ValueError("duplicate product_id values")
    bad_season = set(df["season"].dropna().unique()) - set(SEASON_ORDER)
    if bad_season:
        raise ValueError(f"unknown seasons: {bad_season}")
    return {"n_rows": int(len(df)), "n_missing_cells": int(df[REQUIRED_COLS].isna().sum().sum()),
            "n_duplicate_names": int(df["name"].duplicated().sum())}


def _colour_pattern(colours: list[str]) -> re.Pattern:
    words = sorted({w.lower() for c in colours for w in re.split(r"[\s/]+", str(c)) if w}, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.I)


def add_variant_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Assign ``variant_group``: same name once colour words are removed, same type and gender.

    Colourways of one style share a group, so they can later be forced into one evaluation partition.
    """
    pat = _colour_pattern(df["base_colour"].dropna().unique().tolist())
    base = df["name"].astype(str).str.replace(pat, " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
    key = base + "|" + df["article_type"].astype(str) + "|" + df["gender"].astype(str)
    df = df.copy()
    df["variant_group"] = pd.factorize(key)[0]
    return df


def build_products(cfg: dict[str, Any], df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Filter to modelled categories, build cohort labels and simulated launch dates."""
    c = cfg["catalog"]
    if "master_categories" in c:
        df = df[df["master_category"].isin(c["master_categories"])]
    df = df.dropna(subset=["year", "season"]).copy()
    df["year"] = df["year"].astype(int)
    df["cohort"] = df["year"].astype(str) + "-" + df["season"]
    df["cohort_rank"] = df["year"] * 10 + df["season"].map(SEASON_ORDER)
    sizes = df.groupby("cohort")["product_id"].transform("size")
    df = df[sizes >= c["min_cohort_size"]].copy()
    rng = np.random.default_rng(seed)
    ws = cfg["simulation"]["window_start"]
    start = pd.to_datetime(df["year"].astype(str) + "-" + df["season"].map(ws))
    df["launch_date"] = start + pd.to_timedelta(rng.integers(0, cfg["simulation"]["launch_spread_days"], len(df)), unit="D")
    df = add_variant_groups(df)
    return df.sort_values(["launch_date", "product_id"]).reset_index(drop=True)
