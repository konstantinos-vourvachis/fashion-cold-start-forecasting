"""Image / text embeddings with caching and recorded model provenance.

Backends: ``clip`` (pretrained CLIP image tower + MiniLM text) and ``tiny`` (offline, deterministic
colour-histogram + random projection, used for CI/demo only - NOT a pretrained model).
"""
from __future__ import annotations

import io
import json
import logging
import time
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from fcs.config import resolve

log = logging.getLogger(__name__)


def pixel_stats(img_bytes: bytes) -> dict[str, float]:
    """Low-level visual statistics (classical image processing, no learned model).

    Used by the sales simulator as a hidden 'print/pattern' signal; models never see these directly.
    """
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((64, 64))
    a = np.asarray(im, dtype=np.float32) / 255.0
    rg, yb = a[..., 0] - a[..., 1], 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    colourful = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    g = a.mean(-1)
    # ignore near-white studio background when measuring edges / brightness
    fg = g < 0.93
    gx, gy = np.abs(np.diff(g, axis=1))[:-1], np.abs(np.diff(g, axis=0))[:, :-1]
    edge = float(((gx + gy) > 0.25)[fg[:-1, :-1]].mean()) if fg.sum() > 20 else 0.0
    return {"colourfulness": colourful, "edge_density": edge, "brightness": float(g[fg].mean()) if fg.any() else 1.0}


def _tiny_embed(img_bytes: bytes, dim: int = 64) -> np.ndarray:
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((16, 16))
    a = np.asarray(im, dtype=np.float32).reshape(-1, 3) / 255.0
    hist = np.histogramdd(a, bins=(4, 4, 4), range=[(0, 1)] * 3)[0].ravel()
    small = np.asarray(im.convert("L").resize((6, 6)), dtype=np.float32).ravel() / 255.0
    v = np.concatenate([hist / hist.sum(), small])
    proj = np.random.default_rng(0).normal(size=(v.size, dim)).astype(np.float32)
    e = v @ proj
    return e / (np.linalg.norm(e) + 1e-9)


_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def clip_preprocess(img: Image.Image, size: int = 224) -> np.ndarray:
    """Replicates CLIP preprocessing: bicubic resize of the short side, centre crop, mean/std normalisation."""
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - size) // 2, (h - size) // 2
    a = np.asarray(img.crop((l, t, l + size, t + size)), dtype=np.float32) / 255.0
    return ((a - _CLIP_MEAN) / _CLIP_STD).transpose(2, 0, 1)


def _clip_embed(images: dict[int, bytes], ids: list[int], emb_cfg: dict[str, Any]) -> np.ndarray:
    import torch
    from transformers import CLIPModel

    model = CLIPModel.from_pretrained(emb_cfg["clip_model"], revision=emb_cfg["clip_revision"]).eval()
    bs, out = emb_cfg.get("batch_size", 64), []
    t0 = time.time()
    for i in range(0, len(ids), bs):
        px = torch.from_numpy(np.stack([clip_preprocess(Image.open(io.BytesIO(images[p])).convert("RGB"))
                                        for p in ids[i:i + bs]]))
        with torch.inference_mode():
            f = model.get_image_features(pixel_values=px)
            f = f.pooler_output if hasattr(f, "pooler_output") else f
        out.append(torch.nn.functional.normalize(f, dim=-1).numpy().astype(np.float32))
        if (i // bs) % 20 == 0:
            log.info("CLIP %d/%d  (%.0fs)", i, len(ids), time.time() - t0)
    return np.concatenate(out)


def _text_embed(texts: list[str], emb_cfg: dict[str, Any]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(emb_cfg["text_model"], revision=emb_cfg["text_revision"], device="cpu")
    return m.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def _tiny_text(texts: list[str], dim: int = 32) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in str(t).lower().split():
            out[i, hash_word(w) % dim] += 1
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def hash_word(w: str) -> int:
    h = 5381
    for ch in w:
        h = (h * 33 + ord(ch)) & 0xFFFFFFFF
    return h


def compute_embeddings(cfg: dict[str, Any], products: pd.DataFrame, images: dict[int, bytes]) -> dict[str, Any]:
    """Return ``{'image': (n,d), 'text': (n,d), 'pixel': DataFrame, 'meta': dict}`` aligned with ``products`` rows.

    Results are cached under ``<cache>/embeddings`` keyed by backend + product ids hash.
    """
    e = cfg["embedding"]
    cache = resolve(cfg, "cache") / "embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    ids = products["product_id"].astype(int).tolist()
    key = f"{e['backend']}_{len(ids)}_{abs(hash(tuple(ids[:50]) + (ids[-1],))) % 10**8}"
    f = cache / f"{key}.npz"
    meta_f = cache / f"{key}.json"
    if f.exists() and meta_f.exists():
        z = np.load(f)
        log.info("loaded cached embeddings %s", f.name)
        pix = pd.DataFrame(z["pixel"], columns=["colourfulness", "edge_density", "brightness"])
        return {"image": z["image"], "text": z["text"], "pixel": pix, "meta": json.loads(meta_f.read_text())}
    t0 = time.time()
    pix = pd.DataFrame([pixel_stats(images[p]) for p in ids])
    if e["backend"] == "clip":
        img = _clip_embed(images, ids, e)
        txt = _text_embed(products["name"].astype(str).tolist(), e)
        meta = {"backend": "clip", "image_model": e["clip_model"], "image_revision": e["clip_revision"],
                "text_model": e["text_model"], "text_revision": e["text_revision"]}
    else:
        img = np.stack([_tiny_embed(images[p]) for p in ids])
        txt = _tiny_text(products["name"].astype(str).tolist())
        meta = {"backend": "tiny", "note": "offline deterministic stand-in; not a pretrained model"}
    meta.update(n=len(ids), image_dim=int(img.shape[1]), text_dim=int(txt.shape[1]), seconds=round(time.time() - t0, 1))
    np.savez_compressed(f, image=img, text=txt, pixel=pix.values.astype(np.float32))
    meta_f.write_text(json.dumps(meta, indent=2))
    return {"image": img, "text": txt, "pixel": pix, "meta": meta}
