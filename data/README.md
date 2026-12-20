# Data

## What was NOT used, and why
| Source | Status |
|---|---|
| **VISUELLE 2.0** (primary target) | **Not obtainable automatically.** The dataset page states the download link is issued only after filling in a request form. This project does not submit forms or accept dataset terms on a user's behalf, so no VISUELLE data is included or used. If you obtain it legitimately, adapt `src/fcs/data/catalog.py` (the rest of the pipeline only needs product attributes, image, launch date and a weekly sales matrix). |
| H&M Personalized Fashion (Kaggle) mirrors on the Hugging Face Hub | **Not used.** Competition data, mirrors declare no license, and the mirrors contain no images. |

## What IS used
**Product catalogue (real):** `ashraq/fashion-product-images-small` on the Hugging Face Hub, pinned to revision
`3859c76db2f6f3d3b9a3863345e3ccdbff75879d`. It is a third-party mirror of the Kaggle dataset *Fashion Product Images (Small)*;
the mirror declares **no license**. It is downloaded at run time into `data/raw/` (git-ignored), used for local research only, and
**never redistributed** by this repository (no product photos, names or raw catalogue rows are committed).
Contents used: 60x80 px product images, article type, gender, base colour, usage, season, year, display name for
{apparel, footwear} products (44,072 rows in the full catalogue; the modelled subset is reported in `reports/metrics.json`).
Not available in the source: fabric (only crude keyword flags from product names), real launch dates, prices, sales, stock.

**Sales (SIMULATED):** the catalogue contains no sales. `src/fcs/data/simulate.py` generates weekly store-level sales for the first
12 weeks after launch from product attributes, a hidden pixel-statistics "print" signal, lifecycle curves, calendar seasonality,
irreducible noise and limited initial stock (stock-out censoring). Launch dates are simulated inside each (year, season) window.
Every result in this repository is therefore *synthetic-sales* and says nothing about real retail demand.

**Offline demo (fully synthetic):** `configs/smoke.yaml` draws a procedural catalogue with generated garment images (original work,
MIT) so CI and `make demo` run without network access.

## Layout
```
data/raw/        downloaded catalogue shards (git-ignored)
data/interim*/   modelled products parquet (git-ignored)
data/sample/     tiny committed sample of the offline demo catalogue
```
