# Model card - Fashion cold-start 12-week demand forecaster

* **Intended use:** portfolio/demonstration of cold-start demand forecasting for new fashion products (first-buy support). **Not** validated for production buying.
* **Data:** REAL open product catalogue (images, categories, colours, seasons) with SIMULATED sales. Catalogue: `ashraq/fashion-product-images-small` @ `3859c76db2f6f3d3b9a3863345e3ccdbff75879d` (third-party mirror of a Kaggle dataset; no license declared on the mirror - used locally, not redistributed).
* **Pretrained models:** image `openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`; text `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Embeddings cached; dims image 512, text 384.
* **Targets:** weekly units for weeks 1-12 after launch (observed, stock-out censored).
* **Inputs (pre-launch only):** article type, gender, colour, usage, brand token, name-derived material flags, launch calendar, category sales profile of products whose labels were complete at launch, CLIP image embedding (PCA 32) and similar-image-product profile, MiniLM name embedding and profile.
* **Excluded by design:** future sales, realised discounts, future Google-Trends-like signals, stock levels, any post-launch information. Automated tests assert this.
* **Best model:** M5 LightGBM + CLIP image; test WAPE 0.644 (baseline 0.703); 2,721 test products.
* **Limitations:** simulated sales; fabric/material is only extracted from product names; single launch date per product is simulated within the season window (the catalogue has only year+season); no price/promotion modelling; stock-out censoring not corrected; intervals are marginal (not conditional) and under-cover under distribution shift; embeddings of 60x80 px thumbnails are low resolution.
* **Ethical/legal:** product images are not redistributed in this repository. Respect the upstream dataset terms before any commercial use.
