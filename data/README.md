# Dataset provenance

I-Cheng Yeh (2009). **Default of Credit Card Clients**, UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C55S3H. License: **CC BY 4.0**.

Official source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

Run `python scripts/download_data.py` to retrieve the official ZIP. The downloader requires SHA-256 `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602` and refuses a changed archive. The local downloaded source was read without alteration. This project adapts it by selecting 19 predictors, grouping identical predictor profiles, and generating partitions and prediction inputs. IDs are used for traceability, never as predictors. All data examples are from this public dataset; no company data is used.

Generated files: `split_manifest.csv` (all IDs, fold/group/target), `example_request.json`, and monitoring CSVs. Benchmark JSONL inputs are temporary files removed after each run. Train again to reconstruct the exact split. The source ZIP and large derived files are not required in Git history.
