# Pretrained models

The selected GNN checkpoint, frozen basin geometry/scaler and feature references are distributed with Supplementary Data 1. See [data and models](../docs/data_and_models.md). The default API verifies their identities and loads them without training or fitting a replacement.

`benchmark_reference/` contains the additional frozen model-development references required by the transfer and search-efficiency integrity checks. These 254 dependency-listed files (63.455 MiB) are absent from the three supplementary archives. Their original hashes, predictions, selection records and model bytes are preserved in `configs/benchmark_resources.json`; they are not substituted for the deployed model. Data and model artifacts retain their applicable terms separately from the software licence.
