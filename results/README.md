# Results

[dataset_summary.csv](dataset_summary.csv) contains the class distribution of the prepared NEU-Bin dataset.

The training and evaluation scripts generate the following files in this directory:

- Training history (CSV) and learning curves (PNG).
- Validation and test metrics (JSON).
- Per-class precision, recall and F1-score (CSV).
- Confusion matrices (PNG).

Model comparisons use the same dataset splits. Validation is used for model selection; the test set is reserved for final evaluation. Model performance results are recorded after the corresponding experiments are run.
