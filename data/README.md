# Dataset

BinScan uses the team's prepared NEU-Bin archive, `BinScan_Final_Dataset.zip`, for its current model pipeline. NEU-Bin combines images from TrashNet and Waste-set.

## Dataset development

Our preliminary analysis used two public Kaggle datasets:

- [Unified Waste Classification](https://www.kaggle.com/datasets/siddhantmaji/unified-waste-classification-dataset)
- [Recyclable and Household Waste Classification](https://www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification)

The original selection contained 20,000 images: 8,000 compost, 4,000 recycling and 8,000 trash. Our Phase 3 analysis found 1,835 extra exact copies, class imbalance and limited variety in the trash category. A later experiment balanced the cleaned dataset to 8,538 images.

The current prepared archive is based on [NEU-Bin](https://github.com/ANKIT7044/NEU-Bin). It maps Organic to Compost, Other to Trash, and Paper/Plastic/G_M to Recycling. The existing approximately 70/15/15 train, validation and test splits are retained.

## Dataset checks

- 3,464 images in three categories.
- No exact duplicate files or unreadable images detected in the supplied archive.
- The dataset audit records review of flagged cross-split perceptual-hash pairs. This does not rule out all near-duplicates or label errors.
- Class imbalance remains; the training pipeline supports class weights.

See [class counts](../results/dataset_summary.csv) for the distribution.

## Dataset access

Obtain the prepared ZIP from the team (shared in Discord) and place it in the repository root. The archive is kept outside Git due to its size and redistribution considerations. A publicly accessible copy of the exact prepared archive has not been verified.

Run `python prepare_data.py` to extract and check the dataset. Keep the existing splits for comparisons.

SHA-256 of the prepared archive:

```text
818e5b970bb9f8467d9ea93cee7156799f71d27c8b9766b99b319e610944afdc
```
