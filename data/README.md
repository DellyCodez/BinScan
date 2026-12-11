# Dataset

The current candidate for Phase 4 is the team's cleaned NEU-Bin archive, BinScan_Final_Dataset.zip. Obtain the exact archive from the Phase 4 Discord discussion or a teammate. Before submission, add a stable instructor-accessible download location if redistribution is permitted, and test it from an account outside the team. The upstream source is https://github.com/ANKIT7044/NEU-Bin. NEU-Bin itself combines TrashNet and Waste-set; do not describe it as an originally single-source dataset.

The team's archive README maps Organic to Compost, Other to Trash, and Paper/Plastic/G_M to Recycling. It retains existing approximately 70/15/15 splits. Do not split it again unless the team documents a reason and repeats all experiments.

SHA-256 of the supplied ZIP:
818e5b970bb9f8467d9ea93cee7156799f71d27c8b9766b99b319e610944afdc

An independent byte-hash and Pillow verification check on the supplied archive found 3,464 distinct images, zero exact duplicate copies and zero unreadable images. The team's dataset audit says flagged cross-split perceptual-hash pairs were reviewed; that manual review was not independently repeated. No expert review of every disposal label has been completed.

## Phase 3 history

The original Phase 3 plan used two Kaggle datasets:
- https://www.kaggle.com/datasets/siddhantmaji/unified-waste-classification-dataset
- https://www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification

It started with 20,000 images (8,000 compost, 4,000 recycling, 8,000 trash). The Phase 3 analysis reported 1,835 extra exact copies and limited variety in the trash class. A teammate later reported a balanced 8,538-image version. These are earlier experiments, not the current training dataset.

For the final report, explain the change, compare class diversity and label quality, cite the actual dataset source, and document any further cleaning. Keep the test set separate. Confirm dataset redistribution rights before publishing images.
