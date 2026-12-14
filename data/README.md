# Dataset

BinScan uses a prepared version of NEU-Bin. Organic was mapped to Compost, Other to Trash, and Paper, Plastic and G_M to Recycling. The original source is [NEU-Bin](https://github.com/209sontung/domestic-waste-classification). See [dataset notes](../results/dataset_notes.txt) for the preparation details.

The prepared ZIP used for this run is available from the [team's shared dataset](https://drive.google.com/file/d/1XNpfQxlDvFmvznA6C4aOUnOuDrLFE2h6/view?usp=sharing). The notebook downloads it automatically using gdown. If the download fails, download the ZIP manually and upload it to `/content/BinScan_Final_Dataset.zip` in Colab before rerunning section 1. Keep the original split and archive name.

The archive is about 127 MB and is not mirrored here because redistribution terms for the combined images have not been confirmed. No dataset download is needed to use the standalone app.

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Compost | 332 | 69 | 72 | 473 |
| Recycling | 1397 | 299 | 298 | 1994 |
| Trash | 698 | 150 | 149 | 997 |
| Total | 2427 | 518 | 519 | 3464 |

Prepared ZIP SHA-256: `818e5b970bb9f8467d9ea93cee7156799f71d27c8b9766b99b319e610944afdc`
