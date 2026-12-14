# BinScan

CS 450 — Fall 2026 | San Diego State University

BinScan is a waste-sorting application that classifies photos into Compost, Recycling, or Trash. The project compares a CNN trained from scratch with a pretrained MobileNetV2 model. The selected model is used in a Gradio interface that supports image uploads, camera input, confidence scores and general disposal guidance.

## Run the application

The trained model is included in `models/`, so there is no need to download the dataset or train the model again to use the app. Use Python 3.13 (the recorded run used 3.13.18), preferably in a virtual environment.

```bash
git clone https://github.com/DellyCodez/BinScan.git
cd BinScan
python -m venv .venv
```

Activate the environment on Windows (`.venv\Scripts\activate` in Command Prompt) or macOS/Linux (`source .venv/bin/activate`). Then run:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed in the terminal (usually `http://127.0.0.1:7860`). A CPU is sufficient for inference; camera access depends on browser permissions. The standalone app does not require a Colab runtime. GitHub stores the files but does not host the running application.

## Reproduce training

[Open notebook in Colab](https://colab.research.google.com/github/DellyCodez/BinScan/blob/main/BinScan.ipynb) or open `BinScan.ipynb` from this repository. Select a GPU runtime and run all cells in order. The notebook downloads the prepared dataset and trains both models, selects by validation macro F1, evaluates the held-out test split and saves artifacts to `binscan_results/`. See [dataset instructions](data/README.md) for manual download if needed. Internet access is needed for the dataset and ImageNet initialization. The recorded run used TensorFlow 2.21.0 and seed 42. Results may vary with hardware and training.

## Results

Final recorded run, 519 held-out test images:

| Model | Validation macro F1 | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.5353 | 65.90% | 0.6393 | 0.6016 | 0.5989 |
| Fine-tuned MobileNetV2 | 0.8261 | 84.59% | 0.8417 | 0.8723 | 0.8555 |

MobileNetV2 improved test accuracy by 18.69 percentage points. See [evaluation files](results/) for training curves, per-class reports and confusion matrices.

![Model comparison](results/model_comparison.png)

## Application testing and limitations

Our team tested uploads, desktop and phone cameras, clear and empty-input handling, and the low-confidence warning (below 60%). Earlier application tests successfully classified six common waste items. A parrot image was classified as Recycling (65.7% confidence), and bananas held in a hand were incorrectly classified as Trash (60.1%); when placed on a surface, bananas were classified as Compost (99.9%). A distant photo under colored lighting triggered the warning at 53.7%. These examples were collected using an earlier training run and are separate from the final held-out evaluation. A mobile camera orientation issue was reported.

The model only recognizes three classes, cannot reliably reject unrelated images, and may be sensitive to lighting, backgrounds and framing. Trash recall was 79.19% in the final run. Confidence is not a guarantee of correctness. Disposal rules vary by location; hazardous or special waste needs separate guidance.

## Project files

- `BinScan.ipynb`: complete training and evaluation notebook with recorded outputs.
- `app.py`: standalone application extracted from Section 28.
- `models/`: final inference model and metadata.
- `results/`: final evaluation tables, plots and histories.
- `data/`: dataset source and access instructions.
- `tests/`: smoke test for the saved model and application.

The large intermediate training checkpoints are not included because the notebook regenerates them. The exported inference model is sufficient for running the application.

## Test

After installing the dependencies, run `python tests/smoke_test.py` from the repository root to check the model's output and build the interface. This is a functional check, not an accuracy benchmark.

## Team

Lyvette Reyes, Karlo Tambot, Trevin Simila, Jacob Marra, Alexander Hills.
