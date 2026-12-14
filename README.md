# BinScan

CS 450 — Fall 2026 | San Diego State University

BinScan is a waste-sorting application that classifies photos into Compost, Recycling, or Trash. The project compares a CNN trained from scratch with a pretrained MobileNetV2 model. The selected model is used in a Gradio interface that supports image uploads, camera input, confidence scores and general disposal guidance.

## How to run BinScan

The trained model is already included. You do not need Google Colab, the dataset, a Google account or a GPU to use the app. Follow the steps below to run it on your computer.

### Windows

**Step 1: Install Python**

Download Python 3.12 or 3.13 from [python.org](https://www.python.org/downloads/). If you already have one of these versions, skip the installation. If the installer offers an **Add Python to PATH** option, check it before installing.

**Step 2: Download the project**

Click the green **Code** button at the top of this GitHub page, then click **Download ZIP**. Right-click the downloaded ZIP file and select **Extract All**. Open the extracted `BinScan-main` folder (the folder containing `app.py` and `requirements.txt`).

**Step 3: Open PowerShell in the project folder**

Click the address bar at the top of File Explorer, type `powershell` and press Enter. In the PowerShell window, check your Python version:

```powershell
python --version
```

It should show Python 3.12 or 3.13. If a different version is displayed, run `py -0p` to view your installed Python versions. If Python 3.12 or 3.13 is already installed, replace `python` in the first command of Step 4 with `py -3.12` or `py -3.13`, respectively. If neither version is installed, follow Step 1 and reopen PowerShell.

**Step 4: Install the required packages**

Copy and run these commands one at a time. The first creates a separate Python environment for BinScan so it does not affect other projects.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Wait until the installation finishes. You only need to do this the first time.

**Step 5: Start the application**

```powershell
.\.venv\Scripts\python.exe app.py
```

Wait until PowerShell displays `Running on local URL: http://127.0.0.1:7860`. TensorFlow CPU/GPU warnings on Windows are normal as long as the app starts.

**Step 6: Open BinScan in your browser**

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) (or the local URL displayed in PowerShell if it differs). Upload an image or use your camera to classify waste. Allow camera access if the browser asks.

Keep PowerShell open while using the app. To stop it, press `Ctrl+C` in PowerShell. To use BinScan again later, reopen PowerShell in the same folder and repeat Steps 5 and 6.

### macOS / Linux

1. Install Python 3.12 or 3.13.
2. Download and extract the ZIP using Step 2 above.
3. Open Terminal, type `cd ` (including the space), drag the extracted project folder into Terminal, and press Enter.
4. Run the following commands one at a time:

```bash
python3 --version
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python app.py
```

Make sure `python3 --version` shows Python 3.12 or 3.13 before continuing.

5. Open [http://127.0.0.1:7860](http://127.0.0.1:7860) or the URL shown in Terminal. Keep Terminal open while using the app. Press `Ctrl+C` to stop it.

After the first installation, only the last command is needed to launch the app again from the project folder.

GitHub stores the project files; the application itself runs on your computer.

### iPhone / Android

BinScan can also be opened on your phone using a temporary Gradio link. No app installation is needed on the phone.

**Step 1:** Complete the computer setup above first. Open PowerShell or Terminal in the project folder. If BinScan is already running, press `Ctrl+C` to stop it.

**Step 2:** Run the command for your computer to start BinScan with a share link.

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -c "from app import launch_binscan; launch_binscan('models', share=True)"
```

macOS / Linux:

```bash
./.venv/bin/python -c "from app import launch_binscan; launch_binscan('models', share=True)"
```

If you installed the packages directly without creating a virtual environment, use `python` (or `python3` on macOS/Linux) instead of the virtual environment's Python path in the command above.

**Step 3:** Wait for the public URL ending in `.gradio.live` to appear in PowerShell or Terminal. Copy that URL (not the `127.0.0.1` address) and send it to your phone.

**Step 4:** Open the link in Safari on iPhone or Chrome on Android. Upload a photo or use the camera, allow camera access if asked, and tap **Analyze item**. If the camera does not work, take a photo with your phone's camera app and upload it instead.

Keep your computer connected to the internet and the terminal running while using the phone. The link is temporary and anyone with it can access the app, so only share it with people you trust and avoid uploading private images. Press `Ctrl+C` on your computer to stop the app. If the link expires, run Step 2 again.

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

This optional test checks that the saved model loads, produces valid output and builds the application interface. After Step 4, run the command for your operating system from the project folder:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe tests/smoke_test.py
```

**macOS / Linux:**

```bash
./.venv/bin/python tests/smoke_test.py
```

A successful run prints `Model and application smoke test passed.` This is a functional check, not an accuracy benchmark.

## Team

Lyvette Reyes, Karlo Tambot, Trevin Simila, Jacob Marra, Alexander Hills.
