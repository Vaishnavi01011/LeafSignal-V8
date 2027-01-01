# LeafSignal V8 – Plant Disease Detection

## Project Overview

LeafSignal is a local CPU-based plant disease detection application developed using deep learning, PyTorch and Flask. The project explores plant disease classification using PlantVillage, PlantDoc and PlantWild datasets.

The final application uses the validation-selected V8 ensemble and supports 14 crop types and 38 output classes.

## Final Model

- ConvNeXt-Tiny disease classifier
- EfficientNet-B0 crop classifier
- EfficientNet-B0 disease classifier
- Test-Time Augmentation (TTA)
- Automatic crop and disease prediction
- Optional user-selected crop prediction
- Local CPU inference

## Final Results

| Evaluation | Result |
|---|---:|
| Training images | 9,823 |
| Validation images | 655 |
| Test images | 1,320 |
| Validation accuracy | 74.50% |
| Validation macro-F1 | 73.73% |
| Automatic test accuracy | 76.14% |
| Test macro-F1 | 75.70% |
| External automatic accuracy | 75% (15/20) |
| External known-crop accuracy | 80% (16/20) |
| Deployment parity verification | 6/6 passed |
| Unit tests | 14/14 passed |
| Invalid input response | HTTP 400 |
| Warmed CPU inference time | 1203.85 ms |
| Clean environment installation | Passed |
| Offline CPU prediction | Passed |

The notebook test results are based on 1,320 PlantWild V1 test images covering 29 labels. The test split was reused during model development and is not an independent final test set.

The 20 external images form a repeated diagnostic set rather than an independent evaluation dataset.

V8 does not use the previous V5 confidence rejection threshold. No rejection threshold has been validated for V8.

The CPU inference time represents one warmed prediction on the tested Windows laptop, including preprocessing, six forward passes, TTA and ensemble fusion. It excludes image decoding, upload and application startup.

## Application Download

Repository:

https://github.com/Vaishnavi01011/LeafSignal-V8

GitHub Releases:

https://github.com/Vaishnavi01011/LeafSignal-V8/releases

Download `LeafSignal_ConvNeXt_V8_Complete.zip`.

The complete application package is intended to contain the application code, configuration, all three trained model checkpoints and testing evidence.

Large model weights are distributed through GitHub Releases rather than the source repository.

## Model Artifacts

| File | Description |
|---|---|
| `artifacts/best_convnext_leafsignal_v5.pth` | ConvNeXt-Tiny 38-class disease classifier |
| `artifacts/best_v7_crop_efficientnet_b0.pth` | EfficientNet-B0 14-crop classifier |
| `artifacts/best_v8_disease_efficientnet_b0.pth` | EfficientNet-B0 38-class disease classifier |
| `artifacts/config.json` | Model configuration, normalization and checkpoint hashes |
| `artifacts/labels.json` | Ordered class labels |
| `evidence/v7_validation_results.json` | V7 validation results |
| `evidence/v8_validation_results.json` | V8 validation results |

The application loads the trained state dictionaries locally and does not require pretrained model downloads during inference.

## System Architecture

Browser → Flask → Image Validation → V8 Ensemble → Prediction Results

The Flask application supports the following endpoints:

- `POST /predict`
- `POST /api/predict`

The application validates JPEG and PNG images, applies an 8 MB upload limit and checks the selected crop.

The inference pipeline resizes RGB images to 288 × 288 pixels for ConvNeXt and 224 × 224 pixels for EfficientNet. Images are converted to tensors and normalized using ImageNet mean and standard deviation.

Each model processes the original and horizontally flipped image. Their softmax probabilities are averaged using Test-Time Augmentation, resulting in six forward passes.

The V7 ensemble adjusts ConvNeXt disease probabilities using EfficientNet crop probabilities.

Let p represent the V5 disease probabilities, h represent the V7 crop probabilities, and m represent the sum of V5 disease probabilities within each crop.

The V7 probability for each class is calculated as:

`p(class) / m(crop) × (0.75 × m(crop) + 0.25 × h(crop))`

The resulting probabilities are normalized across all classes.

The final V8 ensemble combines:

- 75% V7 ensemble probabilities
- 25% V8 disease classifier probabilities

These ensemble weights were selected using validation results.

In selected-crop mode, labels outside the selected crop are masked and the remaining probabilities are renormalized.

## System Requirements

- Windows 10 or Windows 11
- Python 3.12
- CPU-compatible PyTorch
- Internet connection for initial installation
- Web browser

A dedicated GPU is not required.

The clean environment verification was performed on Windows 11 using Python 3.12.10 and PyTorch 2.15.0+cpu.

## First-Time Setup on Windows

### Step 1: Install Python

Install Python 3.12 from:

https://www.python.org/downloads/

Ensure the Python launcher is available during installation.

### Step 2: Download the Application

Download the complete application ZIP from GitHub Releases and extract it into a new folder.

Confirm that all three trained model checkpoints are present in the `artifacts` folder.

### Step 3: Open Command Prompt

Open the extracted application folder.

Click the File Explorer address bar, type `cmd` and press Enter.

### Step 4: Create the Virtual Environment

Run:

```bat
py -3.12 -m venv "%LocalAppData%\LeafSignal_venv"
```

If the Python launcher does not work, use the full path to the Python 3.12 executable:

```bat
"%LocalAppData%\Programs\Python\Python312\python.exe" -m venv "%LocalAppData%\LeafSignal_venv"
```

If Python is installed in a different location, adjust the executable path accordingly.

Use only one of the above commands.

### Step 5: Install Dependencies

Run:

```bat
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" -m pip install -r requirements.txt
```

The requirements file specifies exact versions of the direct application dependencies, including CPU-compatible PyTorch and TorchVision.

The required direct dependencies are:

| Package | Version |
|---|---|
| Flask | 3.1.3 |
| Pillow | 13.0.0 |
| PyTorch | 2.15.0+cpu |
| TorchVision | 0.29.2+cpu |
| Requests | 2.34.2 |

The PyTorch CPU package index is included in `requirements.txt`.

## Start the Application

1. Double-click `START_LEAFSIGNAL.bat`.
2. Wait for the Flask server to start.
3. Open http://127.0.0.1:5000 in a browser.
4. Upload a leaf image.
5. Select Auto Detect or choose a supported crop.
6. Run the prediction and view the results.

Keep the server command window open while using the application.

Alternatively, start the application manually:

```bat
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" app.py
```

Press Ctrl+C in the server window to stop the application.

## Offline Execution

Internet access is required for downloading the application and installing its dependencies.

After installation, the application performs inference locally on CPU using the included model checkpoints.

The training notebook, Google Colab and an active internet connection are not required for normal inference.

Offline prediction was successfully demonstrated on the Windows laptop after disconnecting Wi-Fi.

## Clean Environment Verification

On 1 January 2027, an updated application ZIP was extracted into a separate directory and tested using a newly created Python 3.12 virtual environment.

The new environment initially contained only pip. Application dependencies were installed using the pinned requirements file without using the pip download cache.

The application was started directly using the new environment's Python executable.

| Verification | Result |
|---|---|
| Fresh ZIP extraction | Passed |
| Clean virtual environment creation | Passed |
| Dependency installation | Passed |
| Flask application startup | Passed |
| CPU image prediction | Passed |
| Offline image prediction | Passed |
| Notebook reference parity | 6/6 passed |
| Invalid input handling | HTTP 400 |
| Application unit tests | 14/14 passed |
| External automatic classification | 15/20 correct |
| External known-crop classification | 16/20 correct |

This verification used a separate application directory and a new Python environment on the existing Windows laptop. It was not performed on a separate physical computer or a newly installed Windows operating system.

## Deployment Verification

Start the application and open a second Command Prompt in the application folder.

Run the deployment parity check:

```bat
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" scripts\verify_deployment.py
```

Run the external image evaluation:

```bat
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" scripts\verify_external.py
```

Run the application unit tests:

```bat
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" -m unittest discover -s tests -v
```

Verification results are stored in the `evidence` directory.

## Windows Verification Evidence

| Evidence file | Description |
|---|---|
| `evidence/parity_results.csv` | Six notebook reference parity comparisons |
| `evidence/invalid_results.json` | Invalid input verification |
| `evidence/cpu_timing.json` | Windows CPU inference timing |
| `evidence/windows_external_results.csv` | External image prediction results |
| `evidence/windows_external_summary.json` | External diagnostic accuracy summary |
| `evidence/windows_clean_unit_tests.txt` | Clean environment unit test results |
| `evidence/notebook_reference.json` | Notebook reference predictions |
| `evidence/parity_images/` | Reference images used for parity verification |

The latest Windows verification achieved agreement across all 38 output probabilities to three decimal places for all six comparisons.

The maximum absolute probability difference across the six comparisons was approximately 0.0000005364.

## Colab Parity Verification

The `COLAB_V8_PARITY_EXPORT.py` script exports notebook reference predictions using the three trained checkpoints.

To generate the reference evidence, upload and execute the script in the original Colab notebook environment.

```python
from google.colab import files

uploaded = files.upload()

for name, content in uploaded.items():
    exec(compile(content, name, "exec"))
```

Download the generated `LeafSignal_V8_Parity_Evidence.zip` and extract it into the application root.

The exported evidence should be available at:

- `evidence/notebook_reference.json`
- `evidence/parity_images/`

The parity verification compares:

- Model checkpoint hashes
- Input image hashes
- Ordered class labels
- Ensemble weights
- Predicted classes
- Prediction modes
- All 38 output probabilities

Three images are evaluated in automatic and known-crop modes, producing six comparisons.

The verification checks probability agreement to two decimal places and also reports three-decimal agreement and maximum error.

Parity agreement demonstrates consistency between notebook reference predictions and deployed application predictions. It does not represent disease classification accuracy.

## External Image Evaluation

The repeated external diagnostic set contains 20 images.

| Evaluation mode | Correct predictions | Accuracy |
|---|---:|---:|
| Auto Detect | 15/20 | 75% |
| Known Crop | 16/20 | 80% |

These results were reproduced during the clean Windows environment verification.

The external diagnostic set was previously used during development and is not an independent unseen evaluation set.

## Example Classification Failure

During offline application testing, an image labelled as Potato Late Blight in its filename was classified as Potato Early Blight.

- Predicted class: Potato Early Blight
- Predicted probability: 35.24%
- Potato Late Blight probability: 19.14%

The application completed inference successfully, but the prediction disagreed with the filename label.

This example illustrates the model's difficulty distinguishing visually similar disease classes and demonstrates that successful application execution does not guarantee correct classification.

The filename label was not independently verified by a plant disease specialist.

## Project Structure

- `app.py` – Flask application
- `inference.py` – Model inference and ensemble logic
- `requirements.txt` – Pinned direct dependencies
- `START_LEAFSIGNAL.bat` – Windows application launcher
- `COLAB_V8_PARITY_EXPORT.py` – Notebook reference exporter
- `artifacts/` – Model checkpoints and configuration
- `templates/` – HTML interface
- `static/` – Application interface resources
- `training/` – Model training scripts
- `scripts/` – Deployment and external verification
- `tests/` – Application unit tests
- `test_inputs/` – Diagnostic test inputs
- `evidence/` – Evaluation and verification evidence

## Reproducibility

The application uses saved model checkpoints, fixed class ordering, recorded preprocessing settings and validation-selected ensemble weights.

The training notebook and associated training scripts provide the model development workflow.

Direct application dependency versions are pinned in `requirements.txt`. Transitive dependencies are resolved during installation.

Large datasets are not intended to be distributed as part of the application. Dataset usage and redistribution must comply with the original dataset licences.

## Limitations

- The application supports only 14 crop types and 38 output classes.
- Unsupported crops and diseases may receive incorrect predictions.
- High model probability does not guarantee a correct diagnosis.
- V8 does not have a validated confidence rejection threshold.
- Selected-crop predictions depend on the user selecting the correct crop.
- A crop with only one supported label does not provide a meaningful disease probability.
- The notebook test split was reused during model development.
- Repeated external diagnostic images do not constitute independent testing.
- Predictions may be affected by lighting, image quality, background and real-world conditions.
- Clean environment verification was performed on an existing Windows laptop rather than a separate physical computer.

This application is an academic research prototype and is not a substitute for professional plant disease diagnosis.

The Flask development server is intended for local academic demonstration rather than production deployment.

## Author

Vaishnavi Ramisetty

MSc Data Science

University of Roehampton
