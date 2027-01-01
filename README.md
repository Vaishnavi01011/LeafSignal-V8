# LeafSignal V8 – Plant Disease Detection

## Project Overview

LeafSignal is a plant disease detection application developed
using deep learning and Flask. I trained and improved different
models using PlantVillage, PlantDoc and PlantWild datasets.

## Final Model

- ConvNeXt-Tiny
- EfficientNet-B0
- Crop classification and disease prediction
- Test-Time Augmentation (TTA)
- 14 crop types and 38 classes

## Final Results

| Evaluation | Result |
|---|---:|
| Training images | 9,823 |
| Validation images | 655 |
| Test images | 1,320 |
| Automatic test accuracy | 76.14% |
| Macro-F1 | 75.70% |
| External image accuracy | 75% |
| Known-crop accuracy | 80% |
| Deployment verification | 6/6 Passed |
| CPU inference time | 1045.01 ms |

## Download Application

Download LeafSignal_ConvNeXt_V8_Complete.zip from
[GitHub Releases](https://github.com/Vaishnavi01011/LeafSignal-V8/releases).

The complete ZIP includes all three trained models,
application code and testing evidence. The source repository
does not contain the large model weights.

## How to Run the Application
## How to Run the Application

### First-Time Setup (Windows)

1. Install Python 3.12 from https://www.python.org/downloads/.
2. Download the complete application ZIP from GitHub Releases and extract it.
3. Open the extracted application folder.
4. Open Command Prompt in that folder.
5. Create the Python virtual environment:

```cmd
py -3.12 -m venv "%LocalAppData%\LeafSignal_venv"
```

6. Install the required dependencies:

```cmd
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" -m pip install -r requirements.txt
```

### Start the Application

1. Double-click `START_LEAFSIGNAL.bat`.
2. Open http://127.0.0.1:5000 in a browser.
3. Upload a leaf image and run the prediction.
4. Keep the command window open while using the application.

Internet access is required for the initial download and dependency installation. The application is designed to perform subsequent predictions locally on CPU without internet access or the training notebook.
## Project Files

- Notebook: Training and evaluation
- artifacts: Model configuration and class labels
- training: Model training scripts
- evidence: Testing and verification results
- templates and static: Application interface
- scripts: Deployment and external testing

## Limitations

The model supports only 14 crop types and 38 classes.
The test datasets were reused during model development,
so the results are not independent final tests.

This application is an academic research prototype.

## Author

Vaishnavi Ramisetty
MSc Data Science
University of Roehampton
