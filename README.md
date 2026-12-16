# LeafSignal — V8 ensemble | Milestone 03

Local CPU Flask research application. It preserves the LeafSignal screening interface and uses the validation-selected V8 ensemble, not the V5 confidence-threshold mode.

## Evidence and limitations

- User-reported notebook test: **76.14%** automatic top-1 accuracy, **75.70%** macro-F1, 1,320 PlantWild V1 test images (29 covered labels). This test split has been evaluated across versions; it is not an independent untouched set.
- Validation-selected V8 model: 74.50% accuracy, 73.73% macro-F1 on 655 validation images. See original V7/V8 JSON reports in `evidence/`.
- The previously reported V5 86.82% accepted accuracy at 67.8% coverage is **not** V8 overall accuracy. V8 does not apply the old 0.70 rejection threshold. No V8 rejection threshold has been validated.
- This deployment has 38 output labels and 14 crops. It cannot reliably identify unrepresented classes; high model probability is not a confirmed diagnosis. User-selected crops restrict the 38-class probability vector and renormalize it; this is conditional on a correct crop choice. A crop with only one supported label does not provide a meaningful disease probability.
- Local Linux Flask test-client results are included separately: 15/20 automatic, 16/20 known crop, invalid input HTTP 400, 14 contract tests passed. A local exporter self-check matched all 38 probabilities to three decimals for six comparisons, but is not actual Colab/Windows parity. Windows laptop timing, fresh notebook parity, independent external evidence, and final screenshots must be collected for this V8 build. Repeated external diagnostic images are not independent testing.

## Exported artifacts

| File | Role |
|---|---|
| `artifacts/best_convnext_leafsignal_v5.pth` | Original verified ConvNeXt-Tiny 38-class weights, supplied separately by the user |
| `artifacts/best_v7_crop_efficientnet_b0.pth` | EfficientNet-B0 14-crop classifier (included) |
| `artifacts/best_v8_disease_efficientnet_b0.pth` | EfficientNet-B0 38-class classifier (included) |
| `artifacts/config.json` | Architecture, sizes, normalization, weights, SHA-256 checks |
| `artifacts/labels.json` | Ordered 38 labels |
| `evidence/v7_validation_results.json`, `evidence/v8_validation_results.json` | Original selection records |

The state dictionaries load strictly, with verified SHA-256, and without downloading pretrained weights at runtime. In Colab the source checkpoints are saved with `torch.save(model.state_dict(), path)`. Keep the training and data-preparation scripts/notebook with the repository. The supplied labels and configuration are based on the exact recorded checkpoint metadata. The original V5 checkpoint exceeds GitHub's ordinary single-file push limit: keep it separately with a repository release/LFS or authorised download instructions and checksum. Do not commit unlicensed images; inspect image credits in the diagnostic ZIP.

## Architecture

Browser → Flask (`POST /predict` or `POST /api/predict`) → `inference.py` → V8 models
→ probability vectors → prediction and top alternatives.

`app.py` validates JPEG/PNG (8 MB, pixel limit, allowed crop), calls the lazy CPU predictor, and renders the HTML result or JSON. `templates/` and `static/` provide the UI. `inference.py` resizes RGB inputs directly to 288 × 288 for ConvNeXt and 224 × 224 for both EfficientNets, converts to tensor and normalizes with ImageNet mean/std. Each model averages the softmax of its original and horizontally flipped image (TTA): six forward passes total.

Let p be V5 probabilities, h the V7 crop head probabilities, and d the V8 disease probabilities. Sum p within each crop to get crop mass m. V7 uses p(class)/m(crop) × (0.75m(crop)+0.25h(crop)), normalized across classes. V8 combines 0.75 × V7 + 0.25 × d. These weights were selected on validation only, as recorded in the original reports. Selected-crop mode masks other labels and renormalizes. Auto mode has no acceptance threshold.

## Run on Windows

1. Extract this ZIP to a new folder. Keep your older V5 application unchanged.
2. Copy your original `best_convnext_leafsignal_v5.pth` to the new `artifacts` folder. The other two models are included. Do not replace the original V5 checkpoint with a different model.
3. Stop any older Flask server (Ctrl+C). Double-click `START_LEAFSIGNAL.bat` (uses the established LeafSignal virtual environment), or use the following commands from CMD in the extracted folder.

If your earlier environment is missing, run once:

```bat
py -3.12 -m venv "%LocalAppData%\LeafSignal_venv"
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" -m pip install -r requirements.txt
```

Start:

```bat
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" app.py
```

Open http://127.0.0.1:5000. Leave the server CMD running. Default Auto Detect compares all 38 classes. Selected-crop mode is optional.

## Colab parity and local verification

In the same Colab notebook upload and execute `COLAB_V8_PARITY_EXPORT.py`. It uses the exact three checkpoints, restores missing checkpoints from the original result ZIPs or .pth file, and may ask for `test_inputs/LeafSignal_Fresh_External_Test.zip`. No training or dataset preparation required.

```python
from google.colab import files
uploaded = files.upload()
for name, content in uploaded.items():
    exec(compile(content, name, "exec"))
```

Download `LeafSignal_V8_Parity_Evidence.zip` and extract into the **V8 application root**, so `evidence/notebook_reference.json` and `evidence/parity_images/` appear directly under the existing evidence directory. The original inputs are byte-hashed; three images are tested in automatic and known-crop modes (six comparisons). All three checkpoint hashes, ordered labels, ensemble weights, full 38 probabilities, prediction and mode must match.

With V8 server still running, open a second CMD in the same V8 folder:

```bat
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" scripts\verify_deployment.py
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" scripts\verify_external.py
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" -m unittest discover -s tests -v
```

Parity passes when matching input bytes, prediction, decision, and all probabilities to two decimal places match; three-decimal matches and maximum error are also reported. Invalid input must give HTTP 400; one warmed CPU prediction includes preprocessing, six forward passes, TTA and fusion (excludes decoding, upload and startup). Outputs are written into `evidence/`. Use only V8 logs/screenshots in a V8 report. Evaluate at least three genuinely new independently labelled non-dataset inputs if possible and record correct and wrong predictions; the included 20 images are a repeated diagnostic set.

## Repository notes

Include code, labels, config, V7/V8 weights if permitted, original training provenance, reproducible run instructions and generated evidence. The large V5 checkpoint is excluded from this ZIP and ignored by Git. Share it separately with exact checksum and access instructions. The Flask development server is intended for local academic demonstration only.
