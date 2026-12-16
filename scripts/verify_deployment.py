"""Compare Colab reference with the live app, plus input handling and local CPU timing."""
from pathlib import Path
import argparse, csv, hashlib, json, platform, sys
from io import BytesIO
import requests

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"

def post(url, path, crop=None):
    with path.open("rb") as stream:
        response = requests.post(url, files={"image":(path.name, stream)},
                                 data={"crop":crop or ""}, timeout=120)
    response.raise_for_status()
    return response.json()

IDENTITY = ("model_version","checkpoint_sha256","crop_checkpoint_sha256","disease_checkpoint_sha256","crop_weight","disease_weight")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5000/api/predict")
    args = parser.parse_args()
    url = args.url
    labels = json.loads((ROOT/"artifacts/labels.json").read_text())
    config = json.loads((ROOT/"artifacts/config.json").read_text())
    ref_path = EVIDENCE/"notebook_reference.json"
    rows = []
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
        assert all(ref[k] == config[k] for k in IDENTITY), "Reference ensemble differs."
        assert ref["labels"] == labels, "Reference label order differs."
        assert len({s["filename"] for s in ref["samples"]}) >= 3, "Need 3 reference images."
        for sample in ref["samples"]:
            image = EVIDENCE/"parity_images"/sample["filename"]
            actual = post(url, image, sample["selected_crop"])
            assert all(actual.get(k) == config[k] for k in IDENTITY), "The running app is not the selected V8 ensemble."
            delta = max(abs(sample["probabilities"][label]-actual["probabilities"][label]) for label in labels)
            match2 = all(f'{sample["probabilities"][label]:.2f}'==f'{actual["probabilities"][label]:.2f}' for label in labels)
            match3 = all(f'{sample["probabilities"][label]:.3f}'==f'{actual["probabilities"][label]:.3f}' for label in labels)
            matching_bytes = sample["sha256"] == actual["sha256"] == hashlib.sha256(image.read_bytes()).hexdigest()
            ok = matching_bytes and actual["prediction"]==sample["prediction"] and match2 and actual["selected_crop"]==sample["selected_crop"] and actual["decision"]==sample["decision"] and actual["accepted"]==sample["accepted"]
            row = {"image":image.name,"crop":sample["selected_crop"] or "Auto Detect",
                   "notebook_prediction":sample["prediction"],"app_prediction":actual["prediction"],
                   "notebook_probability":sample["confidence"],"app_probability":actual["confidence"],
                   "max_abs_difference_38":delta,"all_38_match_2dp":match2,"all_38_match_3dp":match3,
                   "identical_image_sha256":matching_bytes,"notebook_decision":sample["decision"],"app_decision":actual["decision"],"pass":ok}
            rows.append(row)
            print("PARITY:", row)
        with (EVIDENCE/"parity_results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    else:
        print("PARITY PENDING: run COLAB_V8_PARITY_EXPORT.py and extract its evidence into this directory.")
    response = requests.post(url, files={"image":("invalid.txt", BytesIO(b"not a leaf"))}, timeout=30)
    invalid = {"status":response.status_code,"message":response.json().get("error"),"pass":response.status_code==400}
    print("INVALID:", invalid)
    (EVIDENCE/"invalid_results.json").write_text(json.dumps(invalid, indent=2))
    images = list((EVIDENCE/"parity_images").glob("*.jpg"))
    if images:
        post(url, images[0])  # warm-up
        result = post(url, images[0])
        assert all(result.get(k) == config[k] for k in IDENTITY), "Start the V8 app."
        timings = {"device":"CPU","system":platform.platform(),"processor":platform.processor(),
                   "python":sys.version.split()[0], "cpu_ms":result["cpu_ms"],
                   "measurement":"one warmed prediction, preprocessing + six forward passes + TTA softmax averaging + crop fusion and ensemble; excludes decoding/upload/startup"}
        try:
            import torch
            timings["pytorch"] = torch.__version__
        except ImportError:
            pass
        (EVIDENCE/"cpu_timing.json").write_text(json.dumps(timings, indent=2))
        print("CPU TIMING:", timings)
    else:
        print("CPU timing pending: export the notebook parity images first.")
    if not invalid["pass"] or (rows and not all(r["pass"] for r in rows)):
        print("Parity failure: check notebook preprocessing and checkpoint.")
        sys.exit(1)

if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.ConnectionError:
        sys.exit("Cannot connect. Keep app.py running in the first CMD and run verification in a second CMD.")
