"""Repeated diagnostic set, not a fresh independent accuracy benchmark."""
import csv, io, json, zipfile
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[1]
url = "http://127.0.0.1:5000/api/predict"
rows = []
config = json.loads((ROOT/"artifacts/config.json").read_text())
identity = ("model_version","checkpoint_sha256","crop_checkpoint_sha256","disease_checkpoint_sha256","crop_weight","disease_weight")
with zipfile.ZipFile(ROOT / "test_inputs/LeafSignal_Fresh_External_Test.zip") as z:
    for ref in csv.DictReader(io.StringIO(z.read("SOURCE_LABELS.csv").decode("utf-8"))):
        raw = z.read("images/" + ref["filename"])
        actual = ref["reference_label"]
        crop = actual.split("___", 1)[0]
        def ask(crop):
            r = requests.post(url, files={"image": (ref["filename"], raw)}, data={"crop":crop}, timeout=120)
            r.raise_for_status()
            return r.json()
        a, c = ask(""), ask(crop)
        assert all(a.get(k) == c.get(k) == config[k] for k in identity), "Start the exact V8 app."
        row = dict(image=ref["filename"], actual=actual, auto_candidate=a["prediction"],
                   auto_probability=a["confidence"], decision=a["decision"],
                   auto_correct=a["prediction"] == actual, known_crop=crop,
                   known_crop_candidate=c["prediction"], known_crop_probability=c["confidence"],
                   known_crop_correct=c["prediction"]==actual,
                   source_observation_url=ref["source_observation_url"],
                   attribution=ref["attribution"], license_code=ref["license_code"])
        rows.append(row)
        print(row["image"], row["auto_candidate"], row["decision"], row["auto_correct"])
n = len(rows)
stats = {"scope":"Repeated external diagnostic set; not independent", "total":n,
         "auto_correct":sum(r["auto_correct"] for r in rows),
         "auto_accuracy":sum(r["auto_correct"] for r in rows)/n,
         "known_crop_accuracy":sum(r["known_crop_correct"] for r in rows)/n}
with (ROOT/"evidence/windows_external_results.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(ROOT/"evidence/windows_external_summary.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))
