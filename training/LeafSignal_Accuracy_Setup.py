"""LeafSignal V4: deterministic data setup. Run in Colab after downloading the four datasets.
Does not alter existing checkpoints or train on the previous 20-image external diagnostic set.
PlantWild v1 original test split is reconstructed, not used for training.
"""
import io, csv, json, hashlib, random, zipfile
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
from tqdm.auto import tqdm

LABELS = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']

V1_MAP = {'apple black rot': 'Apple___Black_rot', 'apple scab': 'Apple___Apple_scab', 'apple leaf': 'Apple___healthy', 'blueberry leaf': 'Blueberry___healthy', 'bell pepper leaf': 'Pepper,_bell___healthy', 'cherry leaf': 'Cherry_(including_sour)___healthy', 'cherry powdery mildew': 'Cherry_(including_sour)___Powdery_mildew', 'corn gray leaf spot': 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'corn northern leaf blight': 'Corn_(maize)___Northern_Leaf_Blight', 'corn leaf': 'Corn_(maize)___healthy', 'grape black rot': 'Grape___Black_rot', 'grape leaf': 'Grape___healthy', 'peach leaf': 'Peach___healthy', 'potato early blight': 'Potato___Early_blight', 'potato late blight': 'Potato___Late_blight', 'potato leaf': 'Potato___healthy', 'raspberry leaf': 'Raspberry___healthy', 'soybean leaf': 'Soybean___healthy', 'squash powdery mildew': 'Squash___Powdery_mildew', 'strawberry leaf': 'Strawberry___healthy', 'strawberry leaf scorch': 'Strawberry___Leaf_scorch', 'tomato bacterial leaf spot': 'Tomato___Bacterial_spot', 'tomato early blight': 'Tomato___Early_blight', 'tomato late blight': 'Tomato___Late_blight', 'tomato leaf': 'Tomato___healthy', 'tomato leaf mold': 'Tomato___Leaf_Mold', 'tomato mosaic virus': 'Tomato___Tomato_mosaic_virus', 'tomato septoria leaf spot': 'Tomato___Septoria_leaf_spot', 'tomato yellow leaf curl virus': 'Tomato___Tomato_Yellow_Leaf_Curl_Virus'}

V2_MAP = {'apple black rot': 'Apple___Black_rot', 'apple scab': 'Apple___Apple_scab', 'cherry powdery mildew': 'Cherry_(including_sour)___Powdery_mildew', 'corn gray leaf spot': 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'corn northern leaf blight': 'Corn_(maize)___Northern_Leaf_Blight', 'grape black rot': 'Grape___Black_rot', 'potato early blight': 'Potato___Early_blight', 'potato late blight': 'Potato___Late_blight', 'squash powdery mildew': 'Squash___Powdery_mildew', 'strawberry leaf scorch': 'Strawberry___Leaf_scorch', 'tomato bacterial leaf spot': 'Tomato___Bacterial_spot', 'tomato early blight': 'Tomato___Early_blight', 'tomato late blight': 'Tomato___Late_blight', 'tomato leaf mold': 'Tomato___Leaf_Mold', 'tomato mosaic virus': 'Tomato___Tomato_mosaic_virus', 'tomato septoria leaf spot': 'Tomato___Septoria_leaf_spot', 'tomato yellow leaf curl virus': 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'bell pepper bacterial spot': 'Pepper,_bell___Bacterial_spot'}

PD_MAP = {'Apple Scab Leaf': 'Apple___Apple_scab', 'Apple rust leaf': 'Apple___Cedar_apple_rust', 'Apple leaf': 'Apple___healthy', 'Bell_pepper leaf': 'Pepper,_bell___healthy', 'Blueberry leaf': 'Blueberry___healthy', 'Cherry leaf': 'Cherry_(including_sour)___healthy', 'Corn Gray leaf spot': 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn rust leaf': 'Corn_(maize)___Common_rust_', 'Peach leaf': 'Peach___healthy', 'Potato leaf early blight': 'Potato___Early_blight', 'Potato leaf late blight': 'Potato___Late_blight', 'Raspberry leaf': 'Raspberry___healthy', 'Soyabean leaf': 'Soybean___healthy', 'Squash Powdery mildew leaf': 'Squash___Powdery_mildew', 'Strawberry leaf': 'Strawberry___healthy', 'Tomato Early blight leaf': 'Tomato___Early_blight', 'Tomato Septoria leaf spot': 'Tomato___Septoria_leaf_spot', 'Tomato leaf': 'Tomato___healthy', 'Tomato leaf bacterial spot': 'Tomato___Bacterial_spot', 'Tomato leaf late blight': 'Tomato___Late_blight', 'Tomato leaf mosaic virus': 'Tomato___Tomato_mosaic_virus', 'Tomato leaf yellow virus': 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato mold leaf': 'Tomato___Leaf_Mold', 'grape leaf': 'Grape___healthy', 'grape leaf black rot': 'Grape___Black_rot'}

ROOT = Path("/content/LeafSignal_V4_Data")
V1_ZIP = Path("/content/plantwild.zip")
V2_ZIP = Path("/content/plantwild_v2.zip")
PV_ROOT = Path("/content/PlantVillage-Dataset/raw/color")
PD_ROOT = Path("/content/PlantDoc-Dataset")
SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

class HashIndex:
    """Index 64-bit dHash values with <=3-bit Hamming distance.
    Four disjoint 16-bit chunks ensure a <=3-bit match shares at least one chunk.
    Approximate image duplicate screening, not an exhaustive provenance audit.
    """
    def __init__(self):
        self.buckets = [defaultdict(set) for _ in range(4)]
    def add(self, h):
        for i, b in enumerate(self.buckets):
            b[(h >> (16*i)) & 65535].add(h)
    def has(self, h):
        for i, b in enumerate(self.buckets):
            for old in b.get((h >> (16*i)) & 65535, ()):
                if (h ^ old).bit_count() <= 3:
                    return True
        return False

def dhash(image):
    a = np.asarray(image.convert("L").resize((9, 8))).ravel()
    return sum(int(a[r*9+c] > a[r*9+c+1]) << (r*8+c)
               for r in range(8) for c in range(8))

def index_for(rows):
    idx = HashIndex()
    for r in rows:
        idx.add(r[2])
    return idx

def read_image(raw):
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image = image.convert("RGB")
            image.load()
            return image, dhash(image), hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, Image.DecompressionBombError):
        return None

def store(image, sha, group):
    dest = ROOT / group / (sha[:24] + ".jpg")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        image.save(dest, "JPEG", quality=95)
    return str(dest)

def prepare_data():
    from torchvision import datasets
    from sklearn.model_selection import train_test_split

    assert V1_ZIP.is_file() and zipfile.is_zipfile(V1_ZIP), "Missing or incomplete plantwild.zip"
    assert V2_ZIP.is_file() and zipfile.is_zipfile(V2_ZIP), "Missing or incomplete plantwild_v2.zip"
    assert all((PV_ROOT / label).is_dir() for label in LABELS), "PlantVillage color data missing."
    assert (PD_ROOT / "train").is_dir(), "PlantDoc train folder missing."
    ROOT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    # Recreate the exact previous V1 split rule, with test priority for exact bytes.
    split = {"train": [], "val": [], "test": []}
    mode_names = {0: "test", 2: "val", 1: "train"}
    seen_sha = set()
    with zipfile.ZipFile(V1_ZIP) as z:
        names = set(z.namelist())
        entries = [s.strip().rsplit("=", 2) for s in
                   z.read("plantwild/trainval.txt").decode("utf-8").splitlines()
                   if s.strip()]
        for mode in (0, 2, 1):
            for relative, _, flag in tqdm(entries, desc="V1 " + mode_names[mode]):
                if int(flag) != mode:
                    continue
                label = V1_MAP.get(Path(relative).parent.name)
                member = "plantwild/images/" + relative
                if not label or member not in names:
                    continue
                raw = z.read(member)
                sha = hashlib.sha256(raw).hexdigest()
                if sha in seen_sha:
                    continue
                info = read_image(raw)
                if info is None:
                    continue
                im, h, sha = info
                seen_sha.add(sha)
                group = "v1_" + mode_names[mode]
                split[mode_names[mode]].append((store(im, sha, group), LABELS.index(label),
                                               h, "PlantWild_v1", sha))
    print("Original V1 counts:", {k: len(v) for k, v in split.items()})
    if len(split["test"]) != 1320:
        print("WARNING: V1 count differs from the earlier 1,320 test images; comparison is not identical.")
    v1_all_index = index_for(split["train"] + split["val"] + split["test"])
    test_index = index_for(split["test"])
    # Do not let near-duplicate validation data overlap a reused test.
    v1_val = [r for r in split["val"] if not test_index.has(r[2])]
    print("V1 validation after test-overlap screen:", len(v1_val))

    # Screen V2 candidates against all V1 mapped images and all PlantDoc images.
    # This deliberately rejects overlapping V2 copies even if their labels differ.
    pd_index = HashIndex()
    pd_rows = []
    for p in tqdm(sorted(PD_ROOT.rglob("*")), desc="PlantDoc scan"):
        if not p.is_file() or p.suffix.lower() not in EXTS:
            continue
        info = read_image(p.read_bytes())
        if info is None:
            continue
        _, h, sha = info
        pd_index.add(h)
        parts = p.relative_to(PD_ROOT).parts
        if len(parts) < 3 or parts[0] != "train":
            continue
        source_class = parts[1]
        label = PD_MAP.get(source_class)
        if label is None:
            continue
        # Narrow broad rust labels to explicitly named cases; no southern rust.
        fname = p.stem.lower().replace("_", " ").replace("-", " ")
        if label == "Apple___Cedar_apple_rust" and "cedar" not in fname:
            continue
        if label == "Corn_(maize)___Common_rust_" and (
                "common" not in fname or "southern" in fname):
            continue
        pd_rows.append((str(p), LABELS.index(label), h, "PlantDoc_train", sha))

    v2_index = HashIndex()
    v2_groups = defaultdict(list)
    v2_skips = Counter()
    with zipfile.ZipFile(V2_ZIP) as z:
        for member in tqdm(sorted(z.namelist()), desc="PlantWild V2 mapping"):
            p = Path(member)
            if p.suffix.lower() not in EXTS:
                continue
            label = V2_MAP.get(p.parent.name)
            if label is None:
                v2_skips["unmapped"] += 1
                continue
            info = read_image(z.read(member))
            if info is None:
                v2_skips["unreadable"] += 1
                continue
            im, h, sha = info
            if v1_all_index.has(h) or pd_index.has(h):
                v2_skips["overlap_with_v1_or_plantdoc"] += 1
                continue
            if v2_index.has(h):
                v2_skips["v2_near_duplicate"] += 1
                continue
            v2_index.add(h)
            v2_groups[LABELS.index(label)].append(
                (store(im, sha, "v2_unique"), LABELS.index(label), h, "PlantWild_v2", sha))
    print("V2 excluded:", dict(v2_skips))

    # V2 has no supplied split file. Fix a per-class split BEFORE any training.
    # Classes with fewer than five unique examples are train-only.
    v2_train, v2_val, v2_test = [], [], []
    for y, rows in sorted(v2_groups.items()):
        rng.shuffle(rows)
        n = len(rows)
        if n >= 5:
            nt = max(1, int(0.15*n))
            nv = max(1, int(0.10*n))
            v2_test.extend(rows[:nt])
            v2_val.extend(rows[nt:nt+nv])
            v2_train.extend(rows[nt+nv:])
        else:
            v2_train.extend(rows)
    print("V2 unique split:", len(v2_train), len(v2_val), len(v2_test))
    print("V2 test classes:", len({r[1] for r in v2_test}))

    val_rows = v1_val + v2_val
    test_rows = split["test"]
    # Screen every training source against ALL evaluation rows; never deduplicate
    # by prediction correctness. Keep original test unchanged for comparison.
    eval_idx = index_for(val_rows + test_rows + v2_test)
    train_idx = HashIndex()
    train_rows = []
    dropped = Counter()
    def add_train(row):
        if eval_idx.has(row[2]):
            dropped["evaluation_overlap"] += 1
            return False
        if train_idx.has(row[2]):
            dropped["training_near_duplicate"] += 1
            return False
        train_idx.add(row[2])
        train_rows.append(row)
        return True

    for row in v2_train + split["train"] + pd_rows:
        add_train(row)
    field_counts = Counter(r[1] for r in train_rows)

    # PlantVillage replay uses exactly the earlier 80/20 seed-42 split.
    # This fills labels that do not have reliable field training candidates.
    pv = datasets.ImageFolder(str(PV_ROOT))
    assert pv.classes == LABELS, "PlantVillage classes/order do not match the saved model."
    train_ids, _ = train_test_split(np.arange(len(pv)), test_size=0.20,
                                    random_state=SEED, stratify=pv.targets)
    class_indices = defaultdict(list)
    for i in train_ids:
        class_indices[pv.targets[int(i)]].append(int(i))
    for y in tqdm(range(len(LABELS)), desc="PlantVillage replay"):
        candidates = class_indices[y]
        rng.shuffle(candidates)
        limit = 60 if field_counts[y] >= 100 else (120 if field_counts[y] >= 30 else 220)
        count = 0
        for i in candidates:
            if count >= limit:
                break
            filename, _ = pv.samples[i]
            info = read_image(Path(filename).read_bytes())
            if info is None:
                continue
            _, h, sha = info
            if add_train((filename, y, h, "PlantVillage_train", sha)):
                count += 1

    assert len(set(r[1] for r in train_rows)) == len(LABELS), "A model class is missing from training."
    assert all(not eval_idx.has(r[2]) for r in train_rows), "Duplicate screening failed"
    parts = {"train": train_rows, "validation": val_rows,
             "test_v1": test_rows, "test_v2_new": v2_test}
    summary = {
        "seed": SEED, "model_outputs": len(LABELS),
        "counts": {k: len(v) for k, v in parts.items()},
        "class_coverage": {k: len({r[1] for r in v}) for k, v in parts.items()},
        "source_counts": {k: dict(Counter(r[3] for r in v)) for k, v in parts.items()},
        "v2_exclusions": dict(v2_skips), "training_exclusions": dict(dropped),
        "caveat": "Approximate dHash screening only, not exhaustive. V1 test was previously reused; V2 test covers only unique mapped disease classes and no healthy classes."
    }
    with (ROOT / "split_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "path", "label_index", "label", "dhash", "source", "source_sha256"])
        for name, rows in parts.items():
            for path, y, h, source, sha in rows:
                w.writerow([name, path, y, LABELS[y], str(h), source, sha])
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "labels.json").write_text(json.dumps(LABELS, indent=2))
    print(json.dumps(summary, indent=2))
    print("DATA SETUP COMPLETE — validation and test datasets fixed before training.")
    return {"labels": LABELS, "train_rows": train_rows, "val_rows": val_rows,
            "test_rows": test_rows, "v2_test_rows": v2_test,
            "v1_val_rows": v1_val, "v2_val_rows": v2_val,
            "data_summary": summary}

if __name__ == "__main__":
    globals().update(prepare_data())
