"""Run in Colab after V8 evaluation. Exports genuine reference probabilities; no training."""
from google.colab import files
from pathlib import Path
import hashlib, json, io, zipfile, csv
from PIL import Image
import torch
from torchvision import models, transforms

identity = {'model_version': 'V8', 'checkpoint_sha256': '8b35467a39482c5c3155e85da5e7096fbde250fb11843d4b8bdbdc118629e117', 'crop_checkpoint_sha256': '369714f5f87205380134cdef88b1fec9cf9b6147ea9d2775a062b663f6e4fa57', 'disease_checkpoint_sha256': '7c622b6a8d5df0f03cae23ef160d3aecebd88c1eb1e9047136e088003fe38fe1', 'crop_weight': 0.25, 'disease_weight': 0.25}
expected_labels = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']
crops = ['Apple', 'Blueberry', 'Cherry_(including_sour)', 'Corn_(maize)', 'Grape', 'Orange', 'Peach', 'Pepper,_bell', 'Potato', 'Raspberry', 'Soybean', 'Squash', 'Strawberry', 'Tomato']

root=Path("/content")
weights_path=root/"best_convnext_leafsignal_v5.pth"
crop_path=root/"LeafSignal_V7/best_v7_crop_efficientnet_b0.pth"
disease_path=root/"LeafSignal_V8/best_v8_disease_efficientnet_b0.pth"
zip_path=root/"LeafSignal_Fresh_External_Test.zip"

def restore(target, archive_name, sha):
    if not target.is_file():
        flat=root/target.name
        archive=root/archive_name if archive_name else None
        if not flat.exists() and (archive is None or not archive.exists()):
            print("Choose "+(archive_name or target.name))
            received=files.upload()
            for name, data in received.items():
                if name == target.name or name == archive_name:
                    (root/name).write_bytes(data)
        target.parent.mkdir(parents=True,exist_ok=True)
        if flat.is_file() and flat!=target:
            target.write_bytes(flat.read_bytes())
        elif archive is not None and archive.is_file():
            with zipfile.ZipFile(archive) as z:
                target.write_bytes(z.read(target.name))
    assert target.is_file(), "Missing: "+target.name
    assert hashlib.sha256(target.read_bytes()).hexdigest()==sha, "Incorrect checkpoint: "+target.name

restore(weights_path,None,identity["checkpoint_sha256"])
restore(crop_path,"LeafSignal_V7_Crop_Results.zip",identity["crop_checkpoint_sha256"])
restore(disease_path,"LeafSignal_V8_Disease_Results.zip",identity["disease_checkpoint_sha256"])
if not zip_path.exists():
    print("Choose LeafSignal_Fresh_External_Test.zip from test_inputs")
    received=files.upload()
    if zip_path.name in received: zip_path.write_bytes(received[zip_path.name])
assert zip_path.exists()
# CPU for comparable reference; identical transforms to V8 validation.
def transform(n):
    return transforms.Compose([transforms.Resize((n,n),interpolation=transforms.InterpolationMode.BILINEAR),
                              transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
tf288,tf224=transform(288),transform(224)
m5=models.convnext_tiny(weights=None)
m5.classifier[2]=torch.nn.Linear(768,38)
m7=models.efficientnet_b0(weights=None)
m7.classifier[1]=torch.nn.Linear(1280,14)
m8=models.efficientnet_b0(weights=None)
m8.classifier[1]=torch.nn.Linear(1280,38)
for model, path in [(m5,weights_path),(m7,crop_path),(m8,disease_path)]:
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    model.eval()
groups=torch.tensor([crops.index(label.split("___",1)[0]) for label in expected_labels])
def tta(model,x):
    return (model(x).softmax(1)+model(x.flip([3])).softmax(1))/2
def reference(image):
    with torch.inference_mode():
        p=tta(m5,tf288(image).unsqueeze(0))
        x=tf224(image).unsqueeze(0)
        head=tta(m7,x)
        crop_mass=torch.zeros(len(p),head.shape[1])
        crop_mass.scatter_add_(1,groups.expand(len(p),-1),p)
        conditional=p/crop_mass[:,groups].clamp_min(1e-12)
        new_mass=.75*crop_mass+.25*head
        scores=conditional*new_mass[:,groups]
        v7=scores/scores.sum(1,keepdim=True)
        return (.75*v7+.25*tta(m8,x))[0]
samples = []
output_path = "/content/LeafSignal_V8_Parity_Evidence.zip"
with zipfile.ZipFile(zip_path) as source, zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as out:
    references = list(csv.DictReader(io.StringIO(source.read("SOURCE_LABELS.csv").decode("utf-8"))))
    crops_seen = set()
    for ref in references:
        crop = ref["reference_label"].split("___", 1)[0]
        if crop in crops_seen:
            continue
        crops_seen.add(crop)
        raw = source.read("images/" + ref["filename"])
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        auto_probabilities = reference(image)
        filename = f"parity_{len(crops_seen)}.jpg"
        out.writestr("evidence/parity_images/" + filename, raw)
        for selected in [None, crop]:
            mask = torch.tensor([selected is None or label.split("___",1)[0] == selected for label in expected_labels])
            scores = auto_probabilities.clone()
            if selected is not None:
                scores[~mask] = 0
                scores /= scores.sum()
            probs = scores.tolist()
            pred = int(scores.argmax())
            accepted = None
            decision = "automatic_candidate" if selected is None else ("selected_crop" if int(mask.sum()) > 1 else "limited_class")
            samples.append({
                "filename": filename, "original_filename": ref["filename"],
                "sha256": hashlib.sha256(raw).hexdigest(),
                "reference_label": ref["reference_label"], "selected_crop": selected,
                "prediction": expected_labels[pred], "confidence": probs[pred],
                "probabilities": dict(zip(expected_labels, probs)), "accepted": accepted, "decision": decision,
                "source_observation_url": ref["source_observation_url"],
                "attribution": ref["attribution"], "license_code": ref["license_code"]
            })
            print(filename, selected or "Auto Detect", expected_labels[pred], round(probs[pred], 6), decision)
        if len(crops_seen) == 3:
            break
    assert len(crops_seen) == 3, "Three distinct crops are required."
    out.writestr("evidence/notebook_reference.json", json.dumps({
        **identity, "labels": expected_labels,
        "image_size": [288, 288], "tta": "mean_of_original_and_horizontal_flip_softmax",
        "efficientnet_image_size": [224,224], "auto_confidence_threshold": None, "samples": samples
    }, indent=2))
print("V8 notebook parity reference saved.")
files.download(output_path)
