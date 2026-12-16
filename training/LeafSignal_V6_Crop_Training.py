"""LeafSignal V6 experiment: train a crop head on frozen V5 features.
Uses only the original V4 training and validation manifest; reads no test images.
Selects the automatic inference rule on validation accuracy with macro-F1 tie-break.
Original V5 weights and application are never modified.
"""
import csv, hashlib, json, random, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader, TensorDataset
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, **kwargs): return x

ROOT = Path("/content/LeafSignal_V4_Data")
WEIGHTS = Path("/content/best_convnext_leafsignal_v5.pth")
OUT = Path("/content/LeafSignal_V6")
SHA = "8b35467a39482c5c3155e85da5e7096fbde250fb11843d4b8bdbdc118629e117"
SEED = 42
EPOCHS = 12
BATCH = 32

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def read_splits(root):
    labels = json.loads((root/"labels.json").read_text())
    if len(labels) != 38 or len(set(labels)) != 38 or labels != sorted(labels):
        raise ValueError("Expected the original 38 ordered V5 labels.")
    rows = {"train": [], "validation": []}
    for r in csv.DictReader((root/"split_manifest.csv").open(encoding="utf-8")):
        if r["split"] not in rows:
            continue  # Do not read any test images or labels.
        y = int(r["label_index"])
        if r["label"] != labels[y]:
            raise ValueError("Manifest and label order mismatch.")
        if not Path(r["path"]).is_file():
            raise FileNotFoundError("Missing image: " + r["path"])
        rows[r["split"]].append((r["path"], y))
    if {k:len(v) for k,v in rows.items()} != {"train":9823,"validation":655}:
        raise ValueError("Expected the original 9823 train / 655 validation rows. Restore the V4 data first.")
    return labels, rows

class ManifestImages(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.transform = transforms.Compose([
            transforms.Resize((288,288), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])
        ])
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        path, y = self.rows[i]
        with Image.open(path) as im:
            x = self.transform(im.convert("RGB"))
        return x, y

def load_model(weights, device):
    if sha256(weights) != SHA:
        raise ValueError("This is not the verified V5 checkpoint. Use the original downloaded V5 file.")
    model = models.convnext_tiny(weights=None)
    model.classifier[2] = nn.Linear(768,38)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True),strict=True)
    return model.to(device).eval().requires_grad_(False)

def feature(model, x):
    return model.classifier[1](model.classifier[0](model.avgpool(model.features(x))))

@torch.no_grad()
def extract(model, rows, device, use_flip=False):
    loader = DataLoader(ManifestImages(rows), batch_size=BATCH, shuffle=False, num_workers=0,
                        pin_memory=device.type=="cuda")
    feats, flips, labels, probs = [], [], [], []
    for x, y in tqdm(loader,desc="Validation features" if use_flip else "Training features"):
        x = x.to(device,non_blocking=True)
        f = feature(model,x)
        feats.append(f.cpu())
        labels.append(y)
        if use_flip:
            g = feature(model,x.flip([3]))
            flips.append(g.cpu())
            p = (model.classifier[2](f).softmax(1)+model.classifier[2](g).softmax(1))/2
            probs.append(p.cpu())
    return torch.cat(feats), torch.cat(labels), (torch.cat(flips) if flips else None), (torch.cat(probs) if probs else None)

def crop_head(n_crops):
    return nn.Sequential(nn.Linear(768,256), nn.GELU(), nn.Dropout(.20), nn.Linear(256,n_crops))

def crop_scores(head, f, g):
    head.eval()
    with torch.no_grad():
        return (head(f).softmax(1) + head(g).softmax(1))/2

def metrics(p, y):
    pred = p.argmax(1)
    # Macro-F1 over labels present in the validation ground truth.
    n=p.shape[1]
    cm=torch.bincount(y*n+pred,minlength=n*n).reshape(n,n).float()
    support=cm.sum(1)
    f1=2*cm.diag()/(support+cm.sum(0)).clamp_min(1)
    return {"accuracy":float((pred==y).float().mean()),
            "macro_f1":float(f1[support>0].mean())}

def mixture(p, head_probs, groups, alpha):
    crop_mass = torch.zeros(len(p),head_probs.shape[1],dtype=p.dtype)
    crop_mass.scatter_add_(1,groups.expand(len(p),-1),p)
    conditional = p / crop_mass[:,groups].clamp_min(1e-12)
    if alpha == 0:
        return p
    new_mass = (1-alpha)*crop_mass + alpha*head_probs
    scores = conditional * new_mass[:,groups]
    return scores / scores.sum(1,keepdim=True)

def main():
    if not torch.cuda.is_available():
        print("GPU unavailable. Stop here; choose a GPU runtime before starting feature extraction.")
        return
    if not (ROOT/"split_manifest.csv").exists():
        print("V4 data manifest is missing. Restore the V4 dataset setup before continuing.")
        return
    if not WEIGHTS.is_file():
        print("Upload the original best_convnext_leafsignal_v5.pth into /content and rerun.")
        return
    labels, rows = read_splits(ROOT)
    print("Training images:",len(rows["train"]), "Validation images:",len(rows["validation"]))
    print("No test images will be used for V6 training or model selection.")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")
    crops = sorted({l.split("___",1)[0] for l in labels})
    groups = torch.tensor([crops.index(l.split("___",1)[0]) for l in labels],dtype=torch.long)
    model = load_model(WEIGHTS,device)
    train_f, train_y, _, _ = extract(model,rows["train"],device)
    val_f, val_y, val_flip, val_p = extract(model,rows["validation"],device,True)
    # New head only. No gradient goes through the original V5 model.
    del model
    torch.cuda.empty_cache()
    train_crop = groups[train_y]
    val_crop = groups[val_y]
    head = crop_head(len(crops)).to(device)
    train_loader = DataLoader(TensorDataset(train_f,train_crop),batch_size=128,shuffle=True)
    optim = torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    best_key=(-1.,-1.)
    best=None
    history=[]
    for ep in range(EPOCHS):
        head.train()
        for f,y in train_loader:
            optim.zero_grad(set_to_none=True)
            loss = loss_fn(head(f.to(device)),y.to(device))
            loss.backward()
            optim.step()
        score = crop_scores(head,val_f.to(device),val_flip.to(device)).cpu()
        m = metrics(score,val_crop)
        history.append({"epoch":ep+1,**m})
        print(f"Crop head epoch {ep+1}/{EPOCHS}: validation accuracy {m['accuracy']*100:.2f}% | macro-F1 {m['macro_f1']*100:.2f}%")
        key=(m["accuracy"],m["macro_f1"])
        if key>best_key:
            best_key=key
            best={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(best)
    hp=crop_scores(head,val_f.to(device),val_flip.to(device)).cpu()
    base_crop=torch.zeros(len(val_p),len(crops))
    base_crop.scatter_add_(1,groups.expand(len(val_p),-1),val_p)
    # Predefined comparison grid, including unchanged V5. No hard crop gate and
    # no use of externally supplied actual crop; all predictions are automatic.
    candidates=[]
    for alpha in [0.,.25,.50,.75,1.]:
        p=mixture(val_p,hp,groups,alpha)
        m=metrics(p,val_y)
        candidates.append({"alpha":alpha,"method":"V5 baseline" if alpha==0 else f"V6 crop fusion {alpha:.2f}",**m})
    selected=max(candidates,key=lambda r:(r["accuracy"],r["macro_f1"],-r["alpha"]))
    baseline=candidates[0]
    print("\nVALIDATION COMPARISON (automatic 38 classes)")
    for r in candidates:
        print(f"{r['method']}: accuracy {r['accuracy']*100:.2f}% | macro-F1 {r['macro_f1']*100:.2f}%")
    print("V5 crop marginal accuracy:",round(metrics(base_crop,val_crop)["accuracy"]*100,2),"%")
    print("New crop head accuracy:",round(metrics(hp,val_crop)["accuracy"]*100,2),"%")
    print("Selected method:",selected["method"])
    # Alpha and model checkpoint are frozen here, before any test evaluation.
    summary={"model":"V6 frozen V5 feature crop head","v5_checkpoint_sha256":SHA,
             "manifest_sha256":sha256(ROOT/"split_manifest.csv"),"labels":labels,"crops":crops,
             "training_images":len(train_y),"validation_images":len(val_y),"epochs":history,
             "baseline_crop_metrics":metrics(base_crop,val_crop),"new_crop_metrics":metrics(hp,val_crop),
             "candidates":candidates,"selected":selected,
             "improved_accuracy":selected["accuracy"]>baseline["accuracy"],
             "selection_rule":"highest validation 38-label accuracy, then macro-F1, then smaller alpha",
             "test_status":"not evaluated; V1 test was previously reused and is not independent"}
    OUT.mkdir(exist_ok=True)
    torch.save(best,OUT/"v6_crop_head.pth")
    (OUT/"v6_validation_results.json").write_text(json.dumps(summary,indent=2))
    archive=Path("/content/LeafSignal_V6_Crop_Results.zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for filename in ["v6_crop_head.pth","v6_validation_results.json"]:
            z.write(OUT/filename,arcname=filename)
    print("Saved:",archive)
    if selected["alpha"]==0:
        print("V5 remains the selected model; do not replace it with V6.")
    elif not summary["improved_accuracy"]:
        print("No improvement in validation accuracy (macro-F1 tie-break only).")
    else:
        print("V6 improved validation accuracy; further test evaluation required.")
    from google.colab import files
    files.download(str(archive))

if __name__ == "__main__":
    main()
