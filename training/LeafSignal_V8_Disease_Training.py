"""V8: train an independent 38-class disease classifier initialized from V7.
The model uses an auxiliary crop loss, then blends predictions with frozen V5/V7.
All model and ensemble selection is done using the 655-image validation split.
No test images or labels are used in this script. V5/V6/V7 checkpoints are preserved.
"""
import json, random, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, **kwargs): return x
import LeafSignal_V6_Crop_Training as v6
import LeafSignal_V7_Crop_Training as v7

OUT=Path("/content/LeafSignal_V8")
EPOCHS=5
BATCH=32
SEED=42

class DiseaseDataset(v7.CropDataset):
    def __getitem__(self, i):
        x,_=super().__getitem__(i)
        return x,self.rows[i][1]

def build_model(crop_checkpoint, num_crops, num_labels):
    model=v7.build_crop_model(num_crops,pretrained=False)
    model.load_state_dict(torch.load(crop_checkpoint,map_location="cpu",weights_only=True),strict=True)
    model.classifier[1]=nn.Linear(model.classifier[1].in_features,num_labels)
    return model

@torch.no_grad()
def disease_scores(model, rows, groups, device):
    model.eval()
    loader=DataLoader(DiseaseDataset(rows,groups,False),batch_size=BATCH,shuffle=False,
                      num_workers=0,pin_memory=device.type=="cuda")
    probs,truth=[],[]
    for x,y in loader:
        x=x.to(device,non_blocking=True)
        p=(model(x).softmax(1)+model(x.flip([3])).softmax(1))/2
        probs.append(p.cpu())
        truth.append(y)
    return torch.cat(probs),torch.cat(truth)

def joint_loss(logits, y, group_device, class_weights):
    # Disease cross-entropy plus an auxiliary crop-identification objective.
    logits=logits.float()
    disease=F.cross_entropy(logits,y,weight=class_weights)
    probs=logits.softmax(1)
    n_crops=int(group_device.max().item())+1
    crop_probs=torch.zeros(len(y),n_crops,device=logits.device,dtype=logits.dtype)
    crop_probs.scatter_add_(1,group_device.expand(len(y),-1),probs)
    crop=F.nll_loss(crop_probs.clamp_min(1e-8).log(),group_device[y])
    return disease + .25*crop

def main():
    if not torch.cuda.is_available():
        print("GPU unavailable. Use a GPU runtime before training.")
        return
    crop_path=v7.OUT/"best_v7_crop_efficientnet_b0.pth"
    val_path=v7.OUT/"v7_validation_results.json"
    if not crop_path.is_file() or not val_path.is_file():
        print("Restore LeafSignal_V7_Crop_Results.zip into /content/LeafSignal_V7 before running.")
        return
    if not v6.WEIGHTS.is_file() or not (v6.ROOT/"split_manifest.csv").is_file():
        print("Restore the previous V4 dataset manifest and V5 checkpoint before running.")
        return
    labels,rows=v6.read_splits(v6.ROOT)
    crops=sorted({s.split("___",1)[0] for s in labels})
    groups=torch.tensor([crops.index(s.split("___",1)[0]) for s in labels])
    prev=json.loads(val_path.read_text())
    assert prev["labels"]==labels and prev["crops"]==crops
    assert prev["manifest_sha256"]==v6.sha256(v6.ROOT/"split_manifest.csv"), "Dataset manifest differs from V7."
    assert prev["crop_checkpoint_sha256"]==v6.sha256(crop_path), "Incorrect V7 crop checkpoint."
    assert prev["v5_checkpoint_sha256"]==v6.SHA
    assert prev["selected"]["method"].startswith("V7"), "V7 was not previously selected on validation."
    alpha=float(prev["selected"]["alpha"])
    assert alpha in [.25,.5,.75,1.]
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device=torch.device("cuda")
    OUT.mkdir(exist_ok=True)
    print("Training images:",len(rows["train"]),"Validation images:",len(rows["validation"]))
    print("38 disease/healthy labels; 14 crops. No test images used.")
    # Cache the existing validation predictions once.
    old=v6.load_model(v6.WEIGHTS,device)
    _,val_y,_,v5_probs=v6.extract(old,rows["validation"],device,True)
    del old
    torch.cuda.empty_cache()
    oldcrop=v7.build_crop_model(len(crops),pretrained=False).to(device)
    oldcrop.load_state_dict(torch.load(crop_path,map_location=device,weights_only=True),strict=True)
    crop_p,crop_y=v7.crop_predict(oldcrop,rows["validation"],groups,device)
    assert torch.equal(groups[val_y],crop_y)
    del oldcrop
    torch.cuda.empty_cache()
    v7_probs=v6.mixture(v5_probs,crop_p,groups,alpha)
    baseline=v6.metrics(v7_probs,val_y)
    print("V7 validation baseline:",round(100*baseline["accuracy"],2),"%")
    model=build_model(crop_path,len(crops),len(labels)).to(device)
    # Moderate class balancing; all weights derived from training labels only.
    counts=torch.bincount(torch.tensor([y for _,y in rows["train"]]),minlength=len(labels)).float()
    assert (counts>0).all()
    class_weights=(counts.mean()/counts).sqrt()
    class_weights=(class_weights/class_weights.mean()).to(device)
    gd=groups.to(device)
    train=DataLoader(DiseaseDataset(rows["train"],groups,True),batch_size=BATCH,
                     shuffle=True,num_workers=0,pin_memory=True)
    optimizer=torch.optim.AdamW([
        {"params":model.features.parameters(),"lr":8e-5},
        {"params":model.classifier.parameters(),"lr":6e-4}],weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda")
    best=None
    best_key=(-1.,-1.)
    hist=[]
    # Select V8 standalone checkpoint by disease validation accuracy (then macro-F1).
    for ep in range(EPOCHS):
        model.train()
        model.features.requires_grad_(ep>0)
        if ep==0: model.features.eval()
        running,correct,count=0.,0,0
        for x,y in tqdm(train,desc=f"V8 disease training {ep+1}/{EPOCHS}"):
            x=x.to(device,non_blocking=True)
            y=y.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                logits=model(x)
            loss=joint_loss(logits,y,gd,class_weights)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            n=len(y)
            running+=float(loss.detach())*n
            correct+=int((logits.argmax(1)==y).sum())
            count+=n
        p,truth=disease_scores(model,rows["validation"],groups,device)
        assert torch.equal(truth,val_y)
        m=v6.metrics(p,val_y)
        hist.append({"epoch":ep+1,"train_loss":running/count,"train_accuracy":correct/count,**m})
        print(f"Epoch {ep+1}: disease validation accuracy {m['accuracy']*100:.2f}% | macro-F1 {m['macro_f1']*100:.2f}%")
        key=(m["accuracy"],m["macro_f1"])
        if key>best_key:
            best_key=key
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(best,OUT/"best_v8_disease_efficientnet_b0.pth")
            print("Best V8 disease checkpoint saved.")
    model.load_state_dict(best,strict=True)
    newp,truth=disease_scores(model,rows["validation"],groups,device)
    assert torch.equal(truth,val_y)
    # Fixed, small ensemble grid. All 38 probabilities are combined, not
    # ground-truth crop labels and not confidence rejection.
    candidates=[]
    for w in [0.,.25,.5,.75,1.]:
        fused=(1-w)*v7_probs+w*newp
        m=v6.metrics(fused,val_y)
        name="V7 baseline" if w==0 else ("V8 standalone" if w==1 else f"V7 + V8 (V8 weight {w:.2f})")
        candidates.append({"method":name,"v8_weight":w,**m})
    selected=max(candidates,key=lambda r:(r["accuracy"],r["macro_f1"],-r["v8_weight"]))
    print("\nAUTOMATIC DISEASE VALIDATION")
    for r in candidates:
        print(f"{r['method']}: Accuracy {100*r['accuracy']:.2f}% | Macro-F1 {100*r['macro_f1']:.2f}%")
    print("Selected:",selected["method"])
    print("Improvement over V7:",round(100*(selected["accuracy"]-baseline["accuracy"]),2),"percentage points")
    report={"architecture":"efficientnet_b0","image_size":[224,224],
            "tta":"mean original and horizontally flipped softmax",
            "labels":labels,"crops":crops,"manifest_sha256":v6.sha256(v6.ROOT/"split_manifest.csv"),
            "v5_checkpoint_sha256":v6.SHA,"v7_crop_checkpoint_sha256":v6.sha256(crop_path),
            "v7_fusion_alpha":alpha,
            "v8_checkpoint_sha256":v6.sha256(OUT/"best_v8_disease_efficientnet_b0.pth"),
            "train_count":len(rows["train"]),"validation_count":len(rows["validation"]),
            "history":hist,"candidates":candidates,"selected":selected,
            "test_status":"Not evaluated. Independent field test required.",
            "threshold_status":"Not calibrated; all validation predictions are forced top-1."}
    (OUT/"v8_validation_results.json").write_text(json.dumps(report,indent=2))
    archive=Path("/content/LeafSignal_V8_Disease_Results.zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for name in ["best_v8_disease_efficientnet_b0.pth","v8_validation_results.json"]:
            z.write(OUT/name,arcname=name)
    print("Saved:",archive)
    if selected["v8_weight"]==0:
        print("V8 not selected. Preserve the current model.")
    else:
        print("V8 validation candidate selected; independent evaluation is required.")
    from google.colab import files
    files.download(str(archive))

if __name__=="__main__":
    main()
