"""V7 experiment: independent ImageNet-pretrained EfficientNet-B0 crop classifier.
Train on the unchanged V4 training manifest, select only on its validation split.
Does not modify V5 or V6, and does not evaluate any test images.
Requires LeafSignal_V6_Crop_Training.py from the preceding Colab experiment.
"""
import random, json, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, **kwargs): return x
import LeafSignal_V6_Crop_Training as v6

OUT = Path("/content/LeafSignal_V7")
EPOCHS = 4
BATCH = 32
SEED = 42
IMAGENET_MEAN = [.485,.456,.406]
IMAGENET_STD = [.229,.224,.225]

class CropDataset(Dataset):
    def __init__(self, rows, groups, train=False):
        self.rows = rows
        self.groups = groups
        aug = [transforms.RandomHorizontalFlip(),transforms.ColorJitter(
            brightness=.15,contrast=.15,saturation=.12,hue=.02)] if train else []
        self.transform = transforms.Compose([
            transforms.Resize((224,224), interpolation=transforms.InterpolationMode.BILINEAR),
            *aug, transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN,IMAGENET_STD)
        ])
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        path, disease = self.rows[i]
        with Image.open(path) as image:
            x=self.transform(image.convert("RGB"))
        return x,int(self.groups[disease])

def build_crop_model(num_crops, pretrained=True):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features,num_crops)
    return model

@torch.no_grad()
def crop_predict(model, rows, groups, device):
    model.eval()
    loader=DataLoader(CropDataset(rows,groups),batch_size=BATCH,shuffle=False,
                      num_workers=0,pin_memory=device.type=="cuda")
    ps,ys=[],[]
    for x,y in loader:
        x=x.to(device,non_blocking=True)
        # Full float inference; average two softmax probability vectors.
        p=(model(x).softmax(1)+model(x.flip([3])).softmax(1))/2
        ps.append(p.cpu())
        ys.append(y)
    return torch.cat(ps),torch.cat(ys)

def main():
    if not torch.cuda.is_available():
        print("GPU unavailable. Stop here and choose a GPU runtime.")
        return
    if not (v6.ROOT/"split_manifest.csv").is_file() or not v6.WEIGHTS.is_file():
        print("Original V4 data / V5 checkpoint missing. Restore your previous runtime files.")
        return
    labels, rows=v6.read_splits(v6.ROOT)
    crops=sorted({s.split("___",1)[0] for s in labels})
    groups=torch.tensor([crops.index(s.split("___",1)[0]) for s in labels])
    assert len(crops)==14
    device=torch.device("cuda")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    OUT.mkdir(exist_ok=True)
    print("Training:",len(rows["train"]), "Validation:",len(rows["validation"]), "Crops:",len(crops))
    print("No test images will be used in this experiment.")
    train=DataLoader(CropDataset(rows["train"],groups,True),batch_size=BATCH,shuffle=True,
                     num_workers=0,pin_memory=True)
    crop_model=build_crop_model(len(crops)).to(device)
    criterion=nn.CrossEntropyLoss()
    optim=torch.optim.AdamW([
        {"params":crop_model.features.parameters(),"lr":8e-5},
        {"params":crop_model.classifier.parameters(),"lr":5e-4}],weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda")
    best_key=(-1.,-1.)
    best=None
    hist=[]
    for epoch in range(EPOCHS):
        # Epoch 1: warm up the new crop classifier. Then tune the feature backbone.
        crop_model.features.requires_grad_(epoch>0)
        crop_model.train()
        if epoch==0: crop_model.features.eval()
        running, correct, count=0.,0,0
        for x,y in tqdm(train,desc=f"V7 crop training {epoch+1}/{EPOCHS}"):
            x=x.to(device,non_blocking=True)
            y=y.to(device,non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                logits=crop_model(x)
                loss=criterion(logits,y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            n=len(y)
            running+=float(loss.detach())*n
            correct+=int((logits.argmax(1)==y).sum())
            count+=n
        p,truth=crop_predict(crop_model,rows["validation"],groups,device)
        m=v6.metrics(p,truth)
        hist.append({"epoch":epoch+1,"train_loss":running/count,
                     "train_crop_accuracy":correct/count,**m})
        print(f"Epoch {epoch+1}: crop validation accuracy {m['accuracy']*100:.2f}% | macro-F1 {m['macro_f1']*100:.2f}%")
        key=(m["accuracy"],m["macro_f1"])
        if key>best_key:
            best_key=key
            best={k:v.detach().cpu().clone() for k,v in crop_model.state_dict().items()}
            torch.save(best,OUT/"best_v7_crop_efficientnet_b0.pth")
            print("Best crop checkpoint saved.")
    crop_model.load_state_dict(best,strict=True)
    cp, crop_truth=crop_predict(crop_model,rows["validation"],groups,device)
    del crop_model, optim, scaler
    torch.cuda.empty_cache()
    v5model=v6.load_model(v6.WEIGHTS,device)
    val_f,val_y,val_flip,p=v6.extract(v5model,rows["validation"],device,True)
    assert torch.equal(groups[val_y],crop_truth)
    del v5model
    torch.cuda.empty_cache()
    # All fusion methods use the predicted crop probabilities, never a given crop.
    options=[]
    for alpha in [0.,.25,.50,.75,1.]:
        probs=v6.mixture(p,cp,groups,alpha)
        options.append({"alpha":alpha,"method":"V5 baseline" if alpha==0 else f"V7 crop fusion {alpha:.2f}",**v6.metrics(probs,val_y)})
    # If the V6 artifacts are still present, include its frozen validation rule
    # as a comparator; do not adjust V6 based on any test result.
    v6root=Path("/content/LeafSignal_V6")
    previous=None
    if (v6root/"v6_validation_results.json").is_file() and (v6root/"v6_crop_head.pth").is_file():
        s=json.loads((v6root/"v6_validation_results.json").read_text())
        if s["labels"]==labels and s["crops"]==crops and s["manifest_sha256"]==v6.sha256(v6.ROOT/"split_manifest.csv"):
            head=v6.crop_head(len(crops)).to(device)
            head.load_state_dict(torch.load(v6root/"v6_crop_head.pth",map_location=device,weights_only=True))
            hp=v6.crop_scores(head,val_f.to(device),val_flip.to(device)).cpu()
            previous={"alpha":s["selected"]["alpha"],"method":"V6 previously selected",**v6.metrics(v6.mixture(p,hp,groups,s["selected"]["alpha"]),val_y)}
    compare=options+([previous] if previous is not None else [])
    selected=max(compare,key=lambda r:(r["accuracy"],r["macro_f1"],-r["alpha"]))
    print("\nAUTOMATIC DISEASE VALIDATION COMPARISON")
    for r in compare:
        print(f"{r['method']}: accuracy {r['accuracy']*100:.2f}% | macro-F1 {r['macro_f1']*100:.2f}%")
    print("Separate V7 crop accuracy:",round(v6.metrics(cp,crop_truth)["accuracy"]*100,2),"%")
    print("Selected validation method:",selected["method"])
    summary={"architecture":"efficientnet_b0","crop_image_size":[224,224],"crop_tta":"mean original and horizontal flip softmax",
             "v5_checkpoint_sha256":v6.SHA,"crop_checkpoint_sha256":v6.sha256(OUT/"best_v7_crop_efficientnet_b0.pth"),
             "manifest_sha256":v6.sha256(v6.ROOT/"split_manifest.csv"),"labels":labels,"crops":crops,
             "train_count":len(rows["train"]),"validation_count":len(rows["validation"]),"crop_history":hist,
             "crop_metrics":v6.metrics(cp,crop_truth),"candidates":compare,"selected":selected,
             "selection_rule":"maximum validation disease accuracy, then macro-F1, then smaller alpha",
             "test_status":"No test evaluation; previous PlantWild test reused; fresh independent test still needed.",
             "acceptance_threshold":"Not fitted for V7; V5 threshold cannot be assumed to transfer."}
    (OUT/"v7_validation_results.json").write_text(json.dumps(summary,indent=2))
    archive=Path("/content/LeafSignal_V7_Crop_Results.zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for name in ["best_v7_crop_efficientnet_b0.pth","v7_validation_results.json"]:
            z.write(OUT/name,arcname=name)
    print("Saved:",archive)
    if selected["method"].startswith("V7"):
        print("V7 selected on validation only; further evaluation required.")
    else:
        print("V7 was not selected. Preserve existing deployment.")
    from google.colab import files
    files.download(str(archive))

if __name__=="__main__":
    main()
