"""CPU inference for the validation-selected V8 three-model ensemble."""
from pathlib import Path
import json
import hashlib
import time
import warnings
from io import BytesIO
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000

class InputError(ValueError):
    pass

class ModelUnavailable(RuntimeError):
    pass

def decode_image(data, filename):
    if not data:
        raise InputError("Choose a non-empty leaf image first.")
    if len(data) > MAX_BYTES:
        raise InputError("The image exceeds the 8 MB upload limit.")
    if Path(filename or "").suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise InputError("Unsupported file type. Choose a JPG, JPEG or PNG image.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise InputError("The file contents are not JPEG or PNG.")
                if image.width * image.height > MAX_PIXELS:
                    raise InputError("The image is too large. Use a smaller photo.")
                image.load()
                return image.convert("RGB")
    except InputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InputError("The file could not be read as a valid image.") from exc

class Predictor:
    def __init__(self, artifacts=ARTIFACTS):
        import torch
        from torchvision import models, transforms
        self.torch = torch
        artifacts = Path(artifacts)
        self.config = c = json.loads((artifacts / "config.json").read_text())
        self.labels = json.loads((artifacts / "labels.json").read_text())
        self.crops = c["crops"]
        if (c["model_version"] != "V8" or len(self.labels) != 38 or len(set(self.labels)) != 38
            or self.crops != sorted({label.split("___", 1)[0] for label in self.labels})
            or c["image_size"] != [288, 288] or c["efficientnet_image_size"] != [224, 224]
            or c["crop_weight"] != 0.25 or c["disease_weight"] != 0.25
            or c["auto_confidence_threshold"] is not None or c["color_mode"] != "RGB"
            or c["resize_interpolation"] != "bilinear"
            or c["tta"] != "mean_of_original_and_horizontal_flip_softmax"
            or c["mean"] != [0.485, 0.456, 0.406] or c["std"] != [0.229, 0.224, 0.225]):
            raise ValueError("Invalid V8 configuration.")
        self.groups = torch.tensor([self.crops.index(s.split("___",1)[0]) for s in self.labels])
        self.model = models.convnext_tiny(weights=None)
        self.model.classifier[2] = torch.nn.Linear(self.model.classifier[2].in_features, 38)
        self.crop_model = models.efficientnet_b0(weights=None)
        self.crop_model.classifier[1] = torch.nn.Linear(self.crop_model.classifier[1].in_features, 14)
        self.disease_model = models.efficientnet_b0(weights=None)
        self.disease_model.classifier[1] = torch.nn.Linear(self.disease_model.classifier[1].in_features, 38)
        for model, prefix in ((self.model,""),(self.crop_model,"crop_"),(self.disease_model,"disease_")):
            p = artifacts / c[prefix+"checkpoint"]
            if hashlib.sha256(p.read_bytes()).hexdigest() != c[prefix+"checkpoint_sha256"]:
                raise ValueError("Checkpoint SHA-256 mismatch: "+p.name)
            model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
            model.eval()
        def transform(size):
            return transforms.Compose([transforms.Resize(tuple(size), interpolation=transforms.InterpolationMode.BILINEAR),
                                       transforms.ToTensor(),transforms.Normalize(c["mean"],c["std"])])
        self.transform = transform(c["image_size"])
        self.efficientnet_transform = transform(c["efficientnet_image_size"])

    def tta(self, model, tensor):
        a,b = model(tensor),model(tensor.flip([3]))
        if not bool(self.torch.isfinite(a).all() and self.torch.isfinite(b).all()):
            raise ModelUnavailable("The model returned non-finite scores.")
        return (a.softmax(1)+b.softmax(1))/2

    def predict(self, image, crop=None):
        if crop is not None and crop not in self.crops:
            raise InputError("Select a supported crop or Auto Detect.")
        torch = self.torch
        allowed_indices = [i for i,label in enumerate(self.labels) if crop is None or label.split("___",1)[0]==crop]
        start = time.perf_counter()
        with torch.inference_mode():
            x = self.transform(image).unsqueeze(0)
            y = self.efficientnet_transform(image).unsqueeze(0)
            p = self.tta(self.model,x)
            head = self.tta(self.crop_model,y)
            disease = self.tta(self.disease_model,y)
            mass = torch.zeros(len(p),head.shape[1])
            mass.scatter_add_(1,self.groups.expand(len(p),-1),p)
            conditional = p / mass[:,self.groups].clamp_min(1e-12)
            a = self.config["crop_weight"]
            mixed = conditional * ((1-a)*mass+a*head)[:,self.groups]
            v7 = mixed / mixed.sum(1,keepdim=True)
            b = self.config["disease_weight"]
            auto = ((1-b)*v7+b*disease)[0]
            auto_top = int(auto.argmax())
            scores = auto.clone()
            if crop is not None:
                mask = torch.zeros_like(scores,dtype=torch.bool)
                mask[allowed_indices] = True
                scores[~mask] = 0
                if not bool(scores.sum()>0):
                    raise ModelUnavailable("The selected crop has no finite probability mass.")
                scores /= scores.sum()
            probs = scores.tolist()
        elapsed = (time.perf_counter()-start)*1000
        indices = sorted(allowed_indices,key=lambda i:probs[i],reverse=True)
        top,count = indices[0],len(indices)
        identity = {key:self.config[key] for key in ("model_version","checkpoint_sha256","crop_checkpoint_sha256","disease_checkpoint_sha256","crop_weight","disease_weight")}
        return {**identity,"accepted":None,"decision":"automatic_candidate" if crop is None else ("selected_crop" if count>1 else "limited_class"),"threshold":None,
                "prediction":self.labels[top],"confidence":probs[top],"confidence_meaningful":count>1,
                "top3":[{"label":self.labels[i],"probability":probs[i]} for i in indices[:3]],
                "probabilities":dict(zip(self.labels,probs)),"cpu_ms":elapsed,
                "mode":"selected_crop" if crop is not None else "auto","selected_crop":crop,"candidate_count":count,
                "unrestricted_prediction":self.labels[auto_top],"unrestricted_confidence":float(auto[auto_top])}
