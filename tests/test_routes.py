"""Local Flask contract tests; stub is used for route tests only."""
import unittest
from pathlib import Path
from io import BytesIO
import sys
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_app

class Stub:
    def predict(self, image, crop=None):
        single = crop == "Blueberry"
        label = "Blueberry___healthy" if single else "Apple___healthy"
        confidence = 1.0 if single else (0.45 if image.getpixel((0,0)) == (255,0,0) else 0.7)
        return {"prediction": label, "confidence":confidence,
                "accepted": None,
                "decision": "automatic_candidate" if not crop else ("limited_class" if single else "selected_crop"),
                "threshold": None,
                "confidence_meaningful":not single,
                "top3":[{"label":label,"probability":confidence}],
                "probabilities":{label:confidence}, "cpu_ms":1.0,
                "mode":"selected_crop" if crop else "auto", "selected_crop":crop,
                "candidate_count":1 if single else (4 if crop else 38),
                "unrestricted_prediction":"Apple___healthy", "unrestricted_confidence":0.7}

def png(color="green"):
    buffer = BytesIO()
    Image.new("RGB", (12, 12), color).save(buffer, "PNG")
    buffer.seek(0)
    return buffer

class Routes(unittest.TestCase):
    def setUp(self):
        self.client = create_app(predictor=Stub()).test_client()
    def test_home(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Auto Detect", response.data)
        self.assertIn(b"ConvNeXt-Tiny", response.data)
        self.assertIn(b"Strawberry", response.data)
    def test_invalid(self):
        result = self.client.post("/api/predict", data={"image":(BytesIO(b"hello"), "bad.txt")})
        self.assertEqual(result.status_code, 400)
        self.assertIn("error", result.get_json())
    def test_invalid_crop(self):
        response = self.client.post("/api/predict", data={"image":(png(),"sample.png"),"crop":"Not a crop"})
        self.assertEqual(response.status_code, 400)
    def test_result(self):
        result = self.client.post("/predict", data={"image":(png(),"sample.png")})
        self.assertEqual(result.status_code, 200)
        self.assertIn(b"70.00", result.data)
    def test_low_score_is_not_accepted(self):
        response = self.client.post("/predict", data={"image":(png("red"),"sample.png")})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"45.00", response.data)
        self.assertIn(b"no validated rejection threshold", response.data)
        result = self.client.post("/api/predict", data={"image":(png("red"),"sample.png")}).get_json()
        self.assertIsNone(result["accepted"])
        self.assertEqual(result["decision"], "automatic_candidate")
    def test_api_auto(self):
        result = self.client.post("/api/predict", data={"image":(png(),"sample.png")})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.get_json()["mode"], "auto")
    def test_api_selected(self):
        response = self.client.post("/api/predict", data={"image":(png(),"sample.png"),"crop":"Apple"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["selected_crop"], "Apple")
        self.assertEqual(response.get_json()["mode"], "selected_crop")
    def test_single_class(self):
        response = self.client.post("/predict", data={"image":(png(),"sample.png"),"crop":"Blueberry"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"cannot distinguish diseases", response.data)
        self.assertNotIn(b"100.00", response.data)
    def test_missing_checkpoint(self):
        client = create_app(artifact_dir=Path("/nonexistent-leafsignal-artifacts")).test_client()
        response = client.post("/api/predict", data={"image":(png(),"sample.png")})
        self.assertEqual(response.status_code, 503)
        self.assertIn("missing", response.get_json()["error"].lower())

if __name__ == "__main__":
    unittest.main()
