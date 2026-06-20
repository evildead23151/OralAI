from models.disease_classifier import OralDiseaseClassifier
from PIL import Image
import io

class Predictor:
    def __init__(self):
        self.classifier = OralDiseaseClassifier()

    def run_inference(self, image_data):
        """
        Takes image data (bytes or PIL Image), runs preprocessing and inference.
        """
        if isinstance(image_data, bytes):
            image = Image.open(io.BytesIO(image_data)).convert("RGB")
        elif isinstance(image_data, Image.Image):
            image = image_data.convert("RGB")
        else:
            raise ValueError("Unsupported image data format.")

        # Inference
        results = self.classifier.predict(image)
        
        print(f"DEBUG: Inference Result Type: {type(results)}")
        print(f"DEBUG: Inference Result: {results}")

        if results is None:
            raise RuntimeError("Inference returned None.")
        
        if not isinstance(results, (list, dict)):
            raise TypeError(f"Unexpected inference result type: {type(results)}")

        return results
