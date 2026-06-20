import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

class OralDiseaseClassifier:
    def __init__(self, model_name="ganeshhgupta/tooth-agenesis-model"):
        self.model_name = model_name
        try:
            self.processor = AutoImageProcessor.from_pretrained(model_name)
            self.model = AutoModelForImageClassification.from_pretrained(model_name)
            self.id2label = self.model.config.id2label
        except Exception as e:
            raise RuntimeError(f"Failed to load model {model_name}: {e}")

    def predict(self, image, top_k=3, temperature=1.5):
        """
        Runs inference on a PIL.Image and returns Top-K predictions.
        Temperature scaling helps calibrate confidence scores.
        """
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits / temperature
            
        # DEBUG: Log raw logits structure
        # print(f"DEBUG: Logits type: {type(logits)}")
        # print(f"DEBUG: Logits shape: {logits.shape}")

        probs = torch.nn.functional.softmax(logits, dim=-1)[0]
        
        # Get top-k scores and indices
        top_probs, top_indices = torch.topk(probs, top_k)
        
        results = []
        for i in range(top_k):
            disease = self.id2label[top_indices[i].item()]
            confidence = top_probs[i].item()
            results.append({
                "disease": disease,
                "confidence": confidence
            })
            
        # print(f"DEBUG: Final results: {results}")
        return results
