import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import requests
import json
import os

def validate_model(model_name, sample_urls):
    print(f"--- Validating Model: {model_name} ---")
    
    try:
        # Load processor and model
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModelForImageClassification.from_pretrained(model_name)
        
        # Get labels
        id2label = model.config.id2label
        print(f"Classes: {id2label}")
        
        results = []
        for i, url in enumerate(sample_urls):
            print(f"Testing image {i+1}...")
            image = Image.open(requests.get(url, stream=True).raw).convert("RGB")
            
            inputs = processor(images=image, return_tensors="pt")
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                
            predicted_class_idx = logits.argmax(-1).item()
            confidence = torch.nn.functional.softmax(logits, dim=-1)[0][predicted_class_idx].item()
            
            prediction = id2label[predicted_class_idx]
            print(f"  Prediction: {prediction} ({confidence:.2%})")
            
            results.append({
                "url": url,
                "prediction": prediction,
                "confidence": confidence
            })
            
        return id2label, results

    except Exception as e:
        print(f"Error during validation: {e}")
        return None, None

if __name__ == "__main__":
    MODEL_ID = "ganeshhgupta/tooth-agenesis-model"
    # 3 random oral images (Caries, Ulcer, Healthy-ish from internet)
    SAMPLE_IMAGES = [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4c/Dental_caries_S02.JPG/330px-Dental_caries_S02.JPG", # Caries
        "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8a/Mouth_ulcer_small.jpg/330px-Mouth_ulcer_small.jpg", # Ulcer
        "https://yourcommunitydental.com/wp-content/uploads/2019/08/Understanding-the-Importance-of-Healthy-Gums_ARTWORK-1.jpg" # Healthy
    ]
    
    validate_model(MODEL_ID, SAMPLE_IMAGES)
