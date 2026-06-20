# AI Oral Disease Detection System 🦷

A production-structured AI MVP for oral disease classification and risk assessment, designed for case competitions.

## Overview
This application uses a Vision Transformer (ViT) model tuned for oral pathology to detect common dental and mucosal conditions from images.

### Supported Classes
- **Caries** (Tooth Decay)
- **Gingivitis** (Gum Inflammation)
- **Calculus** (Tartar Buildup)
- **Mouth Ulcers**
- **Tooth Discoloration**
- **Healthy** (Normal Oral Tissues)

## Project Structure
- `app.py`: Streamlit dashboard and UI.
- `models/`: Hugging Face model wrapper.
- `inference/`: End-to-end predictor logic.
- `utils/`: Risk scoring and recommendations.
- `requirements.txt`: Python dependencies.

## Installation & Launch
```bash
# Install dependencies
pip install -r requirements.txt

# Launch Application
python -m streamlit run app.py
```

## How it Works
1. **Image Preprocessing:** Normalizes and resizes uploaded oral images.
2. **Deep Learning Inference:** Runs vision transformer model for classification.
3. **Risk Scoring:** Calculates risk level based on model confidence.
4. **Dashboard:** Displays results with actionable dental health recommendations.

---
*Disclaimer: This tool is for educational and technical demonstration purposes. It is NOT a substitute for professional medical advice.*
