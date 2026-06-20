def calculate_risk(disease, confidence):
    """
    Computes screening severity based on confidence and specific disease overrides.
    
    Thresholds:
    >= 0.90 -> High
    >= 0.70 -> Medium
    < 0.70 -> Low
    """
    # 1. Base logic from confidence
    if confidence >= 0.90:
        base_risk = "High"
    elif confidence >= 0.70:
        base_risk = "Medium"
    else:
        base_risk = "Low"
        
    # 2. Disease-based overrides (Clinical severity)
    high_impact_diseases = ["Mouth Ulcer", "Periodontitis", "Oral Cancer"]
    medium_impact_diseases = ["Gingivitis", "Caries", "Calculus"]
    
    if disease in high_impact_diseases:
        # High impact diseases are at least Medium risk regardless of confidence
        if base_risk == "Low":
            return "Medium"
        return base_risk
    
    if disease == "Healthy":
        return "Low"
        
    return base_risk

def get_recommendation(disease, risk_level, confidence):
    """
    Returns a concise, honest medical screening recommendation.
    """
    if disease == "Healthy" and confidence > 0.8:
        return "Maintain your regular oral hygiene routine and schedule standard bi-annual dental checkups."
        
    if risk_level == "High":
        return f"The model detected patterns strongly consistent with {disease}. Seek a professional dental evaluation for confirmation."
    elif risk_level == "Medium":
        return f"Potential indicators of {disease} were observed. Consider scheduling a checkup if symptoms persist or worsen."
    else:
        return f"Minor characteristics of {disease} were noted. Maintain hygiene and monitor the area during your next routine dental visit."

def get_explanation(disease, confidence):
    """
    Generates a safe clinical explanation.
    """
    strength = "strong" if confidence > 0.8 else "moderate" if confidence > 0.5 else "weak"
    return f"The model detected {strength} visual patterns consistent with **{disease}**. This is a screening result, not a medical diagnosis."
