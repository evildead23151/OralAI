def normalize_predictions(raw_output):
    """
    Standardizes any model output into the final app-facing structure:
    {
        "predictions": [{"label": "...", "score": ...}],
        "primary_label": "...",
        "primary_score": ...
    }
    """
    predictions_list = []
    
    if raw_output is None:
        return {"predictions": [], "primary_label": "Unknown", "primary_score": 0.0}

    # Case 1: List of items (Future Top-K)
    if isinstance(raw_output, list):
        for item in raw_output:
            if isinstance(item, dict):
                label = item.get("label") or item.get("disease") or "Unknown"
                score = item.get("score") if item.get("score") is not None else item.get("confidence")
                # Ensure score is float or 0.0
                try: score = float(score) if score is not None else 0.0
                except: score = 0.0
                predictions_list.append({"label": label, "score": score})
            elif isinstance(item, str):
                predictions_list.append({"label": item, "score": 0.0})
                
    # Case 2: Single dictionary (Current Model Output)
    elif isinstance(raw_output, dict):
        label = raw_output.get("label") or raw_output.get("disease") or "Unknown"
        score = raw_output.get("score") if raw_output.get("score") is not None else raw_output.get("confidence")
        try: score = float(score) if score is not None else 0.0
        except: score = 0.0
        predictions_list.append({"label": label, "score": score})
        
    # Case 3: Single string
    elif isinstance(raw_output, str):
        predictions_list.append({"label": raw_output, "score": 0.0})
        
    # Case 4: Fallback
    else:
        predictions_list.append({"label": str(raw_output), "score": 0.0})

    # Sort results by score if multiple
    predictions_list.sort(key=lambda x: x["score"], reverse=True)

    # Final structure
    primary = predictions_list[0] if predictions_list else {"label": "Unknown", "score": 0.0}
    
    return {
        "predictions": predictions_list,
        "primary_label": primary.get("label"),
        "primary_score": primary.get("score")
    }
