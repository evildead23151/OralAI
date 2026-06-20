class OralHealthReviewer:
    """
    Independent clinical audit layer for screening skepticism.
    """
    def __init__(self):
        pass

    def review_case(self, disease, confidence):
        """
        Provides a secondary conservative audit.
        """
        # Simplified, safe clinical audit language
        if confidence > 0.9:
            return {
                "audit_note": "The automated prediction shows high alignment with visible features.",
                "status": "Correlation: High"
            }
        elif confidence > 0.6:
            return {
                "audit_note": "Features are present but may require human verification for definitive assessment.",
                "status": "Correlation: Moderate"
            }
        else:
            return {
                "audit_note": "Visual indicators are ambiguous. Clinical confirmation is strongly recommended.",
                "status": "Correlation: Low"
            }
