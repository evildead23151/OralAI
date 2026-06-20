import streamlit as st
from PIL import Image
from inference.predictor import Predictor
from inference.normalize import normalize_prediction
from utils.risk_scoring import calculate_risk, get_recommendation, get_explanation
from utils.reviewer import OralHealthReviewer
import requests
import io

def format_confidence(score):
    """Safely formats confidence score for display."""
    if score is None:
        return "N/A"
    try:
        return f"{float(score):.2%}"
    except (ValueError, TypeError):
        return "N/A"

# Page Config
st.set_page_config(page_title="AI Oral Disease Detection System", layout="wide")

# Custom CSS for Healthcare Theme
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #007bff; color: white; }
    .result-card { padding: 20px; border-radius: 10px; background-color: white; border: 1px solid #dee2e6; margin-bottom: 20px; }
    .confidence-meter { height: 10px; background-color: #e9ecef; border-radius: 5px; margin: 10px 0; overflow: hidden; }
    .confidence-value { height: 100%; background-color: #28a745; transition: width 0.5s; }
</style>
""", unsafe_allow_html=True)

# Initialize Predictor
@st.cache_resource
def load_predictor():
    return Predictor()

try:
    predictor = load_predictor()
except Exception as e:
    st.error(f"Error loading AI model: {e}")
    st.stop()

# ============================================
# UNIFIED ANALYSIS FUNCTION
# ============================================
def execute_analysis(image, predictor_instance, debug_mode):
    """
    Single inference + display function used by BOTH upload and sample-case flows.
    Ensures NO raw model output is accessed directly in the UI.
    """
    try:
        # 1. Run raw inference
        raw_output = predictor_instance.run_inference(image)

        # 2. MANDATORY Normalization
        normalized_output = normalize_prediction(raw_output)

        # 3. Debugging (If enabled)
        if debug_mode:
            with st.expander("🛠️ Debug Information", expanded=True):
                st.write("**Raw Output Type:**", type(raw_output))
                st.write("**Raw Output:**", raw_output)
                st.write("**Normalized Output:**", normalized_output)

        # 4. Data Validation
        if not normalized_output.get("predictions"):
            st.error("Unable to interpret model output format.")
            return

        # 5. Extract UI Data
        primary_label = normalized_output["primary_label"]
        primary_score = normalized_output["primary_score"]
        
        # 6. Scoring Logic
        risk = calculate_risk(primary_label, primary_score)
        explanation = get_explanation(primary_label, primary_score)
        recommendation = get_recommendation(primary_label, risk, primary_score)
        
        # Color mapping
        risk_color = "#dc3545" if risk == "High" else "#ffc107" if risk == "Medium" else "#28a745"
        
        # 7. Result Card Rendering
        st.subheader("Analysis Results")
        conf_text = format_confidence(primary_score)
        st.markdown(f"""
        <div class="result-card" style="border-left: 5px solid {risk_color};">
            <h3 style="margin-top:0;">Predicted Condition: {primary_label}</h3>
            <p><strong>Confidence:</strong> {conf_text}</p>
            <div class="confidence-meter">
                <div class="confidence-value" style="width: {(primary_score or 0)*100}%; background-color: {risk_color};"></div>
            </div>
            <p><strong>Risk Level:</strong> <span style="color: {risk_color}; font-weight: bold;">{risk}</span></p>
        </div>
        """, unsafe_allow_html=True)

        
        st.info(f"**Explanation:** {explanation}")
        st.warning(f"**Recommendation:** {recommendation}")
        st.markdown("<p style='font-size:0.8em; color:gray;'>*This is an AI-powered screening result, not a clinical diagnosis. Always consult a dental professional.*</p>", unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Analysis Failure: {e}")
        if debug_mode:
            st.exception(e)

# ============================================
# HEADER
# ============================================
st.title("🦷 OralAI")
st.subheader("AI-Assisted Oral Health Screening")
st.write("AI-assisted oral health screening designed to help identify potential dental conditions for further evaluation.")
st.write("Upload an oral image to receive an automated screening assessment and recommendations for further evaluation.")

# ============================================
# SIDEBAR
# ============================================
st.sidebar.title("Operational Settings")
st.sidebar.info("Designed for clinical screening use cases.")

# HIDDEN DEBUG TOGGLE (Only accessible by scrolling or specific team knowledge)
with st.sidebar.expander("System Controls", expanded=False):
    show_debug = st.checkbox("System Monitoring Logs", value=False)

st.sidebar.markdown("---")
st.sidebar.title("Reference Cases")

demo_cases = {
    "Healthy": "https://yourcommunitydental.com/wp-content/uploads/2019/08/Understanding-the-Importance-of-Healthy-Gums_ARTWORK-1.jpg",
    "Dental Caries": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4c/Dental_caries_S02.JPG/330px-Dental_caries_S02.JPG",
    "Mouth Ulcer": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8a/Mouth_ulcer_small.jpg/330px-Mouth_ulcer_small.jpg",
    "Gingivitis": "https://www.colgate.com/content/dam/cp-sites/oral-care/oral-care-center/en-us/general/gingivitis-causes-symptoms-treatment.jpg"
}

demo_selection = st.sidebar.selectbox("Select Reference Standard", ["None"] + list(demo_cases.keys()))

# ============================================
# MAIN CONTENT
# ============================================
col1, col2 = st.columns([1, 1])

image_to_analyze = None

with col1:
    st.subheader("1. Clinical Data Capture")
    uploaded_file = st.file_uploader("Capture or upload oral image", type=["jpg", "jpeg", "png"])
    
    if demo_selection != "None":
        st.info(f"**Reference Standard:** {demo_selection}")
        try:
            image_to_analyze = Image.open(requests.get(demo_cases[demo_selection], stream=True).raw).convert("RGB")
        except Exception as e:
            st.error(f"Failed to load reference image: {e}")
    elif uploaded_file is not None:
        image_to_analyze = Image.open(uploaded_file).convert("RGB")
        
    if image_to_analyze:
        st.image(image_to_analyze, caption="Patient Imagery", use_container_width=True)
        analyze_btn = st.button("Initiate Screening Analysis")

with col2:
    st.subheader("2. Automated Assessment")
    if image_to_analyze and (st.session_state.get('analyze_clicked', False) or (locals().get('analyze_btn') and analyze_btn)):
        st.session_state.analyze_clicked = True
        with st.spinner("Processing automated assessment..."):
            execute_analysis(image_to_analyze, predictor, show_debug)
    else:
        st.info("Input patient imagery and initiate screening to generate assessment.")

# State Management
current_input = (uploaded_file.name if uploaded_file else None) or demo_selection
if 'last_input' not in st.session_state or st.session_state.last_input != current_input:
    st.session_state.analyze_clicked = False
    st.session_state.last_input = current_input
