import streamlit as st
import os
import requests
import sys
sys.path.append(os.path.dirname(__file__))
from meter_workflow_langgraph import run_workflow

# --- Configurable connection strings ---
OLLAMA_API_URL = st.secrets["OLLAMA_API_URL"] if "OLLAMA_API_URL" in st.secrets else "http://localhost:11434/api"
FAISS_INDEX_PATH = st.secrets["FAISS_INDEX_PATH"] if "FAISS_INDEX_PATH" in st.secrets else "meter_image_results.index"

st.title("Meter Image Validation Frontend")

# Model selection (static, frontend only)
model_options = ["qwen3-vl:latest", "llava:latest", "llama3.2-vision:latest"]
selected_model = st.selectbox("Select Ollama Model", model_options)

# Directory selection
image_dir = st.text_input("Enter path to meter images directory", value="./meter_images")

# Image upload (optional)
uploaded_files = st.file_uploader("Upload meter images", type=["png", "jpg", "jpeg"], accept_multiple_files=True)

progress_placeholder = st.empty()
result_placeholder = st.empty()

# Run validation button
if st.button("Run Validation"):
    progress_placeholder.info("[Thought] Starting workflow...")
    # Prepare initial state for workflow
    state = {
        "model_name": selected_model,
        "image_dir": image_dir
    }
    # Optionally handle uploaded files (not integrated yet)
    # Run backend workflow and capture output
    try:
        result = run_workflow()
        # Show step-by-step thoughts and cues
        if "validated" in result:
            for idx, img in enumerate(result["validated"], 1):
                progress_placeholder.info(f"Image {idx}: {img['image']} | Flag: {img['flag']} | LLM Response: {img['llm_response']}")
        if "final_verdict" in result:
            result_placeholder.success(f"Final Verdict: {result['final_verdict']['summary']}")
            for detail in result['final_verdict']['details']:
                result_placeholder.write(f"{detail['image']}: {detail['flag']} | {detail['llm_response']}")
        else:
            result_placeholder.write(result)
    except Exception as e:
        result_placeholder.error(f"Workflow error: {e}")

# --- Instructions for secrets.toml ---
st.sidebar.header("Backend Connection Strings")
st.sidebar.markdown("Add your connection strings to .streamlit/secrets.toml like this:")
st.sidebar.code("""
OLLAMA_API_URL = "http://localhost:11434/api"
FAISS_INDEX_PATH = "meter_image_results.index"
""")
