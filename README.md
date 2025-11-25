# Meter Image Validation Workflow (LangGraph)

## Overview
This project provides a modular workflow for validating meter images using Ollama LLMs, storing results in FAISS, and orchestrating the process with LangGraph. The workflow includes model selection, parallel validation, self-reflection, pydantic validation, and final verdicts.

## Features
- Interactive model selection (default: `qwen3-vl:latest`)
- Loads meter images and extracts metadata from filenames
- Validates images using the selected Ollama vision model
- Parallel image validation with progress cues
- Generates text embeddings for each image using Ollama's `nomic-embed-text` model (used only for embedding, not selectable)
- Stores embeddings in a FAISS vector index
- Self-reflection node re-evaluates flagged images using predefined rules
- Pydantic validation for schema correctness
- Polish node prints the final verdict for each image and a concise summary reason
- Final results node summarizes all workflow outputs and validation results

## Workflow Structure
```
START → select_model → load_images → orchestrate_images → embed_and_store → self_reflection → pydantic_validation → final_results
```

## Requirements
- Python 3.11+
- Ollama installed and running locally: https://ollama.com/download
- Required Ollama models pulled locally:
  ```powershell
  ollama pull qwen3-vl:latest
  ollama pull llava:latest
  ollama pull nomic-embed-text:latest
  ```
- See `requirements.txt` for Python dependencies

## Usage
1. Activate your virtual environment:
   ```powershell
   .\.venv\Scripts\Activate
   ```
2. Run the workflow:
   ```powershell
   python meter_workflow_langgraph.py
   ```
3. Select the Ollama model and enter the full path to your meter images directory when prompted.

## Output
- Prints progress and LLM responses for each image during validation
- Stores FAISS index as `meter_image_results.index`
- Prints a final verdict for each image and a concise summary reason
- Summarizes all results at the end

## Troubleshooting
- Ensure Ollama is running and models are available
- Use Python 3.11 for best compatibility
- If you see dependency conflicts, update `requirements.txt` as needed

---
For questions or improvements, open an issue or contact the maintainer.
