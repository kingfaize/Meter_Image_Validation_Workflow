from pydantic import BaseModel, ValidationError
from orchestrator_node import orchestrator_node

class ValidatedImage(BaseModel):
    image: str
    reading_value: str
    date: str
    flag: bool
    llm_response: str

def pydantic_validation_node(state):
    print("[Thought] Starting pydantic_validation...")
    validated = state.get("validated", [])
    validation_results = []
    for idx, item in enumerate(validated, 1):
        try:
            validated_item = ValidatedImage(**item)
            validation_results.append({"image": item["image"], "valid": True, "errors": None})
        except ValidationError as e:
            validation_results.append({"image": item.get("image", f"item_{idx}"), "valid": False, "errors": e.errors()})
    state["validation_results"] = validation_results
    print("Pydantic Validation Results:")
    print(validation_results)
    return state
def final_results_node(state):
    print("[Thought] Starting final_results...")
    # Collect all relevant results in a summary dictionary
    summary = {
        "images": state.get("images", []),
        "validated": state.get("validated", []),
        "reflections": state.get("reflections", []),
        "rechecked": state.get("rechecked", []),
        "faiss_index_path": state.get("faiss_index_path", None)
    }
    print("Final Results Summary:")
    print(summary)
    state["final_results"] = summary
    return state
from langgraph.constants import START
"""
LangGraph scaffold for meter image validation and vector storage workflow.
Deprecates the previous monolithic version in image_interpreter.py.
"""

from langgraph.graph import StateGraph
import os
import base64
import requests
import faiss
import numpy as np

def load_images_node(state):
    print("[Thought] Starting load_images...")
    image_dir = state["image_dir"]
    image_files = [fname for fname in os.listdir(image_dir) if fname.lower().endswith((".png", ".jpg", ".jpeg"))]
    results = []
    for fname in image_files:
        parts = fname.split('_')
        reading_value = parts[1] if len(parts) >= 5 else ""
        date_str = f"{parts[2]}.{parts[3]}.{parts[4].split('.')[0]}" if len(parts) >= 5 else ""
        results.append({"image": fname, "reading_value": reading_value, "date": date_str})
    state["images"] = results
    return state

def orchestrator_node(state):
    print("[Thought] Starting orchestrator_node...")
    print(f"[DEBUG] About to call orchestrator_node with state: {state}")
    try:
        image_dir = state["image_dir"]
        model_name = state["model_name"]
        images = state["images"]
        validated = []
        total = len(images)
        print(f"[DEBUG] Images list: {state.get('images')}")
        print(f"[DEBUG] Image directory: {state.get('image_dir')}")
        print(f"[DEBUG] Model name: {state.get('model_name')}")
        for idx, img in enumerate(images, 1):
            image_path = os.path.join(image_dir, img["image"])
            prompt = f"While ignoring leading zeroes, does the image contain the meter reading value '{img['reading_value']}' anywhere in the image without any additional characters? Reply only 'true' or 'false'."
            with open(image_path, "rb") as img_file:
                img_base64 = base64.b64encode(img_file.read()).decode("utf-8")
            payload = {
                "model": model_name,
                "prompt": prompt,
                "images": [img_base64],
                "stream": False
            }
            response = requests.post("http://localhost:11434/api/generate", json=payload)
            if response.status_code == 200:
                llm_response = response.json().get("response", "")
                flag = "true" in llm_response.lower()
            else:
                llm_response = None
                flag = False
            img.update({"flag": flag, "llm_response": llm_response})
            validated.append(img)
        state["validated"] = validated
        print(f"[DEBUG] Orchestrator node returned. Validated: {state.get('validated')}")
    except Exception as e:
        print(f"[ERROR] Exception when calling orchestrator_node: {e}")
    return state

def embedding_faiss_node(state):
    print("[Thought] Starting embed_and_store...")
    docs = [f"Image: {res['image']}; Reading: {res['reading_value']}; Date: {res['date']}; Flag: {res['flag']}; LLM: {res['llm_response']}" for res in state["validated"]]
    embeddings = []
    for doc in docs:
        payload = {"model": "nomic-embed-text", "prompt": doc}
        response = requests.post("http://localhost:11434/api/embeddings", json=payload)
        if response.status_code == 200:
            emb = response.json().get("embedding", [])
            embeddings.append(emb)
        else:
            embeddings.append([0.0]*768)
    embeddings = np.array(embeddings, dtype=np.float32)
    if embeddings.ndim != 2:
        embeddings = embeddings.reshape(len(embeddings), -1)
    print(f"FAISS embeddings shape: {embeddings.shape}, dtype: {embeddings.dtype}")
    print(f"Embeddings contents: {embeddings}")
    # Validation before adding to FAISS
    if embeddings.size == 0 or embeddings.ndim != 2 or embeddings.shape[1] == 0:
        print("[ERROR] Embeddings array is empty or not 2D. Cannot add to FAISS index.")
        return state
    index = faiss.IndexFlatL2(embeddings.shape[1])
    try:
        index.add(x=embeddings)
    except Exception as e:
        print(f"FAISS add error: {e}")
        raise
    faiss.write_index(index, "meter_image_results.index")
    state["faiss_index_path"] = "meter_image_results.index"
    print("Embeddings stored in FAISS index. Proceeding to self-reflection...")
    return state

def self_reflection_node(state):
    validated = state["validated"]
    print("Validation outcomes before self-reflection:")
    for idx, res in enumerate(validated, 1):
        print(f"Image {idx}: {res['image']} | Flag: {res['flag']} | LLM Response: {res['llm_response']}")
    flagged = [res for res in validated if not res["flag"]]
    print("[Thought] Starting self_reflection...")
    image_dir = state["image_dir"]
    model_name = state["model_name"]
    reflections = []
    total = len(flagged)
    for idx, res in enumerate(flagged, 1):
        print(f"Reflecting on image {idx}/{total}: {res['image']}")
        image_path = os.path.join(image_dir, res["image"])
        with open(image_path, "rb") as img_file:
            img_base64 = base64.b64encode(img_file.read()).decode("utf-8")
        prompt = (
            f"You are a meter reading expert. Please re-evaluate the image for the following rules:\n"
            "1. All meter number values must be numeric.\n"
            "2. Ignore numbers after the decimal point.\n"
            "3. Ignore numbers in different colours at the end of the numeric display.\n"
            "4. If a number is partly showing, predict what it should be.\n"
            f"The expected reading value is {res['reading_value']}. Is the value present and correct? If not, predict the most likely value. Explain your reasoning.\n"
        )
        payload = {
            "model": model_name,
            "prompt": prompt,
            "images": [img_base64],
            "stream": False
        }
        response = requests.post("http://localhost:11434/api/generate", json=payload)
        if response.status_code == 200:
            reflection = response.json().get("response", "")
        else:
            reflection = None
        reflections.append({"image": res["image"], "reflection": reflection})
    state["reflections"] = reflections
    return state

import subprocess
from typing import List, Optional

class OllamaModelSelector:
    """
    Node to select a local Ollama model based on size or user preference.
    """
    def __init__(self):
        self.models = self._get_local_models()

    def _get_local_models(self) -> List[str]:
        try:
            result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
            lines = result.stdout.strip().split("\n")
            # Remove nomic-embed-text:latest from selectable models
            return [line.split()[0] for line in lines[1:] if line and not line.startswith("nomic-embed-text")]
        except Exception as e:
            print("Error listing Ollama models:", e)
            return []

    def select_model(self, user_choice: Optional[int] = None) -> Optional[str]:
        if not self.models:
            print("No Ollama models found.")
            return None
        if user_choice is not None and 0 <= user_choice < len(self.models):
            return self.models[user_choice]
        # Default: return first model
        return self.models[0]

def select_model_node(state):
    selector = OllamaModelSelector()
    print("Available Ollama models:")
    for idx, model in enumerate(selector.models):
        print(f"[{idx}] {model}")
    try:
        user_input = input("Select model by number (default qwen3-vl:latest): ").strip()
        if user_input == "":
            user_choice = next((i for i, m in enumerate(selector.models) if m.startswith("qwen3-vl")), 0)
        else:
            user_choice = int(user_input)
    except Exception:
        user_choice = next((i for i, m in enumerate(selector.models) if m.startswith("qwen3-vl")), 0)
    selected_model = selector.select_model(user_choice)
    print(f"Selected model: {selected_model}")
    image_dir_input = input("Enter the full path to the meter images directory (default: ./meter_images): ").strip()
    image_dir = image_dir_input if image_dir_input else os.path.join(os.getcwd(), "meter_images")
    # Ensure image_dir is set only once and as a single value
    state["model_name"] = selected_model
    state["image_dir"] = image_dir
    return state

def polish_node(state):
    print("\n--- Final Verdict ---")
    validated = state.get("validated", [])
    for idx, res in enumerate(validated, 1):
        print(f"Image {idx}: {res['image']} | Flag: {str(res['flag'])} | LLM Response: {str(res['llm_response']).strip()}")
    # Concise reason for verdict
    num_true = sum(1 for res in validated if res['flag'])
    num_false = len(validated) - num_true
    print("\nSummary:")
    if num_false == 0:
        print("All meter readings were successfully detected in the images. The workflow confirms high accuracy for this batch.")
    else:
        print(f"{num_true} images were validated as correct readings, while {num_false} images could not be confirmed. Please review flagged images for possible issues such as poor image quality, occlusion, or model limitations.")
    state["final_verdict"] = {
        "summary": f"{num_true} true, {num_false} false",
        "details": [
            {"image": res["image"], "flag": res["flag"], "llm_response": res["llm_response"]} for res in validated
        ]
    }
    return state

from typing import TypedDict, List, Optional



class MeterState(TypedDict, total=False):
    image_dir: str
    model_name: str
    images: List[dict]
    validated: List[dict]
    faiss_index_path: Optional[str]
    reflections: Optional[List[dict]]
    validation_results: Optional[List[dict]]
    final_results: Optional[dict]
    final_results: Optional[dict]


graph = StateGraph(MeterState)
graph.add_node("load_images", load_images_node)
graph.add_node("orchestrate_images", orchestrator_node)
graph.add_node("embed_and_store", embedding_faiss_node)
graph.add_node("self_reflection", self_reflection_node)
graph.add_node("pydantic_validation", pydantic_validation_node)
graph.add_node("final_results", final_results_node)
graph.add_node("select_model", select_model_node)
graph.add_node("polish", polish_node)

# Only one path from select_model to load_images to orchestrate_images, avoiding parallel updates
graph.add_edge(START, "select_model")
graph.add_edge("select_model", "load_images")
graph.add_edge("load_images", "orchestrate_images")
graph.add_edge("orchestrate_images", "embed_and_store")
graph.add_edge("embed_and_store", "self_reflection")
graph.add_edge("self_reflection", "pydantic_validation")
graph.add_edge("pydantic_validation", "final_results")
# Remove parallel edge from self_reflection to polish to avoid concurrent updates to state
graph.add_edge("polish", "pydantic_validation")

compiled_graph = graph.compile()

def run_workflow():
    state: MeterState = {}
    result = compiled_graph.invoke(state)
    return result

if __name__ == "__main__":
    result = run_workflow()
    print(result)
