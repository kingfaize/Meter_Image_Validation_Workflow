import concurrent.futures
import os
import base64
import requests
from typing import List, Dict

def validate_image_worker(args):
    import os
    image_path, reading_value, model_name = args
    print(f"[DEBUG] Worker starting: {image_path}, reading_value: {reading_value}, model: {model_name}")
    if not os.path.exists(image_path):
        print(f"[ERROR] Image file does not exist: {image_path}")
        return {"flag": False, "llm_response": None}
    try:
        prompt = f"Does the image contain the meter reading value '{reading_value}' in the image with same sequence of integers? Reply 'true' or 'false' with concise reasoning."
        with open(image_path, "rb") as img_file:
            img_base64 = base64.b64encode(img_file.read()).decode("utf-8")
        payload = {
            "model": model_name,
            "prompt": prompt,
            "images": [img_base64],
            "stream": False
        }
        print(f"[DEBUG] Sending API request for {image_path}")
        response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=15)
        print(f"[DEBUG] API response status for {image_path}: {response.status_code}")
        if response.status_code == 200:
            llm_response = response.json().get("response", "")
            flag = "true" in llm_response.lower()
        else:
            llm_response = None
            flag = False
        print(f"[DEBUG] Worker finished: {image_path}, flag: {flag}, llm_response: {llm_response}")
        return {"flag": flag, "llm_response": llm_response}
    except Exception as e:
        print(f"[ERROR] Exception in worker for {image_path}: {e}")
        return {"flag": False, "llm_response": None}

def orchestrator_node(state, num_workers=4):
    print("[DEBUG] Entered orchestrator_node function.")
    image_dir = state["image_dir"]
    model_name = state["model_name"]
    images = state["images"]
    print(f"[Orchestrator] Dividing {len(images)} images across {num_workers} workers...")
    args_list = []
    for img in images:
        image_path = os.path.join(image_dir, img["image"])
        args_list.append((image_path, img["reading_value"], model_name))
    print(f"[DEBUG] Preparing to enter ThreadPoolExecutor context...")
    results = [None] * len(images)
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        print(f"[DEBUG] Entered ThreadPoolExecutor context.")
        future_to_idx = {}
        for idx, args in enumerate(args_list):
            print(f"[DEBUG] Submitting worker {idx+1} for image {args[0]}")
            future = executor.submit(validate_image_worker, args)
            future_to_idx[future] = idx
        print(f"[DEBUG] All futures submitted. Waiting for completion...")
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            res = future.result()
            print(f"[Worker-{idx % num_workers + 1}] Finished: {images[idx]['image']} | Flag: {res['flag']} | LLM Response: {res['llm_response']}")
            img = images[idx]
            img.update(res)
            results[idx] = img
    print(f"[DEBUG] Exited ThreadPoolExecutor context.")
    state["validated"] = results
    print("[Orchestrator] All images processed and results compiled.")
    return state

# Example usage:
if __name__ == "__main__":
    # Dummy state for testing
    state = {
        "image_dir": "./meter_images",
        "model_name": "qwen3-vl:latest",
        "images": [
            {"image": "pic1_015902_25_03_2025.png", "reading_value": "015902"},
            {"image": "pic2_007651_25_03_2025.png", "reading_value": "007651"},
            # Add more images as needed
        ]
    }
    orchestrator_node(state, num_workers=4)
    print(state["validated"])
