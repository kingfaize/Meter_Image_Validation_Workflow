import requests


def self_reflect_and_score(interpretation, model="llama2:latest", min_score=7, max_loops=3):
    """
    Self-reflection node: Assigns a score (1-10) to the result and loops back to local LLM if score < min_score.
    On the third loop, returns hallucination flag (yes/no) and accuracy score (1-10).
    Returns: dict with result, score, num_loops, hallucination
    """
    url = "http://localhost:11434/api/generate"
    loops = 0
    result = interpretation
    score = 0
    hallucination = "no"
    while loops < max_loops:
        prompt = (
            "You are a self-reflection node. Review the following interpretation for factual accuracy and relevance. "
            "Point out any hallucinations or errors, and provide a corrected version if needed. "
            "Then, assign a score from 1 to 10 (10 = perfect, 1 = poor) for factual accuracy and relevance. "
            "Format your response as:\n\nCorrected Interpretation: <text>\nScore: <number>\nHallucination: <yes/no>\n"
            f"Interpretation: {result}"
        )
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False
        }
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            try:
                response_text = response.json().get("response", "")
                # Parse corrected interpretation, score, and hallucination
                corrected = response_text.split("Corrected Interpretation:")[-1].strip()
                hallucination = "no"
                if "Score:" in corrected:
                    parts = corrected.split("Score:")
                    final_text = parts[0].strip()
                    rest = parts[1]
                    try:
                        score = int(rest.strip().split()[0])
                    except Exception:
                        score = 0
                    if "Hallucination:" in rest:
                        hallucination_part = rest.split("Hallucination:")[-1].strip().lower()
                        if "yes" in hallucination_part:
                            hallucination = "yes"
                        elif "no" in hallucination_part:
                            hallucination = "no"
                else:
                    final_text = corrected
                    score = 0
                result = final_text
                loops += 1
                if score >= min_score or loops == max_loops:
                    break
            except Exception as e:
                print("Error parsing self-reflection response:", e)
                print(response.text)
                return {"result": result, "score": score, "num_loops": loops, "hallucination": hallucination}
        else:
            print(f"Self-reflection API error: {response.status_code}")
            return {"result": result, "score": score, "num_loops": loops, "hallucination": hallucination}
    return {"result": result, "score": score, "num_loops": loops, "hallucination": hallucination}

# Example usage:
# reflection = self_reflect_on_interpretation("Ollama interpretation text here")
# print(reflection)
