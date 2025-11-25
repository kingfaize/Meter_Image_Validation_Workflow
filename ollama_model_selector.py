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
            return [line.split()[0] for line in lines[1:] if line]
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

# Example usage:
# selector = OllamaModelSelector(max_size_gb=3.9)
# print("Available models:", selector.models)
# selected = selector.select_model(user_choice=0)
# print("Selected model:", selected)
