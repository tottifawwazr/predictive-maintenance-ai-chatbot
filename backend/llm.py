import requests

try:
    from langchain_ollama import OllamaLLM
except Exception:
    OllamaLLM = None


class LocalLLMAssistant:
    def __init__(self, model_name: str = "llama3.2"):
        self.model_name = model_name
        self.ollama_url = "http://127.0.0.1:11434/api/generate"

        self.langchain_llm = None
        if OllamaLLM is not None:
            try:
                self.langchain_llm = OllamaLLM(model=model_name)
            except Exception:
                self.langchain_llm = None

    def generate(self, prompt: str) -> str:
        if self.langchain_llm is not None:
            try:
                return self.langchain_llm.invoke(prompt)
            except Exception:
                pass

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
        }

        try:
            response = requests.post(
                self.ollama_url,
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            return response.json().get("response", "")
        except Exception as exc:
            return (
                "Ollama is not available or the model has not been pulled yet. "
                "Run `ollama pull llama3.2` and make sure Ollama is running. "
                f"Error detail: {str(exc)}"
            )
