import requests
from langchain.llms.base import LLM

Model_LLM = "mistral"

# ======================================= Partie Ollama : Déjà travaillé dessus précédament =======================================
class OllamaLLM(LLM):
    model: str = Model_LLM
    base_url: str = "http://localho st:11434/api/generate"

    @property
    def _llm_type(self):
        return "ollama"

    def _call(self, prompt, stop=None):
        response = requests.post(
            self.base_url,
            json={
                'model': self.model,
                'prompt': prompt,
                'stream': False
            }
        )

        if response.status_code == 200:
            return response.json().get('response', '')
        else:
            return f"Erreur: {response.status_code}"
