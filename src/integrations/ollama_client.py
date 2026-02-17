from openai import OpenAI
from typing import List, Dict, Any, Optional


class LocalLLMClient:
    def __init__(self, base_url: str = 'http://localhost:11434/v1', api_key: str = 'ollama'):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.base_url = base_url
        self.api_key = api_key

    def generate_completion(
        self, 
        messages: List[Dict[str, str]], 
        model: str = "llama3",
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
        stream: bool = False
    ) -> str:
        try:
            completion_params = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "stream": stream
            }
            
            if max_tokens is not None:
                completion_params["max_tokens"] = max_tokens

            response = self.client.chat.completions.create(**completion_params)
            
            if stream:
                return response
            else:
                return response.choices[0].message.content
                
        except Exception as e:
            raise Exception(f"Error generating completion: {str(e)}")

    def generate_streaming_completion(
        self, 
        messages: List[Dict[str, str]], 
        model: str = "llama3",
        temperature: float = 0.7
    ):
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                stream=True
            )
            
            for chunk in response:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            raise Exception(f"Error generating streaming completion: {str(e)}")

    def test_connection(self, model: str = "llama3") -> bool:
        try:
            test_messages = [{"role": "user", "content": "Hello"}]
            response = self.generate_completion(test_messages, model, max_tokens=10)
            return len(response) > 0
        except Exception as e:
            print(f"Connection test failed: {str(e)}")
            return False

    def list_available_models(self) -> List[str]:
        try:
            models = self.client.models.list()
            return [model.id for model in models.data]
        except Exception as e:
            print(f"Error listing models: {str(e)}")
            return []


class OllamaModelManager:
    def __init__(self):
        self.supported_chat_models = [
            "llama3", "mistral", "codellama", "dolphin-llama3", 
            "llama3.1", "gemma", "phi3", "qwen"
        ]
        self.supported_embedding_models = [
            "qwen3-embedding", "nomic-embed-text", "all-minilm"
        ]

    def get_recommended_chat_model(self) -> str:
        return "llama3"

    def get_recommended_embedding_model(self) -> str:
        return "qwen3-embedding"

    def validate_model_name(self, model_name: str, model_type: str = "chat") -> bool:
        if model_type == "chat":
            return model_name in self.supported_chat_models
        elif model_type == "embedding":
            return model_name in self.supported_embedding_models
        return False

    def get_model_suggestions(self, partial_name: str) -> List[str]:
        all_models = self.supported_chat_models + self.supported_embedding_models
        return [model for model in all_models if partial_name.lower() in model.lower()]


class EnhancedOllamaClient:
    def __init__(self, base_url: str = 'http://localhost:11434/v1', api_key: str = 'ollama'):
        self.llm_client = LocalLLMClient(base_url, api_key)
        self.model_manager = OllamaModelManager()
        self.default_chat_model = self.model_manager.get_recommended_chat_model()

    def chat_with_context(
        self, 
        user_message: str, 
        system_prompt: str = "You are a helpful AI assistant.",
        context: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = 2000,
        temperature: float = 0.7
    ) -> str:
        messages = [{"role": "system", "content": system_prompt}]
        
        if context:
            enhanced_message = f"{user_message}\n\nRelevant Context:\n{context}"
            messages.append({"role": "user", "content": enhanced_message})
        else:
            messages.append({"role": "user", "content": user_message})

        model_name = model or self.default_chat_model
        return self.llm_client.generate_completion(messages, model_name, max_tokens, temperature)

    def chat_with_history(
        self, 
        conversation_history: List[Dict[str, str]],
        system_prompt: str = "You are a helpful AI assistant.",
        model: Optional[str] = None,
        max_tokens: Optional[int] = 2000,
        temperature: float = 0.7
    ) -> str:
        messages = [{"role": "system", "content": system_prompt}] + conversation_history
        model_name = model or self.default_chat_model
        return self.llm_client.generate_completion(messages, model_name, max_tokens, temperature)

    def validate_model_availability(self, model_name: str) -> bool:
        return self.llm_client.test_connection(model_name)

    def get_available_models(self) -> List[str]:
        return self.llm_client.list_available_models()

    def set_default_model(self, model_name: str) -> None:
        self.default_chat_model = model_name

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "current_default": self.default_chat_model,
            "supported_chat_models": self.model_manager.supported_chat_models,
            "supported_embedding_models": self.model_manager.supported_embedding_models,
            "client_config": {
                "base_url": self.llm_client.base_url,
                "api_key": self.llm_client.api_key
            }
        }