import yaml
import os
import json
from typing import Dict, Any, Optional
from dotenv import load_dotenv


class ConfigurationManager:
    def __init__(self, default_config_path: str = "config/settings.yaml"):
        self.default_config_path = default_config_path
        self.config_data: Dict[str, Any] = {}
        load_dotenv()

    def load_configuration(self, config_path: Optional[str] = None) -> Dict[str, Any]:
        config_file = config_path or self.default_config_path
        
        try:
            with open(config_file, 'r', encoding='utf-8') as file:
                self.config_data = yaml.safe_load(file)
        except FileNotFoundError:
            print(f"⚠️ Configuration file '{config_file}' not found. Using defaults.")
            self.config_data = self.get_default_configuration()
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML configuration: {str(e)}")
        
        self.config_data['config_file'] = config_file
        self.apply_environment_overrides()
        return self.config_data

    def get_default_configuration(self) -> Dict[str, Any]:
        return {
            "knowledge_base_file": "data/knowledge_base.txt",
            "embeddings_cache_file": "data/embeddings_cache.json",
            "llm_model": "llama3",
            "embedding_model": "qwen3-embedding",
            "max_context_documents": 7,
            "system_message": "You are a helpful AI assistant specialized in analyzing and extracting useful information from documents. Provide accurate, relevant responses based on the given context.",
            "ollama_config": {
                "base_url": "http://localhost:11434/v1",
                "api_key": "ollama",
                "timeout": 30,
                "max_retries": 3
            },
            "chunking_config": {
                "max_chunk_size": 1000,
                "overlap_size": 100,
                "split_on_sentences": True
            },
            "retrieval_config": {
                "similarity_threshold": 0.5,
                "max_results": 10,
                "rerank_results": True
            }
        }

    def apply_environment_overrides(self) -> None:
        env_mappings = {
            "OLLAMA_BASE_URL": ["ollama_config", "base_url"],
            "OLLAMA_API_KEY": ["ollama_config", "api_key"],
            "LLM_MODEL": ["llm_model"],
            "EMBEDDING_MODEL": ["embedding_model"],
            "KNOWLEDGE_BASE_FILE": ["knowledge_base_file"],
            "EMBEDDINGS_CACHE_FILE": ["embeddings_cache_file"],
            "MAX_CONTEXT_DOCUMENTS": ["max_context_documents"],
            "MAX_CHUNK_SIZE": ["chunking_config", "max_chunk_size"]
        }

        for env_var, config_path in env_mappings.items():
            env_value = os.getenv(env_var)
            if env_value:
                self.set_nested_config(config_path, env_value)

    def set_nested_config(self, path_list: list, value: Any) -> None:
        current = self.config_data
        for key in path_list[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        
        final_key = path_list[-1]
        if final_key in ["max_context_documents", "max_chunk_size", "timeout", "max_retries"]:
            try:
                current[final_key] = int(value)
            except ValueError:
                print(f"⚠️ Invalid integer value for {final_key}: {value}")
        elif final_key in ["similarity_threshold"]:
            try:
                current[final_key] = float(value)
            except ValueError:
                print(f"⚠️ Invalid float value for {final_key}: {value}")
        else:
            current[final_key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.config_data.get(key, default)

    def get_nested(self, path: str, default: Any = None) -> Any:
        keys = path.split('.')
        current = self.config_data
        
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        return current

    def save_configuration(self, config_path: Optional[str] = None) -> None:
        output_file = config_path or self.config_data.get('config_file', self.default_config_path)
        
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        try:
            with open(output_file, 'w', encoding='utf-8') as file:
                yaml.dump(self.config_data, file, default_flow_style=False, indent=2)
            print(f"✅ Configuration saved to '{output_file}'")
        except Exception as e:
            raise IOError(f"Error saving configuration: {str(e)}")

    def validate_configuration(self) -> bool:
        required_fields = [
            "knowledge_base_file",
            "embeddings_cache_file", 
            "llm_model",
            "embedding_model"
        ]

        for field in required_fields:
            if field not in self.config_data:
                print(f"❌ Missing required configuration field: {field}")
                return False

        if not isinstance(self.config_data.get("max_context_documents"), int):
            print("❌ max_context_documents must be an integer")
            return False

        ollama_config = self.config_data.get("ollama_config", {})
        if not ollama_config.get("base_url"):
            print("❌ Missing Ollama base URL configuration")
            return False

        return True

    def create_sample_config_file(self, output_path: str = "config/settings.yaml") -> None:
        sample_config = self.get_default_configuration()
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        try:
            with open(output_path, 'w', encoding='utf-8') as file:
                yaml.dump(sample_config, file, default_flow_style=False, indent=2)
            print(f"✅ Sample configuration created at '{output_path}'")
        except Exception as e:
            raise IOError(f"Error creating sample configuration: {str(e)}")

    def display_current_config(self) -> None:
        print("\n📋 Current Configuration:")
        print("=" * 50)
        for key, value in self.config_data.items():
            if isinstance(value, dict):
                print(f"{key}:")
                for subkey, subvalue in value.items():
                    print(f"  {subkey}: {subvalue}")
            else:
                print(f"{key}: {value}")
        print("=" * 50)


def create_default_environment_file(output_path: str = ".env") -> None:
    env_template = """# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_API_KEY=ollama

# Model Configuration
LLM_MODEL=llama3
EMBEDDING_MODEL=qwen3-embedding

# File Paths
KNOWLEDGE_BASE_FILE=data/knowledge_base.txt
EMBEDDINGS_CACHE_FILE=data/embeddings_cache.json

# Email Configuration (for email collection feature)
GMAIL_USERNAME=
GMAIL_PASSWORD=
OUTLOOK_USERNAME=
OUTLOOK_PASSWORD=

# Advanced Configuration
MAX_CONTEXT_DOCUMENTS=7
MAX_CHUNK_SIZE=1000
"""
    
    try:
        with open(output_path, 'w', encoding='utf-8') as file:
            file.write(env_template)
        print(f"✅ Environment template created at '{output_path}'")
    except Exception as e:
        raise IOError(f"Error creating environment file: {str(e)}")


def main():
    config_manager = ConfigurationManager()
    
    if not os.path.exists("config"):
        os.makedirs("config")
        config_manager.create_sample_config_file()
    
    if not os.path.exists(".env"):
        create_default_environment_file()
    
    config = config_manager.load_configuration()
    config_manager.display_current_config()


if __name__ == "__main__":
    main()