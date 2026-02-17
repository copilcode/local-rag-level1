import pytest
import os
import tempfile
import yaml
from unittest.mock import patch, mock_open

from src.utils.configuration import ConfigurationManager, create_default_environment_file


class TestConfigurationManager:
    
    def test_init(self):
        manager = ConfigurationManager()
        assert manager.default_config_path == "config/settings.yaml"
        assert manager.config_data == {}

    def test_init_custom_path(self):
        manager = ConfigurationManager("custom/path.yaml")
        assert manager.default_config_path == "custom/path.yaml"

    def test_get_default_configuration(self):
        manager = ConfigurationManager()
        config = manager.get_default_configuration()
        
        # Verify essential keys exist
        assert "knowledge_base_file" in config
        assert "embeddings_cache_file" in config
        assert "llm_model" in config
        assert "embedding_model" in config
        assert "ollama_config" in config
        assert "chunking_config" in config
        
        # Verify default values
        assert config["llm_model"] == "llama3"
        assert config["embedding_model"] == "qwen3-embedding"
        assert config["max_context_documents"] == 7

    def test_load_configuration_success(self, temp_dir):
        config_file = os.path.join(temp_dir, "test_config.yaml")
        test_config = {
            "llm_model": "test-model",
            "max_context_documents": 10,
            "ollama_config": {
                "base_url": "http://test:1234/v1"
            }
        }
        
        with open(config_file, 'w') as f:
            yaml.dump(test_config, f)
        
        manager = ConfigurationManager()
        config = manager.load_configuration(config_file)
        
        assert config["llm_model"] == "test-model"
        assert config["max_context_documents"] == 10
        assert config["config_file"] == config_file

    def test_load_configuration_file_not_found(self):
        manager = ConfigurationManager()
        config = manager.load_configuration("nonexistent.yaml")
        
        # Should return default configuration
        assert config["llm_model"] == "llama3"  # Default value
        assert "config_file" in config

    def test_load_configuration_invalid_yaml(self, temp_dir):
        config_file = os.path.join(temp_dir, "invalid.yaml")
        
        with open(config_file, 'w') as f:
            f.write("invalid: yaml: content: [")
        
        manager = ConfigurationManager()
        
        with pytest.raises(ValueError, match="Error parsing YAML"):
            manager.load_configuration(config_file)

    @patch.dict(os.environ, {
        'OLLAMA_BASE_URL': 'http://test:5678/v1',
        'LLM_MODEL': 'test-model',
        'MAX_CONTEXT_DOCUMENTS': '15'
    })
    def test_apply_environment_overrides(self):
        manager = ConfigurationManager()
        manager.config_data = manager.get_default_configuration()
        
        manager.apply_environment_overrides()
        
        assert manager.config_data["ollama_config"]["base_url"] == 'http://test:5678/v1'
        assert manager.config_data["llm_model"] == 'test-model'
        assert manager.config_data["max_context_documents"] == 15

    def test_set_nested_config(self):
        manager = ConfigurationManager()
        manager.config_data = {"level1": {"level2": "old_value"}}
        
        manager.set_nested_config(["level1", "level2"], "new_value")
        
        assert manager.config_data["level1"]["level2"] == "new_value"

    def test_set_nested_config_create_missing_keys(self):
        manager = ConfigurationManager()
        manager.config_data = {}
        
        manager.set_nested_config(["new_level1", "new_level2"], "value")
        
        assert manager.config_data["new_level1"]["new_level2"] == "value"

    def test_set_nested_config_integer_conversion(self):
        manager = ConfigurationManager()
        manager.config_data = {}
        
        manager.set_nested_config(["max_context_documents"], "20")
        
        assert manager.config_data["max_context_documents"] == 20
        assert isinstance(manager.config_data["max_context_documents"], int)

    def test_set_nested_config_float_conversion(self):
        manager = ConfigurationManager()
        manager.config_data = {}
        
        manager.set_nested_config(["similarity_threshold"], "0.75")
        
        assert manager.config_data["similarity_threshold"] == 0.75
        assert isinstance(manager.config_data["similarity_threshold"], float)

    def test_get(self):
        manager = ConfigurationManager()
        manager.config_data = {"test_key": "test_value"}
        
        assert manager.get("test_key") == "test_value"
        assert manager.get("nonexistent") is None
        assert manager.get("nonexistent", "default") == "default"

    def test_get_nested(self):
        manager = ConfigurationManager()
        manager.config_data = {
            "level1": {
                "level2": {
                    "level3": "nested_value"
                }
            }
        }
        
        assert manager.get_nested("level1.level2.level3") == "nested_value"
        assert manager.get_nested("level1.level2") == {"level3": "nested_value"}
        assert manager.get_nested("nonexistent.path") is None
        assert manager.get_nested("nonexistent.path", "default") == "default"

    def test_save_configuration(self, temp_dir):
        output_file = os.path.join(temp_dir, "output_config.yaml")
        
        manager = ConfigurationManager()
        manager.config_data = {
            "test_key": "test_value",
            "nested": {"key": "value"}
        }
        
        manager.save_configuration(output_file)
        
        # Verify file was created and contains correct data
        assert os.path.exists(output_file)
        
        with open(output_file, 'r') as f:
            saved_config = yaml.safe_load(f)
        
        assert saved_config["test_key"] == "test_value"
        assert saved_config["nested"]["key"] == "value"

    def test_validate_configuration_valid(self):
        manager = ConfigurationManager()
        manager.config_data = {
            "knowledge_base_file": "kb.txt",
            "embeddings_cache_file": "cache.json",
            "llm_model": "llama3",
            "embedding_model": "qwen3-embedding",
            "max_context_documents": 5,
            "ollama_config": {
                "base_url": "http://localhost:11434/v1"
            }
        }
        
        assert manager.validate_configuration() is True

    def test_validate_configuration_missing_required_field(self):
        manager = ConfigurationManager()
        manager.config_data = {
            "knowledge_base_file": "kb.txt",
            # Missing other required fields
        }
        
        assert manager.validate_configuration() is False

    def test_validate_configuration_invalid_type(self):
        manager = ConfigurationManager()
        manager.config_data = {
            "knowledge_base_file": "kb.txt",
            "embeddings_cache_file": "cache.json",
            "llm_model": "llama3",
            "embedding_model": "qwen3-embedding",
            "max_context_documents": "not_an_integer",  # Invalid type
            "ollama_config": {
                "base_url": "http://localhost:11434/v1"
            }
        }
        
        assert manager.validate_configuration() is False

    def test_validate_configuration_missing_ollama_url(self):
        manager = ConfigurationManager()
        manager.config_data = {
            "knowledge_base_file": "kb.txt",
            "embeddings_cache_file": "cache.json",
            "llm_model": "llama3",
            "embedding_model": "qwen3-embedding",
            "max_context_documents": 5,
            "ollama_config": {
                # Missing base_url
            }
        }
        
        assert manager.validate_configuration() is False

    def test_create_sample_config_file(self, temp_dir):
        output_path = os.path.join(temp_dir, "sample_config.yaml")
        
        manager = ConfigurationManager()
        manager.create_sample_config_file(output_path)
        
        # Verify file was created
        assert os.path.exists(output_path)
        
        # Verify it contains valid YAML with expected structure
        with open(output_path, 'r') as f:
            config = yaml.safe_load(f)
        
        assert "llm_model" in config
        assert "ollama_config" in config
        assert config["llm_model"] == "llama3"


def test_create_default_environment_file(temp_dir):
    env_file = os.path.join(temp_dir, ".env")
    
    create_default_environment_file(env_file)
    
    # Verify file was created
    assert os.path.exists(env_file)
    
    # Verify it contains expected environment variables
    with open(env_file, 'r') as f:
        content = f.read()
    
    assert "OLLAMA_BASE_URL" in content
    assert "LLM_MODEL" in content
    assert "GMAIL_USERNAME" in content
    assert "OUTLOOK_USERNAME" in content