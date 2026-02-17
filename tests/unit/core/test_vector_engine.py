import pytest
import torch
import json
import os
from unittest.mock import Mock, patch, mock_open

from src.core.vector_engine import EmbeddingGenerator, VectorDatabase, SemanticSearchEngine


class TestEmbeddingGenerator:
    
    def test_init(self):
        generator = EmbeddingGenerator()
        assert generator.model_name == 'qwen3-embedding'
        
        # Test custom model
        generator_custom = EmbeddingGenerator('custom-model')
        assert generator_custom.model_name == 'custom-model'

    @patch('ollama.embeddings')
    def test_create_single_embedding_success(self, mock_embeddings):
        mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]}
        
        generator = EmbeddingGenerator()
        embedding = generator.create_single_embedding("test text")
        
        assert embedding == [0.1, 0.2, 0.3, 0.4, 0.5]
        mock_embeddings.assert_called_once_with(model='qwen3-embedding', prompt="test text")

    @patch('ollama.embeddings')
    def test_create_single_embedding_error(self, mock_embeddings):
        mock_embeddings.side_effect = Exception("Ollama connection error")
        
        generator = EmbeddingGenerator()
        embedding = generator.create_single_embedding("test text")
        
        assert embedding == []

    @patch('ollama.embeddings')
    def test_create_batch_embeddings(self, mock_embeddings):
        mock_embeddings.side_effect = [
            {"embedding": [0.1, 0.2, 0.3]},
            {"embedding": [0.4, 0.5, 0.6]},
            {"embedding": [0.7, 0.8, 0.9]}
        ]
        
        generator = EmbeddingGenerator()
        embeddings = generator.create_batch_embeddings(["text1", "text2", "text3"])
        
        assert len(embeddings) == 3
        assert embeddings[0] == [0.1, 0.2, 0.3]
        assert embeddings[1] == [0.4, 0.5, 0.6]
        assert embeddings[2] == [0.7, 0.8, 0.9]
        assert mock_embeddings.call_count == 3


class TestVectorDatabase:
    
    def test_init(self):
        mock_generator = Mock()
        db = VectorDatabase(mock_generator)
        
        assert db.embedding_generator == mock_generator
        assert db.document_embeddings.nelement() == 0
        assert db.document_contents == []

    def test_load_embeddings_from_cache_success(self, temp_dir):
        cache_file = os.path.join(temp_dir, "test_embeddings.json")
        test_embeddings = [[0.1, 0.2], [0.3, 0.4]]
        
        with open(cache_file, 'w') as f:
            json.dump(test_embeddings, f)
        
        mock_generator = Mock()
        db = VectorDatabase(mock_generator)
        
        result = db.load_embeddings_from_cache(cache_file)
        
        assert result is True
        assert torch.equal(db.document_embeddings, torch.tensor(test_embeddings))

    def test_load_embeddings_from_cache_file_not_found(self):
        mock_generator = Mock()
        db = VectorDatabase(mock_generator)
        
        result = db.load_embeddings_from_cache("nonexistent.json")
        
        assert result is False

    def test_load_embeddings_from_cache_invalid_json(self, temp_dir):
        cache_file = os.path.join(temp_dir, "invalid.json")
        
        with open(cache_file, 'w') as f:
            f.write("invalid json content")
        
        mock_generator = Mock()
        db = VectorDatabase(mock_generator)
        
        result = db.load_embeddings_from_cache(cache_file)
        
        assert result is False

    def test_save_embeddings_to_cache(self, temp_dir):
        cache_file = os.path.join(temp_dir, "test_save.json")
        test_embeddings = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
        
        mock_generator = Mock()
        db = VectorDatabase(mock_generator)
        db.document_embeddings = test_embeddings
        
        db.save_embeddings_to_cache(cache_file)
        
        # Verify file was created and contains correct data
        assert os.path.exists(cache_file)
        with open(cache_file, 'r') as f:
            saved_data = json.load(f)
        
        assert saved_data == [[0.1, 0.2], [0.3, 0.4]]

    def test_build_vector_index_with_cache(self, temp_dir, sample_chunks):
        cache_file = os.path.join(temp_dir, "cache.json")
        existing_embeddings = [[0.1, 0.2], [0.3, 0.4]]
        
        # Create cache file
        with open(cache_file, 'w') as f:
            json.dump(existing_embeddings, f)
        
        mock_generator = Mock()
        db = VectorDatabase(mock_generator)
        
        db.build_vector_index(sample_chunks, cache_file)
        
        assert db.document_contents == sample_chunks
        assert torch.equal(db.document_embeddings, torch.tensor(existing_embeddings))

    def test_build_vector_index_without_cache(self, temp_dir, sample_chunks):
        cache_file = os.path.join(temp_dir, "new_cache.json")
        
        mock_generator = Mock()
        mock_generator.create_batch_embeddings.return_value = [[0.1, 0.2], [0.3, 0.4]]
        
        db = VectorDatabase(mock_generator)
        
        with patch.object(db, 'save_embeddings_to_cache') as mock_save:
            db.build_vector_index(sample_chunks, cache_file)
        
        assert db.document_contents == sample_chunks
        mock_generator.create_batch_embeddings.assert_called_once_with(sample_chunks)
        mock_save.assert_called_once()

    def test_find_similar_documents_empty_embeddings(self):
        mock_generator = Mock()
        db = VectorDatabase(mock_generator)
        
        results = db.find_similar_documents("test query", top_k=3)
        
        assert results == []

    def test_find_similar_documents_success(self, sample_embeddings, sample_chunks):
        mock_generator = Mock()
        mock_generator.create_single_embedding.return_value = [0.2, 0.3, 0.4, 0.5, 0.6]
        
        db = VectorDatabase(mock_generator)
        db.document_embeddings = sample_embeddings
        db.document_contents = sample_chunks
        
        results = db.find_similar_documents("test query", top_k=2)
        
        assert len(results) <= 2
        assert all(result in sample_chunks for result in results)

    def test_find_similar_documents_generator_error(self, sample_embeddings, sample_chunks):
        mock_generator = Mock()
        mock_generator.create_single_embedding.return_value = []
        
        db = VectorDatabase(mock_generator)
        db.document_embeddings = sample_embeddings
        db.document_contents = sample_chunks
        
        results = db.find_similar_documents("test query", top_k=2)
        
        assert results == []


class TestSemanticSearchEngine:
    
    def test_init(self):
        engine = SemanticSearchEngine()
        
        assert isinstance(engine.embedding_generator, EmbeddingGenerator)
        assert isinstance(engine.vector_db, VectorDatabase)
        assert engine.embedding_generator.model_name == 'qwen3-embedding'

    def test_init_custom_model(self):
        engine = SemanticSearchEngine('custom-embed-model')
        
        assert engine.embedding_generator.model_name == 'custom-embed-model'

    def test_initialize_from_knowledge_base_file_not_found(self):
        engine = SemanticSearchEngine()
        
        engine.initialize_from_knowledge_base("nonexistent.txt", "cache.json")
        
        # Should handle gracefully without throwing exception

    def test_initialize_from_knowledge_base_success(self, temp_dir, sample_text):
        kb_file = os.path.join(temp_dir, "kb.txt")
        cache_file = os.path.join(temp_dir, "cache.json")
        
        with open(kb_file, 'w', encoding='utf-8') as f:
            f.write(sample_text)
        
        engine = SemanticSearchEngine()
        
        with patch.object(engine.vector_db, 'build_vector_index') as mock_build:
            engine.initialize_from_knowledge_base(kb_file, cache_file)
        
        mock_build.assert_called_once()
        # Verify documents were loaded
        args, _ = mock_build.call_args
        documents = args[0]
        assert len(documents) > 0

    def test_retrieve_relevant_context(self, temp_dir, sample_text):
        kb_file = os.path.join(temp_dir, "kb.txt")
        cache_file = os.path.join(temp_dir, "cache.json")
        
        # Create knowledge base file
        with open(kb_file, 'w', encoding='utf-8') as f:
            f.write(sample_text)
        
        engine = SemanticSearchEngine()
        
        with patch.object(engine.vector_db, 'find_similar_documents') as mock_find:
            mock_find.return_value = ["relevant document 1", "relevant document 2"]
            
            results = engine.retrieve_relevant_context("test query", max_results=3)
        
        assert results == ["relevant document 1", "relevant document 2"]
        mock_find.assert_called_once_with("test query", 3)

    def test_retrieve_relevant_context_no_results(self):
        engine = SemanticSearchEngine()
        
        with patch.object(engine.vector_db, 'find_similar_documents') as mock_find:
            mock_find.return_value = []
            
            results = engine.retrieve_relevant_context("test query")
        
        assert results == []