import pytest
import os
import tempfile
import json
from unittest.mock import patch, Mock

from src.core.document_processor import DocumentProcessor
from src.core.vector_engine import SemanticSearchEngine
from src.core.chat_interface import IntelligentRAGInterface
from src.integrations.ollama_client import EnhancedOllamaClient
from tests.fixtures.sample_documents import SAMPLE_PDF_TEXT, SAMPLE_JSON_DOCUMENT, TEST_CHUNKS


@pytest.mark.integration
class TestDocumentProcessingFlow:
    """Integration tests for the complete document processing workflow"""
    
    def test_pdf_to_rag_pipeline(self, temp_dir):
        """Test complete pipeline from PDF processing to RAG interaction"""
        # Setup test files
        pdf_chunks_file = os.path.join(temp_dir, "test_chunks.txt")
        embeddings_cache = os.path.join(temp_dir, "embeddings.json")
        
        # Step 1: Process document into chunks
        processor = DocumentProcessor(max_chunk_size=200)
        chunks = processor.segment_text_into_chunks(SAMPLE_PDF_TEXT)
        
        # Save chunks to file
        processor.save_chunks_to_storage(chunks, pdf_chunks_file)
        
        # Verify chunks were saved
        assert os.path.exists(pdf_chunks_file)
        with open(pdf_chunks_file, 'r') as f:
            saved_content = f.read()
        assert "Artificial intelligence" in saved_content
        
        # Step 2: Initialize semantic search with mocked embeddings
        with patch('ollama.embeddings') as mock_embeddings:
            # Mock embedding responses
            mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]}
            
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(pdf_chunks_file, embeddings_cache)
            
            # Verify embeddings were generated and cached
            assert os.path.exists(embeddings_cache)
            assert mock_embeddings.call_count > 0
        
        # Step 3: Test retrieval
        with patch('ollama.embeddings') as mock_embeddings:
            mock_embeddings.return_value = {"embedding": [0.2, 0.3, 0.4, 0.5, 0.6]}
            
            relevant_docs = search_engine.retrieve_relevant_context("What is machine learning?", 3)
            
            assert len(relevant_docs) > 0
            assert any("machine learning" in doc.lower() for doc in relevant_docs)

    def test_json_to_rag_pipeline(self, temp_dir):
        """Test complete pipeline with JSON document processing"""
        json_file = os.path.join(temp_dir, "test_doc.json")
        chunks_file = os.path.join(temp_dir, "json_chunks.txt")
        embeddings_cache = os.path.join(temp_dir, "json_embeddings.json")
        
        # Create test JSON file
        with open(json_file, 'w') as f:
            json.dump(SAMPLE_JSON_DOCUMENT, f)
        
        # Step 1: Process JSON document
        processor = DocumentProcessor(max_chunk_size=300)
        chunks = processor.extract_json_content(json_file)
        processor.save_chunks_to_storage(chunks, chunks_file)
        
        # Step 2: Build search index with mocked embeddings
        with patch('ollama.embeddings') as mock_embeddings:
            mock_embeddings.return_value = {"embedding": [0.3, 0.4, 0.5, 0.6, 0.7]}
            
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(chunks_file, embeddings_cache)
        
        # Step 3: Test specific queries
        with patch('ollama.embeddings') as mock_embeddings:
            mock_embeddings.return_value = {"embedding": [0.4, 0.5, 0.6, 0.7, 0.8]}
            
            # Query about data preparation
            results = search_engine.retrieve_relevant_context("data preparation best practices", 2)
            assert len(results) > 0
            
            # Query about evaluation metrics
            results = search_engine.retrieve_relevant_context("model evaluation metrics", 2)
            assert len(results) > 0

    def test_end_to_end_rag_conversation(self, temp_dir):
        """Test complete RAG conversation flow"""
        knowledge_base = os.path.join(temp_dir, "kb.txt")
        embeddings_cache = os.path.join(temp_dir, "embeddings.json")
        
        # Create knowledge base
        with open(knowledge_base, 'w') as f:
            for chunk in TEST_CHUNKS:
                f.write(chunk + "\n")
        
        # Mock Ollama client
        with patch('ollama.embeddings') as mock_embeddings, \
             patch('src.integrations.ollama_client.OpenAI') as mock_openai_class:
            
            # Setup embedding mocks
            mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]}
            
            # Setup OpenAI client mock
            mock_openai_instance = Mock()
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "AI is the simulation of human intelligence in machines that are programmed to think and learn."
            mock_openai_instance.chat.completions.create.return_value = mock_response
            mock_openai_class.return_value = mock_openai_instance
            
            # Initialize components
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(knowledge_base, embeddings_cache)
            
            ollama_client = EnhancedOllamaClient()
            
            rag_interface = IntelligentRAGInterface(
                ollama_client.llm_client,
                search_engine,
                "You are a helpful AI assistant."
            )
            
            # Test conversation
            response = rag_interface.chat_with_documents("What is artificial intelligence?")
            
            assert isinstance(response, str)
            assert len(response) > 0
            
            # Verify OpenAI API was called
            assert mock_openai_instance.chat.completions.create.called
            
            # Test follow-up question
            response2 = rag_interface.chat_with_documents("Tell me more about machine learning")
            
            assert isinstance(response2, str)
            assert len(response2) > 0

    @pytest.mark.slow
    def test_large_document_processing(self, temp_dir):
        """Test processing of larger documents"""
        large_text = SAMPLE_PDF_TEXT * 10  # Repeat text to make it larger
        large_doc_file = os.path.join(temp_dir, "large_doc.txt")
        chunks_file = os.path.join(temp_dir, "large_chunks.txt")
        embeddings_cache = os.path.join(temp_dir, "large_embeddings.json")
        
        # Create large document
        with open(large_doc_file, 'w') as f:
            f.write(large_text)
        
        # Process with smaller chunk size
        processor = DocumentProcessor(max_chunk_size=150)
        chunks = processor.extract_text_content(large_doc_file)
        processor.save_chunks_to_storage(chunks, chunks_file)
        
        # Should create many chunks
        assert len(chunks) > 20
        
        # Each chunk should be within size limit
        assert all(len(chunk) <= 150 for chunk in chunks)
        
        # Test search engine initialization with many chunks
        with patch('ollama.embeddings') as mock_embeddings:
            mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]}
            
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(chunks_file, embeddings_cache)
            
            # Should handle large number of chunks
            assert mock_embeddings.call_count == len(chunks)

    def test_embeddings_caching_behavior(self, temp_dir):
        """Test that embeddings are properly cached and reused"""
        knowledge_base = os.path.join(temp_dir, "kb.txt")
        embeddings_cache = os.path.join(temp_dir, "cache.json")
        
        # Create knowledge base
        with open(knowledge_base, 'w') as f:
            f.write("Test content for caching.\nAnother line of content.")
        
        # First initialization - should generate embeddings
        with patch('ollama.embeddings') as mock_embeddings:
            mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3]}
            
            search_engine1 = SemanticSearchEngine()
            search_engine1.initialize_from_knowledge_base(knowledge_base, embeddings_cache)
            
            first_call_count = mock_embeddings.call_count
            assert first_call_count > 0
            assert os.path.exists(embeddings_cache)
        
        # Second initialization - should use cache
        with patch('ollama.embeddings') as mock_embeddings:
            mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3]}
            
            search_engine2 = SemanticSearchEngine()
            search_engine2.initialize_from_knowledge_base(knowledge_base, embeddings_cache)
            
            # Should not call embeddings API since cache exists
            assert mock_embeddings.call_count == 0

    def test_error_handling_in_pipeline(self, temp_dir):
        """Test error handling throughout the pipeline"""
        knowledge_base = os.path.join(temp_dir, "kb.txt")
        embeddings_cache = os.path.join(temp_dir, "embeddings.json")
        
        # Test with non-existent knowledge base
        search_engine = SemanticSearchEngine()
        
        # Should handle missing file gracefully
        search_engine.initialize_from_knowledge_base("nonexistent.txt", embeddings_cache)
        
        # Should return empty results for queries
        results = search_engine.retrieve_relevant_context("test query")
        assert results == []
        
        # Test with embedding generation errors
        with open(knowledge_base, 'w') as f:
            f.write("Test content")
        
        with patch('ollama.embeddings') as mock_embeddings:
            mock_embeddings.side_effect = Exception("Ollama connection error")
            
            # Should handle embedding errors gracefully
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(knowledge_base, embeddings_cache)
            
            # Should still work for retrieval (return empty results)
            results = search_engine.retrieve_relevant_context("test query")
            assert results == []

    def test_multi_format_document_integration(self, temp_dir):
        """Test processing multiple document formats together"""
        combined_chunks_file = os.path.join(temp_dir, "combined.txt")
        embeddings_cache = os.path.join(temp_dir, "combined_embeddings.json")
        
        processor = DocumentProcessor(max_chunk_size=200)
        all_chunks = []
        
        # Process text content
        text_chunks = processor.segment_text_into_chunks(SAMPLE_PDF_TEXT)
        all_chunks.extend(text_chunks)
        
        # Process JSON content
        json_chunks = processor.segment_text_into_chunks(
            json.dumps(SAMPLE_JSON_DOCUMENT, ensure_ascii=False)
        )
        all_chunks.extend(json_chunks)
        
        # Save all chunks
        processor.save_chunks_to_storage(all_chunks, combined_chunks_file)
        
        # Test search across all content types
        with patch('ollama.embeddings') as mock_embeddings:
            mock_embeddings.return_value = {"embedding": [0.2, 0.3, 0.4, 0.5, 0.6]}
            
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(combined_chunks_file, embeddings_cache)
            
            # Should be able to find content from both sources
            with patch('ollama.embeddings') as mock_query_embeddings:
                mock_query_embeddings.return_value = {"embedding": [0.3, 0.4, 0.5, 0.6, 0.7]}
                
                results = search_engine.retrieve_relevant_context("machine learning algorithms", 5)
                
                assert len(results) > 0
                # Results should include content from both text and JSON sources
                combined_content = " ".join(results).lower()
                assert "machine learning" in combined_content