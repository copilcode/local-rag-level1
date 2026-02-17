import pytest
import os
import tempfile
from unittest.mock import patch, Mock

from src.core.vector_engine import SemanticSearchEngine
from src.core.chat_interface import IntelligentRAGInterface, ConversationManager, QueryOptimizer
from src.integrations.ollama_client import EnhancedOllamaClient
from tests.fixtures.sample_documents import TEST_CHUNKS, CONVERSATION_EXAMPLES


@pytest.mark.integration
class TestRAGConversationFlow:
    """Integration tests for RAG conversation workflows"""
    
    def test_simple_conversation_flow(self, temp_dir):
        """Test basic question-answer flow with context retrieval"""
        knowledge_base = os.path.join(temp_dir, "kb.txt")
        embeddings_cache = os.path.join(temp_dir, "embeddings.json")
        
        # Setup knowledge base
        with open(knowledge_base, 'w') as f:
            for chunk in TEST_CHUNKS:
                f.write(chunk + "\n")
        
        with patch('ollama.embeddings') as mock_embeddings, \
             patch('src.integrations.ollama_client.OpenAI') as mock_openai_class:
            
            # Mock embeddings
            mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]}
            
            # Mock OpenAI responses
            mock_client = Mock()
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "AI refers to artificial intelligence, which is the simulation of human intelligence in machines."
            mock_client.chat.completions.create.return_value = mock_response
            mock_openai_class.return_value = mock_client
            
            # Initialize system
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(knowledge_base, embeddings_cache)
            
            ollama_client = EnhancedOllamaClient()
            rag_interface = IntelligentRAGInterface(
                ollama_client.llm_client,
                search_engine,
                "You are a helpful AI assistant."
            )
            
            # Test simple question
            response = rag_interface.chat_with_documents("What is AI?")
            
            assert isinstance(response, str)
            assert "artificial intelligence" in response.lower()
            
            # Verify system components were called
            assert mock_client.chat.completions.create.called
            call_args = mock_client.chat.completions.create.call_args[1]
            assert 'messages' in call_args
            
            # Check that context was included in the prompt
            messages = call_args['messages']
            user_message = None
            for msg in messages:
                if msg['role'] == 'user':
                    user_message = msg['content']
                    break
            
            assert user_message is not None
            assert "What is AI?" in user_message

    def test_conversation_with_query_optimization(self, temp_dir):
        """Test conversation flow with query enhancement enabled"""
        knowledge_base = os.path.join(temp_dir, "kb.txt")
        embeddings_cache = os.path.join(temp_dir, "embeddings.json")
        
        with open(knowledge_base, 'w') as f:
            for chunk in TEST_CHUNKS:
                f.write(chunk + "\n")
        
        with patch('ollama.embeddings') as mock_embeddings, \
             patch('src.integrations.ollama_client.OpenAI') as mock_openai_class:
            
            mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]}
            
            # Mock OpenAI responses for both query enhancement and main response
            mock_client = Mock()
            
            def mock_chat_create(*args, **kwargs):
                messages = kwargs.get('messages', [])
                if messages and 'rewrite' in messages[0]['content'].lower():
                    # This is a query enhancement request
                    response = Mock()
                    response.choices = [Mock()]
                    response.choices[0].message.content = "What are the different types and applications of machine learning algorithms?"
                    return response
                else:
                    # This is the main conversation request
                    response = Mock()
                    response.choices = [Mock()]
                    response.choices[0].message.content = "Machine learning algorithms can be categorized into supervised, unsupervised, and reinforcement learning types."
                    return response
            
            mock_client.chat.completions.create.side_effect = mock_chat_create
            mock_openai_class.return_value = mock_client
            
            # Initialize system with query optimization
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(knowledge_base, embeddings_cache)
            
            ollama_client = EnhancedOllamaClient()
            rag_interface = IntelligentRAGInterface(
                ollama_client.llm_client,
                search_engine,
                "You are a helpful AI assistant."
            )
            
            # Enable query optimization
            rag_interface.enable_smart_query_rewriting(True)
            
            # Start a conversation to build history
            rag_interface.chat_with_documents("Tell me about AI")
            
            # Ask a follow-up question that should be enhanced
            response = rag_interface.chat_with_documents("What about ML?")
            
            assert isinstance(response, str)
            assert "machine learning" in response.lower()
            
            # Should have called the LLM twice: once for enhancement, once for response
            assert mock_client.chat.completions.create.call_count >= 2

    def test_multi_turn_conversation_context(self, temp_dir):
        """Test that conversation history is maintained across turns"""
        knowledge_base = os.path.join(temp_dir, "kb.txt")
        embeddings_cache = os.path.join(temp_dir, "embeddings.json")
        
        with open(knowledge_base, 'w') as f:
            for chunk in TEST_CHUNKS:
                f.write(chunk + "\n")
        
        with patch('ollama.embeddings') as mock_embeddings, \
             patch('src.integrations.ollama_client.OpenAI') as mock_openai_class:
            
            mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]}
            
            # Track conversation messages
            conversation_messages = []
            
            def mock_chat_create(*args, **kwargs):
                messages = kwargs.get('messages', [])
                conversation_messages.append(messages)
                
                response = Mock()
                response.choices = [Mock()]
                response.choices[0].message.content = f"Response to message {len(conversation_messages)}"
                return response
            
            mock_client = Mock()
            mock_client.chat.completions.create.side_effect = mock_chat_create
            mock_openai_class.return_value = mock_client
            
            # Initialize system
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(knowledge_base, embeddings_cache)
            
            ollama_client = EnhancedOllamaClient()
            rag_interface = IntelligentRAGInterface(
                ollama_client.llm_client,
                search_engine,
                "You are a helpful AI assistant."
            )
            
            # Have a multi-turn conversation
            response1 = rag_interface.chat_with_documents("What is machine learning?")
            response2 = rag_interface.chat_with_documents("Can you give me examples?")
            response3 = rag_interface.chat_with_documents("How does it work?")
            
            # Verify responses
            assert "Response to message 1" in response1
            assert "Response to message 2" in response2
            assert "Response to message 3" in response3
            
            # Verify conversation history grows
            assert len(conversation_messages) == 3
            
            # Each subsequent call should have more messages (history + new)
            assert len(conversation_messages[0]) == 2  # system + user
            assert len(conversation_messages[1]) == 4  # system + user + assistant + user
            assert len(conversation_messages[2]) == 6  # system + user + assistant + user + assistant + user

    def test_context_relevance_and_retrieval(self, temp_dir):
        """Test that relevant context is retrieved and used appropriately"""
        knowledge_base = os.path.join(temp_dir, "kb.txt")
        embeddings_cache = os.path.join(temp_dir, "embeddings.json")
        
        # Create knowledge base with specific content
        specific_content = [
            "Neural networks are computing systems inspired by biological neural networks.",
            "Deep learning uses multiple layers of neural networks to model complex patterns.",
            "Convolutional neural networks are particularly effective for image recognition.",
            "Recurrent neural networks are designed to handle sequential data.",
            "Natural language processing involves computational linguistics and machine learning."
        ]
        
        with open(knowledge_base, 'w') as f:
            for content in specific_content:
                f.write(content + "\n")
        
        with patch('ollama.embeddings') as mock_embeddings, \
             patch('src.integrations.ollama_client.OpenAI') as mock_openai_class:
            
            # Mock different embeddings for different queries
            def mock_embeddings_func(model, prompt):
                if "neural network" in prompt.lower():
                    return {"embedding": [0.9, 0.8, 0.7, 0.6, 0.5]}
                elif "natural language" in prompt.lower():
                    return {"embedding": [0.1, 0.2, 0.3, 0.4, 0.9]}
                else:
                    return {"embedding": [0.5, 0.5, 0.5, 0.5, 0.5]}
            
            mock_embeddings.side_effect = mock_embeddings_func
            
            # Track what context is provided to the LLM
            provided_context = []
            
            def mock_chat_create(*args, **kwargs):
                messages = kwargs.get('messages', [])
                for msg in messages:
                    if msg['role'] == 'user':
                        provided_context.append(msg['content'])
                
                response = Mock()
                response.choices = [Mock()]
                response.choices[0].message.content = "Response based on provided context"
                return response
            
            mock_client = Mock()
            mock_client.chat.completions.create.side_effect = mock_chat_create
            mock_openai_class.return_value = mock_client
            
            # Initialize system
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(knowledge_base, embeddings_cache)
            
            ollama_client = EnhancedOllamaClient()
            rag_interface = IntelligentRAGInterface(
                ollama_client.llm_client,
                search_engine,
                "You are a helpful AI assistant."
            )
            
            # Test query about neural networks
            response1 = rag_interface.chat_with_documents("Tell me about neural networks", max_context_items=2)
            
            # Test query about NLP
            response2 = rag_interface.chat_with_documents("What is natural language processing?", max_context_items=2)
            
            # Verify context was provided
            assert len(provided_context) == 2
            
            # Context should be relevant to each query
            context1 = provided_context[0]
            context2 = provided_context[1]
            
            assert "neural networks" in context1.lower()
            assert "natural language" in context2.lower()

    def test_conversation_reset_functionality(self, temp_dir):
        """Test conversation reset clears history properly"""
        knowledge_base = os.path.join(temp_dir, "kb.txt")
        embeddings_cache = os.path.join(temp_dir, "embeddings.json")
        
        with open(knowledge_base, 'w') as f:
            for chunk in TEST_CHUNKS:
                f.write(chunk + "\n")
        
        with patch('ollama.embeddings') as mock_embeddings, \
             patch('src.integrations.ollama_client.OpenAI') as mock_openai_class:
            
            mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]}
            
            # Track conversation length
            conversation_lengths = []
            
            def mock_chat_create(*args, **kwargs):
                messages = kwargs.get('messages', [])
                conversation_lengths.append(len(messages))
                
                response = Mock()
                response.choices = [Mock()]
                response.choices[0].message.content = "Test response"
                return response
            
            mock_client = Mock()
            mock_client.chat.completions.create.side_effect = mock_chat_create
            mock_openai_class.return_value = mock_client
            
            # Initialize system
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(knowledge_base, embeddings_cache)
            
            ollama_client = EnhancedOllamaClient()
            rag_interface = IntelligentRAGInterface(
                ollama_client.llm_client,
                search_engine,
                "You are a helpful AI assistant."
            )
            
            # Have some conversation
            rag_interface.chat_with_documents("First question")
            rag_interface.chat_with_documents("Second question")
            
            # Reset conversation
            rag_interface.reset_conversation()
            
            # Continue conversation
            rag_interface.chat_with_documents("New question after reset")
            
            # Verify conversation lengths
            assert len(conversation_lengths) == 3
            
            # After reset, conversation should start fresh
            # First call: system + user (length 2)
            # Second call: system + user + assistant + user (length 4)
            # Third call after reset: system + user (length 2 again)
            assert conversation_lengths[0] == 2  # First question
            assert conversation_lengths[1] == 4  # Second question (with history)
            assert conversation_lengths[2] == 2  # After reset (no history)

    def test_error_handling_in_conversation(self, temp_dir):
        """Test error handling during conversation flow"""
        knowledge_base = os.path.join(temp_dir, "kb.txt")
        embeddings_cache = os.path.join(temp_dir, "embeddings.json")
        
        with open(knowledge_base, 'w') as f:
            for chunk in TEST_CHUNKS:
                f.write(chunk + "\n")
        
        with patch('ollama.embeddings') as mock_embeddings, \
             patch('src.integrations.ollama_client.OpenAI') as mock_openai_class:
            
            mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]}
            
            # Mock client that throws errors
            mock_client = Mock()
            mock_client.chat.completions.create.side_effect = Exception("LLM connection error")
            mock_openai_class.return_value = mock_client
            
            # Initialize system
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(knowledge_base, embeddings_cache)
            
            ollama_client = EnhancedOllamaClient()
            rag_interface = IntelligentRAGInterface(
                ollama_client.llm_client,
                search_engine,
                "You are a helpful AI assistant."
            )
            
            # Test conversation with LLM errors
            response = rag_interface.chat_with_documents("What is AI?")
            
            # Should get error message instead of crashing
            assert isinstance(response, str)
            assert "error" in response.lower()

    @pytest.mark.slow
    def test_conversation_performance_with_large_context(self, temp_dir):
        """Test conversation performance with many context documents"""
        knowledge_base = os.path.join(temp_dir, "large_kb.txt")
        embeddings_cache = os.path.join(temp_dir, "large_embeddings.json")
        
        # Create large knowledge base
        large_chunks = TEST_CHUNKS * 20  # 100 chunks
        
        with open(knowledge_base, 'w') as f:
            for chunk in large_chunks:
                f.write(chunk + "\n")
        
        with patch('ollama.embeddings') as mock_embeddings, \
             patch('src.integrations.ollama_client.OpenAI') as mock_openai_class:
            
            mock_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]}
            
            mock_client = Mock()
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "Response to large context query"
            mock_client.chat.completions.create.return_value = mock_response
            mock_openai_class.return_value = mock_client
            
            # Initialize system
            search_engine = SemanticSearchEngine()
            search_engine.initialize_from_knowledge_base(knowledge_base, embeddings_cache)
            
            ollama_client = EnhancedOllamaClient()
            rag_interface = IntelligentRAGInterface(
                ollama_client.llm_client,
                search_engine,
                "You are a helpful AI assistant."
            )
            
            # Test with different context limits
            response1 = rag_interface.chat_with_documents("What is AI?", max_context_items=5)
            response2 = rag_interface.chat_with_documents("What is machine learning?", max_context_items=10)
            
            # Both should work despite large knowledge base
            assert isinstance(response1, str)
            assert isinstance(response2, str)
            
            # Verify both calls were made
            assert mock_client.chat.completions.create.call_count == 2