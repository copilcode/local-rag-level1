import pytest
from unittest.mock import Mock, MagicMock, patch

from src.core.chat_interface import QueryOptimizer, ConversationManager, IntelligentRAGInterface


class TestQueryOptimizer:
    
    def test_init(self):
        mock_llm_client = Mock()
        optimizer = QueryOptimizer(mock_llm_client)
        
        assert optimizer.llm_client == mock_llm_client

    def test_enhance_user_query_success(self, conversation_history):
        mock_llm_client = Mock()
        mock_llm_client.generate_completion.return_value = "Enhanced query about machine learning algorithms"
        
        optimizer = QueryOptimizer(mock_llm_client)
        
        enhanced = optimizer.enhance_user_query(
            "What is ML?", 
            conversation_history
        )
        
        assert enhanced == "Enhanced query about machine learning algorithms"
        mock_llm_client.generate_completion.assert_called_once()

    def test_enhance_user_query_error(self):
        mock_llm_client = Mock()
        mock_llm_client.generate_completion.side_effect = Exception("LLM error")
        
        optimizer = QueryOptimizer(mock_llm_client)
        original_query = "What is AI?"
        
        enhanced = optimizer.enhance_user_query(original_query, [])
        
        # Should return original query on error
        assert enhanced == original_query

    def test_enhance_user_query_empty_history(self):
        mock_llm_client = Mock()
        mock_llm_client.generate_completion.return_value = "Enhanced query"
        
        optimizer = QueryOptimizer(mock_llm_client)
        
        enhanced = optimizer.enhance_user_query("test query", [])
        
        assert enhanced == "Enhanced query"


class TestConversationManager:
    
    def test_init(self):
        mock_llm_client = Mock()
        system_prompt = "Test system prompt"
        
        manager = ConversationManager(mock_llm_client, system_prompt)
        
        assert manager.llm_client == mock_llm_client
        assert manager.system_prompt == system_prompt
        assert manager.conversation_history == []
        assert manager.query_optimizer is None

    def test_enable_query_optimization(self):
        mock_llm_client = Mock()
        manager = ConversationManager(mock_llm_client, "test")
        
        # Enable optimization
        manager.enable_query_optimization(True)
        assert manager.query_optimizer is not None
        assert isinstance(manager.query_optimizer, QueryOptimizer)
        
        # Disable optimization
        manager.enable_query_optimization(False)
        assert manager.query_optimizer is None

    def test_add_user_message(self):
        mock_llm_client = Mock()
        manager = ConversationManager(mock_llm_client, "test")
        
        manager.add_user_message("Hello")
        
        assert len(manager.conversation_history) == 1
        assert manager.conversation_history[0] == {"role": "user", "content": "Hello"}

    def test_add_assistant_message(self):
        mock_llm_client = Mock()
        manager = ConversationManager(mock_llm_client, "test")
        
        manager.add_assistant_message("Hi there!")
        
        assert len(manager.conversation_history) == 1
        assert manager.conversation_history[0] == {"role": "assistant", "content": "Hi there!"}

    def test_process_user_input_without_optimization(self):
        mock_llm_client = Mock()
        mock_llm_client.generate_completion.return_value = "Assistant response"
        
        manager = ConversationManager(mock_llm_client, "Test system")
        
        response = manager.process_user_input("User query", ["context1", "context2"])
        
        assert response == "Assistant response"
        assert len(manager.conversation_history) == 2  # User message + assistant response
        mock_llm_client.generate_completion.assert_called_once()

    def test_process_user_input_with_optimization(self):
        mock_llm_client = Mock()
        mock_llm_client.generate_completion.return_value = "Assistant response"
        
        manager = ConversationManager(mock_llm_client, "Test system")
        manager.enable_query_optimization(True)
        
        # Mock the query optimizer
        manager.query_optimizer = Mock()
        manager.query_optimizer.enhance_user_query.return_value = "Enhanced query"
        
        # Add some conversation history to trigger optimization
        manager.add_user_message("Previous message")
        manager.add_assistant_message("Previous response")
        
        response = manager.process_user_input("User query", ["context"])
        
        assert response == "Assistant response"
        manager.query_optimizer.enhance_user_query.assert_called_once()

    def test_process_user_input_no_context(self):
        mock_llm_client = Mock()
        mock_llm_client.generate_completion.return_value = "Response without context"
        
        manager = ConversationManager(mock_llm_client, "Test system")
        
        response = manager.process_user_input("Query", [])
        
        assert response == "Response without context"
        # Verify the user message doesn't contain "Relevant Context:"
        user_message = manager.conversation_history[0]["content"]
        assert "Relevant Context:" not in user_message

    def test_process_user_input_llm_error(self):
        mock_llm_client = Mock()
        mock_llm_client.generate_completion.side_effect = Exception("LLM connection error")
        
        manager = ConversationManager(mock_llm_client, "Test system")
        
        response = manager.process_user_input("Query", ["context"])
        
        assert "Error processing request" in response
        assert len(manager.conversation_history) == 2  # Error response still added

    def test_clear_conversation_history(self):
        mock_llm_client = Mock()
        manager = ConversationManager(mock_llm_client, "test")
        
        # Add some history
        manager.add_user_message("Message 1")
        manager.add_assistant_message("Response 1")
        assert len(manager.conversation_history) == 2
        
        # Clear history
        manager.clear_conversation_history()
        assert manager.conversation_history == []


class TestIntelligentRAGInterface:
    
    def test_init(self):
        mock_llm_client = Mock()
        mock_retrieval_engine = Mock()
        system_message = "Test system message"
        
        interface = IntelligentRAGInterface(mock_llm_client, mock_retrieval_engine, system_message)
        
        assert interface.retrieval_engine == mock_retrieval_engine
        assert isinstance(interface.conversation_manager, ConversationManager)
        assert interface.conversation_manager.system_prompt == system_message

    def test_enable_smart_query_rewriting(self):
        mock_llm_client = Mock()
        mock_retrieval_engine = Mock()
        
        interface = IntelligentRAGInterface(mock_llm_client, mock_retrieval_engine, "test")
        
        # Enable rewriting
        interface.enable_smart_query_rewriting(True)
        assert interface.conversation_manager.query_optimizer is not None
        
        # Disable rewriting
        interface.enable_smart_query_rewriting(False)
        assert interface.conversation_manager.query_optimizer is None

    def test_chat_with_documents_no_optimization(self):
        mock_llm_client = Mock()
        mock_retrieval_engine = Mock()
        mock_retrieval_engine.retrieve_relevant_context.return_value = ["relevant doc 1", "relevant doc 2"]
        
        interface = IntelligentRAGInterface(mock_llm_client, mock_retrieval_engine, "test")
        
        with patch.object(interface.conversation_manager, 'process_user_input') as mock_process:
            mock_process.return_value = "Final response"
            
            response = interface.chat_with_documents("User input", max_context_items=3)
        
        assert response == "Final response"
        mock_retrieval_engine.retrieve_relevant_context.assert_called_once_with("User input", 3)
        mock_process.assert_called_once_with("User input", ["relevant doc 1", "relevant doc 2"])

    def test_chat_with_documents_with_optimization(self):
        mock_llm_client = Mock()
        mock_retrieval_engine = Mock()
        mock_retrieval_engine.retrieve_relevant_context.return_value = ["context"]
        
        interface = IntelligentRAGInterface(mock_llm_client, mock_retrieval_engine, "test")
        interface.enable_smart_query_rewriting(True)
        
        # Mock query optimizer
        interface.conversation_manager.query_optimizer = Mock()
        interface.conversation_manager.query_optimizer.enhance_user_query.return_value = "Enhanced query"
        
        # Add conversation history to trigger optimization
        interface.conversation_manager.add_user_message("Previous")
        interface.conversation_manager.add_assistant_message("Response")
        
        with patch.object(interface.conversation_manager, 'process_user_input') as mock_process:
            mock_process.return_value = "Final response"
            
            response = interface.chat_with_documents("User input")
        
        # Should use enhanced query for retrieval
        mock_retrieval_engine.retrieve_relevant_context.assert_called_once_with("Enhanced query", 5)
        mock_process.assert_called_once_with("User input", ["context"])

    def test_chat_with_documents_no_context_found(self):
        mock_llm_client = Mock()
        mock_retrieval_engine = Mock()
        mock_retrieval_engine.retrieve_relevant_context.return_value = []
        
        interface = IntelligentRAGInterface(mock_llm_client, mock_retrieval_engine, "test")
        
        with patch.object(interface.conversation_manager, 'process_user_input') as mock_process:
            mock_process.return_value = "Response without context"
            
            response = interface.chat_with_documents("User input")
        
        mock_process.assert_called_once_with("User input", [])

    def test_reset_conversation(self):
        mock_llm_client = Mock()
        mock_retrieval_engine = Mock()
        
        interface = IntelligentRAGInterface(mock_llm_client, mock_retrieval_engine, "test")
        
        # Add some conversation history
        interface.conversation_manager.add_user_message("Test message")
        assert len(interface.conversation_manager.conversation_history) == 1
        
        # Reset conversation
        interface.reset_conversation()
        assert len(interface.conversation_manager.conversation_history) == 0

    def test_chat_with_documents_custom_max_context(self):
        mock_llm_client = Mock()
        mock_retrieval_engine = Mock()
        mock_retrieval_engine.retrieve_relevant_context.return_value = []
        
        interface = IntelligentRAGInterface(mock_llm_client, mock_retrieval_engine, "test")
        
        with patch.object(interface.conversation_manager, 'process_user_input') as mock_process:
            mock_process.return_value = "Response"
            
            interface.chat_with_documents("User input", max_context_items=10)
        
        # Verify custom max_context_items is passed to retrieval engine
        mock_retrieval_engine.retrieve_relevant_context.assert_called_once_with("User input", 10)