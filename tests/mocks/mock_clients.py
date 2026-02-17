"""Mock clients and external dependencies for testing"""

from unittest.mock import Mock, MagicMock
from typing import List, Dict, Any
import torch


class MockOllamaClient:
    """Mock Ollama client for testing"""
    
    def __init__(self):
        self.embeddings_calls = []
        self.embedding_responses = {}
        
    def embeddings(self, model: str, prompt: str) -> Dict[str, Any]:
        """Mock embeddings endpoint"""
        self.embeddings_calls.append((model, prompt))
        
        # Return different embeddings based on content
        if "artificial intelligence" in prompt.lower():
            return {"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]}
        elif "machine learning" in prompt.lower():
            return {"embedding": [0.2, 0.3, 0.4, 0.5, 0.6]}
        elif "neural network" in prompt.lower():
            return {"embedding": [0.3, 0.4, 0.5, 0.6, 0.7]}
        else:
            return {"embedding": [0.1, 0.1, 0.1, 0.1, 0.1]}


class MockOpenAIClient:
    """Mock OpenAI-compatible client for testing"""
    
    def __init__(self):
        self.chat_calls = []
        self.models = Mock()
        self.models.list.return_value = Mock(data=[
            Mock(id="llama3"),
            Mock(id="mistral"), 
            Mock(id="codellama")
        ])
        
    def create_chat_completion_response(self, content: str) -> Mock:
        """Create a mock chat completion response"""
        response = Mock()
        response.choices = [Mock()]
        response.choices[0].message = Mock()
        response.choices[0].message.content = content
        response.choices[0].delta = Mock()
        response.choices[0].delta.content = content
        return response
    
    @property
    def chat(self):
        """Mock chat property"""
        chat_mock = Mock()
        completions_mock = Mock()
        
        def create_completion(*args, **kwargs):
            self.chat_calls.append((args, kwargs))
            
            # Extract messages to generate appropriate response
            messages = kwargs.get('messages', [])
            user_message = ""
            for msg in messages:
                if msg.get('role') == 'user':
                    user_message = msg.get('content', '')
                    break
            
            # Generate different responses based on input
            if "what is ai" in user_message.lower():
                content = "AI is artificial intelligence, the simulation of human intelligence in machines."
            elif "machine learning" in user_message.lower():
                content = "Machine learning is a subset of AI that enables computers to learn from data."
            elif "error" in user_message.lower():
                raise Exception("Mock LLM error")
            else:
                content = f"This is a response to: {user_message}"
                
            return self.create_chat_completion_response(content)
        
        completions_mock.create = create_completion
        chat_mock.completions = completions_mock
        return chat_mock


class MockEmbeddingGenerator:
    """Mock embedding generator for testing"""
    
    def __init__(self, model_name: str = 'qwen3-embedding'):
        self.model_name = model_name
        self.embedding_calls = []
        
    def create_single_embedding(self, text: str) -> List[float]:
        """Mock single embedding generation"""
        self.embedding_calls.append(text)
        
        # Generate deterministic embeddings based on text hash
        hash_val = hash(text) % 100
        return [float(i + hash_val) / 100 for i in range(5)]
    
    def create_batch_embeddings(self, text_list: List[str]) -> List[List[float]]:
        """Mock batch embedding generation"""
        return [self.create_single_embedding(text) for text in text_list]


class MockVectorDatabase:
    """Mock vector database for testing"""
    
    def __init__(self):
        self.document_embeddings = torch.tensor([])
        self.document_contents = []
        self.cache_operations = []
        
    def load_embeddings_from_cache(self, cache_file_path: str) -> bool:
        """Mock cache loading"""
        self.cache_operations.append(('load', cache_file_path))
        return cache_file_path.endswith('existing_cache.json')
    
    def save_embeddings_to_cache(self, cache_file_path: str) -> None:
        """Mock cache saving"""
        self.cache_operations.append(('save', cache_file_path))
    
    def build_vector_index(self, documents: List[str], cache_file_path: str) -> None:
        """Mock vector index building"""
        self.document_contents = documents
        # Create mock embeddings
        embeddings = [[float(i + j) / 10 for j in range(5)] for i in range(len(documents))]
        self.document_embeddings = torch.tensor(embeddings)
        
    def find_similar_documents(self, query: str, top_k: int = 5) -> List[str]:
        """Mock similarity search"""
        if not self.document_contents:
            return []
        
        # Return first k documents for simplicity
        return self.document_contents[:min(top_k, len(self.document_contents))]


class MockSemanticSearchEngine:
    """Mock semantic search engine for testing"""
    
    def __init__(self, embedding_model: str = 'qwen3-embedding'):
        self.embedding_model = embedding_model
        self.initialization_calls = []
        self.search_calls = []
        self.mock_documents = []
        
    def initialize_from_knowledge_base(self, knowledge_base_path: str, cache_path: str) -> None:
        """Mock initialization"""
        self.initialization_calls.append((knowledge_base_path, cache_path))
        
    def retrieve_relevant_context(self, query: str, max_results: int = 5) -> List[str]:
        """Mock context retrieval"""
        self.search_calls.append((query, max_results))
        
        # Return mock relevant documents
        if "artificial intelligence" in query.lower():
            return [
                "AI is a field of computer science that aims to create intelligent machines.",
                "Machine learning is a subset of artificial intelligence."
            ]
        elif "machine learning" in query.lower():
            return [
                "Machine learning algorithms learn from data to make predictions.",
                "Supervised learning uses labeled training data."
            ]
        else:
            return self.mock_documents[:max_results]
    
    def set_mock_documents(self, documents: List[str]) -> None:
        """Set mock documents for testing"""
        self.mock_documents = documents


class MockConversationManager:
    """Mock conversation manager for testing"""
    
    def __init__(self):
        self.conversation_history = []
        self.system_prompt = "Mock system prompt"
        self.query_optimizer = None
        self.processing_calls = []
        
    def enable_query_optimization(self, enable: bool = True) -> None:
        """Mock query optimization toggle"""
        self.query_optimizer = MockQueryOptimizer() if enable else None
        
    def process_user_input(self, user_query: str, retrieved_context: List[str]) -> str:
        """Mock user input processing"""
        self.processing_calls.append((user_query, retrieved_context))
        
        # Add to conversation history
        context_str = "\n".join(retrieved_context) if retrieved_context else ""
        user_content = f"{user_query}\n\nRelevant Context:\n{context_str}" if context_str else user_query
        
        self.conversation_history.append({"role": "user", "content": user_content})
        
        # Generate mock response
        response = f"Mock response to: {user_query}"
        if retrieved_context:
            response += f" (with {len(retrieved_context)} context items)"
            
        self.conversation_history.append({"role": "assistant", "content": response})
        return response
        
    def clear_conversation_history(self) -> None:
        """Mock conversation clearing"""
        self.conversation_history = []


class MockQueryOptimizer:
    """Mock query optimizer for testing"""
    
    def __init__(self):
        self.enhancement_calls = []
        
    def enhance_user_query(self, original_query: str, conversation_history: List[Dict[str, str]]) -> str:
        """Mock query enhancement"""
        self.enhancement_calls.append((original_query, len(conversation_history)))
        return f"Enhanced: {original_query}"


class MockDocumentProcessor:
    """Mock document processor for testing"""
    
    def __init__(self):
        self.extraction_calls = []
        self.save_calls = []
        
    def extract_pdf_content(self, file_path: str) -> List[str]:
        """Mock PDF extraction"""
        self.extraction_calls.append(('pdf', file_path))
        return [f"PDF content from {file_path}", "More PDF content"]
        
    def extract_text_content(self, file_path: str) -> List[str]:
        """Mock text extraction"""
        self.extraction_calls.append(('text', file_path))
        return [f"Text content from {file_path}"]
        
    def extract_json_content(self, file_path: str) -> List[str]:
        """Mock JSON extraction"""
        self.extraction_calls.append(('json', file_path))
        return [f"JSON content from {file_path}", "Additional JSON data"]
        
    def save_chunks_to_storage(self, chunks: List[str], storage_path: str) -> None:
        """Mock chunk saving"""
        self.save_calls.append((chunks, storage_path))


class MockEmailCollector:
    """Mock email collector for testing"""
    
    def __init__(self):
        self.collection_calls = []
        self.mock_emails = []
        
    def collect_from_gmail(self, username: str, password: str, search_keyword: str = "", 
                          start_date: str = None, end_date: str = None) -> None:
        """Mock Gmail collection"""
        self.collection_calls.append(('gmail', username, search_keyword, start_date, end_date))
        
    def collect_from_outlook(self, username: str, password: str, search_keyword: str = "", 
                           start_date: str = None, end_date: str = None) -> None:
        """Mock Outlook collection"""
        self.collection_calls.append(('outlook', username, search_keyword, start_date, end_date))
        
    def collect_from_environment_credentials(self, search_keyword: str = "", 
                                           start_date: str = None, end_date: str = None) -> None:
        """Mock environment-based collection"""
        self.collection_calls.append(('env', search_keyword, start_date, end_date))


def create_mock_ollama_embedding_response(text: str) -> Dict[str, Any]:
    """Helper function to create mock Ollama embedding responses"""
    # Generate deterministic embeddings based on text
    hash_val = hash(text) % 1000
    embedding = [float((hash_val + i) % 100) / 100 for i in range(384)]  # Common embedding size
    return {"embedding": embedding}


def create_mock_openai_response(content: str, model: str = "llama3") -> Mock:
    """Helper function to create mock OpenAI API responses"""
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message = Mock()
    response.choices[0].message.content = content
    response.model = model
    response.usage = Mock()
    response.usage.total_tokens = len(content.split())
    return response