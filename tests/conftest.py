import pytest
import tempfile
import os
import shutil
from unittest.mock import Mock, MagicMock
import torch
import json

# Test fixtures and configuration


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_text():
    """Sample text for testing document processing"""
    return """
    This is a sample document for testing purposes. It contains multiple sentences 
    to test text chunking functionality. The document discusses artificial intelligence 
    and machine learning concepts. It also covers natural language processing techniques 
    and their applications in modern software systems.
    
    Another paragraph talks about vector embeddings and semantic search capabilities.
    These technologies enable better document retrieval and understanding of user queries.
    """


@pytest.fixture
def sample_chunks():
    """Sample text chunks for testing"""
    return [
        "This is a sample document for testing purposes. It contains multiple sentences to test text chunking functionality.",
        "The document discusses artificial intelligence and machine learning concepts.",
        "It also covers natural language processing techniques and their applications in modern software systems.",
        "Another paragraph talks about vector embeddings and semantic search capabilities.",
        "These technologies enable better document retrieval and understanding of user queries."
    ]


@pytest.fixture
def sample_embeddings():
    """Sample embeddings for testing vector operations"""
    return torch.tensor([
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [0.2, 0.3, 0.4, 0.5, 0.6],
        [0.3, 0.4, 0.5, 0.6, 0.7],
        [0.4, 0.5, 0.6, 0.7, 0.8],
        [0.5, 0.6, 0.7, 0.8, 0.9]
    ])


@pytest.fixture
def sample_config():
    """Sample configuration for testing"""
    return {
        'knowledge_base_file': 'test_knowledge_base.txt',
        'embeddings_cache_file': 'test_embeddings.json',
        'llm_model': 'llama3',
        'embedding_model': 'qwen3-embedding',
        'max_context_documents': 5,
        'system_message': 'Test system message',
        'ollama_config': {
            'base_url': 'http://localhost:11434/v1',
            'api_key': 'test-key',
            'timeout': 30,
            'max_retries': 3
        },
        'chunking_config': {
            'max_chunk_size': 500,
            'overlap_size': 50,
            'split_on_sentences': True
        }
    }


@pytest.fixture
def mock_ollama_client():
    """Mock Ollama client for testing"""
    mock_client = Mock()
    
    # Mock embeddings response
    mock_client.embeddings.return_value = {
        "embedding": [0.1, 0.2, 0.3, 0.4, 0.5]
    }
    
    return mock_client


@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for testing"""
    mock_client = Mock()
    
    # Mock chat completion response
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = "Test response from model"
    
    mock_client.chat.completions.create.return_value = mock_response
    
    return mock_client


@pytest.fixture
def test_pdf_content():
    """Sample PDF content for testing"""
    return "This is sample PDF content that would be extracted from a PDF file. It contains information about testing document processing capabilities."


@pytest.fixture
def test_json_data():
    """Sample JSON data for testing"""
    return {
        "title": "Test Document",
        "content": "This is test JSON content for document processing",
        "metadata": {
            "author": "Test Author",
            "created": "2024-01-01"
        },
        "sections": [
            {"name": "Introduction", "text": "Introduction text"},
            {"name": "Body", "text": "Main body content"},
            {"name": "Conclusion", "text": "Conclusion text"}
        ]
    }


@pytest.fixture
def test_html_content():
    """Sample HTML content for testing"""
    return """
    <html>
    <head><title>Test Document</title></head>
    <body>
        <h1>Test HTML Document</h1>
        <p>This is a paragraph with <strong>bold</strong> text.</p>
        <div>
            <p>Another paragraph in a div.</p>
            <ul>
                <li>List item 1</li>
                <li>List item 2</li>
            </ul>
        </div>
        <script>console.log('This should be removed');</script>
    </body>
    </html>
    """


@pytest.fixture
def sample_email_content():
    """Sample email content for testing"""
    return """From: test@example.com
To: recipient@example.com
Subject: Test Email
Date: Mon, 1 Jan 2024 12:00:00 +0000

This is a test email message with some content.
It has multiple lines and discusses project updates.

Best regards,
Test User

> On previous email wrote:
> This is quoted content that should be cleaned.
"""


@pytest.fixture
def conversation_history():
    """Sample conversation history for testing"""
    return [
        {"role": "user", "content": "What is artificial intelligence?"},
        {"role": "assistant", "content": "Artificial intelligence is a field of computer science..."},
        {"role": "user", "content": "Can you tell me more about machine learning?"},
        {"role": "assistant", "content": "Machine learning is a subset of AI..."}
    ]


@pytest.fixture(autouse=True)
def cleanup_test_files():
    """Automatically cleanup test files after each test"""
    yield
    
    # Clean up any test files that might have been created
    test_files = [
        'test_knowledge_base.txt',
        'test_embeddings.json',
        'test_config.yaml',
        'test_vault.txt'
    ]
    
    for file in test_files:
        if os.path.exists(file):
            os.remove(file)


# Pytest configuration
def pytest_configure(config):
    """Configure pytest with custom markers"""
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "slow: marks tests as slow running"
    )
    config.addinivalue_line(
        "markers", "ollama: marks tests that require Ollama"
    )