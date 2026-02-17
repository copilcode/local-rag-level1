# 🧠 Intelligent Document Assistant

A powerful, privacy-first document analysis and chat system powered by local AI models through Ollama. Transform your documents, emails, and knowledge base into an intelligent assistant that understands context and provides accurate, relevant answers.

## ✨ Key Features

- **🏠 100% Local Processing** - All AI processing happens on your machine using Ollama
- **📚 Multi-Format Support** - PDF, TXT, JSON, and HTML document processing
- **📧 Email Intelligence** - Import and analyze emails from Gmail and Outlook
- **🧠 Advanced RAG** - Retrieval-Augmented Generation with query optimization
- **💬 Contextual Conversations** - Maintains conversation history for follow-up questions
- **🎯 Smart Query Enhancement** - Automatically improves vague questions for better retrieval
- **⚡ Efficient Caching** - Smart embedding cache for fast startup times
- **🖥️ Multiple Interfaces** - Command-line chat and GUI file upload

## 🚀 Quick Start

### 1. Prerequisites

- **Python 3.8+** 
- **Ollama** - Install from [ollama.com](https://ollama.com/download)

### 2. Installation

```bash
# Clone the repository
git clone <repository-url>
cd intelligent-document-assistant

# Install dependencies
pip install -r requirements.txt

# Install Ollama models
ollama pull llama3
ollama pull qwen3-embedding
```

### 3. Configuration

```bash
# Copy environment template
cp config/.env.template .env

# Edit .env with your preferences (optional)
nano .env
```

### 4. Upload Documents

```bash
# Launch the document upload interface
python -m src.interfaces.file_uploader
```

### 5. Start Chatting

```bash
# Enhanced chat with query optimization
python applications/enhanced_chat.py

# Standard document chat
python applications/document_chat.py

# Email assistant (after collecting emails)
python applications/email_assistant.py
```

## 📧 Email Setup (Optional)

### Gmail Setup
1. Enable 2-factor authentication
2. Generate an App Password: Google Account → Security → 2-Step Verification → App Passwords
3. Add credentials to `.env`:
```env
GMAIL_USERNAME=your.email@gmail.com
GMAIL_PASSWORD=your-app-password
```

### Outlook Setup
1. Add credentials to `.env`:
```env
OUTLOOK_USERNAME=your.email@outlook.com
OUTLOOK_PASSWORD=your-password
```

### Collect Emails
```bash
# Collect all recent emails
python -m src.integrations.email_collector

# Collect emails with filters
python -m src.integrations.email_collector --keyword "project" --startdate "01.01.2024" --enddate "31.12.2024"
```

## 🎮 Usage Examples

### Document Analysis
```bash
python applications/enhanced_chat.py --model llama3 --max-context 5
```
**Example conversation:**
```
🤔 Ask a question: What are the main topics covered in my documents?
🤖 Based on your documents, the main topics include...

🤔 Follow-up: Can you provide more details about topic X?
🤖 Regarding topic X, here are the key details from your documents...
```

### Email Intelligence
```bash
python applications/email_assistant.py
```
**Example queries:**
- "What emails did I receive about the budget proposal?"
- "Summarize my conversations with John from last month"
- "Find action items from my project emails"

## ⚙️ Advanced Configuration

### Model Options
```bash
# Use different models
python applications/enhanced_chat.py --model mistral
python applications/enhanced_chat.py --model codellama

# List available models
ollama list
```

### Custom Configuration
Edit `config/settings.yaml`:
```yaml
llm_model: llama3
embedding_model: qwen3-embedding
max_context_documents: 7
system_message: "Your custom system prompt here"
chunking_config:
  max_chunk_size: 1000
  overlap_size: 100
```

## 🛠️ Command Line Options

### Document Chat Applications
```bash
# Basic options
--config CONFIG_FILE     # Custom configuration file
--model MODEL_NAME       # Override default model
--verbose               # Enable detailed logging

# Enhanced chat specific
--no-rewrite           # Disable query optimization
--max-context N        # Maximum context documents
--clear-cache         # Clear embedding cache
```

### Email Collection
```bash
python -m src.integrations.email_collector [OPTIONS]

Options:
  --keyword KEYWORD     # Filter emails by content
  --startdate DATE      # Start date (DD.MM.YYYY)
  --enddate DATE        # End date (DD.MM.YYYY)
  --storage PATH        # Output file path
```

## 🧪 Testing

The project includes comprehensive test coverage with unit tests, integration tests, and performance tests.

### Quick Test Commands

```bash
# Run all tests
make test

# Run specific test types
make test-unit           # Unit tests only
make test-integration    # Integration tests only  
make test-coverage       # Tests with coverage report

# Using the test runner
python run_tests.py --quick      # Fast unit tests
python run_tests.py --all        # All tests
python run_tests.py --ci         # Full CI suite
```

### Test Structure

```
tests/
├── unit/                    # Unit tests
│   ├── core/               # Core functionality tests
│   ├── integrations/       # Integration module tests
│   ├── interfaces/         # UI interface tests
│   └── utils/             # Utility module tests
├── integration/            # Integration tests
├── fixtures/              # Test data and fixtures
└── mocks/                # Mock objects and clients
```

### Test Categories

- **Unit Tests**: Fast, isolated component tests
- **Integration Tests**: End-to-end workflow tests  
- **Slow Tests**: Performance and stress tests
- **Ollama Tests**: Tests requiring Ollama server

### Running Tests

**Basic Usage:**
```bash
# Quick development tests
python run_tests.py --quick

# Full test suite with coverage
python run_tests.py --all --coverage

# Integration tests only
python run_tests.py --integration

# Run specific test file
python run_tests.py --specific tests/unit/core/test_document_processor.py
```

**Quality Checks:**
```bash
# Linting and formatting
python run_tests.py --lint

# Type checking
python run_tests.py --type-check

# Complete CI pipeline
python run_tests.py --ci
```

### Test Configuration

Tests are configured via `pytest.ini` with the following markers:
- `integration`: Integration tests (may be slow)
- `slow`: Performance/stress tests
- `ollama`: Tests requiring Ollama server
- `gui`: Tests requiring GUI components

### Coverage Reports

```bash
# Generate HTML coverage report
python run_tests.py --coverage-report

# View report
open htmlcov/index.html
```

## 🔧 Troubleshooting

### Common Issues

**Ollama Connection Failed**
```bash
# Check if Ollama is running
ollama serve

# Test model availability
ollama run llama3 "Hello"
```

**Memory Issues**
```bash
# Use a smaller model
python applications/document_chat.py --model phi3

# Reduce context documents
python applications/enhanced_chat.py --max-context 3
```

**Slow Performance**
- Ensure embeddings cache exists (`data/embeddings_cache.json`)
- Use SSD storage for better I/O performance
- Consider using a faster embedding model

**Test Failures**
```bash
# Clean test cache and rerun
python run_tests.py --cleanup
python run_tests.py --quick

# Run specific failing test with verbose output
python run_tests.py --specific tests/unit/core/ -v
```

### Performance Tips

1. **First Run**: Initial embedding generation takes time but subsequent runs are fast
2. **Model Selection**: `llama3` offers best quality, `phi3` is faster for simple queries
3. **Context Size**: Balance between relevance (higher) and speed (lower)
4. **Cache Management**: Keep embeddings cache unless documents change significantly
5. **Test Performance**: Use `--quick` for development, full suite for CI/CD

## 🤝 Contributing

This is a rewritten and enhanced version of a local RAG system. Key improvements include:
- Modular architecture for better maintainability  
- Advanced query optimization
- Enhanced error handling and user feedback
- Comprehensive configuration management
- Professional CLI interfaces

## 📄 License

This project is distributed under the same license as the original project.

## 🙏 Acknowledgments

- Built on top of [Ollama](https://ollama.com/) for local LLM inference
- Uses OpenAI-compatible API for seamless integration
- Inspired by modern RAG architectures and best practices

---

**Ready to transform your documents into an intelligent assistant?**
Start by uploading your first document and asking questions! 🚀