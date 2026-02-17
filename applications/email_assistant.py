#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.core.vector_engine import SemanticSearchEngine
from src.core.chat_interface import IntelligentRAGInterface
from src.integrations.ollama_client import EnhancedOllamaClient
from src.interfaces.cli_manager import create_standard_cli_interface
from src.utils.configuration import ConfigurationManager


def initialize_email_assistant():
    cli = create_standard_cli_interface()
    cli.setup_document_chat_interface()
    
    parsed_data = cli.parse_and_validate_args()
    args = parsed_data['args']
    config = parsed_data['config']
    
    cli.display_startup_info(config)
    
    try:
        cli.output.print_info("📧 Initializing Email Intelligence Assistant...")
        
        cli.output.print_info("🔧 Setting up Ollama client for email analysis...")
        ollama_client = EnhancedOllamaClient(
            base_url=config.get('ollama_config', {}).get('base_url', 'http://localhost:11434/v1'),
            api_key=config.get('ollama_config', {}).get('api_key', 'qwen3:8b')
        )
        
        selected_model = config.get('llm_model', 'qwen3:8b')
        ollama_client.set_default_model(selected_model)
        
        cli.output.print_info(f"🤖 Email analysis model: {selected_model}")
        
        if not ollama_client.validate_model_availability(selected_model):
            cli.output.print_warning(f"⚠️ Model '{selected_model}' connectivity issue. Continuing...")
        else:
            cli.output.print_success(f"✅ Model '{selected_model}' ready for email analysis")
        
        cli.output.print_info("🧠 Initializing email-optimized semantic search...")
        search_engine = SemanticSearchEngine(
            embedding_model=config.get('embedding_model', 'qwen3-embedding')
        )
        
        knowledge_base_path = config.get('knowledge_base_file', 'data/knowledge_base.txt')
        embeddings_cache_path = config.get('embeddings_cache_file', 'data/embeddings_cache.json')
        
        if getattr(args, 'clear_cache', False) and os.path.exists(embeddings_cache_path):
            cli.output.print_info("🗑️ Clearing email embeddings cache...")
            os.remove(embeddings_cache_path)
        
        if not os.path.exists(knowledge_base_path):
            cli.output.print_error(f"📭 No email data found at '{knowledge_base_path}'")
            cli.output.print_info("💡 Run the email collection tool first to gather your emails:")
            cli.output.print_info("   python -m src.integrations.email_collector")
            cli.handle_graceful_shutdown()
        
        search_engine.initialize_from_knowledge_base(knowledge_base_path, embeddings_cache_path)
        
        cli.output.print_info("📊 Setting up email-focused RAG interface...")
        email_system_message = """You are an intelligent email assistant specialized in analyzing and retrieving information from email communications. 

Your capabilities include:
- Finding specific emails based on content, sender, or topic
- Summarizing email conversations and threads
- Extracting key information, dates, and action items from emails
- Identifying patterns in communication
- Helping with email-based research and organization

When responding:
- Be specific about which emails or time periods you're referencing
- Highlight important dates, names, and action items
- If asked about sensitive information, remind the user to verify before sharing
- Provide context about the email source when relevant"""

        rag_interface = IntelligentRAGInterface(
            ollama_client.llm_client, 
            search_engine, 
            email_system_message
        )
        
        enable_query_enhancement = not getattr(args, 'no_rewrite', False)
        rag_interface.enable_smart_query_rewriting(enable_query_enhancement)
        
        if enable_query_enhancement:
            cli.output.print_success("✨ Email query enhancement enabled - complex email searches will be optimized")
        else:
            cli.output.print_info("📝 Direct email search mode enabled")
        
        max_email_context = getattr(args, 'max_context', config.get('max_context_documents', 5))
        cli.output.print_info(f"📧 Maximum email context: {max_email_context} email segments")
        
        cli.output.print_success("📬 Email Intelligence Assistant is ready!")
        cli.output.print_info("💡 Try asking: 'What emails did I get about [topic]?' or 'Summarize my recent conversations'")
        
        chat_manager = cli.create_chat_manager(rag_interface)
        
        original_chat_method = chat_manager.rag_interface.chat_with_documents
        
        def email_optimized_chat(user_input: str) -> str:
            return original_chat_method(user_input, max_email_context)
        
        chat_manager.rag_interface.chat_with_documents = email_optimized_chat
        
        chat_manager.start_chat_session()
        
    except KeyboardInterrupt:
        cli.handle_graceful_shutdown()
    except Exception as e:
        cli.handle_graceful_shutdown(f"Email assistant initialization error: {str(e)}")


if __name__ == "__main__":
    initialize_email_assistant()