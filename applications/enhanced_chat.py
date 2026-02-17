#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.core.vector_engine import SemanticSearchEngine
from src.core.chat_interface import IntelligentRAGInterface
from src.integrations.ollama_client import EnhancedOllamaClient
from src.interfaces.cli_manager import create_standard_cli_interface
from src.utils.configuration import ConfigurationManager


def initialize_enhanced_assistant():
    cli = create_standard_cli_interface()
    cli.setup_document_chat_interface()
    
    parsed_data = cli.parse_and_validate_args()
    args = parsed_data['args']
    config = parsed_data['config']
    
    cli.display_startup_info(config)
    
    try:
        cli.output.print_info("🚀 Initializing Enhanced Document Assistant with Query Optimization...")
        
        cli.output.print_info("🔧 Setting up advanced Ollama client...")
        ollama_client = EnhancedOllamaClient(
            base_url=config.get('ollama_config', {}).get('base_url', 'http://localhost:11434/v1'),
            api_key=config.get('ollama_config', {}).get('api_key', 'qwen3:8b')
        )
        
        selected_model = config.get('llm_model', 'qwen3:8b')
        ollama_client.set_default_model(selected_model)
        
        cli.output.print_info(f"🤖 Using model: {selected_model}")
        
        
        cli.output.print_info("🧠 Initializing advanced semantic search engine...")
        search_engine = SemanticSearchEngine(
            embedding_model=config.get('embedding_model', 'qwen3-embedding')
        )
        
        knowledge_base_path = config.get('knowledge_base_file', 'data/knowledge_base.txt')
        embeddings_cache_path = config.get('embeddings_cache_file', 'data/embeddings_cache.json')
        
        if getattr(args, 'clear_cache', False) and os.path.exists(embeddings_cache_path):
            cli.output.print_info("🗑️ Clearing embeddings cache for fresh start...")
            os.remove(embeddings_cache_path)
        
        search_engine.initialize_from_knowledge_base(knowledge_base_path, embeddings_cache_path)
        
        cli.output.print_info("💡 Configuring intelligent RAG interface with query enhancement...")
        enhanced_system_message = config.get('system_message', 
            "You are an advanced AI assistant specialized in document analysis and information extraction. "
            "Provide comprehensive, accurate responses based on the retrieved context. When the context "
            "doesn't fully answer the question, clearly state what information is available and what might be missing. "
            "Use your general knowledge to supplement the context when helpful, but always prioritize the provided documents."
        )
        
        rag_interface = IntelligentRAGInterface(
            ollama_client.llm_client, 
            search_engine, 
            enhanced_system_message
        )
        
        force_disable_enhancement = getattr(args, 'no_rewrite', False)
        if not force_disable_enhancement:
            rag_interface.enable_smart_query_rewriting(True)
            cli.output.print_success("✨ Query enhancement ENABLED - Your questions will be intelligently optimized for better document retrieval")
        else:
            rag_interface.enable_smart_query_rewriting(False)
            cli.output.print_info("📝 Query enhancement DISABLED per user request")
        
        max_context = getattr(args, 'max_context', config.get('max_context_documents', 7))
        cli.output.print_info(f"📚 Maximum context documents: {max_context}")
        
        cli.output.print_success("🎯 Enhanced Document Assistant is ready!")
        cli.output.print_info("💡 Pro tip: Ask follow-up questions to build context and get more relevant answers")
        
        chat_manager = cli.create_chat_manager(rag_interface)
        
        original_chat_method = chat_manager.rag_interface.chat_with_documents
        
        def enhanced_chat_method(user_input: str) -> str:
            return original_chat_method(user_input, max_context)
        
        chat_manager.rag_interface.chat_with_documents = enhanced_chat_method
        
        chat_manager.start_chat_session()
        
    except KeyboardInterrupt:
        cli.handle_graceful_shutdown()
    except Exception as e:
        cli.handle_graceful_shutdown(f"Enhanced assistant initialization error: {str(e)}")


if __name__ == "__main__":
    initialize_enhanced_assistant()