#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.core.vector_engine import SemanticSearchEngine
from src.core.chat_interface import IntelligentRAGInterface
from src.integrations.ollama_client import EnhancedOllamaClient
from src.interfaces.cli_manager import create_standard_cli_interface
from src.utils.configuration import ConfigurationManager


def initialize_document_assistant():
    cli = create_standard_cli_interface()
    cli.setup_document_chat_interface()
    
    parsed_data = cli.parse_and_validate_args()
    args = parsed_data['args']
    config = parsed_data['config']
    
    cli.display_startup_info(config)
    
    try:
        cli.output.print_info("🔧 Initializing Ollama client...")
        ollama_client = EnhancedOllamaClient(
            base_url=config.get('ollama_config', {}).get('base_url', 'http://localhost:11434/v1'),
            api_key=config.get('ollama_config', {}).get('api_key', 'ollama')
        )
        
        selected_model = config.get('llm_model', 'llama3')
        ollama_client.set_default_model(selected_model)
        
        if not ollama_client.validate_model_availability(selected_model):
            cli.output.print_warning(f"Model '{selected_model}' may not be available. Proceeding anyway...")
        
        cli.output.print_info("🧠 Initializing semantic search engine...")
        search_engine = SemanticSearchEngine(
            embedding_model=config.get('embedding_model', 'qwen3-embedding')
        )
        
        knowledge_base_path = config.get('knowledge_base_file', 'data/knowledge_base.txt')
        embeddings_cache_path = config.get('embeddings_cache_file', 'data/embeddings_cache.json')
        
        if args.clear_cache and os.path.exists(embeddings_cache_path):
            cli.output.print_info(f"🗑️ Clearing embeddings cache...")
            os.remove(embeddings_cache_path)
        
        search_engine.initialize_from_knowledge_base(knowledge_base_path, embeddings_cache_path)
        
        cli.output.print_info("💬 Setting up intelligent RAG interface...")
        system_message = config.get('system_message', 
            "You are a helpful AI assistant specialized in analyzing documents and providing accurate information based on the given context."
        )
        
        rag_interface = IntelligentRAGInterface(
            ollama_client.llm_client, 
            search_engine, 
            system_message
        )
        
        enable_query_enhancement = not getattr(args, 'no_rewrite', False)
        rag_interface.enable_smart_query_rewriting(enable_query_enhancement)
        
        if enable_query_enhancement:
            cli.output.print_success("✨ Query enhancement enabled - your questions will be intelligently optimized")
        else:
            cli.output.print_info("📝 Query enhancement disabled - using direct queries")
        
        chat_manager = cli.create_chat_manager(rag_interface)
        chat_manager.start_chat_session()
        
    except KeyboardInterrupt:
        cli.handle_graceful_shutdown()
    except Exception as e:
        cli.handle_graceful_shutdown(f"Initialization error: {str(e)}")


if __name__ == "__main__":
    initialize_document_assistant()