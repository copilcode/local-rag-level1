import argparse
import sys
from typing import Optional, Dict, Any
from ..utils.configuration import ConfigurationManager


class ColoredOutput:
    PURPLE = '\033[95m'
    CYAN = '\033[96m'
    YELLOW = '\033[93m'
    GREEN = '\033[92m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    RESET = '\033[0m'

    @staticmethod
    def print_info(message: str) -> None:
        print(f"{ColoredOutput.CYAN}ℹ️ {message}{ColoredOutput.RESET}")

    @staticmethod
    def print_success(message: str) -> None:
        print(f"{ColoredOutput.GREEN}✅ {message}{ColoredOutput.RESET}")

    @staticmethod
    def print_warning(message: str) -> None:
        print(f"{ColoredOutput.YELLOW}⚠️ {message}{ColoredOutput.RESET}")

    @staticmethod
    def print_error(message: str) -> None:
        print(f"{ColoredOutput.RED}❌ {message}{ColoredOutput.RESET}")

    @staticmethod
    def print_query_prompt() -> str:
        return input(f"{ColoredOutput.YELLOW}🤔 Ask a question about your documents (or type 'quit' to exit): {ColoredOutput.RESET}")

    @staticmethod
    def print_response(response: str) -> None:
        print(f"{ColoredOutput.GREEN}🤖 Response:\n\n{response}{ColoredOutput.RESET}")

    @staticmethod
    def print_original_query(query: str) -> None:
        print(f"{ColoredOutput.PURPLE}📝 Original Query: {query}{ColoredOutput.RESET}")

    @staticmethod
    def print_enhanced_query(query: str) -> None:
        print(f"{ColoredOutput.PURPLE}✨ Enhanced Query: {query}{ColoredOutput.RESET}")

    @staticmethod
    def print_context(context: str) -> None:
        print(f"📚 Retrieved Context:\n\n{ColoredOutput.CYAN}{context}{ColoredOutput.RESET}")


class ApplicationArgumentParser:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="Intelligent Document Assistant")

    def add_standard_arguments(self) -> None:
        self.parser.add_argument(
            "--config", 
            default="config/settings.yaml", 
            help="Path to configuration file (default: config/settings.yaml)"
        )
        self.parser.add_argument(
            "--model", 
            help="Override the default language model"
        )
        self.parser.add_argument(
            "--verbose", 
            action="store_true", 
            help="Enable verbose logging"
        )

    def add_document_chat_arguments(self) -> None:
        self.add_standard_arguments()
        self.parser.add_argument(
            "--no-rewrite", 
            action="store_true", 
            help="Disable query enhancement/rewriting"
        )
        self.parser.add_argument(
            "--max-context", 
            type=int, 
            default=5, 
            help="Maximum number of context documents to retrieve"
        )

    def add_email_collection_arguments(self) -> None:
        self.parser.add_argument(
            "--keyword", 
            default="", 
            help="Search keyword for email filtering"
        )
        self.parser.add_argument(
            "--startdate", 
            help="Start date in DD.MM.YYYY format"
        )
        self.parser.add_argument(
            "--enddate", 
            help="End date in DD.MM.YYYY format"
        )
        self.parser.add_argument(
            "--storage", 
            default="data/knowledge_base.txt", 
            help="Path to store processed emails"
        )

    def add_cache_management_arguments(self) -> None:
        self.add_standard_arguments()
        self.parser.add_argument(
            "--clear-cache", 
            action="store_true", 
            help="Clear embedding cache before starting"
        )
        self.parser.add_argument(
            "--rebuild-index", 
            action="store_true", 
            help="Force rebuild of document index"
        )

    def parse_arguments(self) -> argparse.Namespace:
        return self.parser.parse_args()


class InteractiveChatManager:
    def __init__(self, rag_interface, output_handler: ColoredOutput):
        self.rag_interface = rag_interface
        self.output = output_handler
        self.is_running = False

    def start_chat_session(self) -> None:
        self.output.print_success("🚀 Intelligent Document Assistant is ready!")
        self.output.print_info("Type your questions below. Type 'quit', 'exit', or 'stop' to end the session.")
        self.is_running = True

        while self.is_running:
            try:
                user_query = self.output.print_query_prompt()
                
                if user_query.lower().strip() in ['quit', 'exit', 'stop', 'bye']:
                    self.stop_chat_session()
                    break

                if not user_query.strip():
                    self.output.print_warning("Please enter a question or type 'quit' to exit")
                    continue

                response = self.rag_interface.chat_with_documents(user_query)
                self.output.print_response(response)

            except KeyboardInterrupt:
                self.output.print_info("\nChat session interrupted by user")
                self.stop_chat_session()
            except Exception as e:
                self.output.print_error(f"An error occurred: {str(e)}")

    def stop_chat_session(self) -> None:
        self.output.print_success("👋 Thank you for using Intelligent Document Assistant!")
        self.is_running = False


class CommandLineInterface:
    def __init__(self):
        self.config_manager = ConfigurationManager()
        self.output = ColoredOutput()
        self.arg_parser = ApplicationArgumentParser()

    def setup_document_chat_interface(self) -> None:
        self.arg_parser.add_document_chat_arguments()

    def setup_email_collection_interface(self) -> None:
        self.arg_parser.add_email_collection_arguments()

    def setup_cache_management_interface(self) -> None:
        self.arg_parser.add_cache_management_arguments()

    def parse_and_validate_args(self) -> Dict[str, Any]:
        args = self.arg_parser.parse_arguments()
        
        try:
            config = self.config_manager.load_configuration(args.config)
            
            if hasattr(args, 'model') and args.model:
                config['llm_model'] = args.model
            
            return {
                'args': args,
                'config': config
            }
        except Exception as e:
            self.output.print_error(f"Configuration error: {str(e)}")
            sys.exit(1)

    def create_chat_manager(self, rag_interface) -> InteractiveChatManager:
        return InteractiveChatManager(rag_interface, self.output)

    def display_startup_info(self, config: Dict[str, Any]) -> None:
        self.output.print_info(f"Loading configuration from: {config.get('config_file', 'default')}")
        self.output.print_info(f"Using language model: {config.get('llm_model', 'llama3')}")
        self.output.print_info(f"Knowledge base: {config.get('knowledge_base_file', 'data/knowledge_base.txt')}")

    def handle_graceful_shutdown(self, error_message: Optional[str] = None) -> None:
        if error_message:
            self.output.print_error(error_message)
        self.output.print_info("Shutting down...")
        sys.exit(0 if not error_message else 1)


def create_standard_cli_interface() -> CommandLineInterface:
    return CommandLineInterface()