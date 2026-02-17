import pytest
import argparse
import sys
from unittest.mock import Mock, patch, StringIO
from src.interfaces.cli_manager import (
    ColoredOutput, ApplicationArgumentParser, InteractiveChatManager, 
    CommandLineInterface, create_standard_cli_interface
)


class TestColoredOutput:
    
    def test_print_info(self, capsys):
        ColoredOutput.print_info("Test info message")
        
        captured = capsys.readouterr()
        assert "Test info message" in captured.out
        assert "ℹ️" in captured.out

    def test_print_success(self, capsys):
        ColoredOutput.print_success("Test success message")
        
        captured = capsys.readouterr()
        assert "Test success message" in captured.out
        assert "✅" in captured.out

    def test_print_warning(self, capsys):
        ColoredOutput.print_warning("Test warning message")
        
        captured = capsys.readouterr()
        assert "Test warning message" in captured.out
        assert "⚠️" in captured.out

    def test_print_error(self, capsys):
        ColoredOutput.print_error("Test error message")
        
        captured = capsys.readouterr()
        assert "Test error message" in captured.out
        assert "❌" in captured.out

    def test_print_response(self, capsys):
        ColoredOutput.print_response("Test response")
        
        captured = capsys.readouterr()
        assert "Test response" in captured.out
        assert "🤖 Response:" in captured.out

    def test_print_original_query(self, capsys):
        ColoredOutput.print_original_query("What is AI?")
        
        captured = capsys.readouterr()
        assert "What is AI?" in captured.out
        assert "📝 Original Query:" in captured.out

    def test_print_enhanced_query(self, capsys):
        ColoredOutput.print_enhanced_query("Enhanced AI query")
        
        captured = capsys.readouterr()
        assert "Enhanced AI query" in captured.out
        assert "✨ Enhanced Query:" in captured.out

    def test_print_context(self, capsys):
        test_context = "This is test context for verification"
        ColoredOutput.print_context(test_context)
        
        captured = capsys.readouterr()
        assert test_context in captured.out
        assert "📚 Retrieved Context:" in captured.out

    @patch('builtins.input', return_value='test query')
    def test_print_query_prompt(self):
        result = ColoredOutput.print_query_prompt()
        
        assert result == 'test query'


class TestApplicationArgumentParser:
    
    def test_init(self):
        parser = ApplicationArgumentParser()
        assert isinstance(parser.parser, argparse.ArgumentParser)

    def test_add_standard_arguments(self):
        parser = ApplicationArgumentParser()
        parser.add_standard_arguments()
        
        # Test parsing with standard arguments
        args = parser.parser.parse_args(['--config', 'test.yaml', '--model', 'test-model', '--verbose'])
        
        assert args.config == 'test.yaml'
        assert args.model == 'test-model'
        assert args.verbose is True

    def test_add_document_chat_arguments(self):
        parser = ApplicationArgumentParser()
        parser.add_document_chat_arguments()
        
        args = parser.parser.parse_args(['--no-rewrite', '--max-context', '10'])
        
        assert args.no_rewrite is True
        assert args.max_context == 10

    def test_add_email_collection_arguments(self):
        parser = ApplicationArgumentParser()
        parser.add_email_collection_arguments()
        
        args = parser.parser.parse_args([
            '--keyword', 'project',
            '--startdate', '01.01.2024',
            '--enddate', '31.12.2024',
            '--storage', 'emails.txt'
        ])
        
        assert args.keyword == 'project'
        assert args.startdate == '01.01.2024'
        assert args.enddate == '31.12.2024'
        assert args.storage == 'emails.txt'

    def test_add_cache_management_arguments(self):
        parser = ApplicationArgumentParser()
        parser.add_cache_management_arguments()
        
        args = parser.parser.parse_args(['--clear-cache', '--rebuild-index'])
        
        assert args.clear_cache is True
        assert args.rebuild_index is True

    def test_parse_arguments_with_defaults(self):
        parser = ApplicationArgumentParser()
        parser.add_document_chat_arguments()
        
        # Test with no arguments (should use defaults)
        with patch.object(sys, 'argv', ['test_program']):
            args = parser.parse_arguments()
        
        assert args.config == 'config/settings.yaml'
        assert args.no_rewrite is False
        assert args.max_context == 5


class TestInteractiveChatManager:
    
    def test_init(self):
        mock_rag_interface = Mock()
        mock_output_handler = Mock()
        
        chat_manager = InteractiveChatManager(mock_rag_interface, mock_output_handler)
        
        assert chat_manager.rag_interface == mock_rag_interface
        assert chat_manager.output == mock_output_handler
        assert chat_manager.is_running is False

    @patch('builtins.input')
    def test_start_chat_session_quit_immediately(self, mock_input):
        mock_input.return_value = 'quit'
        
        mock_rag_interface = Mock()
        mock_output_handler = Mock()
        mock_output_handler.print_query_prompt.return_value = 'quit'
        
        chat_manager = InteractiveChatManager(mock_rag_interface, mock_output_handler)
        
        chat_manager.start_chat_session()
        
        # Should have called success and info methods
        mock_output_handler.print_success.assert_called()
        mock_output_handler.print_info.assert_called()

    @patch('builtins.input')
    def test_start_chat_session_with_queries(self, mock_input):
        # Simulate user asking a question then quitting
        mock_input.side_effect = ['What is AI?', 'quit']
        
        mock_rag_interface = Mock()
        mock_rag_interface.chat_with_documents.return_value = "AI is artificial intelligence"
        
        mock_output_handler = Mock()
        mock_output_handler.print_query_prompt.side_effect = ['What is AI?', 'quit']
        
        chat_manager = InteractiveChatManager(mock_rag_interface, mock_output_handler)
        
        chat_manager.start_chat_session()
        
        # Should have processed the query
        mock_rag_interface.chat_with_documents.assert_called_once_with('What is AI?')
        mock_output_handler.print_response.assert_called_once_with("AI is artificial intelligence")

    @patch('builtins.input')
    def test_start_chat_session_empty_input_warning(self, mock_input):
        mock_input.side_effect = ['', 'quit']
        
        mock_rag_interface = Mock()
        mock_output_handler = Mock()
        mock_output_handler.print_query_prompt.side_effect = ['', 'quit']
        
        chat_manager = InteractiveChatManager(mock_rag_interface, mock_output_handler)
        
        chat_manager.start_chat_session()
        
        # Should have shown warning for empty input
        mock_output_handler.print_warning.assert_called()
        # Should not have processed any queries
        mock_rag_interface.chat_with_documents.assert_not_called()

    @patch('builtins.input')
    def test_start_chat_session_keyboard_interrupt(self, mock_input):
        mock_input.side_effect = KeyboardInterrupt()
        
        mock_rag_interface = Mock()
        mock_output_handler = Mock()
        mock_output_handler.print_query_prompt.side_effect = KeyboardInterrupt()
        
        chat_manager = InteractiveChatManager(mock_rag_interface, mock_output_handler)
        
        chat_manager.start_chat_session()
        
        # Should handle keyboard interrupt gracefully
        mock_output_handler.print_info.assert_called()

    @patch('builtins.input')
    def test_start_chat_session_exception_handling(self, mock_input):
        mock_input.side_effect = ['test query', 'quit']
        
        mock_rag_interface = Mock()
        mock_rag_interface.chat_with_documents.side_effect = Exception("Test error")
        
        mock_output_handler = Mock()
        mock_output_handler.print_query_prompt.side_effect = ['test query', 'quit']
        
        chat_manager = InteractiveChatManager(mock_rag_interface, mock_output_handler)
        
        chat_manager.start_chat_session()
        
        # Should have handled the exception
        mock_output_handler.print_error.assert_called()

    def test_stop_chat_session(self):
        mock_rag_interface = Mock()
        mock_output_handler = Mock()
        
        chat_manager = InteractiveChatManager(mock_rag_interface, mock_output_handler)
        chat_manager.is_running = True
        
        chat_manager.stop_chat_session()
        
        assert chat_manager.is_running is False
        mock_output_handler.print_success.assert_called()

    def test_multiple_quit_commands(self):
        """Test that various quit commands work"""
        mock_rag_interface = Mock()
        mock_output_handler = Mock()
        
        chat_manager = InteractiveChatManager(mock_rag_interface, mock_output_handler)
        
        quit_commands = ['quit', 'exit', 'stop', 'bye', 'QUIT', 'Exit']
        
        for quit_cmd in quit_commands:
            chat_manager.is_running = True
            mock_output_handler.print_query_prompt.return_value = quit_cmd
            
            chat_manager.start_chat_session()
            
            assert chat_manager.is_running is False


class TestCommandLineInterface:
    
    def test_init(self):
        cli = CommandLineInterface()
        
        assert hasattr(cli, 'config_manager')
        assert hasattr(cli, 'output')
        assert hasattr(cli, 'arg_parser')

    def test_setup_document_chat_interface(self):
        cli = CommandLineInterface()
        
        # Should not raise any exceptions
        cli.setup_document_chat_interface()
        
        # Verify parser has been configured
        assert cli.arg_parser.parser is not None

    def test_setup_email_collection_interface(self):
        cli = CommandLineInterface()
        
        # Should not raise any exceptions
        cli.setup_email_collection_interface()
        
        # Verify parser has been configured
        assert cli.arg_parser.parser is not None

    def test_setup_cache_management_interface(self):
        cli = CommandLineInterface()
        
        # Should not raise any exceptions
        cli.setup_cache_management_interface()
        
        # Verify parser has been configured
        assert cli.arg_parser.parser is not None

    @patch.object(sys, 'argv', ['test_program', '--config', 'test_config.yaml'])
    def test_parse_and_validate_args_success(self, temp_dir):
        cli = CommandLineInterface()
        cli.setup_document_chat_interface()
        
        # Create a test config file
        import yaml
        test_config = {
            'llm_model': 'test-model',
            'knowledge_base_file': 'test.txt'
        }
        config_file = f"{temp_dir}/test_config.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(test_config, f)
        
        with patch.object(cli.config_manager, 'load_configuration') as mock_load:
            mock_load.return_value = test_config
            
            result = cli.parse_and_validate_args()
            
            assert 'args' in result
            assert 'config' in result
            assert result['config']['llm_model'] == 'test-model'

    @patch.object(sys, 'argv', ['test_program'])
    def test_parse_and_validate_args_config_error(self):
        cli = CommandLineInterface()
        cli.setup_document_chat_interface()
        
        with patch.object(cli.config_manager, 'load_configuration') as mock_load:
            mock_load.side_effect = Exception("Config error")
            
            with patch.object(sys, 'exit') as mock_exit:
                cli.parse_and_validate_args()
                
                mock_exit.assert_called_once_with(1)

    @patch.object(sys, 'argv', ['test_program', '--model', 'custom-model'])
    def test_parse_and_validate_args_model_override(self):
        cli = CommandLineInterface()
        cli.setup_document_chat_interface()
        
        test_config = {'llm_model': 'default-model'}
        
        with patch.object(cli.config_manager, 'load_configuration') as mock_load:
            mock_load.return_value = test_config
            
            result = cli.parse_and_validate_args()
            
            # Model should be overridden by command line argument
            assert result['config']['llm_model'] == 'custom-model'

    def test_create_chat_manager(self):
        cli = CommandLineInterface()
        mock_rag_interface = Mock()
        
        chat_manager = cli.create_chat_manager(mock_rag_interface)
        
        assert isinstance(chat_manager, InteractiveChatManager)
        assert chat_manager.rag_interface == mock_rag_interface

    def test_display_startup_info(self, capsys):
        cli = CommandLineInterface()
        
        test_config = {
            'config_file': 'test_config.yaml',
            'llm_model': 'test-model',
            'knowledge_base_file': 'test_kb.txt'
        }
        
        cli.display_startup_info(test_config)
        
        # Should not raise exceptions and should print info
        # The actual output testing would depend on the output handler implementation

    def test_handle_graceful_shutdown_without_error(self):
        cli = CommandLineInterface()
        
        with patch.object(sys, 'exit') as mock_exit:
            cli.handle_graceful_shutdown()
            
            mock_exit.assert_called_once_with(0)

    def test_handle_graceful_shutdown_with_error(self):
        cli = CommandLineInterface()
        
        with patch.object(sys, 'exit') as mock_exit:
            cli.handle_graceful_shutdown("Test error message")
            
            mock_exit.assert_called_once_with(1)

    def test_display_startup_info_with_defaults(self, capsys):
        cli = CommandLineInterface()
        
        config = {}  # Empty config to test defaults
        
        cli.display_startup_info(config)
        
        # Should handle missing keys gracefully
        # The exact output would depend on the implementation


def test_create_standard_cli_interface():
    cli = create_standard_cli_interface()
    
    assert isinstance(cli, CommandLineInterface)
    assert hasattr(cli, 'config_manager')
    assert hasattr(cli, 'output')
    assert hasattr(cli, 'arg_parser')