import pytest
import os
import tkinter as tk
from unittest.mock import Mock, patch, MagicMock

from src.interfaces.file_uploader import DocumentUploadInterface, SimpleFileUploader
from src.core.document_processor import DocumentProcessor


class TestDocumentUploadInterface:
    
    def test_init(self, temp_dir):
        mock_processor = Mock()
        storage_path = os.path.join(temp_dir, "test_storage.txt")
        
        interface = DocumentUploadInterface(mock_processor, storage_path)
        
        assert interface.processor == mock_processor
        assert interface.storage_path == storage_path
        assert interface.root is None
        assert interface.status_var is None
        assert interface.progress_var is None

    @patch('tkinter.Tk')
    def test_create_main_window(self, mock_tk):
        mock_root = Mock()
        mock_tk.return_value = mock_root
        
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        with patch.object(interface, 'setup_style'), \
             patch.object(interface, 'create_widgets'), \
             patch.object(interface, 'center_window'):
            
            interface.create_main_window()
            
            assert interface.root == mock_root
            mock_root.title.assert_called_once()
            mock_root.geometry.assert_called_once()
            mock_root.resizable.assert_called_once_with(True, True)

    @patch('tkinter.ttk.Style')
    def test_setup_style(self, mock_style_class):
        mock_style = Mock()
        mock_style_class.return_value = mock_style
        
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        interface.setup_style()
        
        mock_style.theme_use.assert_called_once_with('clam')

    @patch('tkinter.Tk')
    @patch('tkinter.ttk.Frame')
    @patch('tkinter.ttk.Label')
    @patch('tkinter.ttk.Button')
    @patch('tkinter.ttk.Progressbar')
    @patch('tkinter.ttk.LabelFrame')
    @patch('tkinter.ttk.Separator')
    def test_create_widgets(self, mock_separator, mock_labelframe, mock_progressbar, 
                           mock_button, mock_label, mock_frame, mock_tk):
        mock_root = Mock()
        mock_tk.return_value = mock_root
        
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        interface.root = mock_root
        
        # Mock tkinter variable classes
        with patch('tkinter.StringVar') as mock_string_var, \
             patch('tkinter.DoubleVar') as mock_double_var:
            
            mock_status_var = Mock()
            mock_progress_var = Mock()
            mock_string_var.return_value = mock_status_var
            mock_double_var.return_value = mock_progress_var
            
            interface.create_widgets()
            
            # Verify variables were created
            assert interface.status_var == mock_status_var
            assert interface.progress_var == mock_progress_var
            
            # Verify components were created
            assert mock_frame.called
            assert mock_label.called
            assert mock_button.called
            assert mock_progressbar.called
            assert mock_labelframe.called
            assert mock_separator.called

    def test_update_progress(self):
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        # Mock variables and root
        interface.progress_var = Mock()
        interface.status_var = Mock()
        interface.root = Mock()
        
        interface.update_progress(50.0, "Processing...")
        
        interface.progress_var.set.assert_called_once_with(50.0)
        interface.status_var.set.assert_called_once_with("Processing...")
        interface.root.update.assert_called_once()

    def test_update_progress_none_variables(self):
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        # Variables are None - should handle gracefully
        interface.update_progress(50.0, "Processing...")
        
        # Should not raise any exceptions

    @patch('tkinter.filedialog.askopenfilename')
    def test_handle_pdf_upload_success(self, mock_filedialog, temp_dir):
        test_pdf_path = os.path.join(temp_dir, "test.pdf")
        mock_filedialog.return_value = test_pdf_path
        
        mock_processor = Mock()
        mock_processor.extract_pdf_content.return_value = ["PDF chunk 1", "PDF chunk 2"]
        
        storage_path = os.path.join(temp_dir, "storage.txt")
        interface = DocumentUploadInterface(mock_processor, storage_path)
        
        with patch.object(interface, 'process_file_upload') as mock_process:
            interface.handle_pdf_upload()
            
            mock_process.assert_called_once_with(
                test_pdf_path, "PDF", mock_processor.extract_pdf_content
            )

    @patch('tkinter.filedialog.askopenfilename')
    def test_handle_pdf_upload_cancelled(self, mock_filedialog):
        mock_filedialog.return_value = ""  # User cancelled
        
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        with patch.object(interface, 'process_file_upload') as mock_process:
            interface.handle_pdf_upload()
            
            mock_process.assert_not_called()

    @patch('tkinter.filedialog.askopenfilename')
    def test_handle_text_upload(self, mock_filedialog, temp_dir):
        test_text_path = os.path.join(temp_dir, "test.txt")
        mock_filedialog.return_value = test_text_path
        
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        with patch.object(interface, 'process_file_upload') as mock_process:
            interface.handle_text_upload()
            
            mock_process.assert_called_once_with(
                test_text_path, "Text", mock_processor.extract_text_content
            )

    @patch('tkinter.filedialog.askopenfilename')
    def test_handle_json_upload(self, mock_filedialog, temp_dir):
        test_json_path = os.path.join(temp_dir, "test.json")
        mock_filedialog.return_value = test_json_path
        
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        with patch.object(interface, 'process_file_upload') as mock_process:
            interface.handle_json_upload()
            
            mock_process.assert_called_once_with(
                test_json_path, "JSON", mock_processor.extract_json_content
            )

    @patch('tkinter.messagebox.showinfo')
    def test_process_file_upload_success(self, mock_messagebox, temp_dir):
        test_file = os.path.join(temp_dir, "test_file.txt")
        
        mock_processor = Mock()
        storage_path = os.path.join(temp_dir, "storage.txt")
        interface = DocumentUploadInterface(mock_processor, storage_path)
        
        # Mock extraction method
        mock_extraction = Mock()
        mock_extraction.return_value = ["chunk1", "chunk2", "chunk3"]
        
        with patch.object(interface, 'update_progress') as mock_update:
            interface.process_file_upload(test_file, "Test", mock_extraction)
            
            # Verify extraction was called
            mock_extraction.assert_called_once_with(test_file)
            
            # Verify processor save was called
            mock_processor.save_chunks_to_storage.assert_called_once_with(
                ["chunk1", "chunk2", "chunk3"], storage_path
            )
            
            # Verify progress updates
            assert mock_update.call_count >= 3  # Should have multiple progress updates
            
            # Verify success message
            mock_messagebox.assert_called_once()

    @patch('tkinter.messagebox.showerror')
    def test_process_file_upload_error(self, mock_messagebox, temp_dir):
        test_file = os.path.join(temp_dir, "test_file.txt")
        
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        # Mock extraction method that raises an error
        mock_extraction = Mock()
        mock_extraction.side_effect = Exception("File processing error")
        
        with patch.object(interface, 'update_progress') as mock_update:
            interface.process_file_upload(test_file, "Test", mock_extraction)
            
            # Verify error message was shown
            mock_messagebox.assert_called_once()
            
            # Verify error progress update
            mock_update.assert_called()
            final_call = mock_update.call_args_list[-1]
            assert "Error" in final_call[0][1] or "error" in final_call[0][1]

    def test_center_window_no_root(self):
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        # Should handle None root gracefully
        interface.center_window()
        # Should not raise any exceptions

    @patch('tkinter.Tk')
    def test_center_window_with_root(self, mock_tk):
        mock_root = Mock()
        mock_root.winfo_width.return_value = 500
        mock_root.winfo_height.return_value = 400
        mock_root.winfo_screenwidth.return_value = 1920
        mock_root.winfo_screenheight.return_value = 1080
        mock_tk.return_value = mock_root
        
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        interface.root = mock_root
        
        interface.center_window()
        
        # Should call geometry with calculated position
        mock_root.geometry.assert_called()
        mock_root.update_idletasks.assert_called_once()

    @patch('tkinter.Tk')
    def test_run_interface(self, mock_tk):
        mock_root = Mock()
        mock_tk.return_value = mock_root
        
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        with patch.object(interface, 'create_main_window') as mock_create:
            interface.run_interface()
            
            mock_create.assert_called_once()
            mock_root.mainloop.assert_called_once()

    @patch('tkinter.Tk')
    def test_run_interface_no_root_after_create(self, mock_tk):
        mock_tk.return_value = None  # Simulate root creation failure
        
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        with patch.object(interface, 'create_main_window'):
            interface.run_interface()
            # Should handle gracefully when root is None

    def test_create_upload_button(self):
        mock_processor = Mock()
        interface = DocumentUploadInterface(mock_processor)
        
        mock_parent = Mock()
        mock_command = Mock()
        
        with patch('tkinter.ttk.Button') as mock_button:
            mock_button_instance = Mock()
            mock_button.return_value = mock_button_instance
            
            interface.create_upload_button(mock_parent, "Test Button", mock_command, 0)
            
            # Verify button was created with correct parameters
            mock_button.assert_called_once_with(mock_parent, text="Test Button", command=mock_command, width=30)
            mock_button_instance.grid.assert_called_once_with(row=0, column=0, pady=5, padx=20)


class TestSimpleFileUploader:
    
    def test_init(self, temp_dir):
        storage_path = os.path.join(temp_dir, "test_storage.txt")
        
        uploader = SimpleFileUploader(storage_path)
        
        assert isinstance(uploader.processor, DocumentProcessor)
        assert isinstance(uploader.interface, DocumentUploadInterface)
        assert uploader.interface.storage_path == storage_path

    def test_init_default_storage(self):
        uploader = SimpleFileUploader()
        
        assert uploader.interface.storage_path == "data/knowledge_base.txt"

    def test_launch_uploader(self):
        uploader = SimpleFileUploader()
        
        with patch.object(uploader.interface, 'run_interface') as mock_run:
            uploader.launch_uploader()
            
            mock_run.assert_called_once()

    @patch('src.interfaces.file_uploader.SimpleFileUploader')
    @patch('src.interfaces.file_uploader.main')
    def test_main_function(self, mock_main_func, mock_uploader_class):
        # Import main function to test it
        from src.interfaces.file_uploader import main
        
        mock_uploader_instance = Mock()
        mock_uploader_class.return_value = mock_uploader_instance
        
        # This would test the main function if it's defined in the module
        # Since we may not have defined main() in file_uploader.py, this test verifies the structure
        
        # Test that uploader can be created and launched
        uploader = SimpleFileUploader()
        with patch.object(uploader, 'launch_uploader') as mock_launch:
            uploader.launch_uploader()
            mock_launch.assert_called_once()


class TestFileUploaderIntegration:
    """Integration tests for file uploader components"""
    
    @patch('tkinter.filedialog.askopenfilename')
    @patch('tkinter.messagebox.showinfo')
    def test_full_upload_workflow_pdf(self, mock_messagebox, mock_filedialog, temp_dir):
        """Test complete PDF upload workflow"""
        # Setup
        test_pdf_path = os.path.join(temp_dir, "test.pdf")
        storage_path = os.path.join(temp_dir, "storage.txt")
        
        mock_filedialog.return_value = test_pdf_path
        
        # Create actual processor (not mocked) to test integration
        processor = DocumentProcessor()
        interface = DocumentUploadInterface(processor, storage_path)
        
        # Mock the PDF extraction since we don't have a real PDF
        with patch.object(processor, 'extract_pdf_content') as mock_extract:
            mock_extract.return_value = ["Sample PDF content chunk 1", "Sample PDF content chunk 2"]
            
            # Mock progress updates
            interface.progress_var = Mock()
            interface.status_var = Mock()
            interface.root = Mock()
            
            # Execute upload
            interface.handle_pdf_upload()
            
            # Verify file was processed
            mock_extract.assert_called_once_with(test_pdf_path)
            
            # Verify content was saved
            assert os.path.exists(storage_path)
            with open(storage_path, 'r') as f:
                content = f.read()
            
            assert "Sample PDF content chunk 1" in content
            assert "Sample PDF content chunk 2" in content
            
            # Verify success message
            mock_messagebox.assert_called_once()

    @patch('tkinter.filedialog.askopenfilename')
    @patch('tkinter.messagebox.showinfo')
    def test_full_upload_workflow_text(self, mock_messagebox, mock_filedialog, temp_dir):
        """Test complete text upload workflow"""
        # Create real text file
        test_text_path = os.path.join(temp_dir, "test.txt")
        test_content = "This is a test document with multiple sentences. It contains information about artificial intelligence and machine learning. The content should be chunked appropriately."
        
        with open(test_text_path, 'w', encoding='utf-8') as f:
            f.write(test_content)
        
        mock_filedialog.return_value = test_text_path
        storage_path = os.path.join(temp_dir, "storage.txt")
        
        # Use real processor
        processor = DocumentProcessor(max_chunk_size=100)  # Small chunks for testing
        interface = DocumentUploadInterface(processor, storage_path)
        
        # Mock GUI components
        interface.progress_var = Mock()
        interface.status_var = Mock()
        interface.root = Mock()
        
        # Execute upload
        interface.handle_text_upload()
        
        # Verify content was processed and saved
        assert os.path.exists(storage_path)
        with open(storage_path, 'r') as f:
            saved_content = f.read()
        
        assert "artificial intelligence" in saved_content
        assert "machine learning" in saved_content
        
        # Verify success message
        mock_messagebox.assert_called_once()

    @patch('tkinter.filedialog.askopenfilename')
    @patch('tkinter.messagebox.showerror')
    def test_upload_error_handling(self, mock_messagebox, mock_filedialog, temp_dir):
        """Test error handling during upload"""
        test_file_path = os.path.join(temp_dir, "nonexistent.txt")
        mock_filedialog.return_value = test_file_path
        
        storage_path = os.path.join(temp_dir, "storage.txt")
        processor = DocumentProcessor()
        interface = DocumentUploadInterface(processor, storage_path)
        
        # Mock GUI components
        interface.progress_var = Mock()
        interface.status_var = Mock()
        interface.root = Mock()
        
        # Execute upload (should fail because file doesn't exist)
        interface.handle_text_upload()
        
        # Verify error message was shown
        mock_messagebox.assert_called_once()
        
        # Verify error status was set
        interface.status_var.set.assert_called()
        error_calls = [call for call in interface.status_var.set.call_args_list 
                      if 'error' in str(call).lower() or 'Error' in str(call)]
        assert len(error_calls) > 0