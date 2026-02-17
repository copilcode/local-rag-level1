import pytest
import tempfile
import os
import json
from unittest.mock import Mock, patch, mock_open
import PyPDF2

from src.core.document_processor import DocumentProcessor, InteractiveFileProcessor


class TestDocumentProcessor:
    
    def test_init(self):
        processor = DocumentProcessor(max_chunk_size=500)
        assert processor.max_chunk_size == 500
        
        # Test default value
        processor_default = DocumentProcessor()
        assert processor_default.max_chunk_size == 1000

    def test_segment_text_into_chunks_simple(self):
        processor = DocumentProcessor(max_chunk_size=100)
        text = "This is a test. Another sentence. Final sentence."
        
        chunks = processor.segment_text_into_chunks(text)
        
        assert len(chunks) >= 1
        assert all(len(chunk) <= 100 for chunk in chunks)
        assert "This is a test." in chunks[0]

    def test_segment_text_into_chunks_long_text(self, sample_text):
        processor = DocumentProcessor(max_chunk_size=200)
        
        chunks = processor.segment_text_into_chunks(sample_text)
        
        assert len(chunks) > 1
        assert all(len(chunk) <= 200 for chunk in chunks)
        assert all(chunk.strip() for chunk in chunks)  # No empty chunks

    def test_segment_text_into_chunks_empty_text(self):
        processor = DocumentProcessor()
        
        chunks = processor.segment_text_into_chunks("")
        
        assert chunks == []

    def test_segment_text_into_chunks_whitespace_normalization(self):
        processor = DocumentProcessor(max_chunk_size=100)
        text = "This    has   multiple     spaces.\n\n\nAnd   newlines."
        
        chunks = processor.segment_text_into_chunks(text)
        
        # Should normalize whitespace
        for chunk in chunks:
            assert "    " not in chunk
            assert "\n\n" not in chunk

    @patch('PyPDF2.PdfReader')
    def test_extract_pdf_content_success(self, mock_pdf_reader):
        # Mock PDF reader
        mock_page = Mock()
        mock_page.extract_text.return_value = "Sample PDF content for testing."
        
        mock_reader_instance = Mock()
        mock_reader_instance.pages = [mock_page]
        mock_pdf_reader.return_value = mock_reader_instance
        
        processor = DocumentProcessor(max_chunk_size=100)
        
        with patch('builtins.open', mock_open()):
            chunks = processor.extract_pdf_content("test.pdf")
        
        assert len(chunks) >= 1
        assert "Sample PDF content for testing." in chunks[0]

    @patch('PyPDF2.PdfReader')
    def test_extract_pdf_content_empty_pages(self, mock_pdf_reader):
        # Mock PDF with empty pages
        mock_page = Mock()
        mock_page.extract_text.return_value = None
        
        mock_reader_instance = Mock()
        mock_reader_instance.pages = [mock_page]
        mock_pdf_reader.return_value = mock_reader_instance
        
        processor = DocumentProcessor()
        
        with patch('builtins.open', mock_open()):
            chunks = processor.extract_pdf_content("test.pdf")
        
        assert chunks == []

    def test_extract_text_content(self, temp_dir, sample_text):
        processor = DocumentProcessor(max_chunk_size=200)
        
        # Create a temporary text file
        text_file = os.path.join(temp_dir, "test.txt")
        with open(text_file, 'w', encoding='utf-8') as f:
            f.write(sample_text)
        
        chunks = processor.extract_text_content(text_file)
        
        assert len(chunks) > 0
        assert any("artificial intelligence" in chunk.lower() for chunk in chunks)

    def test_extract_json_content(self, temp_dir, test_json_data):
        processor = DocumentProcessor(max_chunk_size=300)
        
        # Create a temporary JSON file
        json_file = os.path.join(temp_dir, "test.json")
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(test_json_data, f)
        
        chunks = processor.extract_json_content(json_file)
        
        assert len(chunks) > 0
        assert any("Test Document" in chunk for chunk in chunks)
        assert any("Test Author" in chunk for chunk in chunks)

    def test_save_chunks_to_storage(self, temp_dir, sample_chunks):
        processor = DocumentProcessor()
        storage_path = os.path.join(temp_dir, "test_storage.txt")
        
        processor.save_chunks_to_storage(sample_chunks, storage_path)
        
        # Verify file was created and contains content
        assert os.path.exists(storage_path)
        
        with open(storage_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        for chunk in sample_chunks:
            assert chunk.strip() in content


class TestInteractiveFileProcessor:
    
    def test_init(self, temp_dir):
        processor = Mock()
        storage_path = os.path.join(temp_dir, "test_storage.txt")
        
        file_processor = InteractiveFileProcessor(processor, storage_path)
        
        assert file_processor.processor == processor
        assert file_processor.storage_path == storage_path

    @patch('tkinter.filedialog.askopenfilename')
    def test_launch_pdf_uploader_success(self, mock_filedialog, temp_dir):
        # Mock file dialog to return a file path
        test_pdf_path = os.path.join(temp_dir, "test.pdf")
        mock_filedialog.return_value = test_pdf_path
        
        # Mock processor
        mock_processor = Mock()
        mock_processor.extract_pdf_content.return_value = ["PDF chunk 1", "PDF chunk 2"]
        mock_processor.save_chunks_to_storage = Mock()
        
        storage_path = os.path.join(temp_dir, "storage.txt")
        file_processor = InteractiveFileProcessor(mock_processor, storage_path)
        
        file_processor.launch_pdf_uploader()
        
        # Verify processor methods were called
        mock_processor.extract_pdf_content.assert_called_once_with(test_pdf_path)
        mock_processor.save_chunks_to_storage.assert_called_once_with(
            ["PDF chunk 1", "PDF chunk 2"], storage_path
        )

    @patch('tkinter.filedialog.askopenfilename')
    def test_launch_pdf_uploader_cancelled(self, mock_filedialog, temp_dir):
        # Mock file dialog to return empty string (cancelled)
        mock_filedialog.return_value = ""
        
        mock_processor = Mock()
        storage_path = os.path.join(temp_dir, "storage.txt")
        file_processor = InteractiveFileProcessor(mock_processor, storage_path)
        
        file_processor.launch_pdf_uploader()
        
        # Verify processor methods were not called
        mock_processor.extract_pdf_content.assert_not_called()
        mock_processor.save_chunks_to_storage.assert_not_called()

    @patch('tkinter.filedialog.askopenfilename')
    def test_launch_text_uploader(self, mock_filedialog, temp_dir):
        test_text_path = os.path.join(temp_dir, "test.txt")
        mock_filedialog.return_value = test_text_path
        
        mock_processor = Mock()
        mock_processor.extract_text_content.return_value = ["Text chunk 1"]
        mock_processor.save_chunks_to_storage = Mock()
        
        storage_path = os.path.join(temp_dir, "storage.txt")
        file_processor = InteractiveFileProcessor(mock_processor, storage_path)
        
        file_processor.launch_text_uploader()
        
        mock_processor.extract_text_content.assert_called_once_with(test_text_path)
        mock_processor.save_chunks_to_storage.assert_called_once()

    @patch('tkinter.filedialog.askopenfilename')
    def test_launch_json_uploader(self, mock_filedialog, temp_dir):
        test_json_path = os.path.join(temp_dir, "test.json")
        mock_filedialog.return_value = test_json_path
        
        mock_processor = Mock()
        mock_processor.extract_json_content.return_value = ["JSON chunk 1"]
        mock_processor.save_chunks_to_storage = Mock()
        
        storage_path = os.path.join(temp_dir, "storage.txt")
        file_processor = InteractiveFileProcessor(mock_processor, storage_path)
        
        file_processor.launch_json_uploader()
        
        mock_processor.extract_json_content.assert_called_once_with(test_json_path)
        mock_processor.save_chunks_to_storage.assert_called_once()

    @patch('tkinter.Tk')
    @patch('tkinter.Button')
    def test_create_upload_interface(self, mock_button, mock_tk, temp_dir):
        mock_root = Mock()
        mock_tk.return_value = mock_root
        
        processor = Mock()
        storage_path = os.path.join(temp_dir, "storage.txt")
        file_processor = InteractiveFileProcessor(processor, storage_path)
        
        file_processor.create_upload_interface()
        
        # Verify Tkinter components were created
        mock_tk.assert_called_once()
        mock_root.title.assert_called_once()
        assert mock_button.call_count == 3  # Three upload buttons