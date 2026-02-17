import pytest
from unittest.mock import Mock, patch

from src.utils.text_processing import (
    AdvancedTextCleaner, 
    IntelligentTextChunker, 
    DocumentTextProcessor,
    create_text_processor
)


class TestAdvancedTextCleaner:
    
    def test_normalize_unicode_text_no_accents(self):
        text = "Hello world with unicode characters: café, résumé, naïve"
        
        result = AdvancedTextCleaner.normalize_unicode_text(text, remove_accents=False)
        
        assert "café" in result
        assert "résumé" in result

    def test_normalize_unicode_text_remove_accents(self):
        text = "Hello world with unicode characters: café, résumé, naïve"
        
        result = AdvancedTextCleaner.normalize_unicode_text(text, remove_accents=True)
        
        # Accents should be removed
        assert "cafe" in result
        assert "resume" in result
        assert "naive" in result

    def test_remove_email_artifacts(self):
        email_text = """
        > > This is quoted text
        > > Another quoted line
        
        On Mon, Jan 1, 2024 at 12:00 PM, someone wrote:
        Original message content.
        
        -----Original Message-----
        From: sender@example.com
        This should be removed.
        
        ________________________________
        From: another@example.com
        This should also be removed.
        """
        
        result = AdvancedTextCleaner.remove_email_artifacts(email_text)
        
        assert "> >" not in result
        assert "On Mon, Jan 1" not in result
        assert "-----Original Message-----" not in result
        assert "________________________________" not in result
        assert "Original message content." in result

    def test_remove_urls_and_links_default(self):
        text = "Check out https://example.com and www.test.org for more info."
        
        result = AdvancedTextCleaner.remove_urls_and_links(text)
        
        assert "[URL_REMOVED]" in result
        assert "https://example.com" not in result
        assert "www.test.org" not in result

    def test_remove_urls_and_links_preserve_domains(self):
        text = "Check out https://example.com and www.test.org for more info."
        
        result = AdvancedTextCleaner.remove_urls_and_links(text, preserve_domains=True)
        
        assert "[DOMAIN: example.com]" in result
        assert "[DOMAIN: www.test.org]" in result
        assert "https://" not in result

    def test_remove_excessive_whitespace(self):
        text = """
        This text has    many     spaces.
        
        
        
        Multiple newlines.
        
        ---- Dashes ----
        ____ Underscores ____
        ==== Equals ====
        **** Asterisks ****
        """
        
        result = AdvancedTextCleaner.remove_excessive_whitespace(text)
        
        assert "    " not in result  # No excessive spaces
        assert "\n\n\n" not in result  # No triple newlines
        assert "----" not in result  # Dashes replaced
        assert "____" not in result  # Underscores replaced
        assert "====" not in result  # Equals replaced
        assert "****" not in result  # Asterisks replaced

    def test_extract_text_from_html(self, test_html_content):
        result = AdvancedTextCleaner.extract_text_from_html(test_html_content)
        
        assert "Test HTML Document" in result
        assert "This is a paragraph with bold text." in result
        assert "List item 1" in result
        assert "List item 2" in result
        # Script content should be removed
        assert "console.log" not in result

    def test_extract_text_from_html_preserve_structure(self, test_html_content):
        result = AdvancedTextCleaner.extract_text_from_html(test_html_content, preserve_structure=True)
        
        assert "Test HTML Document" in result
        # Should have more newlines when preserving structure
        assert result.count('\n') > 5

    def test_extract_text_from_html_empty(self):
        result = AdvancedTextCleaner.extract_text_from_html("")
        assert result == ""

    def test_extract_text_from_html_invalid(self):
        # Test with invalid HTML that might cause parsing errors
        invalid_html = "<div><p>Unclosed tags<div><span>"
        
        # Should not raise exception
        result = AdvancedTextCleaner.extract_text_from_html(invalid_html)
        assert "Unclosed tags" in result

    def test_comprehensive_clean_all_options(self, sample_email_content):
        result = AdvancedTextCleaner.comprehensive_clean(
            sample_email_content,
            remove_urls=True,
            remove_email_artifacts=True,
            normalize_unicode=True,
            preserve_domains=False
        )
        
        assert ">" not in result  # Email artifacts removed
        assert "   " not in result  # Excessive whitespace removed
        assert "This is a test email message" in result

    def test_comprehensive_clean_minimal(self):
        text = "Simple text without artifacts."
        
        result = AdvancedTextCleaner.comprehensive_clean(
            text,
            remove_urls=False,
            remove_email_artifacts=False,
            normalize_unicode=False
        )
        
        assert result == "Simple text without artifacts."

    def test_comprehensive_clean_empty_text(self):
        result = AdvancedTextCleaner.comprehensive_clean("")
        assert result == ""


class TestIntelligentTextChunker:
    
    def test_init(self):
        chunker = IntelligentTextChunker()
        assert chunker.max_chunk_size == 1000
        assert chunker.overlap_size == 100
        
        # Test custom values
        custom_chunker = IntelligentTextChunker(500, 50)
        assert custom_chunker.max_chunk_size == 500
        assert custom_chunker.overlap_size == 50

    def test_split_by_sentences(self):
        text = "First sentence. Second sentence! Third sentence? Fourth statement."
        
        chunker = IntelligentTextChunker()
        sentences = chunker.split_by_sentences(text)
        
        assert len(sentences) == 4
        assert "First sentence" in sentences[0]
        assert "Second sentence" in sentences[1]
        assert "Third sentence" in sentences[2]
        assert "Fourth statement" in sentences[3]

    def test_split_by_paragraphs(self):
        text = """First paragraph with content.
        
        Second paragraph with more content.
        
        
        Third paragraph after double newline."""
        
        chunker = IntelligentTextChunker()
        paragraphs = chunker.split_by_paragraphs(text)
        
        assert len(paragraphs) == 3
        assert "First paragraph" in paragraphs[0]
        assert "Second paragraph" in paragraphs[1]
        assert "Third paragraph" in paragraphs[2]

    def test_create_overlapping_chunks_small_text(self):
        chunker = IntelligentTextChunker(max_chunk_size=100, overlap_size=20)
        segments = ["Short text.", "Another short text."]
        
        chunks = chunker.create_overlapping_chunks(segments)
        
        assert len(chunks) == 1
        assert "Short text. Another short text." in chunks[0]

    def test_create_overlapping_chunks_large_text(self):
        chunker = IntelligentTextChunker(max_chunk_size=50, overlap_size=10)
        segments = [
            "This is a long sentence that exceeds the chunk size limit.",
            "Another long sentence that also exceeds the limit.",
            "And a third long sentence for testing purposes."
        ]
        
        chunks = chunker.create_overlapping_chunks(segments)
        
        assert len(chunks) > 1
        assert all(len(chunk) <= 50 for chunk in chunks)

    def test_chunk_text_intelligently_sentences(self):
        chunker = IntelligentTextChunker(max_chunk_size=100, overlap_size=20)
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        
        chunks = chunker.chunk_text_intelligently(text, "sentences")
        
        assert len(chunks) >= 1
        assert all(len(chunk) <= 100 for chunk in chunks)

    def test_chunk_text_intelligently_paragraphs(self):
        text = """First paragraph with some content.
        
        Second paragraph with more content.
        
        Third paragraph with even more content."""
        
        chunker = IntelligentTextChunker(max_chunk_size=100, overlap_size=20)
        chunks = chunker.chunk_text_intelligently(text, "paragraphs")
        
        assert len(chunks) >= 1
        assert all(len(chunk) <= 100 for chunk in chunks)

    def test_chunk_text_intelligently_words(self):
        chunker = IntelligentTextChunker(max_chunk_size=50, overlap_size=10)
        text = "Word by word chunking should split this text appropriately into smaller pieces."
        
        chunks = chunker.chunk_text_intelligently(text, "words")
        
        assert len(chunks) >= 2
        assert all(len(chunk) <= 50 for chunk in chunks)

    def test_chunk_text_intelligently_empty(self):
        chunker = IntelligentTextChunker()
        
        chunks = chunker.chunk_text_intelligently("", "sentences")
        assert chunks == []

    def test_chunk_text_intelligently_small_text(self):
        chunker = IntelligentTextChunker(max_chunk_size=1000)
        text = "Short text."
        
        chunks = chunker.chunk_text_intelligently(text, "sentences")
        
        assert len(chunks) == 1
        assert chunks[0] == "Short text."


class TestDocumentTextProcessor:
    
    def test_init(self):
        processor = DocumentTextProcessor()
        
        assert isinstance(processor.cleaner, AdvancedTextCleaner)
        assert isinstance(processor.chunker, IntelligentTextChunker)
        assert processor.chunker.max_chunk_size == 1000
        assert processor.chunker.overlap_size == 100

    def test_init_custom_params(self):
        processor = DocumentTextProcessor(500, 50)
        
        assert processor.chunker.max_chunk_size == 500
        assert processor.chunker.overlap_size == 50

    def test_process_raw_text_basic(self, sample_text):
        processor = DocumentTextProcessor(max_chunk_size=200)
        
        chunks = processor.process_raw_text(sample_text)
        
        assert len(chunks) > 0
        assert all(len(chunk) >= 50 for chunk in chunks)  # Minimum length filter
        assert all(len(chunk) <= 200 for chunk in chunks)

    def test_process_raw_text_with_email_cleaning(self, sample_email_content):
        processor = DocumentTextProcessor()
        
        chunks = processor.process_raw_text(
            sample_email_content,
            clean_email_artifacts=True,
            remove_urls=True
        )
        
        assert len(chunks) > 0
        # Email artifacts should be cleaned
        for chunk in chunks:
            assert ">" not in chunk

    def test_process_raw_text_short_chunks_filtered(self):
        processor = DocumentTextProcessor(max_chunk_size=100)
        text = "Short. Very short text that will be filtered out."
        
        chunks = processor.process_raw_text(text)
        
        # Short chunks should be filtered out (< 50 characters)
        assert all(len(chunk.strip()) >= 50 for chunk in chunks)

    def test_process_html_content(self, test_html_content):
        processor = DocumentTextProcessor()
        
        chunks = processor.process_html_content(test_html_content)
        
        assert len(chunks) > 0
        assert any("Test HTML Document" in chunk for chunk in chunks)
        # Script content should not be present
        assert not any("console.log" in chunk for chunk in chunks)

    def test_process_html_content_preserve_structure(self, test_html_content):
        processor = DocumentTextProcessor()
        
        chunks = processor.process_html_content(test_html_content, preserve_structure=True)
        
        assert len(chunks) > 0
        # When preserving structure, should use paragraph-based chunking

    def test_get_text_statistics(self, sample_text):
        processor = DocumentTextProcessor()
        
        stats = processor.get_text_statistics(sample_text)
        
        assert "character_count" in stats
        assert "word_count" in stats
        assert "sentence_count" in stats
        assert "paragraph_count" in stats
        assert "estimated_chunks" in stats
        
        assert stats["character_count"] > 0
        assert stats["word_count"] > 0
        assert stats["sentence_count"] > 0
        assert isinstance(stats["estimated_chunks"], int)

    def test_get_text_statistics_empty(self):
        processor = DocumentTextProcessor()
        
        stats = processor.get_text_statistics("")
        
        assert stats["character_count"] == 0
        assert stats["word_count"] == 0
        assert stats["sentence_count"] == 0
        assert stats["estimated_chunks"] == 0


def test_create_text_processor():
    processor = create_text_processor()
    
    assert isinstance(processor, DocumentTextProcessor)
    assert processor.chunker.max_chunk_size == 1000
    assert processor.chunker.overlap_size == 100

def test_create_text_processor_custom():
    processor = create_text_processor(max_chunk_size=500, overlap_size=50)
    
    assert isinstance(processor, DocumentTextProcessor)
    assert processor.chunker.max_chunk_size == 500
    assert processor.chunker.overlap_size == 50