import re
import unicodedata
from typing import List, Optional, Tuple
from bs4 import BeautifulSoup


class AdvancedTextCleaner:
    @staticmethod
    def normalize_unicode_text(text: str, remove_accents: bool = False) -> str:
        if remove_accents:
            text = unicodedata.normalize('NFKD', text)
            text = ''.join(char for char in text if not unicodedata.combining(char))
        else:
            text = unicodedata.normalize('NFKC', text)
        return text

    @staticmethod
    def remove_email_artifacts(text: str) -> str:
        text = re.sub(r'\s*(?:>\s*){2,}', ' ', text)
        text = re.sub(r'On .* wrote:', '', text, flags=re.IGNORECASE)
        text = re.sub(r'From:.*?To:.*?Subject:.*?Date:.*?\n', '', text, flags=re.DOTALL)
        text = re.sub(r'-----Original Message-----.*', '', text, flags=re.DOTALL)
        text = re.sub(r'________________________________.*', '', text, flags=re.DOTALL)
        return text

    @staticmethod
    def remove_urls_and_links(text: str, preserve_domains: bool = False) -> str:
        if preserve_domains:
            text = re.sub(r'https?://(\S+)', r'[DOMAIN: \1]', text)
        else:
            text = re.sub(r'https?://\S+|www\.\S+', '[URL_REMOVED]', text)
        return text

    @staticmethod
    def remove_excessive_whitespace(text: str) -> str:
        text = re.sub(r'-{3,}', ' ', text)
        text = re.sub(r'_{3,}', ' ', text)
        text = re.sub(r'={3,}', ' ', text)
        text = re.sub(r'\*{3,}', ' ', text)
        text = re.sub(r'\s{2,}', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    @staticmethod
    def extract_text_from_html(html_content: str, preserve_structure: bool = False) -> str:
        if not html_content:
            return ""
        
        try:
            soup = BeautifulSoup(html_content, 'lxml')
            
            for element in soup(['script', 'style', 'nav', 'header', 'footer']):
                element.decompose()
            
            if preserve_structure:
                for p in soup.find_all('p'):
                    p.insert_after('\n')
                for br in soup.find_all('br'):
                    br.replace_with('\n')
            
            return soup.get_text(separator=' ' if not preserve_structure else '\n')
        except Exception as e:
            print(f"⚠️ HTML parsing error: {str(e)}")
            return html_content

    @classmethod
    def comprehensive_clean(
        cls, 
        text: str, 
        remove_urls: bool = True,
        remove_email_artifacts: bool = True,
        normalize_unicode: bool = True,
        preserve_domains: bool = False
    ) -> str:
        if not text:
            return ""

        if normalize_unicode:
            text = cls.normalize_unicode_text(text)

        if remove_email_artifacts:
            text = cls.remove_email_artifacts(text)

        if remove_urls:
            text = cls.remove_urls_and_links(text, preserve_domains)

        text = cls.remove_excessive_whitespace(text)
        
        return text


class IntelligentTextChunker:
    def __init__(self, max_chunk_size: int = 1000, overlap_size: int = 100):
        self.max_chunk_size = max_chunk_size
        self.overlap_size = overlap_size

    def split_by_sentences(self, text: str) -> List[str]:
        sentence_endings = r'(?<=[.!?])\s+'
        sentences = re.split(sentence_endings, text)
        return [sentence.strip() for sentence in sentences if sentence.strip()]

    def split_by_paragraphs(self, text: str) -> List[str]:
        paragraphs = re.split(r'\n\s*\n', text)
        return [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]

    def create_overlapping_chunks(self, text_segments: List[str]) -> List[str]:
        chunks = []
        current_chunk = ""
        
        for i, segment in enumerate(text_segments):
            if len(current_chunk) + len(segment) + 1 <= self.max_chunk_size:
                current_chunk += (segment + " ").strip()
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                if len(segment) > self.max_chunk_size:
                    sub_chunks = self._split_long_segment(segment)
                    chunks.extend(sub_chunks[:-1])
                    current_chunk = sub_chunks[-1] if sub_chunks else ""
                else:
                    current_chunk = segment + " "

                if self.overlap_size > 0 and chunks and current_chunk:
                    overlap_text = self._get_overlap_text(chunks[-1])
                    if overlap_text:
                        current_chunk = overlap_text + " " + current_chunk

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _split_long_segment(self, segment: str) -> List[str]:
        words = segment.split()
        sub_chunks = []
        current_sub_chunk = ""
        
        for word in words:
            if len(current_sub_chunk) + len(word) + 1 <= self.max_chunk_size:
                current_sub_chunk += (word + " ").strip()
            else:
                if current_sub_chunk:
                    sub_chunks.append(current_sub_chunk.strip())
                current_sub_chunk = word + " "
        
        if current_sub_chunk:
            sub_chunks.append(current_sub_chunk.strip())
        
        return sub_chunks

    def _get_overlap_text(self, previous_chunk: str) -> str:
        words = previous_chunk.split()
        if len(words) <= 10:
            return previous_chunk
        
        overlap_words = []
        current_length = 0
        
        for word in reversed(words):
            if current_length + len(word) + 1 <= self.overlap_size:
                overlap_words.insert(0, word)
                current_length += len(word) + 1
            else:
                break
        
        return " ".join(overlap_words)

    def chunk_text_intelligently(
        self, 
        text: str, 
        split_method: str = "sentences"
    ) -> List[str]:
        if not text or len(text) <= self.max_chunk_size:
            return [text] if text else []

        if split_method == "sentences":
            text_segments = self.split_by_sentences(text)
        elif split_method == "paragraphs":
            text_segments = self.split_by_paragraphs(text)
        else:
            text_segments = text.split()

        return self.create_overlapping_chunks(text_segments)


class DocumentTextProcessor:
    def __init__(self, max_chunk_size: int = 1000, overlap_size: int = 100):
        self.cleaner = AdvancedTextCleaner()
        self.chunker = IntelligentTextChunker(max_chunk_size, overlap_size)

    def process_raw_text(
        self, 
        text: str, 
        clean_email_artifacts: bool = False,
        remove_urls: bool = True,
        chunk_method: str = "sentences"
    ) -> List[str]:
        cleaned_text = self.cleaner.comprehensive_clean(
            text, 
            remove_urls=remove_urls,
            remove_email_artifacts=clean_email_artifacts
        )
        
        chunks = self.chunker.chunk_text_intelligently(cleaned_text, chunk_method)
        
        return [chunk for chunk in chunks if len(chunk.strip()) >= 50]

    def process_html_content(self, html_content: str, preserve_structure: bool = False) -> List[str]:
        text = self.cleaner.extract_text_from_html(html_content, preserve_structure)
        return self.process_raw_text(text, chunk_method="paragraphs" if preserve_structure else "sentences")

    def get_text_statistics(self, text: str) -> dict:
        return {
            "character_count": len(text),
            "word_count": len(text.split()),
            "sentence_count": len(self.chunker.split_by_sentences(text)),
            "paragraph_count": len(self.chunker.split_by_paragraphs(text)),
            "estimated_chunks": len(self.chunker.chunk_text_intelligently(text))
        }


def create_text_processor(max_chunk_size: int = 1000, overlap_size: int = 100) -> DocumentTextProcessor:
    return DocumentTextProcessor(max_chunk_size, overlap_size)