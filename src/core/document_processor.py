import os
import re
import json
import tkinter as tk
from tkinter import filedialog
import PyPDF2
from typing import List, Optional


class DocumentProcessor:
    def __init__(self, max_chunk_size: int = 1000):
        self.max_chunk_size = max_chunk_size

    def segment_text_into_chunks(self, text: str) -> List[str]:
        text = re.sub(r'\s+', ' ', text).strip()
        sentences = re.split(r'(?<=[.!?]) +', text)
        chunks = []
        current_segment = ""
        
        for sentence in sentences:
            if len(current_segment) + len(sentence) + 1 < self.max_chunk_size:
                current_segment += (sentence + " ").strip()
            else:
                if current_segment:
                    chunks.append(current_segment)
                current_segment = sentence + " "
        
        if current_segment:
            chunks.append(current_segment)
        return chunks

    def extract_pdf_content(self, file_path: str) -> List[str]:
        with open(file_path, 'rb') as pdf_file:
            reader = PyPDF2.PdfReader(pdf_file)
            extracted_text = ''
            
            for page in reader.pages:
                if page.extract_text():
                    extracted_text += page.extract_text() + " "
            
            return self.segment_text_into_chunks(extracted_text)

    def extract_text_content(self, file_path: str) -> List[str]:
        with open(file_path, 'r', encoding="utf-8") as text_file:
            content = text_file.read()
            return self.segment_text_into_chunks(content)

    def extract_json_content(self, file_path: str) -> List[str]:
        with open(file_path, 'r', encoding="utf-8") as json_file:
            data = json.load(json_file)
            flattened_text = json.dumps(data, ensure_ascii=False)
            return self.segment_text_into_chunks(flattened_text)

    def save_chunks_to_storage(self, chunks: List[str], storage_path: str) -> None:
        with open(storage_path, "a", encoding="utf-8") as storage_file:
            for chunk in chunks:
                storage_file.write(chunk.strip() + "\n")


class InteractiveFileProcessor:
    def __init__(self, processor: DocumentProcessor, storage_path: str = "data/knowledge_base.txt"):
        self.processor = processor
        self.storage_path = storage_path

    def launch_pdf_uploader(self) -> None:
        file_path = filedialog.askopenfilename(filetypes=[("PDF Files", "*.pdf")])
        if file_path:
            chunks = self.processor.extract_pdf_content(file_path)
            self.processor.save_chunks_to_storage(chunks, self.storage_path)
            print(f"PDF content processed and saved to {self.storage_path}")

    def launch_text_uploader(self) -> None:
        file_path = filedialog.askopenfilename(filetypes=[("Text Files", "*.txt")])
        if file_path:
            chunks = self.processor.extract_text_content(file_path)
            self.processor.save_chunks_to_storage(chunks, self.storage_path)
            print(f"Text file content processed and saved to {self.storage_path}")

    def launch_json_uploader(self) -> None:
        file_path = filedialog.askopenfilename(filetypes=[("JSON Files", "*.json")])
        if file_path:
            chunks = self.processor.extract_json_content(file_path)
            self.processor.save_chunks_to_storage(chunks, self.storage_path)
            print(f"JSON file content processed and saved to {self.storage_path}")

    def create_upload_interface(self) -> None:
        root = tk.Tk()
        root.title("Document Upload Interface")

        pdf_button = tk.Button(root, text="Upload PDF Document", command=self.launch_pdf_uploader)
        pdf_button.pack(pady=10)

        text_button = tk.Button(root, text="Upload Text Document", command=self.launch_text_uploader)
        text_button.pack(pady=10)

        json_button = tk.Button(root, text="Upload JSON Document", command=self.launch_json_uploader)
        json_button.pack(pady=10)

        root.mainloop()