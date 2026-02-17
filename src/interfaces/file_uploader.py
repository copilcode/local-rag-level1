import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
from typing import Optional, Callable
from ..core.document_processor import DocumentProcessor


class DocumentUploadInterface:
    def __init__(self, processor: DocumentProcessor, storage_path: str = "data/knowledge_base.txt"):
        self.processor = processor
        self.storage_path = storage_path
        self.root: Optional[tk.Tk] = None
        self.status_var: Optional[tk.StringVar] = None
        self.progress_var: Optional[tk.DoubleVar] = None

    def create_main_window(self) -> None:
        self.root = tk.Tk()
        self.root.title("Intelligent Document Assistant - File Upload")
        self.root.geometry("500x400")
        self.root.resizable(True, True)

        self.setup_style()
        self.create_widgets()
        self.center_window()

    def setup_style(self) -> None:
        style = ttk.Style()
        style.theme_use('clam')

    def create_widgets(self) -> None:
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)

        title_label = ttk.Label(
            main_frame, 
            text="📚 Document Upload Center", 
            font=('Helvetica', 16, 'bold')
        )
        title_label.grid(row=0, column=0, pady=(0, 20))

        description_label = ttk.Label(
            main_frame, 
            text="Upload documents to add them to your knowledge base.\nSupported formats: PDF, TXT, JSON",
            justify=tk.CENTER,
            font=('Helvetica', 10)
        )
        description_label.grid(row=1, column=0, pady=(0, 30))

        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=2, column=0, pady=10, sticky=(tk.W, tk.E))
        button_frame.columnconfigure(0, weight=1)

        self.create_upload_button(button_frame, "📄 Upload PDF Document", self.handle_pdf_upload, 0)
        self.create_upload_button(button_frame, "📝 Upload Text Document", self.handle_text_upload, 1)
        self.create_upload_button(button_frame, "📊 Upload JSON Document", self.handle_json_upload, 2)

        separator = ttk.Separator(main_frame, orient='horizontal')
        separator.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=20)

        self.status_var = tk.StringVar(value="Ready to upload documents...")
        status_label = ttk.Label(main_frame, textvariable=self.status_var, font=('Helvetica', 9))
        status_label.grid(row=4, column=0, pady=5)

        self.progress_var = tk.DoubleVar()
        progress_bar = ttk.Progressbar(
            main_frame, 
            variable=self.progress_var, 
            maximum=100,
            mode='determinate',
            length=400
        )
        progress_bar.grid(row=5, column=0, pady=10, sticky=(tk.W, tk.E))

        info_frame = ttk.LabelFrame(main_frame, text="Storage Information", padding="10")
        info_frame.grid(row=6, column=0, pady=20, sticky=(tk.W, tk.E))
        info_frame.columnconfigure(1, weight=1)

        ttk.Label(info_frame, text="Storage Location:").grid(row=0, column=0, sticky=tk.W, padx=(0, 10))
        ttk.Label(info_frame, text=self.storage_path, font=('Courier', 9)).grid(row=0, column=1, sticky=tk.W)

        if os.path.exists(self.storage_path):
            file_size = os.path.getsize(self.storage_path)
            size_text = f"{file_size:,} bytes" if file_size < 1024 else f"{file_size/1024:.1f} KB"
        else:
            size_text = "File not created yet"

        ttk.Label(info_frame, text="Current Size:").grid(row=1, column=0, sticky=tk.W, padx=(0, 10))
        ttk.Label(info_frame, text=size_text).grid(row=1, column=1, sticky=tk.W)

    def create_upload_button(self, parent: ttk.Frame, text: str, command: Callable, row: int) -> None:
        button = ttk.Button(parent, text=text, command=command, width=30)
        button.grid(row=row, column=0, pady=5, padx=20)

    def center_window(self) -> None:
        if not self.root:
            return
        
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')

    def update_progress(self, value: float, status: str) -> None:
        if self.progress_var:
            self.progress_var.set(value)
        if self.status_var:
            self.status_var.set(status)
        if self.root:
            self.root.update()

    def handle_pdf_upload(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select PDF Document",
            filetypes=[("PDF Files", "*.pdf")],
            initialdir=os.path.expanduser("~/Documents")
        )
        
        if file_path:
            self.process_file_upload(file_path, "PDF", self.processor.extract_pdf_content)

    def handle_text_upload(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select Text Document",
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")],
            initialdir=os.path.expanduser("~/Documents")
        )
        
        if file_path:
            self.process_file_upload(file_path, "Text", self.processor.extract_text_content)

    def handle_json_upload(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select JSON Document",
            filetypes=[("JSON Files", "*.json")],
            initialdir=os.path.expanduser("~/Documents")
        )
        
        if file_path:
            self.process_file_upload(file_path, "JSON", self.processor.extract_json_content)

    def process_file_upload(self, file_path: str, file_type: str, extraction_method: Callable) -> None:
        try:
            filename = os.path.basename(file_path)
            self.update_progress(10, f"📂 Processing {file_type} file: {filename}")

            self.update_progress(30, f"🔍 Extracting content from {file_type} document...")
            chunks = extraction_method(file_path)

            self.update_progress(60, f"💾 Saving {len(chunks)} chunks to knowledge base...")
            self.processor.save_chunks_to_storage(chunks, self.storage_path)

            self.update_progress(100, f"✅ Successfully processed {filename} - {len(chunks)} chunks added")

            messagebox.showinfo(
                "Upload Complete", 
                f"Successfully processed {filename}\n\n"
                f"• File type: {file_type}\n"
                f"• Chunks created: {len(chunks)}\n"
                f"• Storage location: {self.storage_path}"
            )

            self.root.after(3000, lambda: self.update_progress(0, "Ready to upload documents..."))

        except Exception as e:
            self.update_progress(0, f"❌ Error processing file: {str(e)}")
            messagebox.showerror("Upload Failed", f"Failed to process file:\n\n{str(e)}")

    def run_interface(self) -> None:
        self.create_main_window()
        if self.root:
            self.root.mainloop()


class SimpleFileUploader:
    def __init__(self, storage_path: str = "data/knowledge_base.txt"):
        self.processor = DocumentProcessor()
        self.interface = DocumentUploadInterface(self.processor, storage_path)

    def launch_uploader(self) -> None:
        self.interface.run_interface()


def main():
    uploader = SimpleFileUploader()
    uploader.launch_uploader()


if __name__ == "__main__":
    main()