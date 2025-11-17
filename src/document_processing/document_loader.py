import os
from typing import List, Dict, Any
from abc import ABC, abstractmethod
import PyPDF2
from docx import Document

class DocumentLoader(ABC):
    @abstractmethod
    def load(self, file_path: str) -> str:
        pass

class PDFLoader(DocumentLoader):
    def load(self, file_path: str) -> str:
        """Load text from PDF file"""
        try:
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            raise Exception(f"Error loading PDF {file_path}: {str(e)}")

class DocxLoader(DocumentLoader):
    def load(self, file_path: str) -> str:
        """Load text from DOCX file"""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            raise Exception(f"Error loading DOCX {file_path}: {str(e)}")

class TextLoader(DocumentLoader):
    def load(self, file_path: str) -> str:
        """Load text from plain text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            raise Exception(f"Error loading text file {file_path}: {str(e)}")

class DocumentProcessor:
    def __init__(self):
        self.loaders = {
            '.pdf': PDFLoader(),
            '.docx': DocxLoader(),
            '.txt': TextLoader()
        }
    
    def process_document(self, file_path: str) -> Dict[str, Any]:
        """Process a single document and return metadata"""
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext not in self.loaders:
            raise ValueError(f"Unsupported file type: {file_ext}")
        
        loader = self.loaders[file_ext]
        content = loader.load(file_path)
        
        return {
            'file_path': file_path,
            'file_type': file_ext,
            'content': content,
            'char_count': len(content),
            'word_count': len(content.split())
        }
    
    def process_directory(self, directory_path: str) -> List[Dict[str, Any]]:
        """Process all documents in a directory"""
        processed_docs = []
        
        for filename in os.listdir(directory_path):
            file_path = os.path.join(directory_path, filename)
            if os.path.isfile(file_path):
                try:
                    doc_info = self.process_document(file_path)
                    processed_docs.append(doc_info)
                except Exception as e:
                    print(f"Failed to process {filename}: {str(e)}")
        
        return processed_docs