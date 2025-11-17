import PyPDF2
from typing import List, Dict, Any

class AdvancedPDFProcessor:
    """Enhanced PDF processing with metadata extraction"""
    
    def __init__(self):
        pass
    
    def extract_with_metadata(self, file_path: str) -> Dict[str, Any]:
        """Extract text with page-level metadata"""
        try:
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                page_metadata = []
                
                for page_num, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    text += page_text + "\n"
                    
                    page_metadata.append({
                        'page_number': page_num + 1,
                        'char_count': len(page_text),
                        'word_count': len(page_text.split())
                    })
                
                return {
                    'content': text,
                    'total_pages': len(reader.pages),
                    'page_metadata': page_metadata,
                    'author': reader.metadata.get('/Author', ''),
                    'title': reader.metadata.get('/Title', ''),
                    'subject': reader.metadata.get('/Subject', '')
                }
        except Exception as e:
            raise Exception(f"Error processing PDF {file_path}: {str(e)}")