"""
Document Parser Service - Extract text from various document formats
Author: Liushutao
"""

import os
from pathlib import Path
from typing import Optional, List


class DocumentParser:
    """Service for parsing various document formats"""
    
    def __init__(self):
        self.supported_formats = {".pdf", ".txt", ".md", ".docx"}
    
    def parse(self, file_path: str, file_ext: str) -> str:
        """
        Parse a document and extract text content.
        
        Args:
            file_path: Path to the document
            file_ext: File extension (e.g., '.pdf')
            
        Returns:
            Extracted text content
        """
        if file_ext not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        parsers = {
            ".pdf": self._parse_pdf,
            ".txt": self._parse_txt,
            ".md": self._parse_txt,  # Markdown is treated as plain text
            ".docx": self._parse_docx
        }
        
        parser = parsers.get(file_ext)
        return parser(file_path)
    
    def _parse_pdf(self, file_path: str) -> str:
        """Extract text from PDF"""
        try:
            from PyPDF2 import PdfReader
            
            reader = PdfReader(file_path)
            text_parts = []
            
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
            
            return "\n\n".join(text_parts)
        except ImportError:
            return self._fallback_parse(file_path)
        except Exception as e:
            print(f"Error parsing PDF: {e}")
            return ""
    
    def _parse_txt(self, file_path: str) -> str:
        """Extract text from plain text files"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, "r", encoding="latin-1") as f:
                return f.read()
    
    def _parse_docx(self, file_path: str) -> str:
        """Extract text from DOCX files"""
        try:
            from docx import Document
            
            doc = Document(file_path)
            paragraphs = []
            
            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text)
            
            return "\n\n".join(paragraphs)
        except ImportError:
            return "python-docx not installed. Install with: pip install python-docx"
        except Exception as e:
            print(f"Error parsing DOCX: {e}")
            return ""
    
    def _fallback_parse(self, file_path: str) -> str:
        """Fallback parser using text extraction"""
        try:
            # Try reading as text
            return self._parse_txt(file_path)
        except Exception:
            return ""
    
    def chunk_text(
        self, 
        text: str, 
        chunk_size: int = 500, 
        overlap: int = 50
    ) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            chunk_size: Target size of each chunk (characters)
            overlap: Number of overlapping characters between chunks
            
        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            # Find a good break point (end of sentence or paragraph)
            end = start + chunk_size
            
            if end < text_length:
                # Try to find a sentence break
                for punct in ['.\n', '.\n\n', '!\n', '?\n', '。', '！', '？']:
                    break_point = text.rfind(punct, start + int(chunk_size * 0.7), end)
                    if break_point > start:
                        end = break_point + len(punct)
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - overlap if end - overlap > start + overlap else start + chunk_size
        
        # Ensure we don't have empty chunks
        return [c for c in chunks if c.strip()]
