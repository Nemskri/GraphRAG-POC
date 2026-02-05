"""
Document ingestion and chunking for RAG pipeline.
Processes PDF, text, and CSV files into chunks with metadata.
"""

import csv
import json
import os
from pathlib import Path
from typing import List, Dict, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_text_file(file_path: Path) -> str:
    """Load content from a text file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def load_pdf_file(file_path: Path) -> str:
    """Load content from a PDF file using pypdf."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except ImportError:
        # Fallback to pdfplumber
        import pdfplumber
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text


def load_csv_file(file_path: Path) -> str:
    """
    Load content from a CSV file and convert to readable text.
    Handles different CSV formats intelligently.
    """
    content_parts = []
    
    # Try to detect delimiter
    with open(file_path, 'r', encoding='utf-8') as f:
        sample = f.read(2048)
        # Check if semicolon-delimited (common in the HP dataset)
        if sample.count(';') > sample.count(','):
            delimiter = ';'
        else:
            delimiter = ','
    
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        headers = reader.fieldnames
        
        if not headers:
            return ""
        
        # Detect CSV type and format accordingly
        headers_lower = [h.lower() for h in headers]
        
        # Type 1: Dialogue format (Character, Sentence)
        if 'character' in headers_lower and 'sentence' in headers_lower:
            char_col = headers[headers_lower.index('character')]
            sent_col = headers[headers_lower.index('sentence')]
            
            current_scene = []
            for row in reader:
                character = row.get(char_col, '').strip()
                sentence = row.get(sent_col, '').strip()
                if character and sentence:
                    current_scene.append(f"{character}: {sentence}")
                    
                    # Group dialogues into scenes (every 20 lines)
                    if len(current_scene) >= 20:
                        content_parts.append("\n".join(current_scene))
                        current_scene = []
            
            if current_scene:
                content_parts.append("\n".join(current_scene))
        
        # Type 2: Character data format (Name, attributes...)
        elif 'name' in headers_lower:
            name_col = headers[headers_lower.index('name')]
            
            for row in reader:
                name = row.get(name_col, '').strip()
                if not name:
                    continue
                
                # Build character description
                char_desc = [f"Character: {name}"]
                
                for header in headers:
                    if header.lower() == 'name' or header.lower() == 'id':
                        continue
                    value = row.get(header, '').strip()
                    if value and value.lower() not in ['', 'none', 'n/a', 'unknown']:
                        # Clean up pipe-separated values
                        value = value.replace('|', ', ')
                        char_desc.append(f"  {header}: {value}")
                
                if len(char_desc) > 1:
                    content_parts.append("\n".join(char_desc))
        
        # Type 3: Spells/Potions format
        elif any(x in headers_lower for x in ['spell', 'incantation', 'potion', 'effect']):
            for row in reader:
                item_desc = []
                for header in headers:
                    value = row.get(header, '').strip()
                    if value and value.lower() not in ['', 'none', 'n/a']:
                        item_desc.append(f"{header}: {value}")
                
                if item_desc:
                    content_parts.append("\n".join(item_desc))
        
        # Type 4: Generic CSV - convert each row to readable text
        else:
            for row in reader:
                row_parts = []
                for header in headers:
                    value = row.get(header, '').strip()
                    if value:
                        row_parts.append(f"{header}: {value}")
                if row_parts:
                    content_parts.append("\n".join(row_parts))
    
    return "\n\n".join(content_parts)


def load_documents(raw_dir: Path) -> List[Dict[str, Any]]:
    """
    Load all documents from the raw directory.
    
    Returns:
        List of dicts with 'content' and 'source' keys
    """
    documents = []
    
    if not raw_dir.exists():
        print(f"Warning: {raw_dir} does not exist. Creating it.")
        raw_dir.mkdir(parents=True, exist_ok=True)
        return documents
    
    for file_path in raw_dir.iterdir():
        if file_path.is_file():
            content = None
            
            if file_path.suffix.lower() == '.pdf':
                print(f"Loading PDF: {file_path.name}")
                content = load_pdf_file(file_path)
            elif file_path.suffix.lower() in ['.txt', '.md', '.text']:
                print(f"Loading text: {file_path.name}")
                content = load_text_file(file_path)
            elif file_path.suffix.lower() == '.csv':
                print(f"Loading CSV: {file_path.name}")
                content = load_csv_file(file_path)
            
            if content and content.strip():
                documents.append({
                    'content': content,
                    'source': file_path.name
                })
    
    return documents


def chunk_documents(
    documents: List[Dict[str, Any]],
    chunk_size: int = 500,
    chunk_overlap: int = 50
) -> List[Dict[str, Any]]:
    """
    Split documents into chunks with metadata.
    
    Args:
        documents: List of document dicts
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks
    
    Returns:
        List of chunk dicts with content and metadata
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = []
    chunk_id = 0
    
    for doc in documents:
        doc_chunks = text_splitter.split_text(doc['content'])
        
        for i, chunk_text in enumerate(doc_chunks):
            chunks.append({
                'id': chunk_id,
                'content': chunk_text,
                'source': doc['source'],
                'chunk_index': i,
                'total_chunks_in_doc': len(doc_chunks)
            })
            chunk_id += 1
    
    return chunks


def save_chunks(chunks: List[Dict[str, Any]], output_path: Path) -> None:
    """Save chunks to JSON file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(chunks)} chunks to {output_path}")


def load_chunks(chunks_path: Path) -> List[Dict[str, Any]]:
    """Load chunks from JSON file."""
    if not chunks_path.exists():
        return []
    with open(chunks_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    """Main ingestion pipeline."""
    # Define paths
    base_dir = Path(__file__).parent.parent
    raw_dir = base_dir / 'data' / 'raw'
    output_path = base_dir / 'data' / 'chunks.json'
    
    # Ensure data directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Load documents
    print("=" * 50)
    print("Document Ingestion Pipeline")
    print("=" * 50)
    
    documents = load_documents(raw_dir)
    
    if not documents:
        print(f"\nNo documents found in {raw_dir}")
        print("Please add PDF or text files to the data/raw/ directory.")
        return
    
    print(f"\nLoaded {len(documents)} document(s)")
    
    # Chunk documents
    print("\nChunking documents...")
    chunks = chunk_documents(documents, chunk_size=500, chunk_overlap=50)
    
    # Save chunks
    save_chunks(chunks, output_path)
    
    # Print summary
    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    for doc in documents:
        doc_chunks = [c for c in chunks if c['source'] == doc['source']]
        print(f"  {doc['source']}: {len(doc_chunks)} chunks")
    print(f"\nTotal: {len(chunks)} chunks")


if __name__ == '__main__':
    main()
