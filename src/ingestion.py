import os
import re
import pandas as pd
from typing import List, Dict

class ContentIngestor:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir

    def load_all_documents(self) -> List[Dict]:
        documents = []
        for filename in os.listdir(self.data_dir):
            file_path = os.path.join(self.data_dir, filename)
            
            if filename.endswith(".md"):
                documents.extend(self._process_markdown(file_path, filename))
            elif filename.endswith(".csv"):
                documents.extend(self._process_csv(file_path, filename))
        
        print(f" Ingested {len(documents)} total chunks from {self.data_dir}")
        return documents

    def _process_markdown(self, file_path: str, filename: str) -> List[Dict]:
        """
        Splits Markdown files by Header (H1/H2/H3) to preserve context.
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Regex to split by headers (## Header) while keeping the header
        # This looks for lines starting with #, ##, or ###
        sections = re.split(r'(^#{1,3}\s.*$)', content, flags=re.MULTILINE)
        
        chunks = []
        current_header = "General Context"
        
        # The split puts the header in one list item and text in the next
        # We iterate and combine them.
        for i in range(len(sections)):
            part = sections[i].strip()
            
            # If it looks like a header, update context
            if re.match(r'^#{1,3}\s', part):
                current_header = part.replace("#", "").strip()
            elif part: # If it's text content
                chunks.append({
                    "text": part,
                    "metadata": {
                        "source": filename,
                        "section": current_header,
                        "type": "text"
                    }
                })
        return chunks

    def _process_csv(self, file_path: str, filename: str) -> List[Dict]:
        """
        Converts CSV rows into natural language sentences (Row-to-Text).
        """
        df = pd.read_csv(file_path)
        chunks = []
        
        for _, row in df.iterrows():
            # Construct a rich sentence representation for the embedding model
            # This handles missing values gracefully
            text_repr = (
                f"Product: {row.get('name', 'Unknown')}. "
                f"Category: {row.get('category', 'General')}. "
                f"Format: {row.get('format', 'N/A')}. "
                f"Key Ingredients: {row.get('key_herbs', 'N/A')}. "
                f"Target Concerns: {row.get('target_concerns', 'N/A')}. "
                f"Safety Note: {row.get('contraindications_short', 'None listed')}."
            )
            
            chunks.append({
                "text": text_repr,
                "metadata": {
                    "source": filename,
                    "section": row.get('name', 'Product Item'),
                    "type": "product_row"
                }
            })
        return chunks