import json
from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser

class LegalStatuteParser:
    def __init__(self, file_path):
        self.file_path = file_path

    def parse_to_documents(self):
        with open(self.file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        docs = []
        for item in data:
            safe_title = item.get("title", "LexiCore").replace(" ", "")
            safe_article = item.get("section", "Art").replace("Article ", "Art").replace(" ", "")
            robust_source_id = f"{safe_title}_{safe_article}"
            
            md_text = f"# {item['title']}\n## {item['chapter']}\n### {item['section']}\n\n**Status**: {item.get('status', 'Active')}\n**Authority Level**: {item.get('authority_level', 'Unknown')}\n**Effective**: {item.get('effective_date', 'Unknown')}\n\n{item['content']}"
            doc = Document(
                text=md_text,
                metadata={
                    "source_id": robust_source_id,
                    "title": item["title"],
                    "chapter": item["chapter"],
                    "section": item["section"],
                    "status": item.get("status", "Active"),
                    "effective_date": item.get("effective_date", "Unknown"),
                    "authority_level": item.get("authority_level", "Unknown")
                }
            )
            docs.append(doc)
        return docs

    def get_hierarchical_nodes(self, docs):
        # We configure MarkdownNodeParser to chunk the statutory texts 
        # naturally at boundaries with 0 overlap, maintaining the 'Tree' concept.
        parser = MarkdownNodeParser()
        nodes = parser.get_nodes_from_documents(docs)
        
        # In a real environment, you'd chain a SentenceSplitter(chunk_overlap=0)
        # here if chunks exceed context window, but for statutes MarkdownNodeParser suffices.
        
        return nodes, nodes
