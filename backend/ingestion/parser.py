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
        parser = MarkdownNodeParser()
        nodes = parser.get_nodes_from_documents(docs)
        
        # Programmatically inject hierarchical metadata deeply
        for node in nodes:
            # MarkdownNodeParser might store headers in metadata, we ensure it's explicitly set
            # so the "Tree" hierarchy is preserved
            if "Header_1" in node.metadata:
                node.metadata["title"] = node.metadata["Header_1"]
            if "Header_2" in node.metadata:
                node.metadata["chapter"] = node.metadata["Header_2"]
            if "Header_3" in node.metadata:
                node.metadata["section"] = node.metadata["Header_3"]

            # If doc metadata had these, keep them or fallback
            parent_doc = next((d for d in docs if d.id_ == node.ref_doc_id), None)
            if parent_doc:
                for k, v in parent_doc.metadata.items():
                    if k not in node.metadata:
                        node.metadata[k] = v

        return nodes, nodes
