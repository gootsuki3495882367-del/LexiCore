import json
import os
import asyncio
import re
from dotenv import load_dotenv

# Load LlamaIndex components
from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.vector_stores import VectorStoreQuery
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.retrievers.bm25 import BM25Retriever
from sqlalchemy import make_url

load_dotenv()

PG_URL = os.getenv("POSTGRES_URL", "postgresql://user:password@localhost:5432/lexicore")
BM25_PERSIST_DIR = "./data/bm25"
STATUTES_FILE = "prc_civil_code.json"

def create_markdown_documents(statutes_data):
    """
    Format JSON statutes into semantic Markdown blocks to maintain hierarchical 
    relationships through header sizes (H1 - Title, H2 - Chapter, H3 - Section).
    """
    documents = []
    
    # We group by Title -> Chapter, but here we can just create individual docs
    # Or simply one large markdown doc that gets parsed, which naturally creates parent-child.
    # To keep metadata easily bound, we will generate one markdown chunk per statute and label correctly,
    # but to utilize MarkdownNodeParser effectively, we can format it as a continuous text.
    
    # Let's create a single concatenated markdown so the parser builds the tree
    md_content = ""
    # We will also maintain a mapping of header path to source_id
    # But wait, MarkdownNodeParser uses Headers. If we have multiple statutes, 
    # we can map "Section" back to the original statutory ID. 
    # Better yet, inject the ID directly in the text or metadata.
    
    # Alternative strategy to ensure strict chunks and No Overlap:
    # Instead of one big doc, we manually format and give it to MarkdownNodeParser.
    
    for item in statutes_data:
        title = item.get("title", "")
        chapter = item.get("chapter", "")
        section = item.get("section", "")
        content = item.get("content", "")
        source_id = item.get("id", "")
        
        # Source ID formulation (e.g. ContractLaw_Art1)
        # 所有的 source_id 必须严格遵循 File_Name_ArtNumber 格式
        # e.g., prc_civil_code_Art1
        file_name = "prc_civil_code"

        # Extract ArtNumber from section like "Article 1"
        match = re.search(r'\d+', section)
        art_number = match.group(0) if match else "Unknown"

        robust_source_id = f"{file_name}_Art{art_number}"
        
        # We can construct the markdown
        md_text = f"# {title}\n## {chapter}\n### {section}\n\n{content}\n"
        
        doc = Document(
            text=md_text,
            metadata={
                "source_id": robust_source_id,
                "original_id": source_id,
                "title": title,
                "chapter": chapter,
                "section": section,
                "status": item.get("status", "Active"),
                "authority_level": item.get("authority_level", "Unknown"),
                "effective_date": item.get("effective_date", "Unknown")
            }
        )
        documents.append(doc)
        print(f"Prepared document: {robust_source_id}")

    return documents

async def main():
    print("Loading mock statutes...")
    with open(STATUTES_FILE, 'r', encoding='utf-8') as f:
        statutes_data = json.load(f)

    documents = create_markdown_documents(statutes_data)

    print("Parsing documents into nodes using MarkdownNodeParser...")
    parser = MarkdownNodeParser()
    nodes = parser.get_nodes_from_documents(documents)
    
    # Ensure source_id is passed down to all nodes
    for node in nodes:
        node.metadata["source_id"] = node.ref_doc_id  # fallback
        if "source_id" not in node.metadata:
            # We can extract it from the original doc metadata
            pass

    print(f"Extracted {len(nodes)} nodes.")

    # Initialize PostgreSQL PGVector Store
    url = make_url(PG_URL)
    vector_store = PGVectorStore.from_params(
        database=url.database,
        host=url.host,
        password=url.password,
        port=url.port,
        user=url.username,
        table_name="lexicore_statutes",
        embed_dim=1536 # OpenAI ada-002 dimension
    )

    print("Setting up storage context and creating index...")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(nodes, storage_context=storage_context)
    print("Vector embedding completed and stored in pgvector.")

    # Setting up BM25 Retriever
    print("Creating BM25 persistent index...")
    os.makedirs(BM25_PERSIST_DIR, exist_ok=True)
    bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=20)
    bm25_retriever.persist(BM25_PERSIST_DIR)
    print(f"BM25 index saved to {BM25_PERSIST_DIR}.")

    print("Ingestion completed successfully.")

if __name__ == "__main__":
    asyncio.run(main())
