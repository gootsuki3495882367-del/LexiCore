from backend.rag.local_engine import LocalLegalEngine
import logging

logging.basicConfig(level=logging.INFO)
engine = LocalLegalEngine()
engine.load()
print(f"Loaded {len(engine.nodes)} statutes")
