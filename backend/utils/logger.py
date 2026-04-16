import logging

logger = logging.getLogger("LexiCore_Observability")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
formatter = logging.Formatter(
    '%(asctime)s - [ZERO-HALLUCINATION AUDIT] - %(message)s'
)
handler.setFormatter(formatter)
logger.addHandler(handler)

def log_source_usage(query: str, source_id: str, snippet: str):
    logger.info(f"Query: '{query}' | Source_ID utilized: {source_id} | Snippet: {snippet[:50]}...")
