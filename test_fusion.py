from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core import QueryBundle
from llama_index.core.retrievers import BaseRetriever

class MockRetriever(BaseRetriever):
    def _retrieve(self, query_bundle: QueryBundle):
        return [NodeWithScore(node=TextNode(text="hello"), score=0.9)]

r1 = MockRetriever()
r2 = MockRetriever()

fusion = QueryFusionRetriever([r1, r2], mode="relative_score", retriever_weights=[0.7, 0.3])
print("relative_score created")
