from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever

from app.rag.bm25 import BM25
from app.common.logger import get_logger
from app.common.custom_exception import CustomException

logger = get_logger(__name__)


class Retriever:
    """Hybrid retriever combining ChromaDB dense search with BM25 sparse search."""

    def __init__(self, embedding_model, documents, persist_directory: str, collection_name: str):
        try:
            vectorstore = Chroma(
                collection_name=collection_name,
                embedding_function=embedding_model,
                persist_directory=persist_directory,
            )

            dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
            bm25_retriever = BM25().create_retriever(documents)

            self.retriever = EnsembleRetriever(
                retrievers=[dense_retriever, bm25_retriever],
                weights=[0.5, 0.5],
            )

            logger.info("Hybrid Retriever Initialized (ChromaDB + BM25)")

        except Exception as e:
            raise CustomException(e)

    def similarity_search(self, query):
        try:
            return self.retriever.invoke(query)
        except Exception as e:
            raise CustomException(e)
