from langchain_chroma import Chroma

from app.common.logger import get_logger
from app.common.custom_exception import CustomException
from app.config.config import (
    KB_DIR, RESOLVED_TICKETS_FILE, OUTPUT_PATH,
    CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL,
    CHROMA_PERSIST_DIR, CHROMA_COLLECTION,
)
from app.rag.loader import Loader
from app.rag.chunk import Chunker
from app.rag.embedding import Embedding

logger = get_logger(__name__)


class ChromaDB:
    """Manages local persistent ChromaDB vector store indexing."""

    def __init__(self, persist_directory: str, collection_name: str, embedding_model):
        try:
            self.persist_directory = persist_directory
            self.collection_name = collection_name
            self.embedding_model = embedding_model

            logger.info(f"Connecting to ChromaDB at '{self.persist_directory}'...")
            self.vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_model,
                persist_directory=self.persist_directory,
            )
            logger.info("Connected to ChromaDB successfully.")
        except Exception as e:
            logger.error("Failed to initialize ChromaDB.")
            raise CustomException(e)

    def collection_exists_with_data(self) -> bool:
        """Return True if the ChromaDB collection already contains indexed documents."""
        try:
            return self.vector_store._collection.count() > 0
        except Exception:
            return False

    def upload_document(self, documents):
        """Embed and persist document chunks into ChromaDB."""
        try:
            if not documents:
                raise ValueError("No documents to upload.")

            logger.info(f"Uploading {len(documents)} documents to ChromaDB...")
            self.vector_store.add_documents(documents=documents)
            logger.info("Documents uploaded to ChromaDB successfully.")
            return self.vector_store
        except Exception as e:
            logger.error("Failed to upload documents to ChromaDB.")
            raise CustomException(e)


if __name__ == "__main__":
    loader = Loader(kb_path=KB_DIR, resolved_path=RESOLVED_TICKETS_FILE, output_path=OUTPUT_PATH)
    docs = loader.load_all_documents()

    chunk = Chunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = chunk.create_text_chunks(docs)

    embedding = Embedding(model_name=EMBEDDING_MODEL)
    embedding_model = embedding.get_embedding()

    chroma = ChromaDB(
        persist_directory=CHROMA_PERSIST_DIR,
        collection_name=CHROMA_COLLECTION,
        embedding_model=embedding_model,
    )
    if not chroma.collection_exists_with_data():
        chroma.upload_document(documents=chunks)
