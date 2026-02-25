from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.utils.logger import get_logger, handle_errors
import pandas as pd
import os

logger = get_logger("vector_db")

class VectorStoreManager:
    def __init__(self, persist_directory: str = "data/faiss_index"):
        self.persist_directory = persist_directory
        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        self.vector_store = None

    @handle_errors
    def add_feedback(self, df: pd.DataFrame):
        """Chunk feedback and add to vector store with metadata."""
        if df.empty:
            return
            
        logger.info(f"Adding {len(df)} feedbacks to vector store...")
        documents = []
        metadatas = []
        
        for _, row in df.iterrows():
            chunks = self.text_splitter.split_text(str(row['content']))
            for chunk in chunks:
                documents.append(chunk)
                metadatas.append({
                    "source": row['source'],
                    "sentiment": row['sentiment'],
                    "rating": row['rating'],
                    "date": str(row['date'])
                })
        
        if documents:
            try:
                # Check if we can actually get embeddings
                test_embed = self.embeddings.embed_documents([documents[0]])
                if not test_embed or len(test_embed[0]) == 0:
                    logger.warning("Embedder returned empty vectors. Skipping FAISS update.")
                    return

                self.vector_store = FAISS.from_texts(
                    texts=documents,
                    embedding=self.embeddings,
                    metadatas=metadatas
                )
                # FAISS local persistence
                self.vector_store.save_local(self.persist_directory)
                logger.info("Feedback successfully vectorized and saved to FAISS.")
            except Exception as e:
                logger.error(f"Failed to vectorize: {str(e)}")
        else:
            logger.warning("No documents to vectorize.")

    @handle_errors
    def search(self, query: str, n_results: int = 5, filter_dict: dict = None):
        """Perform semantic search with FAISS."""
        if not self.vector_store:
            # Try to load existing
            if os.path.exists(os.path.join(self.persist_directory, "index.faiss")):
                self.vector_store = FAISS.load_local(
                    self.persist_directory, 
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            else:
                return []
                
        logger.info(f"Searching for: {query}")
        return self.vector_store.similarity_search(query, k=15, filter=filter_dict)
