from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "RAG_VA_vector_db"
COLLECTION_NAME = "meeting_transcript"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

# Initialize the vector store with transcript chunks and embeddings
def build_vector_store(transcript: str) -> Chroma:
    print("Building vector Store")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=30)
    chunks = splitter.split_text(transcript)

    docs = [ Document(page_content=chunk, metadata={"chunk_index": i}) for i, chunk in enumerate(chunks) ]

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embedding_model,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR
    )

    return vector_store

# Load the existing vector store from the specified directory
def load_vector_store() -> Chroma:
    # Reconnect to the persisted vector store using its directory and collection name
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=CHROMA_DIR
    )
    return vector_store


def get_retriever(vector_store: Chroma, k: int = 5):
    return vector_store.as_retriever( search_type="similarity", search_kwargs={"k": k} ) 
    # Alternative strategies, such as MMR, can be used depending on retrieval requirements.
