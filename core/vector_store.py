from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "RAG_VA_vector_db"
COLLECTION_NAME = "meeting_transcript"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

#creation of vector store
def build_vector_store(transcript : str)->Chroma: #Chroma as the return type of a Python function. This is possible because Chroma is a Python class, just like str, int, list, etc.
    print("Building vector Store")

    splitter = RecursiveCharacterTextSplitter( chunk_size = 500, chunk_overlap = 30 )
    chunks = splitter.split_text(transcript)
    docs = [
        Document(page_content=chunk, metadata = {'chunk_index' : i}) for i,chunk in enumerate(chunks)
    ]

    vector_store = Chroma.from_documents(
        documents= docs,
        embedding=embedding_model,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR
    )

    return vector_store

#load the vector store
def load_vector_store()->Chroma:
    #notice we r not sending any information, we r just stating the location where it is:
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function= embedding_model,
        persist_directory=CHROMA_DIR
    )
    return vector_store

def get_retriever(vector_store : Chroma, k :int = 5):
    return vector_store.as_retriever( search_type = 'similarity', search_kwargs = {"k": k} ) #or search_type mmr or use completely diff retriever based on the need.