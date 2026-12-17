from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langchain_postgres import PGVector
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from config.settings import DATABASE_URL

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = PGVector(
    embeddings=embeddings,
    connection=DATABASE_URL,
    collection_name="farmfresh_docs",
    use_jsonb=True,
)

chunks = []

def ingestion_pipeline():
   
    loader = DirectoryLoader(
        "D:/Farm_fresh_chatbot/Farm_fresh_chatbot/ingestion_pipeline/",
        glob="*.md",
        loader_cls=TextLoader,
        recursive=True,
    )

    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)

    chunks = text_splitter.split_documents(documents)
    print(f"Number of chunks: {len(chunks)}")
    print(f"chunks: {chunks}")

    from pathlib import Path

    for chunk in chunks:
        filename = Path(chunk.metadata["source"]).name
        chunk.metadata["document_id"] = filename.split("_")[0]


def add_documents_to_vectorstore(vectorstore, chunks):
    """Add documents to the vectorstore."""
    ids = [
            f"{chunk.metadata['document_id']}_{i}"
            for i, chunk in enumerate(chunks)
        ]
    vectorstore.add_documents(documents=chunks, ids=ids)


def main() -> None:
    ingestion_pipeline()    

if __name__ == "__main__":
    main()