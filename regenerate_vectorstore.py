"""
Script to regenerate the vector store with all documents from data/documents/
"""

import os
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    DirectoryLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def regenerate_vectorstore():
    """Regenerate the vector store with all documents"""

    print("=" * 60)
    print("Regenerating Vector Store with All Documents")
    print("=" * 60)

    # Load all documents
    documents = []
    documents_dir = "data/documents"

    # Load all .txt files
    print("\n1. Loading .txt files...")
    if os.path.exists(documents_dir):
        txt_loader = DirectoryLoader(
            documents_dir, glob="**/*.txt", loader_cls=TextLoader, show_progress=True
        )
        txt_docs = txt_loader.load()
        documents.extend(txt_docs)
        print(f"   ✓ Loaded {len(txt_docs)} .txt documents")

        # Load all .pdf files if any exist
        print("\n2. Loading .pdf files...")
        try:
            pdf_loader = DirectoryLoader(
                documents_dir,
                glob="**/*.pdf",
                loader_cls=PyPDFLoader,
                show_progress=True,
            )
            pdf_docs = pdf_loader.load()
            documents.extend(pdf_docs)
            print(f"   ✓ Loaded {len(pdf_docs)} .pdf documents")
        except Exception as e:
            print(f"   ℹ No PDF files found: {e}")

    print(f"\n3. Total documents loaded: {len(documents)}")

    # Show what was loaded
    if documents:
        print("\n   Documents loaded:")
        for doc in documents:
            source = doc.metadata.get("source", "unknown")
            filename = os.path.basename(source)
            print(f"     - {filename}")

    # Split documents into chunks
    print("\n4. Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    splits = text_splitter.split_documents(documents)
    print(f"   ✓ Created {len(splits)} chunks from {len(documents)} documents")

    # Create vector store
    print("\n5. Creating vector store...")
    persist_directory = "data/vectorstore"
    os.makedirs(persist_directory, exist_ok=True)

    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(
        documents=splits, embedding=embeddings, persist_directory=persist_directory
    )

    print(f"   ✓ Vector store created and persisted to {persist_directory}")
    print(f"   ✓ Total vectors stored: {len(splits)}")

    # Test the vector store
    print("\n6. Testing vector store with sample queries...")
    test_queries = [
        "HVAC optimization",
        "seasonal energy management",
        "renewable energy",
        "energy storage",
    ]

    for query in test_queries:
        docs = vectorstore.similarity_search(query, k=1)
        if docs:
            source = os.path.basename(docs[0].metadata.get("source", "unknown"))
            print(f"   ✓ '{query}' → {source}")

    print("\n" + "=" * 60)
    print("✓ Vector Store Regeneration Complete!")
    print("=" * 60)
    print(f"\nIndexed {len(documents)} documents with {len(splits)} total chunks")
    print("All documents are now searchable via the RAG pipeline.\n")


if __name__ == "__main__":
    regenerate_vectorstore()
