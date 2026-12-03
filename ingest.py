import fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def process_pdfs(uploaded_files):
    documents = []
    pages_by_file = {}

    for uploaded_file in uploaded_files:
        pdf_bytes = uploaded_file.read()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        file_pages = {}

        for page_num in range(len(doc)):
            text = doc[page_num].get_text("text").strip()
            if text:
                page_idx = page_num + 1
                file_pages[page_idx] = text
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": uploaded_file.name,
                            "page": page_idx,
                        },
                    )
                )

        pages_by_file[uploaded_file.name] = file_pages

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(documents)

    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)

    stats = {
        "files_count": len(pages_by_file),
        "pages_count": len(documents),
        "chunks_count": len(chunks),
    }

    return vector_store, pages_by_file, stats