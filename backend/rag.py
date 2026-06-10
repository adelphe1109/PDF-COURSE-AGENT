import os
from dotenv import load_dotenv
from typing import List, Tuple
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.schema import Document
import tempfile

load_dotenv()

CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def load_and_chunk_pdf(file_path: str) -> List[Document]:
    """Load a PDF and split it into smart chunks."""
    loader = PyPDFLoader(file_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", "!", "?", ",", " "],
        length_function=len,
    )
    chunks = splitter.split_documents(pages)
    return chunks


def build_vectorstore(chunks: List[Document]) -> Chroma:
    """Build or update the Chroma vectorstore from document chunks."""
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    return vectorstore


def load_vectorstore() -> Chroma:
    """Load an existing Chroma vectorstore from disk."""
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )


def vectorstore_exists() -> bool:
    return os.path.exists(CHROMA_DIR) and len(os.listdir(CHROMA_DIR)) > 0


class CourseAgent:
    def __init__(self):
        self.vectorstore = None
        self.chain = None
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        )
        if vectorstore_exists():
            self._init_chain()

    def _init_chain(self):
        self.vectorstore = load_vectorstore()
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.2,
            max_tokens=1024,
        )
        retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 10},
        )
        self.chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever,
            memory=self.memory,
            return_source_documents=True,
            verbose=False,
        )

    def ingest_pdf(self, file_bytes: bytes, filename: str) -> int:
        """Ingest a PDF file and add it to the vectorstore."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        chunks = load_and_chunk_pdf(tmp_path)
        os.unlink(tmp_path)

        embeddings = get_embeddings()
        if vectorstore_exists():
            self.vectorstore = load_vectorstore()
            self.vectorstore.add_documents(chunks)
        else:
            self.vectorstore = build_vectorstore(chunks)

        self._init_chain()
        return len(chunks)

    def ask(self, question: str) -> Tuple[str, List[dict]]:
        """Ask a question and return the answer with sources."""
        if self.chain is None:
            return "Veuillez d'abord uploader un ou plusieurs fichiers PDF.", []

        result = self.chain.invoke({"question": question})
        answer = result["answer"]

        sources = []
        seen = set()
        for doc in result.get("source_documents", []):
            meta = doc.metadata
            key = (meta.get("source", ""), meta.get("page", ""))
            if key not in seen:
                seen.add(key)
                sources.append({
                    "file": os.path.basename(meta.get("source", "Inconnu")),
                    "page": meta.get("page", "?") + 1 if isinstance(meta.get("page"), int) else "?",
                    "excerpt": doc.page_content[:200].strip() + "...",
                })

        return answer, sources

    def reset_memory(self):
        """Clear conversation history."""
        self.memory.clear()

    def reset_all(self):
        """Clear vectorstore and conversation history."""
        import shutil
        if os.path.exists(CHROMA_DIR):
            shutil.rmtree(CHROMA_DIR)
        self.vectorstore = None
        self.chain = None
        self.memory.clear()
