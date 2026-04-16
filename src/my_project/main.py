import fitz
from dotenv import load_dotenv
import os
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from openai import OpenAI


# باید 4 بار '..' بزنی تا به پوشه amin برسی
dotenv_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '.env')

# برای اینکه خودت هم ببینی آدرس درسته یا نه، این پرینت رو بزار:
print(f"Searching for .env at: {os.path.abspath(dotenv_path)}")

load_dotenv(dotenv_path)

# Retrieve the API key from environment variables
api_key = os.getenv("OPENAI_API_KEY")
# Initialize the OpenAI client with the retrieved API key
client = OpenAI(api_key=api_key)

# Load Hugging Face embedding model (not GPT!)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


pdf_path = r"D:\desktop\coverletter3.pdf"


class RAGPipeline:
    def __init__(self, pdf_path, embedding_model, openai_api_key):
        """Initialize the RAG pipeline by loading and indexing the document."""
        self.pdf_path = pdf_path
        self.model = embedding_model  # ✅ Use the passed model
        self.client = OpenAI(api_key=openai_api_key)
        self.chunks = self._prepare_chunks()  # Extract & split text
        self.embeddings = self._compute_embeddings()  # Convert to embeddings
        self.index = self._index_embeddings()  # Build FAISS index

    def _extract_text(self):
        """Extract text from the PDF document."""
        doc = fitz.open(self.pdf_path)
        return " ".join([page.get_text() for page in doc])

    def _prepare_chunks(self, chunk_size=300):
        """Split extracted text into chunks."""
        text = self._extract_text()
        return [text[i: i + chunk_size] for i in range(0, len(text), chunk_size)]

    def _compute_embeddings(self):
        """Convert text chunks to embeddings using Hugging Face."""
        return self.model.encode(self.chunks, convert_to_numpy=True).astype(np.float32)

    def _index_embeddings(self):
        """Index the embeddings in FAISS."""
        index = faiss.IndexFlatL2(self.embeddings.shape[1])  # L2 distance index
        index.add(self.embeddings)
        return index

    def search_faiss(self, query_embedding, top_k=3):
        """Retrieve the top-k most relevant chunks from FAISS."""
        distances, indices = self.index.search(query_embedding, top_k)
        return [self.chunks[i] for i in indices[0]], distances[0]

    def convert_query_to_embedding(self, query):
        """Convert a user query into an embedding using Hugging Face."""
        return self.model.encode([query], convert_to_numpy=True).astype(np.float32)

    def answer(self, query):
        """Retrieve relevant context & generate a response using OpenAI's GPT."""
        query_embedding = self.convert_query_to_embedding(query)
        top_matches, _ = self.search_faiss(query_embedding, top_k=3)

        context = "\n".join(top_matches)  # Join top retrieved chunks
        prompt = f"Use the following context to answer the question:\n{context}\n\nQuestion: {query}"

        # ✅ Use OpenAI v1.0+ client method
        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",  # or "gpt-4"
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=300
        )

        return response.choices[0].message.content.strip()

# ✅ Initialize pipeline using Hugging Face embeddings & OpenAI LLM
rag_pipeline = RAGPipeline(pdf_path, embedding_model, openai_api_key=api_key)
