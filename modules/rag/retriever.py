# modules/rag/retriever.py

from sentence_transformers import SentenceTransformer
import chromadb
import os

class RAGRetriever:

    def __init__(self):
        print("🔄 Initialisation du RAG...")

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        chroma_host = os.getenv("CHROMA_HOST", "chromadb")
        chroma_port = int(os.getenv("CHROMA_PORT", "8000"))

        self.client = chromadb.HttpClient(
            host=chroma_host,
            port=chroma_port
        )

        self.collection = self.client.get_or_create_collection(
            name="ats_knowledge",
            metadata={"hnsw:space": "cosine"}
        )

        print("✅ RAG initialisé !")

    def index_knowledge_base(self, documents: list[str]):
        """
        Indexe tous les documents dans ChromaDB
        Appelé UNE SEULE FOIS au démarrage
        """
        print(f"📥 Indexation de {len(documents)} documents...")

        # Supprimer l'ancienne collection si elle existe
        try:
            self.client.delete_collection("ats_knowledge")
            self.collection = self.client.get_or_create_collection(
                name="ats_knowledge",
                metadata={"hnsw:space": "cosine"}
            )
        except:
            pass

        # Indexer par batch de 50
        batch_size = 50
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            embeddings = self.model.encode(batch).tolist()
            self.collection.add(
                documents=batch,
                embeddings=embeddings,
                ids=[f"doc_{i + j}" for j in range(len(batch))]
            )
            print(f"✅ Batch {i//batch_size + 1} indexé !")

        print(f"✅ {len(documents)} documents indexés dans ChromaDB !")

    def get_context(self, query: str, k: int = 5) -> str:
        """
        Cherche les k documents les plus similaires
        Retourne le contexte enrichi pour Gemini
        """
        query_embedding = self.model.encode([query]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(k, self.collection.count())
        )

        if results["documents"] and results["documents"][0]:
            context = "\n".join(results["documents"][0])
            return context

        return ""

    def get_skills_context(self, skills: list[str]) -> str:
        """
        Récupère le contexte pour une liste de compétences
        Utile pour enrichir l'analyse des agents
        """
        contexts = []
        for skill in skills:
            context = self.get_context(skill, k=2)
            if context:
                contexts.append(context)

        return "\n".join(set(contexts))

    def is_indexed(self) -> bool:
        """Vérifie si la base est déjà indexée"""
        try:
            count = self.collection.count()
            return count > 0
        except:
            return False