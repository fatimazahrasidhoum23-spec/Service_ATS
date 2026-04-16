from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import uvicorn
from modules.parser.cv_parser import CVParser
from modules.rag.retriever import RAGRetriever
from modules.rag.knowledge_base import knowledge_documents
from modules.agents.final_scorer import FinalScorer

app = FastAPI(
    title="ATS Service",
    description="Service de scoring automatique des CVs",
    version="1.0.0"
)

# ─────────────────────────────────────────
# INITIALISATION DES MODULES
# ─────────────────────────────────────────
parser = CVParser()
scorer = FinalScorer()

# Initialisation RAG au démarrage
retriever = RAGRetriever()

# Indexer seulement si pas encore fait
if not retriever.is_indexed():
    retriever.index_knowledge_base(knowledge_documents)
    # Forcer la réindexation avec les nouveaux documents
retriever = RAGRetriever()
retriever.index_knowledge_base(knowledge_documents)

# ─────────────────────────────────────────
# MODÈLES DE DONNÉES
# ─────────────────────────────────────────

class JobOffer(BaseModel):
    job_offer_id: str
    title: str
    description: str
    required_skills: list[str]
    required_experience: int
    required_education: str

class ScoreRequest(BaseModel):
    candidate_id: str
    job_offer_id: str
    cv_text: str
    job_offer: JobOffer

class ScoreResponse(BaseModel):
    candidate_id: str
    job_offer_id: str
    final_score: float
    grade: str
    recommendation: str
    breakdown: dict
    explanation: dict

# ─────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "ATS Service",
        "status": "running ✅",
        "version": "1.0.0"
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/api/ats/parse-cv")
async def parse_cv(file: UploadFile = File(...)):
    """
    Reçoit un fichier PDF ou DOCX
    Retourne le texte extrait
    """
    file_bytes = await file.read()
    text = parser.parse(file_bytes, file.filename)
    return {
        "filename": file.filename,
        "status": "parsed ✅",
        "text": text,
        "characters": len(text)
    }

@app.post("/api/ats/score", response_model=ScoreResponse)
async def score_candidate(request: ScoreRequest):
    """
    Reçoit un CV et une offre d'emploi
    Retourne un score /100 avec explication
    """
    # Récupérer le contexte RAG
    rag_context = retriever.get_context(
        query=f"{request.cv_text} {request.job_offer.description}",
        k=5
    )

    # Construire l'offre en texte
    job_offer_text = f"""
    Titre: {request.job_offer.title}
    Description: {request.job_offer.description}
    Compétences requises: {', '.join(request.job_offer.required_skills)}
    Expérience requise: {request.job_offer.required_experience} ans
    Formation requise: {request.job_offer.required_education}
    """

    # Calculer le score avec les agents IA
    result = scorer.calculate(
        cv_text=request.cv_text,
        job_offer=job_offer_text,
        rag_context=rag_context
    )

    return ScoreResponse(
        candidate_id=request.candidate_id,
        job_offer_id=request.job_offer_id,
        final_score=result["final_score"],
        grade=result["grade"],
        recommendation=result["recommendation"],
        breakdown=result["breakdown"],
        explanation=result["explanations"]
    )

@app.get("/api/ats/scores/{candidate_id}")
def get_candidate_scores(candidate_id: str):
    """Récupère tous les scores d'un candidat"""
    return {
        "candidate_id": candidate_id,
        "scores": []
    }

@app.get("/api/ats/ranking/{job_offer_id}")
def get_ranking(job_offer_id: str):
    """Retourne le classement des candidats"""
    return {
        "job_offer_id": job_offer_id,
        "ranking": []
    }

@app.get("/api/ats/rag/search")
def search_rag(query: str):
    """
    Teste le RAG — cherche des documents similaires
    """
    context = retriever.get_context(query, k=3)
    return {
        "query": query,
        "context_found": context
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )