📚 PDF Course Agent
Un agent conversationnel RAG (Retrieval-Augmented Generation) qui répond à des questions sur des documents PDF de cours, avec historique de conversation et citation des sources.
Stack technique
Composant Technologie
LLM LLaMA 3.3 70B (via Groq — gratuit)
Framework RAG LangChain
Base vectorielle ChromaDB
Embeddings sentence-transformers (multilingue)
Backend FastAPI
Frontend HTML / CSS / JS (vanilla)
Architecture

```
pdf-course-agent/
├── backend/
│   ├── main.py          # API FastAPI (upload, ask, reset)
│   ├── rag.py           # Pipeline RAG (chunking, vectorstore, chain)
│   └── requirements.txt
├── frontend/
│   └── index.html       # Interface chat
└── README.md
```

Pipeline RAG
Ingestion : PyPDFLoader → RecursiveCharacterTextSplitter (chunks 800 tokens, overlap 150)
Indexation : Embeddings multilingues → ChromaDB (persisté sur disque)
Retrieval : MMR (Maximum Marginal Relevance) — top 5 chunks parmi 10 candidats
Generation : ConversationalRetrievalChain avec mémoire de conversation (buffer)
Installation
Prérequis
Python ≥ 3.10
Clé API Groq

1. Cloner le projet

```bash
git clone <url-du-repo>
cd pdf-course-agent
```

2. Créer un environnement virtuel

```bash
python -m venv env
source env/bin/activate        # Linux / macOS
# ou
env\Scripts\activate           # Windows
```

3. Installer les dépendances

```bash
pip install -r backend/requirements.txt
```

4. Configurer la clé API Groq (gratuite)
   Crée un compte sur console.groq.com → API Keys → Create API Key

```bash
export GROQ_API_KEY="gsk_..."   # Linux / macOS
# ou
set GROQ_API_KEY=gsk_...        # Windows CMD
```

5. Lancer le serveur

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Ouvrez http://localhost:8000 dans votre navigateur.
Utilisation
Glissez-déposez un ou plusieurs PDFs dans le panneau gauche
Attendez la confirmation d'ingestion (nombre de chunks créés)
Posez vos questions dans la zone de texte
Cliquez sur les sources pour voir les extraits utilisés
Utilisez "Effacer la conversation" pour repartir à zéro sans perdre les PDFs
Points techniques clés (pour l'entretien)
Chunking récursif : découpe intelligente respectant la structure du texte (paragraphes > phrases > mots)
MMR retrieval : évite la redondance en sélectionnant des chunks diversifiés
Mémoire conversationnelle : reformulation automatique des questions avec le contexte précédent
Embeddings multilingues : fonctionne en français et en anglais sans configuration supplémentaire
Persistance : la base vectorielle survive aux redémarrages du serveur
Variables d'environnement
Variable Description Obligatoire
`GROQ_API_KEY` Clé API Groq (gratuite sur console.groq.com) ✅
