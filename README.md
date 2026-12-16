# Reclutamiento-AI: AI-Powered Candidate Screening

A web app that helps HR teams run the **first screening of job applicants**. A recruiter uploads a job description and a batch of CVs; the app extracts structured information from each document with a **local LLM**, scores every candidate against every open position, and recommends who should move forward. Shortlisted candidates can then receive an online aptitude test by email.

> **Designed as a first filter, not a final decision.** Every recommendation comes with a score breakdown so a human recruiter can review and override it.

## How it works

1. **Upload a job description** (PDF, DOCX or TXT). The LLM extracts the role, required skills, years of experience, education level and sector into structured JSON.
2. **Upload CVs** and select which positions to compare them against. The LLM extracts name, contact details, skills, experience, education and sectors from each CV.
3. **Score each candidate** against each position with a weighted model:

   | Component | Default weight | How it is measured |
   |---|---|---|
   | Semantic similarity | 25% | Cosine similarity of sentence embeddings (CV vs. job description) |
   | Technical skills | 30% | Overlap between required and detected skills |
   | Experience | 25% | Candidate years vs. required years |
   | Education | 10% | Candidate level vs. required level |
   | Sector | 10% | Match between job sector and candidate's past sectors |

   Weights can be customized per position.
4. **Get a recommendation** for each candidate, with strengths and weaknesses, and candidates ranked by best-matching position.
5. **Send an aptitude test** by email with a unique link, and review the answers once it is completed.

## AI architecture

The extraction pipeline is designed to keep working even when a model fails:

```
Document text
   │
   ├─ Short text (< 69 words) ──► mT5 XLSum summarizer (Hugging Face, local)
   │
   └─ Long text ──► Gemma 2B via Ollama (local LLM, JSON output)
                         │
                         ├─ Valid JSON ──► missing fields filled by rule-based extraction
                         │
                         └─ Error / empty JSON ──► fallback: TF-IDF + regex extraction
```

- **Local LLM (Gemma 2B via Ollama)** for structured extraction from job descriptions and CVs.
- **Sentence embeddings** (`paraphrase-MiniLM-L6-v2`) for semantic similarity between a CV and a job.
- **TF-IDF and regex** as a deterministic fallback when the LLM returns invalid or empty output.
- **Optional OpenAI** (`FORCE_OPENAI=true`) for comparison with a cloud model.

### Why a local model?

CVs contain personal data (names, emails, phone numbers, work history). Running the LLM locally means **candidate data never leaves the company's infrastructure**, which simplifies GDPR compliance and removes per-request API costs. The trade-off is lower output quality from a small 2B model, which is why the app validates the LLM output and falls back to deterministic extraction.

## Tech stack

- **Backend:** Python, Flask
- **Database:** MongoDB (multi-company: each company's data is stored separately)
- **Auth:** JWT tokens with sessions, admin and user roles
- **AI/ML:** Ollama (Gemma 2B), Hugging Face Transformers, Sentence-Transformers, scikit-learn
- **Documents:** PyPDF2, python-docx
- **Frontend:** HTML, CSS, JavaScript (Jinja templates)

## Project structure

```
app.py               # Flask app, AI pipeline and API routes
auth.py              # Company registration, login and JWT sessions
auth_decorators.py   # @require_auth and @require_admin decorators
aptitude.py          # Aptitude test questions and answers
mongo.py             # MongoDB helpers
create_data.py       # Creates a demo company and admin user
download_models.py   # Downloads the local Hugging Face models
utils/email_utils.py # Sends emails via SMTP
templates/           # HTML pages
static/              # CSS
sample_data/         # Fictional job descriptions and CVs for testing
```

## Getting started

### Requirements

- Python 3.10+
- MongoDB running locally or a MongoDB Atlas URI
- [Ollama](https://ollama.com) installed

### Setup

```bash
# 1. Clone and install dependencies
git clone <this-repository-url>
cd Reclutamiento-AI
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Download the local models
ollama pull gemma:2b
python download_models.py

# 3. Configure environment variables
cp .env.example .env            # then edit .env with your own values

# 4. Create a demo company and admin user
python create_data.py

# 5. Start Ollama (in a separate terminal) and run the app
ollama serve
python app.py
```

Open `http://127.0.0.1:5000`, log in with the demo admin you defined in `.env`, and try the files in `sample_data/`.

## Limitations

- **Small model, imperfect extraction.** Gemma 2B sometimes returns malformed or empty JSON; the fallback pipeline handles this, but extracted fields can still be wrong.
- **Experience is estimated heuristically** from dates found in the CV, which can include study years and overestimate experience.
- **Keyword-based skill detection** only recognizes skills from a fixed list.
- **Models are loaded on each request**, which makes processing large batches slow.

## Responsible use

Automated CV screening can reproduce bias. This tool is meant to **support** recruiters, not replace them: the score is built only from skills, experience, education, sector and text similarity, it shows how each score was calculated, and final decisions should always be made by a person. All sample CVs in this repository are fictional.

## Future improvements

- Load models once at startup and process CVs in parallel
- Build an evaluation set of labeled CVs to measure extraction accuracy
- Replace keyword skill matching with embedding-based skill matching
- Add bias checks on scoring results
