# Automated Legal Compliance for Data Privacy Regulations (GDPR & CCPA)

> **University Specialization Project — Enterprise AI Platform**
> Day 1: Machine Learning Foundation

---

## 📋 Project Overview

An enterprise-grade AI-powered legal compliance platform that automatically detects Personally Identifiable Information (PII), classifies sensitive data, evaluates regulatory compliance against GDPR and CCPA, and generates audit-ready reports.

This project is built across **9 progressive development days**, each extending the previous phase while preserving all prior functionality.

---

## 🏗️ Architecture

```
project_root/
├── backend/               # FastAPI backend
│   ├── api/v1/            # REST API endpoints
│   ├── authentication/    # JWT + RBAC
│   ├── config/            # Application settings
│   └── core/              # App factory, middleware, exceptions
├── database/              # SQLAlchemy + SQLite (→ PostgreSQL ready)
│   ├── models/            # ORM models
│   ├── schemas/           # Pydantic schemas
│   └── crud/              # Database operations
├── datasets/              # PII dataset generation
├── machine_learning/      # Scikit-learn ML pipeline
│   ├── preprocessing/     # Text cleaning + TF-IDF
│   ├── classifiers/       # LR, RF, SVM models
│   ├── evaluation/        # Metrics + comparison
│   └── pipelines/         # End-to-end orchestration
├── services/              # Business logic layer
│   └── pii_detection.py   # ML + Regex PII detection
├── frontend/              # Streamlit dashboard
│   ├── pages/             # Dashboard, EDA, Scanner, Models
│   └── components/        # Reusable UI components
├── tests/                 # Pytest test suite
├── utils/                 # Logger, helpers, validators
├── models/                # Saved model artifacts (.pkl)
├── logs/                  # Application logs
├── main.py                # CLI entry point
└── requirements.txt       # All dependencies
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Verify Setup
```bash
python main.py check
```

### 3. Generate Dataset
```bash
python main.py dataset
```

### 4. Train ML Models
```bash
python main.py train
```

### 5. Start the Dashboard
```bash
python main.py ui
# Opens at http://localhost:8501
```

### 6. Start the API (optional, separate terminal)
```bash
python main.py api
# Opens at http://localhost:8000
# Swagger docs at http://localhost:8000/api/docs
```

---

## 🔐 Default Credentials

| Username | Password | Role |
|---|---|---|
| `admin` | `Admin@1234` | ADMIN |

> ⚠️ Change the default password immediately in any non-development environment.

---

## 🤖 PII Detection

### Supported Categories (11 Classes)

| Category | Examples |
|---|---|
| `EMAIL` | `john@example.com` |
| `PHONE` | `+91-9876543210` |
| `AADHAAR` | `2345 6789 0123` |
| `PAN` | `ABCDE1234F` |
| `PASSPORT` | `A1234567` |
| `CREDIT_CARD` | `4532 1234 5678 9012` |
| `ADDRESS` | `42, MG Road, Bangalore 560001` |
| `PERSON_NAME` | `Mr. Rajesh Kumar` |
| `ORGANIZATION` | `Tata Consultancy Services` |
| `DOB` | `15/08/1990` |
| `NON_SENSITIVE` | General business text |

### Detection Methods
- **Regex** — High-confidence structured pattern matching
- **ML (TF-IDF + Sklearn)** — Context-aware classification

---

## 📊 ML Models (Day 1)

| Model | Notes |
|---|---|
| **Logistic Regression** | Multinomial, L2-regularized, fast & interpretable |
| **Random Forest** | 100 estimators, feature importance support |
| **SVM (LinearSVC)** | Calibrated for probability output |

All models use a **TF-IDF vectorizer** (10,000 features, unigrams + bigrams) as the feature extraction layer.

**Evaluation Metrics**: Accuracy, F1 (Macro + Weighted), Precision, Recall, ROC-AUC, Confusion Matrix, Per-class Classification Report.

---

## 🌐 API Endpoints

### Authentication
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/auth/register` | Register new user |
| `POST` | `/api/v1/auth/login` | Login → JWT tokens |
| `POST` | `/api/v1/auth/refresh` | Refresh access token |
| `GET` | `/api/v1/auth/me` | Current user profile |

### PII Scanning
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/scan/text` | Scan raw text for PII |
| `POST` | `/api/v1/scan/file` | Upload + scan .txt file |
| `GET` | `/api/v1/scan/results` | List scan results |
| `GET` | `/api/v1/scan/results/{id}` | Get scan by ID |

### Model Management
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/models/train` | Train all ML models |
| `GET` | `/api/v1/models/` | List model registry |
| `GET` | `/api/v1/models/best` | Get best active model |
| `GET` | `/api/v1/models/compare` | Compare model metrics |
| `GET` | `/api/v1/models/status` | Pipeline readiness check |

### Health
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | API health check |

---

## 🖥️ Streamlit Dashboard Pages

| Page | Description |
|---|---|
| **🏠 Dashboard** | System status, metrics, roadmap |
| **📊 Data Analysis** | EDA — class distribution, text length, samples |
| **🔍 PII Scanner** | Real-time text/file scanning with visualization |
| **🤖 Model Analytics** | Model comparison, confusion matrix, per-class F1 |

---

## 🗄️ Database

**SQLite (default)** — Zero configuration, file-based.
**PostgreSQL (production)** — Change `DATABASE_URL` in `.env`:
```
DATABASE_URL=postgresql+psycopg2://user:password@localhost:5432/compliance_db
```
Then run: `alembic upgrade head`

### Tables
- `users` — Authentication + roles
- `documents` — Uploaded document metadata
- `scan_results` — Aggregate scan results
- `pii_entities` — Individual PII entity records
- `compliance_records` — GDPR/CCPA evaluations
- `model_registry` — Trained model versions + metrics
- `audit_logs` — Immutable system audit trail

---

## 🧪 Running Tests

```bash
# All tests
pytest tests/ -v

# Unit tests only
pytest tests/unit/ -v

# With coverage
pytest tests/ -v --cov=. --cov-report=html
```

---

## 🗺️ 9-Day Execution Roadmap

| Level | Day | Feature | Status |
|---|---|---|---|
| L1 | **Day 1** | ML Foundation | ✅ **Complete** |
| L1 | Day 2 | Ensemble Learning + Dashboard | 🔜 |
| L1 | Day 3 | Deep Learning + FastAPI | 🔜 |
| L2 | Day 4 | Sequence Models (LSTM/GRU) | 🔜 |
| L2 | Day 5 | NLP (spaCy + BERT) | 🔜 |
| L2 | Day 6 | Small Language Models (Ollama) | 🔜 |
| L3 | Day 7 | Low-Level Design + Testing | 🔜 |
| L3 | Day 8 | RAG (LangChain + FAISS) | 🔜 |
| L3 | Day 9 | Agentic AI (ReAct + Tools) | 🔜 |

---

## 📁 Environment Variables (`.env`)

```env
# App
APP_NAME="Automated Legal Compliance Platform"
APP_VERSION="1.0.0"
DEBUG=False

# Database
DATABASE_URL=sqlite:///./database/compliance.db

# Security (change in production!)
SECRET_KEY=your-strong-secret-key-here
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30

# ML
TFIDF_MAX_FEATURES=10000
TEST_SIZE=0.2
RANDOM_STATE=42
```

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Backend API | FastAPI 0.115 |
| Frontend | Streamlit 1.39 |
| Database | SQLite → PostgreSQL (SQLAlchemy 2.0) |
| Migrations | Alembic |
| Validation | Pydantic v2 |
| Auth | JWT (python-jose) + bcrypt (passlib) |
| ML | Scikit-learn 1.5, TF-IDF |
| Visualization | Plotly 5.24 |
| Testing | Pytest 8.3 |
| Logging | Python logging (rotating file handler) |

---

## 📄 License

University Research Project — All rights reserved.

---

*Last updated: Day 1 — Machine Learning Foundation*
