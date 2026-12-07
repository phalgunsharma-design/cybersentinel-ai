🛡️ AI-Powered Cyber Threat Intelligence & Log Analysis Assistant

An AI-powered, defensive cybersecurity analytics platform that combines network log analysis, machine-learning anomaly detection, Retrieval-Augmented Generation (RAG) and LLM-based reasoning to help analysts understand suspicious traffic and produce structured incident reports.

⚠️ Defensive & educational use only. This project uses simulated or authorized, sanitized network logs. It contains no offensive capabilities, exploitation, unauthorized scanning, or automated actions against external systems.

Built as a project for the Samsung Innovation Campus program.

📌 Table of Contents
Introduction
Problem Statement
Proposed Solution
Features
Technology Stack
System Architecture
RAG Workflow
Machine Learning Methodology
Project Structure
Installation
API Key Configuration
Running the Application
Testing the Features
Screenshots
Limitations
Future Enhancements
License & Disclaimer
📖 Introduction

Security analysts deal with huge volumes of network traffic and scattered threat documentation. This project brings both together in one Streamlit-based SOC-style dashboard: upload flow logs, detect unusual behavior with machine learning, ask questions in natural language, and generate a structured incident report grounded in the evidence and in your own threat-intelligence documents.

❗ Problem Statement
Network flow logs are large and noisy; manually spotting unusual patterns is slow and error-prone.
Threat-intelligence knowledge lives in PDFs and documents that are hard to search quickly during an investigation.
Raw anomaly scores are hard to interpret and are often mistaken for confirmed threats.
Writing incident reports by hand is time-consuming and inconsistent.
💡 Proposed Solution

A modular platform that:

Validates and cleans uploaded network flow data.
Flags unusual flows using an Isolation Forest model.
Retrieves relevant passages from uploaded cybersecurity documents using RAG (ChromaDB + sentence-transformers).
Uses an LLM (Groq or Gemini) to explain findings, clearly separating observed facts, model-generated assessments and general cybersecurity knowledge.
Generates structured incident reports exportable as PDF or CSV.

Important: An anomaly score is a statistical signal, not confirmation of a security threat. All flagged flows require analyst review.

✨ Features
Module	Description
Network Log Analyzer	Upload CSV flow data, validate fields, handle missing values, preview and summarize the dataset
Anomaly Detection	Isolation Forest scoring with adjustable settings; anomalies clearly labeled as model output
Dashboard	Total flows, flagged anomalies, protocol distribution, traffic over time, source/destination distribution, anomaly score distribution, suspicious traffic trends
Threat Intelligence KB (RAG)	Upload PDFs, chunk, embed, store in ChromaDB, semantic search with document name and page citations
AI Cybersecurity Chatbot	Conversational assistant combining analysis results, ML output and retrieved knowledge
Incident Reports	Structured reports (ID, timestamp, summary, anomalies, risk level, evidence, references, defensive steps) exportable to PDF/CSV
Investigation Workflow	Staged pipeline: validation → analysis → anomaly detection → retrieval → LLM explanation → report

Design principles

✅ Never fabricates evidence — answers are grounded in data and retrieved sources
✅ Separates observed facts, model assessments and general knowledge
✅ Non-LLM features keep working even without an API key
✅ No hardcoded secrets; keys are loaded from environment variables
🧰 Technology Stack
Area	Tools
Data analysis	Pandas, NumPy
Visualization	Matplotlib, Seaborn
Machine learning	Scikit-learn (Isolation Forest, train/test split, evaluation metrics)
Generative AI	LangChain, LangGraph, Groq API / Google Gemini API, Pydantic
RAG	ChromaDB, Hugging Face sentence-transformers, PyPDF, LangChain text splitters
Frontend	Streamlit
🏗️ System Architecture
                ┌──────────────────────────────────────┐
                │          Streamlit Frontend          │
                │  (SOC-style dashboard, 7 sections)   │
                └───────────────┬──────────────────────┘
                                │
                ┌───────────────▼──────────────────────┐
                │   Investigation Workflow (LangGraph) │
                │  Pydantic-structured stage outputs   │
                └──┬─────────┬───────────┬──────────┬──┘
                   │         │           │          │
          ┌────────▼───┐ ┌───▼─────┐ ┌───▼──────┐ ┌─▼────────────┐
          │ Data Loader│ │ Anomaly │ │   RAG    │ │ LLM Assistant│
          │ + Preproc. │ │Detector │ │ Pipeline │ │ (Groq/Gemini)│
          │  (Pandas)  │ │(IsoFrst)│ │(ChromaDB)│ │              │
          └────────────┘ └─────────┘ └──────────┘ └──────────────┘
                                │
                      ┌─────────▼─────────┐
                      │ Report Generator  │
                      │   (PDF / CSV)     │
                      └───────────────────┘

Investigation stages

Dataset validation
Network traffic analysis
Anomaly detection
Threat intelligence retrieval
LLM-based explanation
Incident report generation
🔎 RAG Workflow
PDF upload → PyPDF text extraction → LangChain text splitter (chunks)
          → sentence-transformers embeddings → ChromaDB vector store
User question → query embedding → semantic similarity search (top-k)
          → retrieved passages + analysis context → LLM
          → answer with source citations (document name + page)
🤖 Machine Learning Methodology
Algorithm: Isolation Forest (unsupervised anomaly detection). It isolates observations by random splits; points that are isolated in fewer splits receive a more anomalous score.
Features: Numeric flow attributes such as ports, packet count, byte count and duration (plus encoded protocol where applicable).
Preprocessing: Missing-value handling, type validation, duplicate cleanup and scaling where required.
Output: Per-flow anomaly score and an anomaly flag based on the configured contamination level.
Evaluation: Train/test split and evaluation metrics are applied where labels are available (for example on the synthetic dataset).
Interpretation: Scores indicate statistical unusualness, not malicious intent. Legitimate but rare behavior (backups, scans by admins, new services) can also be flagged.
📁 Project Structure
cyber/
├── app.py                      # Streamlit entry point
├── requirements.txt
├── .env.example
├── README.md
├── config/
│   └── settings.py             # App & environment configuration
├── data/
│   ├── sample_network_logs.csv # Synthetic network flow dataset
│   └── knowledge_base/         # Sample cybersecurity documents
├── modules/
│   ├── data_loader.py
│   ├── data_preprocessing.py
│   ├── network_analyzer.py
│   ├── anomaly_detector.py
│   ├── visualizations.py
│   ├── rag_pipeline.py
│   ├── llm_assistant.py
│   ├── report_generator.py
│   └── investigation_workflow.py
├── utils/
│   ├── helpers.py
│   └── validators.py
├── vectorstore/                # ChromaDB persistence
└── reports/                    # Generated incident reports
⚙️ Installation

Prerequisites: Python 3.10+ and pip (Git optional).

bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
🔑 API Key Configuration

The app supports Groq or Google Gemini as the LLM provider.

Copy the example file:
bash
cp .env.example .env        # Windows: copy .env.example .env
Add your key(s) to .env:
env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_gemini_api_key
Choose your provider inside the app.

🔒 Never commit .env. Make sure it is listed in .gitignore.

If no key is set, the app shows a setup message and all non-LLM features (log analysis, anomaly detection, dashboard, document retrieval, report export) continue to work.

▶️ Running the Application
bash
streamlit run app.py

Open the URL shown in the terminal (usually http://localhost:8501).

In VS Code: open the project folder → open the integrated terminal (Ctrl + ~) → activate the virtual environment → run the command above.

🧪 Testing the Features
CSV upload & preprocessing — Go to Network Log Analyzer, upload data/sample_network_logs.csv, and review the preview, validation messages and summary statistics.
Anomaly detection — Open Anomaly Detection, run the model, and check flagged flows and the score distribution.
Dashboard charts — Open Overview Dashboard to view protocol, traffic-over-time and source/destination charts.
Knowledge base (RAG) — In Threat Intelligence Knowledge Base, upload a PDF (or the sample document in data/knowledge_base/), then run a search and confirm document/page citations appear.
Chatbot — With an API key set, ask for example: "What unusual traffic patterns were identified?" or "What defensive investigation steps should an analyst consider?"
Incident report — Open Incident Reports, generate a report, and export it as PDF and CSV from the reports/ folder.
🖼️ Screenshots

Add your screenshots to a screenshots/ folder and update the paths below.

Overview Dashboard	Anomaly Detection
Dashboard	Anomaly
Knowledge Base (RAG)	AI Chatbot
RAG	Chatbot
Incident Report
Report
⚠️ Limitations
Trained and demonstrated on a small synthetic dataset; results do not represent real-world detection performance.
Isolation Forest is unsupervised and can produce false positives and false negatives.
LLM outputs depend on the retrieved context and the chosen model and should be reviewed by a human analyst.
Not a replacement for a production SIEM/IDS.
🚀 Future Enhancements
Support for real flow formats (NetFlow, IPFIX, Zeek, PCAP-derived features)
Additional models (Autoencoders, One-Class SVM, LOF) and model comparison
Threat-intel feed integration (e.g., MITRE ATT&CK mapping)
Real-time / streaming log analysis
User authentication and role-based access
Alerting and ticketing integrations
Dockerization and cloud deployment
Improved evaluation with labeled public datasets (e.g., CIC-IDS)
📜 License & Disclaimer

Released under the MIT License (add a LICENSE file to your repo).

This project is for educational and defensive research purposes only. All sample data is fictional. The authors are not responsible for misuse.

⭐ If you found this project useful, consider giving it a star!
