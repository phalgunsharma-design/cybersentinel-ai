# 🛡️ CyberSentinel AI — Cyber Threat Intelligence & Log Analysis Assistant

An end-to-end, defensive AI-powered cybersecurity analytics platform built with **Python**, **Pandas**, **Scikit-learn**, **LangChain**, **LangGraph**, **ChromaDB**, **Hugging Face Sentence-Transformers**, and **Streamlit**.

> **Defensive & Educational Use Notice:** This platform is designed strictly for defensive cybersecurity research, SOC analyst education, and portfolio demonstration using synthetic or authorized sanitized logs. It performs no offensive scanning, exploitation, or automated actions against external systems.

---

## 1. Problem Statement

Security Operations Center (SOC) analysts and cybersecurity learners frequently face two parallel challenges:
1. **High-volume network telemetry** (flow logs) where subtle reconnaissance scans, unexpected outbound transfers, or non-standard port beacons are buried among thousands of normal connections.
2. **Fragmented threat intelligence documentation** (PDF advisories, playbooks, and protocol references) that must be manually cross-referenced during incident triage.

Without automated anomaly scoring, contextual retrieval, and structured reporting, incident triage becomes slow, inconsistent, and difficult to document.

## 2. Proposed Solution

**CyberSentinel AI** unifies three layers into a cohesive dark-navy SOC dashboard:
- **Statistical & ML Telemetry Engine:** Cleans uploaded CSV network logs with **Pandas**, computes traffic statistics, and detects statistical outliers using **Scikit-learn Isolation Forest** — clearly distinguishing model-generated anomaly scores from confirmed security threats.
- **RAG Threat Intelligence Engine:** Extracts text from cybersecurity PDFs using **PyPDF**, chunks passages with **LangChain Text Splitters**, generates embeddings via **Hugging Face (`all-MiniLM-L6-v2`)**, and stores/queries vectors in **ChromaDB** with document and page citations.
- **Agentic GenAI Workflow & Reporting:** Uses **LangGraph** and **Pydantic** to run a 6-stage investigation pipeline powered by **Groq** or **Google Gemini** (with a graceful offline deterministic fallback when no API key is configured), producing downloadable **PDF** and **CSV** incident reports.

---

## 3. Core Features

1. **Overview Dashboard:** Real-time SOC KPI cards, traffic volume over time, protocol distribution, anomaly score distribution, suspicious traffic trends, and top triage queue.
2. **Network Log Analyzer:** Upload custom CSV network flow logs (with flexible column alias mapping), inspect validation errors/warnings, view Pandas cleaning metrics, explore top IPs/ports, and detect multi-port fan-out sources.
3. **ML Anomaly Detection:** Interactive Isolation Forest tuning (`contamination`, `n_estimators`), normalized `0–1` anomaly scores, severity triage tiers (`High`, `Medium`, `Low`, `Baseline`), per-flow statistical explanations, and 70/30 stratified train/test evaluation metrics when ground-truth labels exist.
4. **Threat Intelligence Knowledge Base (RAG):** Upload `.pdf`, `.txt`, or `.md` cybersecurity references, inspect indexed chunk/page coverage in ChromaDB, and perform semantic search with exact page citations.
5. **AI Cybersecurity Chatbot:** Conversational SOC assistant grounded in observed telemetry, ML anomaly results, and retrieved documents—never fabricating evidence and explicitly separating observed facts from model assessments.
6. **6-Stage LangGraph Investigation & Incident Reports:** Automated end-to-end investigation generating Pydantic-validated incident reports exportable as **PDF** and **CSV**.

---

## 4. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Data Analysis & Visualization** | Pandas, NumPy, Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn (`IsolationForest`, `StandardScaler`, `train_test_split`, metrics) |
| **Generative AI & Orchestration** | LangChain, LangGraph, Pydantic, Groq API (`langchain-groq`), Google Gemini API (`langchain-google-genai`) |
| **RAG & Vector Store** | ChromaDB, Hugging Face `sentence-transformers` (`all-MiniLM-L6-v2`), PyPDF, LangChain Text Splitters |
| **Frontend & Export** | Streamlit, FPDF2, python-dotenv |

---

## 5. System Architecture

```text
+-------------------------------------------------------------------------+
|                   Streamlit Dark-Navy SOC Dashboard (app.py)            |
+-------------------------------------------------------------------------+
       |                        |                         |
       v                        v                         v
+---------------+      +------------------+      +--------------------+
| Data & ML     |      | RAG Pipeline     |      | LangGraph Workflow |
| Pipeline      |      | (rag_pipeline.py)|      | (6 Stages)         |
+---------------+      +------------------+      +--------------------+
| data_loader   |      | PyPDF Extraction |      | 1. Validate CSV    |
| preprocessing |      | Text Splitter    |      | 2. Traffic Stats   |
| net_analyzer  |      | MiniLM-L6-v2     |      | 3. IsolationForest |
| anomaly_det   |      | ChromaDB Store   |      | 4. RAG Retrieval   |
| visualizations|      | Cited Retrieval  |      | 5. LLM / Fallback  |
+---------------+      +------------------+      | 6. PDF/CSV Report  |
                                                 +--------------------+
```

---

## 6. RAG Workflow

1. **Document Ingestion:** PDFs in `data/knowledge_base/` or uploaded via UI are parsed page-by-page using `pypdf.PdfReader` so page numbers are preserved in metadata.
2. **Chunking:** `RecursiveCharacterTextSplitter` splits pages into overlapping chunks (`chunk_size=800`, `chunk_overlap=150`).
3. **Embedding:** `sentence-transformers/all-MiniLM-L6-v2` encodes chunks into normalized 384-dimensional vectors.
4. **Vector Storage & Retrieval:** ChromaDB (`vectorstore/`) stores vectors using cosine distance. At query time, top-K matching passages are returned with filename, page number, and similarity score.
5. **Grounded Synthesis:** Retrieved passages are injected alongside network telemetry and ML anomaly results into the LLM prompt with strict citation rules.

---

## 7. Machine Learning Methodology

- **Preprocessing:** Column alias mapping, duplicate removal, timestamp parsing, median imputation for missing numeric values, and feature engineering (`bytes_per_packet`, `bytes_per_second`, `packets_per_second`, `is_well_known_port`).
- **Feature Matrix:** Numeric flow features + `log1p`-transformed heavy-tailed volume features + one-hot encoded `protocol`, scaled with `StandardScaler`.
- **Model:** `IsolationForest` isolates rare combinations of flow volume, rate, duration, and ports. Raw `decision_function` scores are inverted and min-max scaled into an interpretable `[0.0, 1.0]` `anomaly_score`.
- **Evaluation:** When a dataset contains a `label` column (such as `data/sample_network_logs.csv`), the module runs a 70/30 stratified `train_test_split` and reports Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.

---

## 8. Project Structure

```text
cyber/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── config/
│   └── settings.py
├── data/
│   ├── sample_network_logs.csv
│   └── knowledge_base/
│       └── cybersecurity_threat_intelligence_guide.pdf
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
├── vectorstore/
└── reports/
```

---

## 9. Installation & API Key Configuration

### Step 1: Clone or Open the `cybersentinel-ai` Folder
```bash
git clone https://github.com/phalgunsharma-design/cybersentinel-ai.git
cd cybersentinel-ai
```

### Step 2: Create a Virtual Environment (Recommended)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Configure API Keys
Copy `.env.example` to `.env` and add your Groq or Gemini API key:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_gemini_api_key
```
> **Note:** If no API key is provided, all non-LLM features (log analysis, Isolation Forest, charts, ChromaDB semantic retrieval, and deterministic incident reports) continue working in **Offline Analytical Mode**. You can also enter a session-only API key in the Streamlit sidebar.

---

## 10. How to Run the Application

```bash
streamlit run app.py
```
Then open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.

---

## 11. Sample Screenshots

> Add screenshots of your running dashboard here after launching `streamlit run app.py`:
- **Overview Dashboard:** KPI cards, protocol distribution, traffic volume over time, and anomaly score distribution.
- **Anomaly Detection:** Isolation Forest tuning controls, evaluation metrics, and flagged flow triage queue.
- **AI Cybersecurity Chatbot & Incident Reports:** Grounded Q&A with document/page citations and exported PDF report preview.

---

## 12. Future Enhancements

- Support for PCAP-to-flow conversion via `scapy` or `pyshark` on authorized lab captures.
- Time-window baseline drift comparison across multiple uploaded log batches.
- Integration with MITRE ATT&CK STIX/TAXII open defensive knowledge feeds.
- Multi-model ensemble scoring (Isolation Forest + Local Outlier Factor).
