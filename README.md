# 🩺 InsureEase AI — Health Insurance Document Q&A Assistant (RAG)

**InsureEase AI** is a Retrieval-Augmented Generation (RAG) web application built with **Streamlit**, **LangChain**, **FAISS**, and **Groq AI** for analyzing health insurance policy PDFs, exploring clauses page-by-page, generating structured policy briefs, checking claim/exclusion scenarios across **12 languages**, saving Q&A history on the dashboard, and exporting formatted **PDF** session reports.

---

## 📌 Project Overview
Reading dense health insurance policy documents is time-consuming and often leads to missed waiting periods, room rent caps, sub-limits, co-payment rules, or exclusions. **InsureEase AI** indexes uploaded health policy PDFs into a FAISS vector store and retrieves relevant clauses with page-level source citations so users can get clear, grounded answers, policy briefs, and claim verification checks quickly—while avoiding fabricated answers when information is not in the document.

---

## ✨ Key Features
- **Multi-Page Health Policy Dashboard & Subpages:** Top navigation cards (`Policy Q&A Chat`, `Policy Summary & Checklist`, `Page Clause Explorer`) with a `← Dashboard` return flow.
- **Square Dialogue Summary Cards & Readiness Meter:** Live overview of loaded policies, pages, vector chunks, active response mode, selected language, saved history count, and policy intelligence readiness progress.
- **Clause Radar & Scenario / Red-Flag Checkers:** One-click clause scans (`Waiting Period`, `Exclusions`, `Room Rent`, `Claim Rules`, `Co-Pay & Limits`) and health insurance checks (`Pre-Existing Disease (PED)`, `Hospitalization & Room Rent`, `Non-Covered & Exclusions`, `Claim Settlement & Documents`, `Emergency Admission`, `Planned Surgery`, `Pre-Existing Condition`, `Higher Room Category`).
- **4 Response Modes & Tunable Top-K:** *Detailed Policy Explanation*, *Exclusions & Waiting Periods*, *Claim & Eligibility Guide*, and *Quick 2-Line Summary* with a `2` to `8` chunk retrieval slider.
- **12-Language UI & Output Support with Auto-Refresh:** *English*, *Hinglish*, *Hindi*, *Marathi*, *Gujarati*, *Tamil*, *Telugu*, *Bengali*, *Kannada*, *Malayalam*, *Punjabi*, and *Spanish*, including automatic refresh of existing chat answers and policy briefs when the language changes.
- **Saved Dashboard History & PDF Report Export:** Persistent session & Q&A history displayed on the Dashboard, plus formatted **PDF** report export (`insureease_ai_report.pdf`) available from both the **Sidebar** and the **Policy Q&A Chat** page.
- **Automated Policy Brief & Page Clause Explorer:** Structured policy summary and verification checklist generation, page-by-page text inspection, and keyword line filtering.

---

## 🛠️ Tech Stack
- **Frontend / UI:** Streamlit
- **Orchestration:** LangChain (`langchain-core`, `langchain-groq`, `langchain-community`, text splitters/embeddings)
- **Vector Database:** FAISS
- **PDF Processing & Report Export:** PyMuPDF (`fitz`) and PDF ingestion (`ingest.py`)
- **LLM Inference:** Groq API (`rag_chain.py`)
- **Environment Management:** `python-dotenv` (`.env`)

---

## ⚙️ Setup & Run Steps

 1. **Clone the repository**
   
   git clone https://github.com/Rupak2005/SKCollege_GenAI_RupakkumarManojJha.git
   cd SKCollege_GenAI_RupakkumarManojJha

## Create and activate a virtual environment
   python -m venv venv
venv\Scripts\activate

## Install dependencies
pip install -r requirements.txt

## Configure environment variables
Create a .env file in the project root and add your Groq API key:
GROQ_API_KEY=your_groq_api_key_here

## Run the Streamlit application
streamlit run app.py

## Test Questions & Observations (7 Test Cases)

Test Question: "What is the initial waiting period and Pre-Existing Disease (PED) waiting period in this policy?"

Mode / Language: Detailed / English

Observation: Retrieved the relevant waiting period clauses and displayed exact source page snippets in the expander.

Test Question: "Is policy mein kaunse major exclusions ya non-covered cheezein hain?"

Mode / Language: Exclusions & Wait / Hinglish

Observation: Listed key exclusions clearly in Hinglish with grounded references to the policy PDF.

Test Question: "Are there any room rent limits, ICU caps, or proportionate deduction rules?"

Mode / Language: Detailed / English

Observation: Extracted room rent capping and deduction conditions accurately from the retrieved policy chunks.

Test Question: "What is the cashless vs reimbursement claim process and what documents are required?"

Mode / Language: Claim Guide / English

Observation: Provided structured claim steps, intimation rules, and required documents cleanly.

Test Question: "Summarize the most important coverage and claim rule of this policy in 2-3 lines."

Mode / Language: Quick Summary / English

Observation: Produced a concise 2–3 line summary of primary coverage and claim terms.

Test Question: "Is policy mein maternity ya dental cover ke kya rules hain?" (Language switched to Hindi mid-session)

Mode / Language: Detailed / Hindi

Observation: Switching the language automatically refreshed existing outputs and generated the answer in Hindi while preserving source citations.

Test Question: "What is the car engine repair coverage and zero-depreciation bumper claim limit in this policy?" (Out-of-document question)

Mode / Language: Detailed / English

Observation: Properly indicated that motor vehicle / car engine repair coverage is not present in the health insurance document instead of guessing.
---




---

## 🎥 Demo Video Link

> - **Google Drive Demo Video URL:** `https://drive.google.com/file/d/12o5m4gkNVvHamoq6VzRwQugejMMR8DfG/view?usp=drive_link `
> - **GitHub Repository URL:** `https://github.com/Rupak2005/SKCollege_GenAI_RupakkumarManojJha.git`

### Demo Video Structure (3–5 Minutes)
1. **Introduction (~30 sec):** Rupakkumar Manoj Jha, TY BSc IT / SKCollege, and project title (*InsureEase AI — Health Insurance Document Q&A Assistant*).
2. **Problem Statement (~30 sec):** Health insurance policy document complexity and how the assistant simplifies clause lookup, exclusions, and claim checks.
3. **Architecture & Build (~1.5 min):** PyMuPDF (`fitz`) document loading, text chunking, embeddings, FAISS vector store, Top-K retrieval, Groq AI generation, and Streamlit UI (`app.py`, `ingest.py`, `rag_chain.py`).
4. **Live Demo (~1.5 min):** Health PDF upload & analysis, 3 policy questions with answers and retrieved source text, 1 out-of-document question showing non-hallucination / "not found" behavior, plus dashboard history / PDF export.
5. **Conclusion (~30 sec):** Key learnings and planned future improvements.

---

## 📸 Screenshots
All screenshots are stored in the `screenshots/` folder:

1. **Health Insurance Dashboard**
   ![Health Insurance Dashboard](screenshots/Dashboard.png)
   ![Health Insurance Dashboard 2](screenshots/Dashboard%20(2).png)
2. **Policy Q&A Chat**
   ![Policy Q&A Chat](screenshots/Chat.png)
3. **Quick Prompts & Policy Q&A**
   ![Quick Policy Prompts](screenshots/quick%20button.png)
   ![Policy Q&A](screenshots/policy%20Q&A.png)
4. **Retrieved Source Clause References**
   ![Source Clause References](screenshots/Source_clause.png)
5. **Out-of-Document Question ("Not Found" / Non-Hallucination Check)**
   ![Out-of-Document Question](screenshots/Not_related_question.png)
   ![Out-of-Document Question 2](screenshots/Not_related_question2.png)
6. **Multi-Language Support**
   ![Different Language](screenshots/different%20language.png)
7. **Insurance Scenario & Red-Flag Checker**
   ![Insurance Scenario and Red-Flag Checker](screenshots/insurance%20senario%20and%20red%20flag%20checker.png)
8. **Page Clause Explorer**
   ![Page Clause Explorer](screenshots/clause_explorer.png)
   ![Page Clause Explorer 2](screenshots/clause_explorer1.png)
9. **Session Report & PDF Download**
   ![Session Report](screenshots/report.png)
   ![PDF Report Download](screenshots/report_download.png)
---

## 🤖 AI-Use Disclosure
AI tools were used during development to assist with code structuring, UI styling, multi-language localization, PDF report formatting, and documentation refinement; all retrieval logic, testing, and final outputs were verified against the uploaded policy documents.