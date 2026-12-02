# AI-Powered Document Data Extraction Pipeline

## 1. Project Overview

The **AI-Powered Document Data Extraction Pipeline** is a modular Python application that converts unstructured text documents—specifically **resumes** and **invoices**—into clean, schema-validated JSON data. It integrates with the **Google Gemini API** (via the official `google-genai` SDK) for LLM-powered structured extraction and enforces strict type and constraint checking using **Pydantic**.

When no API key is configured (or when running offline), the pipeline automatically switches to a clearly labeled **DEMO fallback mode** using deterministic rule-based parsing so the project can be demonstrated and tested safely without credentials.

---

## 2. Problem Statement

Organizations, HR teams, and finance departments receive large volumes of resumes and invoices in unstructured plain-text formats. Manually reading these documents and entering fields into databases or spreadsheets is slow, repetitive, and error-prone. Standard regular-expression scripts alone struggle with varied phrasing and layouts across real-world documents, while raw LLM outputs without validation can produce malformed JSON or incorrect data types.

---

## 3. Project Objectives

- Build a clean, modular Python pipeline for extracting structured fields from unstructured resumes and invoices.
- Use parameterized, reusable prompt templates with the Google Gemini API to request structured JSON responses.
- Validate all extracted fields (types, email format, numeric bounds, and required/optional fields) using Pydantic models.
- Export validated records to formatted JSON files (`output/resume_output.json` and `output/invoice_output.json`).
- Provide an offline DEMO fallback mode and automated unit tests so the system is reliable, transparent, and easy to demonstrate.

---

## 4. Features

### Resume Data Extraction
- Extracts candidate name, email address, and optional phone number.
- Extracts structured education history (degree, institution, graduation year, GPA/CGPA).
- Extracts technical skills as a cleaned list.
- Extracts work experience entries (job title, company, duration, responsibilities).
- Extracts total experience years (`float` with bounds validation).

### Invoice Data Extraction
- Extracts invoice number and invoice date.
- Extracts structured seller and buyer details (name, optional address, email, and tax ID).
- Extracts total amount, optional tax amount, and normalized currency code.
- Enforces numeric constraints (positive total amount, non-negative tax not exceeding total).

### AI Integration, Validation & CLI
- Connects to Google Gemini via the official `google-genai` Python SDK.
- Loads credentials securely from `.env` using `python-dotenv` (never hardcoded).
- Clearly distinguishes `"gemini_api"` extraction from `"demo_fallback"` extraction.
- Handles missing API keys, missing files, invalid JSON, and Pydantic `ValidationError` gracefully without crashing.

---

## 5. Technologies Used

- **Python 3**
- **Google Gemini API** (`google-genai`)
- **Pydantic** (data modeling and validation)
- **JSON** (structured output format)
- **python-dotenv** (environment variable management)
- **pytest / unittest** (automated testing)

---

## 6. Project Architecture

```text
document-data-extraction/
│
├── main.py                  # CLI entry point
├── config.py                # Environment variables & path configuration
├── requirements.txt         # Project dependencies
├── README.md                # Project documentation
├── .env.example             # Safe template for environment variables
├── .gitignore               # Git ignore rules
│
├── models/
│   ├── __init__.py
│   ├── resume.py            # Pydantic models for ResumeData
│   └── invoice.py           # Pydantic models for InvoiceData
│
├── extractors/
│   ├── __init__.py
│   ├── gemini_client.py     # Shared Google Gemini API wrapper
│   ├── resume_extractor.py  # Resume extraction (Gemini + Demo fallback)
│   └── invoice_extractor.py # Invoice extraction (Gemini + Demo fallback)
│
├── utils/
│   ├── __init__.py
│   ├── prompt_templates.py  # Reusable parameterized prompt templates
│   └── json_handler.py      # File reading, JSON cleaning, and saving
│
├── sample_data/
│   ├── sample_resume.txt    # Sample unstructured resume text
│   └── sample_invoice.txt   # Sample unstructured invoice text
│
├── output/
│   └── .gitkeep             # Keeps output/ directory tracked in Git
│
└── tests/
    ├── __init__.py
    └── test_validation.py   # Validation, optional fields, and JSON tests
```

---

## 7. Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/nandinilandge79-max/document-data-extraction.git
   cd document-data-extraction
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate        # On Linux/macOS
   # venv\Scripts\activate         # On Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 8. Environment Variable Configuration

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and add your Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
3. **Never commit `.env` to GitHub.** It is already excluded in `.gitignore`.

If `GEMINI_API_KEY` is not set (or left as the placeholder), the application automatically runs in **DEMO mode** using local rule-based extraction.

---

## 9. How to Run the Application

### Run Both Sample Extractions (Auto-detects API key or falls back to DEMO mode)
```bash
python3 main.py --sample
```

### Force Offline DEMO Mode
```bash
python3 main.py --sample --demo
```

### Extract a Custom Resume File
```bash
python3 main.py --type resume --input sample_data/sample_resume.txt
```

### Extract a Custom Invoice File with a Custom Output Path
```bash
python3 main.py --type invoice --input sample_data/sample_invoice.txt --output output/custom_invoice.json
```

---

## 10. Sample Resume Extraction

Input (`sample_data/sample_resume.txt`):
```text
Aarav Sharma
Email: aarav.sharma@example.com
Phone: +91-9876543210
...
TECHNICAL SKILLS
Python, FastAPI, Pydantic, Google Gemini API, SQL, PostgreSQL, Docker, Git, Scikit-learn, Pandas, Linux
```

Command:
```bash
python3 main.py --type resume --input sample_data/sample_resume.txt --demo
```

---

## 11. Sample Invoice Extraction

Input (`sample_data/sample_invoice.txt`):
```text
TAX INVOICE
Invoice Number: INV-2026-0418
Invoice Date: 2026-11-28
Currency: INR
...
Tax Amount (18% GST): INR 8100.00
Total Amount: INR 53100.00
```

Command:
```bash
python3 main.py --type invoice --input sample_data/sample_invoice.txt --demo
```

---

## 12. Sample JSON Output

### `output/resume_output.json` (Generated in DEMO mode)
```json
{
  "candidate_name": "Aarav Sharma",
  "email": "aarav.sharma@example.com",
  "phone": "+91-9876543210",
  "education": [
    {
      "degree": "B.Tech in Computer Science and Engineering (AI & ML)",
      "institution": "Pune Institute of Computer Technology",
      "graduation_year": "2024",
      "gpa": "8.9/10"
    }
  ],
  "technical_skills": [
    "Python",
    "FastAPI",
    "Pydantic",
    "Google Gemini API",
    "SQL",
    "PostgreSQL",
    "Docker",
    "Git",
    "Scikit-learn",
    "Pandas",
    "Linux"
  ],
  "work_experience": [
    {
      "job_title": "Junior ML Engineer",
      "company": "TechNova Analytics Pvt. Ltd.",
      "duration": "Jan 2025 - Present",
      "responsibilities": [
        "Built automated document parsing and data validation microservices using Python and Pydantic.",
        "Integrated LLM-based text classification APIs and reduced manual data entry time."
      ]
    }
  ],
  "experience_years": 2.5,
  "extraction_mode": "demo_fallback"
}
```

### `output/invoice_output.json` (Generated in DEMO mode)
```json
{
  "invoice_number": "INV-2026-0418",
  "invoice_date": "2026-11-28",
  "seller": {
    "name": "Vertex Cloud Services Pvt. Ltd.",
    "address": "402 Cyber Park, Baner Road, Pune, Maharashtra 411045",
    "email": "billing@vertexcloud.example.com",
    "tax_id": "27AABCV1234F1Z5"
  },
  "buyer": {
    "name": "Horizon AI Labs",
    "address": "18 Indiranagar 100 Feet Road, Bengaluru, Karnataka 560038",
    "email": "accounts@horizonai.example.com",
    "tax_id": "29AADCH5678K1Z2"
  },
  "total_amount": 53100.0,
  "tax_amount": 8100.0,
  "currency": "INR",
  "extraction_mode": "demo_fallback"
}
```

---

## 13. Testing Instructions

Run the unit and validation test suite using `pytest`:
```bash
pytest -v
```

Or using Python's built-in `unittest` runner:
```bash
python3 -m unittest discover -s tests -v
```

The test suite verifies:
- Valid resume and invoice data models.
- Rejection of invalid email addresses, blank names, and invalid numeric values.
- Handling of missing optional fields.
- Valid JSON file generation from demo extractors.

---

## 14. Limitations

- Accepts plain-text (`.txt`) input directly; PDF or image-based documents require text extraction/OCR beforehand.
- Offline DEMO fallback mode relies on rule-based patterns and works best with clearly labeled text; arbitrary unstructured layouts require the Google Gemini API.
- Live Gemini API accuracy depends on prompt clarity, document quality, and an active API key.

---

## 15. Future Improvements

- Add PDF and DOCX text extraction support (e.g., `pypdf` or `python-docx`).
- Add batch directory processing to extract multiple documents in one run.
- Build a lightweight web interface (Streamlit or FastAPI) for uploading documents and viewing validated JSON.
- Add line-item extraction for invoices.

---

## 16. Author

**Nandini gopal Landge**  
- GitHub: [https://github.com/nandinilandge79-max](https://github.com/nandinilandge79-max)  
- LinkedIn: [https://www.linkedin.com/in/nandini-landge-58](https://www.linkedin.com/in/nandini-landge-58)
