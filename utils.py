"""Utility functions for the Medical Report Analyser."""

import json
import os
import io
from typing import Any, Dict, List

HISTORY_FILE = "report_history.json"


def extract_text_from_file(uploaded_file) -> str:
    """Extract text from uploaded PDF, TXT, or MD files."""
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        return _extract_from_pdf(uploaded_file)
    elif filename.endswith((".txt", ".md")):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: {filename}")


def _extract_from_pdf(uploaded_file) -> str:
    """Extract text from PDF using pdfplumber with pypdf fallback."""
    file_bytes = uploaded_file.read()

    # Try pdfplumber first (better layout preservation)
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            pages_text = []
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)

                # Also extract tables
                tables = page.extract_tables()
                for table in tables:
                    for row in table:
                        if row:
                            row_text = " | ".join([str(cell) if cell else "" for cell in row])
                            pages_text.append(row_text)

            result = "\n".join(pages_text)
            if result.strip():
                return result
    except Exception:
        pass

    # Fallback: pypdf
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        texts = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                texts.append(t)
        result = "\n".join(texts)
        if result.strip():
            return result
    except Exception:
        pass

    raise ValueError("Could not extract text from PDF. The file may be scanned or image-based.")


def save_report_to_history(result: Dict[str, Any], filename: str, patient_name: str, report_date: str):
    """Save analysis result to local JSON history file."""
    history = load_history()

    entry = {
        "filename": filename,
        "patient_name": patient_name or "Unknown",
        "report_date": report_date,
        "report_type": result.get("report_type", "General"),
        "summary": result.get("summary", ""),
        "abnormal_values": result.get("abnormal_values", []),
        "recommendations": result.get("recommendations", []),
        "detailed_analysis": result.get("detailed_analysis", ""),
    }

    history.append(entry)

    try:
        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2, default=str)
    except Exception as e:
        print(f"Warning: Could not save history: {e}")


def load_history() -> List[Dict[str, Any]]:
    """Load analysis history from JSON file."""
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []
