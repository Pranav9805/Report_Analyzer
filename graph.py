"""
LangGraph pipeline for Medical Report Analysis — RAG edition.

Pipeline:
  index_report (RAG) → classify_report → analyse_content → detect_abnormals
  → generate_recommendations → summarise_report

Each analysis node retrieves relevant context from:
  1. FAISS report index  — chunks of the uploaded report
  2. FAISS KB index      — curated medical reference knowledge base
"""

import json
import re
import requests
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from rag_engine import MedicalRAGEngine


# ── State ─────────────────────────────────────────────────────────────────────
class MedicalReportState(TypedDict):
    raw_text: str
    patient_name: str
    report_date: str
    filename: str
    messages: List[Dict[str, str]]
    # RAG
    rag_engine: Any
    chunks_indexed: int
    rag_available: bool
    # Set by nodes
    report_type: str
    extracted_info: Dict[str, Any]
    detailed_analysis: str
    abnormal_values: List[Dict[str, Any]]
    recommendations: List[Dict[str, Any]]
    summary: str


# ── Ollama LLM ────────────────────────────────────────────────────────────────
def call_ollama(prompt: str, ollama_url: str, model: str, system: str = "") -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        response = requests.post(
            f"{ollama_url}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 2048},
            },
            timeout=180,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        raise ConnectionError(f"Cannot connect to Ollama at {ollama_url}. Is `ollama serve` running?")
    except requests.exceptions.Timeout:
        raise TimeoutError("Ollama request timed out. Try a smaller/faster model.")
    except Exception as e:
        raise RuntimeError(f"Ollama error: {e}")


def safe_json_extract(text: str) -> Any:
    clean = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    for start_char, end_char in [("[", "]"), ("{", "}")]:
        start = clean.find(start_char)
        end = clean.rfind(end_char)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(clean[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


# ── Node 0: Index the report into FAISS ──────────────────────────────────────
def make_index_node(ollama_url: str, embed_model: str, batch_size: int = 64):
    def index_report(state: MedicalReportState) -> MedicalReportState:
        rag = MedicalRAGEngine(ollama_url=ollama_url, embed_model=embed_model, batch_size=batch_size)
        available = rag.check_embed_available()

        if available:
            n = rag.index_report(state["raw_text"], source=state.get("filename", "report"))
        else:
            n = 0

        return {**state, "rag_engine": rag, "chunks_indexed": n, "rag_available": available}

    return index_report


# ── Node 1: Classify ──────────────────────────────────────────────────────────
def make_classify_node(ollama_url: str, model: str):
    def classify_report(state: MedicalReportState) -> MedicalReportState:
        rag: MedicalRAGEngine = state.get("rag_engine")
        rag_available = state.get("rag_available", False)

        if rag_available and rag:
            context = rag.retrieve("report type document classification medical", top_k=3, source="report")
        else:
            context = state["raw_text"][:1500]

        prompt = f"""Analyse this medical document excerpt and classify it.

Document Content:
\"\"\"
{context[:2000]}
\"\"\"

Respond with ONLY a valid JSON object:
{{
  "report_type": "Blood Test" | "General Medical Report" | "Prescription" | "Radiology" | "Other",
  "detected_sections": ["section1", "section2"],
  "patient_indicators": ["any patient info found"],
  "document_language": "English"
}}"""

        response = call_ollama(prompt, ollama_url, model,
                               system="You are a medical document classifier. Return only valid JSON.")
        parsed = safe_json_extract(response)
        if parsed and isinstance(parsed, dict):
            return {**state,
                    "report_type": parsed.get("report_type", "General Medical Report"),
                    "extracted_info": parsed}
        return {**state, "report_type": "General Medical Report", "extracted_info": {}}

    return classify_report


# ── Node 2: Analyse ───────────────────────────────────────────────────────────
def make_analyse_node(ollama_url: str, model: str):
    def analyse_content(state: MedicalReportState) -> MedicalReportState:
        rag: MedicalRAGEngine = state.get("rag_engine")
        rag_available = state.get("rag_available", False)
        report_type = state.get("report_type", "General Medical Report")

        if report_type == "Blood Test":
            query = "blood test CBC metabolic panel lipid panel liver kidney thyroid values normal ranges"
        elif report_type == "Prescription":
            query = "prescription medication dosage drug interactions side effects warnings"
        else:
            query = "medical report diagnosis findings clinical notes vital signs test results"

        if rag_available and rag:
            report_context = rag.retrieve(query, top_k=5, source="report")
            kb_context = rag.retrieve(query, top_k=3, source="kb")
            context_block = f"""--- Report Content ---
{report_context}

--- Medical Reference Information ---
{kb_context}"""
        else:
            context_block = state["raw_text"][:4000]

        if report_type == "Blood Test":
            focus = "Focus on CBC, metabolic panel, lipid panel, thyroid, liver, kidney function markers. Compare against the reference ranges provided."
        elif report_type == "Prescription":
            focus = "Focus on medications listed, dosages, frequencies, potential interactions, and any warnings."
        else:
            focus = "Focus on diagnoses, findings, vital signs, test results, and clinical notes."

        prompt = f"""You are an expert medical analyst. Analyse this {report_type} report.
{focus}

Use the reference information provided to give accurate, grounded analysis.

{context_block[:4500]}

Provide a detailed clinical analysis covering:
1. Key findings and measurements
2. Clinical significance (using reference ranges where relevant)
3. Notable patterns or concerns
4. What the patient should know

Write clearly and educationally."""

        analysis = call_ollama(prompt, ollama_url, model,
                               system="You are an expert medical analyst. Be thorough, accurate, and ground your analysis in the reference data provided.")
        return {**state, "detailed_analysis": analysis}

    return analyse_content


# ── Node 3: Detect Abnormals ──────────────────────────────────────────────────
def make_detect_abnormals_node(ollama_url: str, model: str):
    def detect_abnormals(state: MedicalReportState) -> MedicalReportState:
        rag: MedicalRAGEngine = state.get("rag_engine")
        rag_available = state.get("rag_available", False)
        report_type = state.get("report_type", "General Medical Report")

        if rag_available and rag:
            report_chunks = rag.retrieve(
                "test result value measurement unit reference range high low abnormal",
                top_k=6, source="report"
            )
            kb_ranges = rag.retrieve(
                f"{report_type} normal reference ranges critical values",
                top_k=4, source="kb"
            )
            content = f"""Report Values:
{report_chunks}

Reference Ranges for Comparison:
{kb_ranges}"""
        else:
            content = state["raw_text"][:4000]

        prompt = f"""Extract ALL abnormal, critical, or notable values from this medical report.
Use the reference ranges provided to accurately classify severity.

{content[:4500]}

Return ONLY a JSON array. Each item:
{{
  "parameter": "test name",
  "value": "actual value from report",
  "unit": "unit or empty string",
  "reference_range": "normal range",
  "severity": "normal" | "warning" | "critical",
  "explanation": "patient-friendly explanation of what this means and why it matters"
}}

Classify severity as:
- "critical": far outside range, requires urgent attention
- "warning": outside range or borderline, should be monitored/treated
- "normal": within acceptable range

Return [] if all values are normal."""

        response = call_ollama(prompt, ollama_url, model,
                               system="You are a medical analyst. Return only valid JSON arrays. Use provided reference ranges to assess severity accurately.")
        parsed = safe_json_extract(response)
        if isinstance(parsed, list):
            abnormals = [x for x in parsed if isinstance(x, dict) and x.get("severity", "") != "normal"]
            return {**state, "abnormal_values": abnormals}
        return {**state, "abnormal_values": []}

    return detect_abnormals


# ── Node 4: Recommendations ───────────────────────────────────────────────────
def make_recommendations_node(ollama_url: str, model: str):
    def generate_recommendations(state: MedicalReportState) -> MedicalReportState:
        rag: MedicalRAGEngine = state.get("rag_engine")
        rag_available = state.get("rag_available", False)
        abnormals = state.get("abnormal_values", [])
        report_type = state.get("report_type", "General")
        analysis = state.get("detailed_analysis", "")

        abnormal_summary = "\n".join([
            f"- {a.get('parameter')}: {a.get('value')} {a.get('unit','')} (severity: {a.get('severity')})"
            for a in abnormals
        ]) or "None detected"

        if rag_available and rag and abnormals:
            param_names = " ".join([a.get("parameter", "") for a in abnormals[:5]])
            kb_guidelines = rag.retrieve(
                f"management treatment guidelines {param_names}",
                top_k=4, source="kb"
            )
        else:
            kb_guidelines = ""

        prompt = f"""Generate actionable, evidence-based patient recommendations for this {report_type} report.

Abnormal Values Found:
{abnormal_summary}

Analysis Summary:
{analysis[:1200]}

{f"Clinical Guidelines for Reference:{chr(10)}{kb_guidelines[:1500]}" if kb_guidelines else ""}

Return ONLY a JSON array of 3-6 recommendations:
{{
  "title": "short title",
  "detail": "specific action steps and explanation",
  "priority": "high" | "medium" | "low"
}}

Priority: high = critical/urgent, medium = follow up within days-weeks, low = general optimisation.
Always include a recommendation to consult a doctor for critical findings."""

        response = call_ollama(prompt, ollama_url, model,
                               system="You are a medical advisor. Return only valid JSON arrays.")
        parsed = safe_json_extract(response)
        if isinstance(parsed, list):
            return {**state, "recommendations": parsed}
        return {**state, "recommendations": [{
            "title": "Consult Your Doctor",
            "detail": "Please share these results with your healthcare provider for personalised guidance.",
            "priority": "high"
        }]}

    return generate_recommendations


# ── Node 5: Summarise ─────────────────────────────────────────────────────────
def make_summarise_node(ollama_url: str, model: str):
    def summarise_report(state: MedicalReportState) -> MedicalReportState:
        analysis = state.get("detailed_analysis", "")
        abnormals = state.get("abnormal_values", [])
        recs = state.get("recommendations", [])
        report_type = state.get("report_type", "General")
        patient = state.get("patient_name", "the patient")
        rag_available = state.get("rag_available", False)
        chunks_indexed = state.get("chunks_indexed", 0)

        abnormal_count = len(abnormals)
        critical_count = sum(1 for a in abnormals if a.get("severity") == "critical")

        prompt = f"""Write a clear, warm, plain-language summary of this {report_type} medical report for {patient}.

Analysis:
{analysis[:1500]}

Key Findings: {abnormal_count} abnormal value(s) found ({critical_count} critical).

Top Recommendations:
{chr(10).join(['- ' + r.get('title', '') for r in recs[:3]])}

Writing guidelines:
- Use simple language a patient can understand, avoid jargon
- Be reassuring but honest about concerns
- Write 2-4 short paragraphs (no markdown headers)
- Structure: overview → key findings → what to do next"""

        summary = call_ollama(
            prompt, ollama_url, model,
            system="You are a compassionate medical communicator explaining results to patients in plain, caring language."
        )

        rag_note = ""
        if rag_available and chunks_indexed > 0:
            rag_note = f"\n\n---\n*Analysis powered by FAISS RAG — {chunks_indexed} report chunks indexed, cross-referenced with medical knowledge base.*"

        return {**state, "summary": summary + rag_note}

    return summarise_report


# ── Build Graph ───────────────────────────────────────────────────────────────
def build_graph(
    ollama_url: str,
    model: str,
    embed_model: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    options: Dict[str, bool] = None,
):
    """Build and compile the RAG-powered LangGraph medical analysis pipeline."""
    if options is None:
        options = {}

    workflow = StateGraph(MedicalReportState)

    workflow.add_node("index_report", make_index_node(ollama_url, embed_model, batch_size))
    workflow.add_node("classify_report", make_classify_node(ollama_url, model))
    workflow.add_node("analyse_content", make_analyse_node(ollama_url, model))
    workflow.add_node("detect_abnormals", make_detect_abnormals_node(ollama_url, model))
    workflow.add_node("generate_recommendations", make_recommendations_node(ollama_url, model))
    workflow.add_node("summarise_report", make_summarise_node(ollama_url, model))

    workflow.set_entry_point("index_report")
    workflow.add_edge("index_report", "classify_report")
    workflow.add_edge("classify_report", "analyse_content")
    workflow.add_edge("analyse_content", "detect_abnormals")
    workflow.add_edge("detect_abnormals", "generate_recommendations")
    workflow.add_edge("generate_recommendations", "summarise_report")
    workflow.add_edge("summarise_report", END)

    return workflow.compile()
