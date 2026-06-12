import streamlit as st
import json
import time
from datetime import datetime
from graph import build_graph
from utils import extract_text_from_file, save_report_to_history, load_history

st.set_page_config(
    page_title="Medical Report Analyser",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a73e8 0%, #0d47a1 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 2rem;
        text-align: center;
    }
    .metric-card {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .abnormal-badge {
        background: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 6px;
        padding: 0.2rem 0.6rem;
        font-size: 0.8rem;
        color: #856404;
        font-weight: 600;
    }
    .critical-badge {
        background: #f8d7da;
        border: 1px solid #dc3545;
        border-radius: 6px;
        padding: 0.2rem 0.6rem;
        font-size: 0.8rem;
        color: #842029;
        font-weight: 600;
    }
    .normal-badge {
        background: #d1e7dd;
        border: 1px solid #198754;
        border-radius: 6px;
        padding: 0.2rem 0.6rem;
        font-size: 0.8rem;
        color: #0a3622;
        font-weight: 600;
    }
    .section-card {
        background: white;
        border: 1px solid #dee2e6;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .step-indicator {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.4rem 0.8rem;
        background: #e7f3ff;
        border-radius: 20px;
        font-size: 0.85rem;
        color: #0066cc;
        margin: 0.2rem 0;
    }
    .disclaimer {
        background: #fff8e1;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.85rem;
        color: #5d4037;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🏥 Medical Report Analyser</h1>
    <p style="margin:0; opacity:0.9;">Upload your medical reports for AI-powered analysis, insights, and recommendations</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
    ⚠️ <strong>Disclaimer:</strong> This tool is for informational purposes only and does not constitute medical advice.
    Always consult a qualified healthcare professional for diagnosis and treatment decisions.
</div>
""", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    ollama_model = st.selectbox(
        "Ollama LLM Model",
        ["llama3.2", "llama3.1", "mistral", "gemma2", "medllama2", "llama2"],
        help="Make sure the model is pulled locally via `ollama pull <model>`"
    )

    embed_model = st.selectbox(
        "Embedding Model (local)",
        ["all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5", "BAAI/bge-large-en-v1.5"],
        help="Runs locally via sentence-transformers. Downloaded automatically on first use."
    )

    ollama_url = st.text_input(
        "Ollama Base URL",
        value="http://localhost:11434",
        help="Default Ollama server URL"
    )

    embed_batch_size = st.slider(
        "⚡ Embedding Batch Size",
        min_value=16, max_value=256, value=64, step=16,
        help="Chunks processed per batch. Higher = faster on GPU, lower = less RAM usage."
    )

    st.markdown("---")
    st.markdown("## 🧠 FAISS Knowledge Base")
    import os as _os
    from rag_engine import load_manifest as _lm
    _mf = _lm()
    _nf = len(_mf.get("files", {}))
    _nc = _mf.get("total_chunks", 0)
    if _os.path.exists("medical_kb.faiss") and _nf > 0:
        st.success(f"✅ {_nf} book(s) · {_nc:,} chunks")
    else:
        st.warning("⚠️ KB empty — add books in 📚 tab")

    st.markdown("---")
    st.markdown("## 📋 Analysis Options")

    analyze_blood = st.checkbox("Blood Test Analysis", value=True)
    analyze_general = st.checkbox("General Report Summary", value=True)
    analyze_prescription = st.checkbox("Prescription Analysis", value=True)
    show_trends = st.checkbox("Trend Analysis (multi-report)", value=True)

    st.markdown("---")
    st.markdown("## 📊 Analysis History")
    history = load_history()
    if history:
        st.info(f"📁 {len(history)} report(s) analysed")
        if st.button("🗑️ Clear History"):
            import os
            if os.path.exists("report_history.json"):
                os.remove("report_history.json")
            st.rerun()
    else:
        st.info("No analysis history yet.")

    st.markdown("---")
    st.markdown("**💡 Supported formats:** PDF, TXT, MD")
    st.markdown("**🤖 Backend:** Ollama (local)")

# ── Main area ────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📤 Upload & Analyse", "📈 Trend Analysis", "📂 History", "📚 Knowledge Base"])

# ────────────── TAB 1: Upload & Analyse ──────────────────────────────────────
with tab1:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("### 📁 Upload Medical Report")
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["pdf", "txt", "md"],
            help="Upload a blood test, general medical report, or prescription PDF/text file"
        )

        patient_name = st.text_input("Patient Name (optional)", placeholder="e.g. John Doe")
        report_date = st.date_input("Report Date", value=datetime.today())

        analyse_btn = st.button("🔍 Analyse Report", type="primary", use_container_width=True, disabled=not uploaded_file)

    with col2:
        st.markdown("### 🔄 Analysis Pipeline")
        st.markdown("""
        The LangGraph pipeline runs these steps:
        """)
        steps = [
            ("📄", "Extract", "Parse text from PDF/TXT"),
            ("🗂️", "Index", "Chunk & embed into FAISS (RAG)"),
            ("🏷️", "Classify", "Identify report type"),
            ("🔬", "Analyse", "RAG-grounded content analysis"),
            ("⚠️", "Flag", "Detect abnormals vs KB reference ranges"),
            ("💊", "Recommend", "KB-backed recommendations"),
            ("📝", "Summarise", "Plain-language summary"),
        ]
        for icon, name, desc in steps:
            st.markdown(f"""
            <div class="step-indicator">
                <span>{icon}</span>
                <strong>{name}</strong> — {desc}
            </div>
            """, unsafe_allow_html=True)

    # ── Analysis ─────────────────────────────────────────────────────────────
    if analyse_btn and uploaded_file:
        st.markdown("---")
        st.markdown("### 🧠 Running Analysis...")

        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            # Extract text
            status_text.markdown("**📄 Step 1/6:** Extracting text from report...")
            progress_bar.progress(10)
            raw_text = extract_text_from_file(uploaded_file)

            if not raw_text.strip():
                st.error("❌ Could not extract text from the file. Please check the file format.")
                st.stop()

            # Build and run graph
            status_text.markdown("**🗂️ Step 2/7:** Chunking & embedding report into FAISS (RAG)...")
            progress_bar.progress(20)

            graph = build_graph(
                ollama_url=ollama_url,
                model=ollama_model,
                embed_model=embed_model,
                batch_size=embed_batch_size,
                options={
                    "analyze_blood": analyze_blood,
                    "analyze_general": analyze_general,
                    "analyze_prescription": analyze_prescription,
                }
            )

            status_text.markdown("**🔬 Step 3-6/7:** RAG retrieval, analysis, abnormal detection, recommendations...")
            progress_bar.progress(50)

            result = graph.invoke({
                "raw_text": raw_text,
                "patient_name": patient_name or "Unknown",
                "report_date": str(report_date),
                "filename": uploaded_file.name,
                "messages": [],
            })

            progress_bar.progress(85)
            status_text.markdown("**📝 Step 6/6:** Generating summary...")
            time.sleep(0.3)

            progress_bar.progress(100)
            status_text.markdown("✅ **Analysis complete!**")
            time.sleep(0.5)
            status_text.empty()
            progress_bar.empty()

            # ── Save to history ───────────────────────────────────────────
            save_report_to_history(result, uploaded_file.name, patient_name, str(report_date))

            # ── Display Results ───────────────────────────────────────────
            st.markdown("---")
            st.markdown(f"## 📊 Analysis Results — `{uploaded_file.name}`")

            # Metadata row
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            with mc1:
                st.metric("Report Type", result.get("report_type", "General"))
            with mc2:
                abnormal_count = len(result.get("abnormal_values", []))
                st.metric("Abnormal Values", abnormal_count, delta=f"{'⚠️ Review' if abnormal_count > 0 else '✅ All normal'}", delta_color="inverse" if abnormal_count > 0 else "normal")
            with mc3:
                st.metric("Patient", patient_name or "N/A")
            with mc4:
                st.metric("Report Date", str(report_date))
            with mc5:
                chunks = result.get("chunks_indexed", 0)
                rag_ok = result.get("rag_available", False)
                st.metric("RAG", f"{'✅' if rag_ok else '⚠️'} {chunks} chunks")

            st.markdown("<br>", unsafe_allow_html=True)

            # Results in tabs
            r_tab1, r_tab2, r_tab3, r_tab4 = st.tabs(["📝 Summary", "⚠️ Abnormal Values", "💡 Recommendations", "🔍 Raw Analysis"])

            with r_tab1:
                st.markdown('<div class="section-card">', unsafe_allow_html=True)
                st.markdown("### 📝 Plain Language Summary")
                st.markdown(result.get("summary", "No summary generated."))
                st.markdown('</div>', unsafe_allow_html=True)

            with r_tab2:
                abnormals = result.get("abnormal_values", [])
                if abnormals:
                    st.markdown("### ⚠️ Abnormal / Notable Values")
                    for item in abnormals:
                        severity = item.get("severity", "warning").lower()
                        badge_class = "critical-badge" if severity == "critical" else "abnormal-badge"
                        with st.expander(f"🔸 {item.get('parameter', 'Unknown')} — {item.get('value', '')}"):
                            col_a, col_b = st.columns(2)
                            with col_a:
                                st.markdown(f"**Value:** `{item.get('value', 'N/A')}`")
                                st.markdown(f"**Reference Range:** {item.get('reference_range', 'N/A')}")
                            with col_b:
                                st.markdown(f"**Severity:** <span class='{badge_class}'>{severity.upper()}</span>", unsafe_allow_html=True)
                                st.markdown(f"**Unit:** {item.get('unit', 'N/A')}")
                            if item.get("explanation"):
                                st.markdown(f"**What this means:** {item['explanation']}")
                else:
                    st.success("✅ No abnormal values detected in this report.")

            with r_tab3:
                recs = result.get("recommendations", [])
                if recs:
                    st.markdown("### 💡 Recommendations")
                    for i, rec in enumerate(recs, 1):
                        priority = rec.get("priority", "medium").lower()
                        icon = "🔴" if priority == "high" else "🟡" if priority == "medium" else "🟢"
                        st.markdown(f"""
                        <div class="section-card">
                            {icon} <strong>#{i} — {rec.get('title', 'Recommendation')}</strong>
                            <br><br>
                            {rec.get('detail', '')}
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No specific recommendations generated.")

            with r_tab4:
                st.markdown("### 🔍 Full Analysis")
                st.markdown(result.get("detailed_analysis", "No detailed analysis available."))
                with st.expander("🗂️ Raw JSON Output"):
                    st.json({k: v for k, v in result.items() if k not in ["messages", "raw_text"]})

        except ConnectionError as e:
            progress_bar.empty()
            status_text.empty()
            st.error(f"""
            ❌ **Cannot connect to Ollama server at `{ollama_url}`**

            Please make sure:
            1. Ollama is installed: `curl -fsSL https://ollama.com/install.sh | sh`
            2. Ollama server is running: `ollama serve`
            3. The model is pulled: `ollama pull {ollama_model}`
            """)
        except Exception as e:
            progress_bar.empty()
            status_text.empty()
            st.error(f"❌ Analysis failed: {str(e)}")
            with st.expander("Error Details"):
                import traceback
                st.code(traceback.format_exc())

# ────────────── TAB 2: Trend Analysis ────────────────────────────────────────
with tab2:
    st.markdown("### 📈 Trend Analysis — Multiple Reports")
    history = load_history()

    if len(history) < 2:
        st.info("📋 Upload and analyse at least **2 reports** to see trend analysis.")
    else:
        st.success(f"✅ Found **{len(history)}** analysed reports for trend analysis.")

        # Filter by patient
        patients = list(set(r.get("patient_name", "Unknown") for r in history))
        selected_patient = st.selectbox("Filter by Patient", ["All"] + patients)

        filtered = history if selected_patient == "All" else [r for r in history if r.get("patient_name") == selected_patient]

        if len(filtered) >= 2:
            import pandas as pd
            import plotly.express as px
            import plotly.graph_objects as go

            st.markdown("#### Abnormal Value Count Over Time")
            trend_data = []
            for r in sorted(filtered, key=lambda x: x.get("report_date", "")):
                trend_data.append({
                    "Date": r.get("report_date", "N/A"),
                    "Abnormal Count": len(r.get("abnormal_values", [])),
                    "Report": r.get("filename", "unknown"),
                    "Type": r.get("report_type", "General")
                })

            df = pd.DataFrame(trend_data)
            fig = px.line(df, x="Date", y="Abnormal Count", markers=True,
                         hover_data=["Report", "Type"],
                         title="Abnormal Values Over Time",
                         color_discrete_sequence=["#1a73e8"])
            fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### All Analysed Reports")
            st.dataframe(
                df[["Date", "Type", "Report", "Abnormal Count"]].sort_values("Date", ascending=False),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("Need at least 2 reports for the selected patient.")

# ────────────── TAB 3: History ───────────────────────────────────────────────
with tab3:
    st.markdown("### 📂 Analysis History")
    history = load_history()

    if not history:
        st.info("No reports analysed yet. Upload a report to get started!")
    else:
        for i, report in enumerate(reversed(history)):
            with st.expander(f"📄 {report.get('filename', 'Unknown')} — {report.get('report_date', 'N/A')} ({report.get('report_type', 'General')})"):
                hc1, hc2 = st.columns(2)
                with hc1:
                    st.markdown(f"**Patient:** {report.get('patient_name', 'N/A')}")
                    st.markdown(f"**Type:** {report.get('report_type', 'General')}")
                with hc2:
                    st.markdown(f"**Date:** {report.get('report_date', 'N/A')}")
                    st.markdown(f"**Abnormal Values:** {len(report.get('abnormal_values', []))}")

                st.markdown("**Summary:**")
                st.markdown(report.get("summary", "N/A"))

                if report.get("recommendations"):
                    st.markdown("**Recommendations:**")
                    for rec in report["recommendations"]:
                        st.markdown(f"- {rec.get('title', '')}: {rec.get('detail', '')}")

# ────────────── TAB 4: Knowledge Base Manager ────────────────────────────────
with tab4:
    st.markdown("### 📚 Knowledge Base Manager")
    st.markdown("""
    Upload medical books, clinical guidelines, and reference PDFs to build your FAISS knowledge base.
    The RAG pipeline retrieves relevant passages from these documents during analysis to ground the AI's
    responses in authoritative medical content.
    """)

    import os
    from rag_engine import MedicalRAGEngine, load_manifest

    col_kb1, col_kb2 = st.columns([1, 1], gap="large")

    with col_kb1:
        st.markdown("#### ➕ Add Documents to KB")
        st.caption("Supported: PDF, TXT, MD — e.g. Harrison's, Merck Manual, WHO guidelines, drug references")

        kb_category = st.selectbox("Document Category", [
            "medical_reference", "clinical_guidelines", "drug_reference",
            "lab_reference", "pharmacology", "pathology", "other"
        ])

        kb_files = st.file_uploader(
            "Upload medical books / PDFs",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="kb_uploader",
            help="You can upload multiple files at once. Large PDFs (100+ pages) will take several minutes to embed."
        )

        if kb_files:
            st.info(f"📁 {len(kb_files)} file(s) selected")
            if st.button("🔨 Index Selected Files into KB", type="primary", use_container_width=True):
                rag = MedicalRAGEngine(ollama_url=ollama_url, embed_model=embed_model, batch_size=embed_batch_size)

                if not rag.check_embed_available():
                    st.error(f"❌ Embedding model `{embed_model}` not available. Run: `ollama pull {embed_model}`")
                else:
                    overall_progress = st.progress(0)
                    overall_status = st.empty()
                    results_placeholder = st.empty()
                    all_results = []

                    for file_idx, kb_file in enumerate(kb_files):
                        overall_status.markdown(f"**Processing file {file_idx+1}/{len(kb_files)}: `{kb_file.name}`**")
                        file_bytes = kb_file.read()

                        chunk_progress = st.progress(0)
                        chunk_status = st.empty()

                        def make_progress_cb(cprog, cstat):
                            def cb(current, total, msg):
                                cprog.progress(current / total)
                                cstat.caption(msg)
                            return cb

                        result = rag.add_document_to_kb(
                            file_bytes=file_bytes,
                            filename=kb_file.name,
                            category=kb_category,
                            progress_callback=make_progress_cb(chunk_progress, chunk_status),
                        )
                        all_results.append(result)
                        chunk_progress.empty()
                        chunk_status.empty()
                        overall_progress.progress((file_idx + 1) / len(kb_files))

                    overall_status.empty()
                    overall_progress.empty()

                    st.markdown("#### Indexing Results")
                    for r in all_results:
                        if r.get("error"):
                            st.error(f"❌ **{r['filename']}**: {r['error']}")
                        elif r.get("skipped"):
                            st.warning(f"⏭️ **{r['filename']}**: {r.get('reason', 'Already indexed')}")
                        else:
                            st.success(f"✅ **{r['filename']}**: {r['chunks_added']:,} chunks added (KB total: {r.get('total_kb_chunks', '?'):,})")

                    st.rerun()

    with col_kb2:
        st.markdown("#### 📊 Current Knowledge Base")
        manifest = load_manifest()
        files_in_kb = manifest.get("files", {})

        if not files_in_kb:
            st.info("No documents indexed yet. Upload medical books/PDFs to get started.")
            st.markdown("""
            **Recommended sources:**
            - Harrison's Principles of Internal Medicine (PDF)
            - The Merck Manual (PDF)
            - WHO Clinical Guidelines
            - Lab Reference Handbook
            - Drug Interaction Database (PDFs)
            - Any specialty guidelines (cardiology, endocrinology, etc.)
            """)
        else:
            total_chunks = manifest.get("total_chunks", 0)
            st.metric("Total KB Chunks", f"{total_chunks:,}", help="More chunks = richer retrieval")
            st.markdown(f"**{len(files_in_kb)} document(s) indexed:**")

            for fhash, finfo in files_in_kb.items():
                with st.expander(f"📖 {finfo['filename']} ({finfo['chunks']:,} chunks)"):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown(f"**Category:** {finfo.get('category', 'N/A')}")
                        st.markdown(f"**Chunks:** {finfo['chunks']:,}")
                        st.markdown(f"**Size:** {finfo.get('file_size_kb', '?')} KB")
                    with c2:
                        st.markdown(f"**~Pages:** {finfo.get('pages_approx', '?')}")
                        added = finfo.get('added_at', 'N/A')
                        if added != 'N/A':
                            added = added[:10]
                        st.markdown(f"**Added:** {added}")

                    if st.button(f"🗑️ Remove from KB", key=f"remove_{fhash}"):
                        with st.spinner(f"Removing {finfo['filename']} from KB (re-embedding remaining chunks)..."):
                            rag_del = MedicalRAGEngine(ollama_url=ollama_url, embed_model=embed_model, batch_size=embed_batch_size)
                            success = rag_del.remove_document_from_kb(fhash)
                        if success:
                            st.success("Removed successfully.")
                            st.rerun()
                        else:
                            st.error("Removal failed.")

    st.markdown("---")
    st.markdown("#### 🔍 Test KB Retrieval")
    st.caption("Enter a query to see what the KB returns — useful to verify your documents were indexed correctly.")
    test_query = st.text_input("Test query", placeholder="e.g. normal range for hemoglobin, metformin dosage, LDL cholesterol")
    if test_query:
        rag_test = MedicalRAGEngine(ollama_url=ollama_url, embed_model=embed_model, batch_size=embed_batch_size)
        if rag_test.check_embed_available() and rag_test.kb_index:
            with st.spinner("Retrieving..."):
                result_text = rag_test.retrieve(test_query, top_k=4, source="kb")
            if result_text:
                st.markdown("**Retrieved context:**")
                st.text_area("", value=result_text, height=300, disabled=True)
            else:
                st.warning("No relevant chunks found. Try a different query or check that documents are indexed.")
        elif not rag_test.check_embed_available():
            st.error(f"Embedding model `{embed_model}` not available.")
        else:
            st.info("KB is empty. Upload documents first.")
