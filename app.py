import os
import io
import json
import re
from typing import Optional

import streamlit as st
from groq import Groq
from pypdf import PdfReader
from docx import Document

st.set_page_config(page_title="AI Resume Assistant", page_icon="📄", layout="wide")

MODEL = "openai/gpt-oss-120b"

st.title("📄 AI Resume Assistant")
st.write(
    "Compare your resume with a job description, estimate an ATS-style match score, "
    "find missing keywords, and get practical improvement suggestions."
)
st.caption(
    "Note: The score is an AI-generated estimate, not a score from a real ATS platform. "
    "Your resume is not submitted to employers."
)

def extract_pdf(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def extract_docx(uploaded_file) -> str:
    document = Document(uploaded_file)
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            paragraphs.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(paragraphs)

def extract_resume(uploaded_file) -> str:
    suffix = uploaded_file.name.lower().rsplit(".", 1)[-1]
    if suffix == "pdf":
        return extract_pdf(uploaded_file)
    if suffix == "docx":
        return extract_docx(uploaded_file)
    if suffix == "txt":
        return uploaded_file.getvalue().decode("utf-8", errors="replace")
    raise ValueError("Please upload a PDF, DOCX, or TXT file.")

def get_api_key() -> Optional[str]:
    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return os.getenv("GROQ_API_KEY", "")

def analyze_resume(api_key: str, resume_text: str, job_description: str) -> str:
    client = Groq(api_key=api_key)
    system_prompt = """
You are a careful, fair resume and ATS-readiness reviewer.
Compare the resume ONLY with the supplied job description. Do not invent skills,
qualifications, employers, dates, achievements, or experience.

Return a useful report in Markdown with these exact sections:
1. Estimated ATS Match Score (0-100) — give a score and explain that it is an estimate.
2. Overall Assessment — concise assessment of fit.
3. Strong Matches — skills, experience, and qualifications genuinely supported by the resume.
4. Missing or Weak Keywords — separate essential and preferred terms; distinguish truly absent
   terms from terms that are present but not clearly expressed.
5. Recommended Keywords to Add — only recommend a term if the resume provides evidence for it.
   If a keyword is not supported by the resume, say the user should add it only if truthful.
6. Resume Improvements — specific changes to summary, skills, experience, projects, and formatting.
7. Suggested Rewrite Examples — provide a few truthful, editable examples based on existing resume facts.
8. Priority Action Plan — the 5 most important next steps.

Scoring guidance: assess role/skill alignment, relevant experience, education/certifications,
evidence and measurable achievements, and clarity/ATS-friendly structure. Do not claim to
replicate a proprietary ATS algorithm. Do not penalize a resume for a detail the job description
does not request. Never advise keyword stuffing or hiding keywords.
If the resume is unreadable or too short, say so and ask for a better file.
"""
    user_prompt = f"""JOB DESCRIPTION:
{job_description[:18000]}

RESUME:
{resume_text[:22000]}

Please assess this resume against this job description. Keep recommendations practical
and never add unsupported claims."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_completion_tokens=3000,
    )
    return response.choices[0].message.content or "The model returned an empty response."

with st.sidebar:
    st.header("Settings")
    st.write(f"**Groq model:** `{MODEL}`")
    entered_api_key = st.text_input(
        "Groq API key",
        type="password",
        help="You can paste your key here for this session, or save it in Streamlit Secrets.",
    )
    st.info(
        "For deployment, the safer option is Streamlit Cloud → App → Settings → Secrets. "
        "For local use, create `.streamlit/secrets.toml`."
    )
    st.caption("Never put your API key in app.py or commit it to GitHub.")

col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Upload your resume")
    resume_file = st.file_uploader(
        "Choose a resume file",
        type=["pdf", "docx", "txt"],
        help="PDF, DOCX, and TXT are supported. Scanned/image-only PDFs may not extract correctly.",
    )
with col2:
    st.subheader("2. Add the job description")
    job_description = st.text_area(
        "Paste the complete job description",
        height=240,
        placeholder="Paste the job title, responsibilities, required skills, qualifications, and experience...",
    )

if st.button("Analyze my resume", type="primary", use_container_width=True):
    api_key = entered_api_key.strip() or get_api_key()
    if not resume_file:
        st.error("Please upload your resume first.")
    elif not job_description.strip():
        st.error("Please paste the job description.")
    elif not api_key:
        st.error("Groq API key not found. Add GROQ_API_KEY to Streamlit Secrets or your environment.")
    else:
        try:
            with st.spinner("Reading your resume and preparing the analysis..."):
                resume_text = extract_resume(resume_file)
            if len(resume_text.strip()) < 80:
                st.error(
                    "I could not extract enough text. If this is a scanned PDF, use an OCR/text-based "
                    "PDF or upload a DOCX/TXT version."
                )
            else:
                with st.spinner("Analyzing your resume against the job description..."):
                    report = analyze_resume(api_key, resume_text, job_description.strip())
                st.session_state["resume_report"] = report
                st.session_state["resume_filename"] = resume_file.name
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
            st.caption("Check your API key, internet connection, Groq model access, and uploaded file.")

if "resume_report" in st.session_state:
    st.divider()
    st.subheader(f"Analysis report — {st.session_state.get('resume_filename', 'Resume')}")
    st.markdown(st.session_state["resume_report"])
    st.download_button(
        "Download report as Markdown",
        data=st.session_state["resume_report"],
        file_name="resume_analysis_report.md",
        mime="text/markdown",
        use_container_width=True,
    )

with st.expander("How the estimated score works"):
    st.write(
        "The model estimates how closely the resume matches the job description by reviewing "
        "relevant skills, experience, education, evidence of achievements, and resume clarity. "
        "Different ATS products use different methods, so this is guidance—not a guaranteed "
        "employer ATS score or a hiring prediction."
    )
