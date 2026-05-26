import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="centered")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.big-title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
    color: #4A90E2;
}

.score-box {
    padding: 20px;
    border-radius: 12px;
    background: linear-gradient(135deg, #4A90E2, #0072ff);
    text-align: center;
    font-size: 26px;
    font-weight: bold;
    color: white;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">AI Resume Analyzer 🚀</div>', unsafe_allow_html=True)
st.write("Upload your resume and check how well it matches different job roles.")

# ---------------- PDF TEXT EXTRACTION ----------------
def extract_text_from_pdf(uploaded_file):
    text = ""
    reader = PyPDF2.PdfReader(uploaded_file)
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted
    return text.lower()

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])

# ---------------- JOB ROLE SELECTION ----------------
job_role = st.selectbox(
    "Select Job Role",
    ["Data Scientist", "Web Developer", "ML Engineer", "Software Developer"]
)

# ---------------- JOB DATA ----------------
job_data = {
    "Data Scientist": {
        "description": """
        Looking for a Data Scientist with Python, Machine Learning,
        SQL, Pandas, Deep Learning, Statistics, Data Visualization skills.
        """,
        "skills": [
            "python", "machine learning", "sql",
            "pandas", "deep learning",
            "statistics", "data visualization"
        ]
    },
    "Web Developer": {
        "description": """
        Looking for a Web Developer with HTML, CSS, JavaScript,
        React, Node.js, APIs skills.
        """,
        "skills": [
            "html", "css", "javascript",
            "react", "node", "api"
        ]
    },
    "ML Engineer": {
        "description": """
        Looking for an ML Engineer with Python, TensorFlow,
        PyTorch, Deep Learning, Model Deployment skills.
        """,
        "skills": [
            "python", "tensorflow", "pytorch",
            "deep learning", "model deployment"
        ]
    },
    "Software Developer": {
        "description": """
        Looking for a Software Developer with Java, Python,
        Data Structures, Algorithms, OOP skills.
        """,
        "skills": [
            "java", "python",
            "data structures", "algorithms", "oop"
        ]
    }
}

# ---------------- ANALYSIS ----------------
if uploaded_file is not None:

    # Get selected job details
    selected_job = job_data[job_role]
    job_description = selected_job["description"].lower()
    required_skills = selected_job["skills"]

    with st.spinner("Analyzing resume..."):
        resume_text = extract_text_from_pdf(uploaded_file)

        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([resume_text, job_description])
        similarity = cosine_similarity(vectors[0], vectors[1])
        score = similarity[0][0] * 100

    # ---------------- DISPLAY SCORE ----------------
    st.markdown(
        f'<div class="score-box">Match Score: {score:.2f}%</div>',
        unsafe_allow_html=True
    )

    st.progress(int(score))

    # ---------------- SCORE INTERPRETATION ----------------
    if score > 75:
        st.success("Excellent match! 🚀")
    elif score > 50:
        st.warning("Good match, but can improve.")
    else:
        st.error("Low match. Consider adding more relevant skills.")

    # ---------------- SKILL ANALYSIS ----------------
    st.subheader("Skill Analysis")

    matched_skills = []
    missing_skills = []

    for skill in required_skills:
        if skill in resume_text:
            matched_skills.append(skill)
        else:
            missing_skills.append(skill)

    st.write("### ✅ Matched Skills")
    if matched_skills:
        for skill in matched_skills:
            st.write("•", skill)
    else:
        st.write("No matching skills found.")

    st.write("### ❌ Missing Skills")
    if missing_skills:
        for skill in missing_skills:
            st.write("•", skill)
    else:
        st.success("No missing skills detected 🎉")