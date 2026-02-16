!pip install streamlit
!pip install PyPDF2 scikit-learn
import streamlit as st
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2

nltk.download('stopwords')

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Resume Screening System", layout="wide")
st.title("📄 Resume / Candidate Screening System")

st.write(
    "Upload a CV or paste resume text to evaluate how well it matches a job role."
)

# =========================
# TEXT CLEANING
# =========================
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# =========================
# PDF READER
# =========================
def read_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# =========================
# INPUT SECTION
# =========================
st.subheader("1️⃣ Resume Input")

# Set input_method to 'Paste Resume Text' to use the hardcoded resume_text
input_method = st.radio(
    "Choose input method:",
    ["Upload CV (PDF)", "Paste Resume Text"], index=1
)

# Example resume text
resume_text = """
Nara Smith, Data Scientist
Experienced Data Scientist with 5+ years in machine learning, Python, and SQL.
Strong background in data analysis, data visualization, and statistical modeling.
Proficient in Power BI and Excel for reporting. Passionate about solving complex problems.
"""

if input_method == "Upload CV (PDF)":
    uploaded_file = st.file_uploader("Upload CV (PDF only)", type=["pdf"])
    if uploaded_file:
        resume_text = read_pdf(uploaded_file)
        st.success("CV uploaded successfully!")

else:
    resume_text = st.text_area(
        "Paste resume content here:",
        height=200,
        value=resume_text, # Set the value of the text area to the example resume_text
        placeholder="Paste candidate resume text..."
    )

# =========================
# JOB DESCRIPTION
# =========================
st.subheader("2️⃣ Job Description")

# Example job description
job_description = """
We are looking for a Data Analyst with strong skills in SQL, Excel, and Power BI.
Experience with data visualization and reporting is essential. Knowledge of basic statistics and Python is a plus.
"""

st.text_area(
    "Paste the job description:",
    height=200,
    value=job_description, # Set the value of the text area to the example job_description
    placeholder="Paste job role requirements here..."
)

# =========================
# SKILL SET (EDITABLE)
# =========================
required_skills = {
    "python", "sql", "power bi", "excel",
    "machine learning", "data analysis",
    "data visualization", "statistics"
}

# =========================
# ANALYSIS RESULTS (Directly printed for Colab execution)
# =========================
# This section is modified to directly run the analysis and print results
# because the Streamlit button is not interactive in Colab cell execution.

if resume_text.strip() == "" or job_description.strip() == "":
    st.warning("Please provide both resume and job description.")
else:
    # Clean text
    clean_resume = clean_text(resume_text)
    clean_job = clean_text(job_description)

    # TF-IDF
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([clean_resume, clean_job])

    similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

    # Skill extraction
    resume_words = set(clean_resume.split())
    matched_skills = resume_words.intersection(required_skills)
    missing_skills = required_skills - matched_skills

    # Print results to standard output for Colab visibility
    print("\n--- Screening Results ---")
    print(f"Match Score: {similarity:.2f}")
    print(f"Matched Skills: {', '.join(matched_skills) if matched_skills else 'None'}")
    print(f"Missing Skills: {', '.join(missing_skills) if missing_skills else 'None'}")

    if similarity > 0.7:
        print("🟢 Strong Fit for the Role")
    elif similarity > 0.4:
        print("🟡 Moderate Fit – Upskilling Recommended")
    else:
        print("🔴 Low Fit for the Role")

# The Streamlit UI components (like st.metric, st.success, st.error) will still run
# but their visual output won't appear in the Colab cell output directly. 
# The printed output above provides the same information.
