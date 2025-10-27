# app.py
import streamlit as st
import pandas as pd
import numpy as np
from openai import OpenAI

st.set_page_config(page_title="🎓 Scholarship Finder AI", layout="wide")
st.title("🎓 Scholarship Finder AI")
st.write("Find scholarships matched to you and generate essay drafts automatically.")

# ---- User input ----
with st.sidebar:
    st.header("Your Profile")
    name = st.text_input("Name", "Alex Rivera")
    major = st.text_input("Major", "Computer Science")
    gpa = st.number_input("GPA", 0.0, 4.0, 3.7, 0.1)
    gender = st.selectbox("Gender", ["Female", "Male", "Other"])
    interests = st.text_area("Achievements / Interests", "Robotics club, AI research, tutoring girls in STEM")
    st.markdown("---")
    st.info("Enter your OpenAI API key below to start.")

# ---- Scholarship data ----
data = [
    {
        "name": "Women in Tech Grant",
        "description": "Awarded to women pursuing computer science or technology degrees who show leadership.",
        "amount": 4000,
    },
    {
        "name": "STEM Innovators Scholarship",
        "description": "For students in science, technology, engineering, or math who excel academically and show creativity.",
        "amount": 5000,
    },
    {
        "name": "Community Impact Award",
        "description": "For students making a positive difference in their communities through volunteering or leadership.",
        "amount": 1500,
    },
    {
        "name": "Global Leaders Fellowship",
        "description": "For international students showing academic excellence and global engagement.",
        "amount": 2500,
    },
]

df = pd.DataFrame(data)

# ---- Get API key ----
api_key = st.text_input("🔑 OpenAI API Key", type="password")
if not api_key:
    st.warning("Enter your API key in the box above to start.")
    st.stop()

client = OpenAI(api_key=api_key)

# ---- Create profile text ----
profile_text = (
    f"My name is {name}. I am studying {major} with a GPA of {gpa}. "
    f"My interests and achievements include {interests}. I identify as {gender}."
)

# ---- Compute embeddings ----
def embed(text):
    emb = client.embeddings.create(model="text-embedding-3-small", input=text)
    return np.array(emb.data[0].embedding)

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

with st.spinner("Finding your best scholarship matches..."):
    profile_vec = embed(profile_text)
    df["embedding"] = df["description"].apply(embed)
    df["similarity"] = df["embedding"].apply(lambda e: cosine_sim(profile_vec, e))

matches = df.sort_values("similarity", ascending=False).head(5)

st.subheader("🏆 Top Scholarships for You")
for _, row in matches.iterrows():
    st.markdown(f"### {row['name']} — ${row['amount']}")
    st.write(row["description"])
    st.write(f"**AI Match Score:** {row['similarity']:.2f}")
    if st.button(f"Generate Essay for {row['name']}", key=row['name']):
        with st.spinner("Writing your essay..."):
            prompt = f"""
            Write a 300-word scholarship essay for the scholarship titled "{row['name']}".
            Student profile:
            {profile_text}
            Scholarship description:
            {row['description']}
            Make it inspiring, personal, and professional.
            """
            essay = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.8,
            )
            st.markdown("#### ✍️ Essay Draft")
            st.write(essay.choices[0].message.content)
    st.divider()
