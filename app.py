import pandas as pd, streamlit as st
from model import build, df

st.set_page_config(page_title="Language Detector")

@st.cache_resource
def load():
    return build().fit(df.text, df.language)

model = load()
st.title("Language Detector")
st.write("Supports English, Hindi, Gujarati, Spanish and French.")
text = st.text_area("Type a sentence")

if st.button("Detect"):
    if not any(ch.isalpha() for ch in text):
        st.warning("Please type a sentence.")
    else:
        probs = pd.Series(model.predict_proba([text])[0], index=model.classes_)
        st.success(f"Language: {probs.idxmax()}")
        st.bar_chart(probs)
