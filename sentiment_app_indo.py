# 1. Import library
import streamlit as st
import pandas as pd
import altair as alt
from transformers import pipeline

# 2. Load model HuggingFace Sentiment Indo
classifier = pipeline("sentiment-analysis", model="w11wo/indonesian-roberta-base-sentiment-classifier")

# 3. Function untuk menyimpan hasil ke dataframe
def convert_to_df(result):
    sentiment_dict = {
        'label': result['label'],
        'score': result['score']
    }
    sentiment_df = pd.DataFrame(sentiment_dict.items(), columns=['metric', 'value'])
    return sentiment_df

# 4. Function untuk main page
def main():
    st.title("🇮🇩 Analisis Sentimen Bahasa Indonesia")
    st.subheader("Menggunakan HuggingFace Transformers")

    menu = ["Home", "About"]
    choice = st.sidebar.selectbox("Menu", menu)

    if choice == "Home":
        st.subheader("Home")

        with st.form("nlpForm"):
            raw_text = st.text_area("Masukkan teks Bahasa Indonesia")
            submit_button = st.form_submit_button(label='Analisis')

        col1, col2 = st.columns(2)

        if submit_button and raw_text.strip() != "":
            with col1:
                st.info("Hasil Analisis")

                # Analisis menggunakan HuggingFace
                result = classifier(raw_text)[0]
                st.write(result)

                # Emoji sesuai hasil
                if "POS" in result['label'].upper() or "POSITIVE" in result['label'].upper():
                    st.markdown("Sentiment:: Positif 😃")
                elif "NEG" in result['label'].upper() or "NEGATIVE" in result['label'].upper():
                    st.markdown("Sentiment:: Negatif 😡")
                else:
                    st.markdown("Sentiment:: Netral 😐")

                # Dataframe
                result_df = convert_to_df(result)
                st.dataframe(result_df)

                # Visualisasi
                c = alt.Chart(result_df).mark_bar().encode(
                    x='metric',
                    y='value',
                    color='metric'
                )
                st.altair_chart(c, use_container_width=True)

            with col2:
                st.info("Token Sentiment (opsional)")
                st.write("Model ini berbasis kalimat, bukan token kata per kata seperti VADER.")

    else:
        st.subheader("About")
        st.markdown("""
        Aplikasi ini menggunakan **HuggingFace Transformers**
        dengan model bahasa Indonesia untuk analisis sentimen.
        """)

if __name__ == '__main__':
    main()