import streamlit as st
from textblob import TextBlob
import pandas as pd
import altair as alt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# -----------------------------------------------------------------------------
# 1. Function untuk menyimpan data teks menjadi dataframe (TextBlob results)
# -----------------------------------------------------------------------------
def convert_to_df(sentiment):
    """
    Mengubah hasil polarity dan subjectivity dari TextBlob ke DataFrame.
    """
    sentiment_dict = {
        'metric': ['Polarity', 'Subjectivity'],
        'value': [sentiment.polarity, sentiment.subjectivity]
    }
    sentiment_df = pd.DataFrame(sentiment_dict)
    return sentiment_df

# -----------------------------------------------------------------------------
# 2. Function untuk analisis token (VADER results)
# -----------------------------------------------------------------------------
def analyze_token_sentiment(docx):
    """
    Menganalisis sentimen per kata (token) menggunakan VADER Sentiment Analyzer.
    Mengembalikan dictionary yang berisi kata-kata positif, negatif, dan netral.
    """
    analyzer = SentimentIntensityAnalyzer()
    pos_list = []
    neg_list = []
    neu_list = []
    
    # Memproses teks per kata (token)
    for word in docx.split():
        # Dapatkan nilai compound sentiment VADER
        res = analyzer.polarity_scores(word)['compound']
        
        # Klasifikasi berdasarkan threshold VADER
        if res >= 0.1:  # Positif
            pos_list.append(f"{word} ({res:.2f})")
        elif res <= -0.1:  # Negatif
            neg_list.append(f"{word} ({res:.2f})")
        else:  # Netral
            neu_list.append(f"{word} ({res:.2f})")
    
    # Menggabungkan hasil dalam satu dictionary
    result = {
        'positives': pos_list,
        'negatives': neg_list,
        'neutral': neu_list
    }
    return result

# -----------------------------------------------------------------------------
# 3. Function utama aplikasi Streamlit
# -----------------------------------------------------------------------------
def main():
    """
    Fungsi utama untuk menjalankan aplikasi Streamlit.
    """
    st.set_page_config(layout="wide", page_title="Sentiment Analysis App")
    
    # Judul dan menu sidebar
    st.title("Sentiment Analysis NLP App")
    st.subheader("Dibangun dengan Streamlit, TextBlob, dan VADER")
    
    menu = ["Home", "About"]
    choice = st.sidebar.selectbox("Menu", menu)

    if choice == "Home":
        st.subheader("Analisis Sentimen Teks Tunggal")
        
        # Form input teks
        with st.form("nlpForm", clear_on_submit=False):
            # Mengganti `st.text_area` menjadi `st.text_area` dengan tinggi yang lebih baik
            raw_text = st.text_area("Masukkan Teks di Sini:", height=150)
            submit_button = st.form_submit_button(label='Analisis Sentimen')
        
        # Tampilkan hasil setelah tombol ditekan
        if submit_button and raw_text:
            
            # TextBlob Analysis (Analisis Keseluruhan)
            sentiment = TextBlob(raw_text).sentiment
            
            # Layout hasil menggunakan 2 kolom
            col1, col2 = st.columns(2)
            
            with col1:
                st.info("Hasil Analisis Keseluruhan (TextBlob)")
                
                # 1. Tampilkan Polarity dan Subjectivity
                st.metric(label="Polarity (Kutub Sentimen)", value=f"{sentiment.polarity:.4f}", help="Nilai antara -1.0 (Negatif) dan +1.0 (Positif).")
                st.metric(label="Subjectivity (Objektivitas)", value=f"{sentiment.subjectivity:.4f}", help="Nilai antara 0.0 (Objektif) dan 1.0 (Subjektif).")
                
                # 2. Tampilkan Emoji dan Status Sentimen
                if sentiment.polarity > 0.1:
                    sentiment_status = "Positive"
                    emoji = ":smile:"
                    st.markdown(f"**Sentimen Teks:** <span style='font-size: 24px; color: green;'>{sentiment_status} {emoji}</span>", unsafe_allow_html=True)
                elif sentiment.polarity < -0.1:
                    sentiment_status = "Negative"
                    emoji = ":angry:"
                    st.markdown(f"**Sentimen Teks:** <span style='font-size: 24px; color: red;'>{sentiment_status} {emoji}</span>", unsafe_allow_html=True)
                else:
                    sentiment_status = "Neutral"
                    emoji = ":neutral_face:"
                    st.markdown(f"**Sentimen Teks:** <span style='font-size: 24px; color: gray;'>{sentiment_status} {emoji}</span>", unsafe_allow_html=True)
                
                # 3. Dataframe dan Visualisasi
                result_df = convert_to_df(sentiment)
                st.markdown("---")
                st.subheader("Visualisasi Metrik TextBlob")
                st.dataframe(result_df, hide_index=True, use_container_width=True)

                # Chart menggunakan Altair
                c = alt.Chart(result_df).mark_bar(opacity=0.8, color='steelblue').encode(
                    x=alt.X('metric', axis=alt.Axis(title='Metrik')),
                    y=alt.Y('value', axis=alt.Axis(title='Nilai')),
                    tooltip=['metric', 'value']
                ).properties(
                    title='Polarity vs Subjectivity'
                )
                st.altair_chart(c, use_container_width=True)


            with col2:
                # VADER Analysis (Analisis per Kata)
                st.info("Hasil Analisis Token (VADER)")
                
                token_sentiments = analyze_token_sentiment(raw_text)
                
                st.subheader("Kata-kata Positif :thumbsup:")
                if token_sentiments['positives']:
                    st.success(", ".join(token_sentiments['positives']))
                else:
                    st.markdown("*(Tidak ada kata positif yang terdeteksi)*")

                st.subheader("Kata-kata Negatif :thumbsdown:")
                if token_sentiments['negatives']:
                    st.error(", ".join(token_sentiments['negatives']))
                else:
                    st.markdown("*(Tidak ada kata negatif yang terdeteksi)*")

                st.subheader("Kata-kata Netral :hand:")
                if token_sentiments['neutral']:
                    st.info(", ".join(token_sentiments['neutral']))
                else:
                    st.markdown("*(Tidak ada kata netral yang terdeteksi)*")

        elif submit_button and not raw_text:
            st.warning("Mohon masukkan teks untuk dianalisis.")


    elif choice == "About":
        st.subheader("Tentang Aplikasi Sentiment Analysis")
        st.markdown("""
        Aplikasi ini adalah contoh implementasi analisis sentimen menggunakan kerangka kerja **Streamlit** untuk antarmuka web yang sederhana.

        ### Metode yang Digunakan:

        1.  **TextBlob (Analisis Keseluruhan)**
            * Menghitung **Polarity** (sentimen: positif/negatif/netral) dan **Subjectivity** (apakah teks merupakan opini atau fakta).
        2.  **VADER (Analisis Per Kata/Token)**
            * VADER (Valence Aware Dictionary and sEntiment Reasoner) dioptimalkan untuk sentimen yang diekspresikan di media sosial.
            * Memproses teks per kata (token) dan memberi nilai `compound` (gabungan).
            * Kata-kata diklasifikasikan berdasarkan ambang batas skor VADER.

        **Catatan:** Analisis ini berfungsi paling baik untuk teks berbahasa Inggris. Untuk bahasa Indonesia, model yang lebih spesifik mungkin diperlukan.
        """)
        st.info("Kode ini didasarkan pada draf yang Anda berikan dan disempurnakan untuk tampilan dan fungsi yang lebih baik.")

if __name__ == '__main__':
    main()
