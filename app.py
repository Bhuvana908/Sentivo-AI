import streamlit as st
import joblib
import re

# --- 1. PREMIUM CONFIGURATION ---
st.set_page_config(
    page_title="Sentivo | Intelligence Redefined",
    page_icon="✨",
    layout="wide", 
    initial_sidebar_state="collapsed"
)

# --- 2. THE "LIVING" BACKGROUND & GLASS UI ---
st.markdown("""
    <style>
    /* Animated Mesh Gradient Background */
    .stApp {
        background: linear-gradient(-45deg, #ee7752, #e73c7e, #23a6d5, #23d5ab);
        background-size: 400% 400%;
        animation: gradient 15s ease infinite;
    }

    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Full Screen Centering */
    .block-container {
        padding-top: 5rem;
        max-width: 80rem;
    }

    /* Ultra-Glassmorphism Card */
    .glass-card {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(25px) saturate(150%);
        -webkit-backdrop-filter: blur(25px) saturate(150%);
        border-radius: 30px;
        padding: 60px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.2);
    }

    /* Premium Input Styling */
    .stTextArea textarea {
        background: rgba(255, 255, 255, 0.8) !important;
        border-radius: 15px !important;
        border: none !important;
        font-size: 1.1rem !important;
    }

    /* High-End Button */
    .stButton>button {
        width: 100%;
        border-radius: 15px;
        height: 4em;
        background: #ffffff;
        color: #1e3a8a !important;
        font-size: 1.2em;
        font-weight: 700;
        border: none;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }
    
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 10px 25px rgba(255,255,255,0.3);
        background: #f8f9fa;
    }

    /* Hide UI Noise */
    #MainMenu, footer, header {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

# --- 3. ASSET LOADING ---
@st.cache_resource
def load_assets():
    m = joblib.load('sentiment_model.pkl')
    v = joblib.load('tfidf_vectorizer.pkl')
    l = joblib.load('label_encoder.pkl')
    return m, v, l

try:
    model, vectorizer, label_encoder = load_assets()
except:
    st.error("Assets missing. Please verify .pkl files.")

def clean_text(text):
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[?|!|\'|"|#|.|,|)|(|\|/]', '', text)
    return text.lower().strip()

# --- 4. INTERFACE DESIGN ---
_, main_content, _ = st.columns([1, 4, 1])

with main_content:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    
    # Hero Title
    st.markdown("<h1 style='text-align: center; color: white; font-size: 5rem; font-weight: 800; letter-spacing: -2px; margin-bottom: 0;'>Sentivo</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: rgba(255,255,255,0.8); font-size: 1.4rem; margin-bottom: 2rem;'>The Future of Emotional Intelligence</p>", unsafe_allow_html=True)

    # Experience Input
    user_input = st.text_area("Input", placeholder="Paste customer feedback or brand reviews here...", height=200, label_visibility="collapsed")
    
    st.write("")
    
    if st.button("ANALYZE PERCEPTION"):
        if user_input.strip():
            cleaned = clean_text(user_input)
            vec = vectorizer.transform([cleaned])
            probs = model.predict_proba(vec)[0]
            prediction = model.predict(vec)[0]
            label = label_encoder.inverse_transform([prediction])[0]
            certainty = probs[prediction] * 100

            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)

            # Result Tiles
            with c1:
                col_hex = "#10b981" if label == "positive" else "#ef4444"
                status_text = "POSITIVE" if label == "positive" else "NEGATIVE"
                st.markdown(f"""
                    <div style="background: white; padding: 30px; border-radius: 20px; text-align: center; box-shadow: 0 10px 20px rgba(0,0,0,0.1);">
                        <p style="color: #64748b; font-weight: 800; font-size: 0.9rem; margin-bottom: 5px;">DETECTED EMOTION</p>
                        <h1 style="color: {col_hex}; margin: 0; font-size: 2.5rem;">{status_text}</h1>
                    </div>
                """, unsafe_allow_html=True)

            with c2:
                st.markdown(f"""
                    <div style="background: white; padding: 30px; border-radius: 20px; text-align: center; box-shadow: 0 10px 20px rgba(0,0,0,0.1);">
                        <p style="color: #64748b; font-weight: 800; font-size: 0.9rem; margin-bottom: 5px;">AI CERTAINTY</p>
                        <h1 style="color: #1e3a8a; margin: 0; font-size: 2.5rem;">{certainty:.1f}%</h1>
                    </div>
                """, unsafe_allow_html=True)
            
            st.write("<br>", unsafe_allow_html=True)
            st.progress(certainty / 100)
        else:
            st.toast("Input required for analysis.")

    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: rgba(255,255,255,0.6); margin-top: 40px; font-weight: 500;'>Sentivo Intelligence • Enterprise Grade v3.0</p>", unsafe_allow_html=True)