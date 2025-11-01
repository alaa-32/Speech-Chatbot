import os
import io
import time
import string
import numpy as np
import streamlit as st
import speech_recognition as sr
from pydub import AudioSegment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem import WordNetLemmatizer

# ---------- NLTK lazy setup (runs only if needed) ----------
def _ensure_nltk():
    import nltk
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab")
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet")
    try:
        nltk.data.find("corpora/omw-1.4")
    except LookupError:
        nltk.download("omw-1.4")
    return nltk

nltk = _ensure_nltk()

# ---------- App Config ----------
st.set_page_config(page_title="Speech Chatbot", page_icon="🗣️", layout="centered")

# ---------- Styling (subtle) ----------
st.markdown(
    """
    <style>
    .stChatMessage { font-size: 1rem; line-height: 1.5; }
    .stButton>button { border-radius: 10px; padding: 0.5rem 1rem; }
    .pill { display:inline-block; padding:6px 10px; border-radius:999px; border:1px solid #ddd; margin-right:6px; cursor:pointer; }
    .pill:hover { background:#f5f5f5; }
    .small-note { color:#777; font-size:0.9rem; }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------- Sidebar ----------
st.sidebar.title("⚙️ Settings")
speech_lang = st.sidebar.selectbox(
    "Speech recognition language",
    ["en-US", "fr-FR", "ar-AR", "zh-CN", "de-DE", "es-ES"],
    index=0,
)
similarity_threshold = st.sidebar.slider(
    "Answer confidence threshold", 0.0, 0.9, 0.2, 0.05
)
st.sidebar.markdown("—")
clear = st.sidebar.button("🧹 Clear conversation")

# ---------- Utilities ----------
lemmatizer = WordNetLemmatizer()
punct_map = str.maketrans("", "", string.punctuation)

def normalize_text(text: str) -> str:
    tokens = nltk.word_tokenize(text.lower().translate(punct_map))
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(lemmas)

def load_corpus(file_path="chat_corpus.txt"):
    # Friendly defaults if file missing
    if not os.path.exists(file_path):
        raw = (
            "Hello! I am a friendly chatbot. "
            "Ask me about deep learning, speech recognition, or Streamlit. "
            "Overfitting happens when models memorize noise; fix it with regularization or more data. "
            "Speech recognition turns voice into text using acoustic and language models. "
            "Streamlit helps you build data apps quickly."
        )
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
    sents = nltk.sent_tokenize(raw)
    return [s.strip() for s in sents if s.strip()]

class SimpleChatbot:
    def __init__(self, sents):
        self.original = sents
        self.norm = [normalize_text(s) for s in sents]
        self.vectorizer = TfidfVectorizer()
        self.X = self.vectorizer.fit_transform(self.norm)

    def respond(self, user_text: str, threshold: float = 0.2) -> str:
        if not user_text or not user_text.strip():
            return "Please say or type something 🙂"
        q = normalize_text(user_text)
        q_vec = self.vectorizer.transform([q])
        sims = cosine_similarity(q_vec, self.X).flatten()
        best_idx = int(np.argmax(sims))
        best = sims[best_idx]
        if best < threshold:
            return "I'm not sure yet 🤔 Could you rephrase or ask differently?"
        return self.original[best_idx]

recognizer = sr.Recognizer()

def ensure_wav(audio_bytes: bytes, sample_width=2, channels=1, frame_rate=16000) -> bytes:
    """Convert any supported format (mp3/m4a/webm/wav) to 16k mono WAV."""
    audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
    audio = audio.set_frame_rate(frame_rate).set_channels(channels).set_sample_width(sample_width)
    buf = io.BytesIO()
    audio.export(buf, format="wav")
    return buf.getvalue()

def transcribe_wav_bytes(wav_bytes: bytes, language: str) -> str:
    """Google Web Speech via SpeechRecognition (no API key; rate-limited)."""
    with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
        audio = recognizer.record(source)
    try:
        return recognizer.recognize_google(audio, language=language)
    except sr.UnknownValueError:
        return ""
    except sr.RequestError as e:
        return f"[Speech API error: {e}]"

# ---------- Cache chatbot model ----------
@st.cache_resource
def get_bot():
    return SimpleChatbot(load_corpus("chat_corpus.txt"))

bot = get_bot()

# ---------- Session State ----------
if clear or "messages" not in st.session_state:
    st.session_state.messages = []
if "greeted" not in st.session_state:
    st.session_state.greeted = False

# ---------- Header ----------
st.title("🗣️ Friendly Speech-Enabled Chatbot")
st.caption("Type or talk — I’ll transcribe your voice and answer from the corpus. Change language & confidence in the sidebar.")

# ---------- Welcome & Quick suggestions ----------
if not st.session_state.greeted:
    st.session_state.messages.append({"role": "assistant", "content": "Hi! 👋 How can I help today?"})
    st.session_state.greeted = True

quick_prompts = [
    "What is a neural network?",
    "Explain overfitting and how to reduce it.",
    "How does speech recognition work?",
    "What is Streamlit?",
]
st.write("Try a quick question:")
cols = st.columns(len(quick_prompts))
for i, q in enumerate(quick_prompts):
    if cols[i].button(q, key=f"qp_{i}"):
        st.session_state.messages.append({"role": "user", "content": q})
        reply = bot.respond(q, threshold=similarity_threshold)
        st.session_state.messages.append({"role": "assistant", "content": reply})

st.markdown("---")

# ---------- Conversation (chat bubbles) ----------
for m in st.session_state.messages[-50:]:
    with st.chat_message(m["role"]):
        st.write(m["content"])

# ---------- Input mode tabs ----------
tab_text, tab_upload, tab_record = st.tabs(["💬 Text chat", "📤 Voice (upload)", "🎙️ Voice (record)"])

# --- Text chat ---
with tab_text:
    user_text = st.chat_input("Type your message and press Enter…")
    if user_text:
        st.session_state.messages.append({"role": "user", "content": user_text})
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                reply = bot.respond(user_text, threshold=similarity_threshold)
                time.sleep(0.2)
                st.write(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})

# --- Voice upload ---
with tab_upload:
    st.write("Upload a short audio clip (.wav/.mp3/.m4a/.webm). I’ll transcribe and reply.")
    af = st.file_uploader("Choose file", type=["wav", "mp3", "m4a", "webm"], accept_multiple_files=False, key="uploader")
    if af and st.button("Transcribe & send", use_container_width=True):
        raw = af.read()
        wav = ensure_wav(raw)
        text = transcribe_wav_bytes(wav, language=speech_lang)
        st.session_state.messages.append({"role": "user", "content": f"(voice) {text or '[unrecognized]'}"})
        with st.chat_message("assistant"):
            if not text:
                st.warning("I couldn’t understand that audio. Try speaking closer to the mic or reduce noise.")
                st.stop()
            with st.spinner("Thinking…"):
                reply = bot.respond(text, threshold=similarity_threshold)
                time.sleep(0.2)
                st.write(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})

# --- Voice record (optional) ---
with tab_record:
    try:
        from st_audiorec import st_audiorec  # pip install streamlit-audiorec
        st.write("Click START to record, STOP when done, then send.")
        wav_raw = st_audiorec()  # returns wav bytes or None
        if wav_raw is not None and st.button("Transcribe & send (recorded)", use_container_width=True):
            wav_bytes = wav_raw if isinstance(wav_raw, (bytes, bytearray)) else bytes(wav_raw)
            # Some browsers/OS produce raw PCM; standardize
            wav = ensure_wav(wav_bytes)
            text = transcribe_wav_bytes(wav, language=speech_lang)
            st.session_state.messages.append({"role": "user", "content": f"(voice) {text or '[unrecognized]'}"})
            with st.chat_message("assistant"):
                if not text:
                    st.warning("I couldn’t understand the recording. Please try again.")
                    st.stop()
                with st.spinner("Thinking…"):
                    reply = bot.respond(text, threshold=similarity_threshold)
                    time.sleep(0.2)
                    st.write(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
    except Exception as e:
        st.info("Microphone recorder unavailable. To enable it: `pip install streamlit-audiorec`, then restart the app.")
        st.caption(f"Details: {e}")
