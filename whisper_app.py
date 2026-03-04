import streamlit as st
import whisper
import ollama
import tempfile
import os

st.set_page_config(page_title="Audio Transcriber", page_icon="🎙️")
st.title("🎙️ Audio to Text + Summary")

# Load Whisper model (cached so it only loads once)
@st.cache_resource
def load_model():
    return whisper.load_model("base")  # Options: tiny, base, small, medium, large

model = load_model()

uploaded_file = st.file_uploader(
    "Upload an audio or video file",
    type=["mp3", "mp4", "wav", "m4a", "ogg", "webm"]
)

if uploaded_file is not None:
    st.audio(uploaded_file)

    if st.button("Transcribe & Summarize"):

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        # Transcribe with Whisper
        with st.spinner("Transcribing audio..."):
            result = model.transcribe(tmp_path)
            transcript = result["text"]

        os.unlink(tmp_path)  # Clean up temp file

        # Show transcript
        st.subheader("📝 Transcript")
        st.text_area("Full transcript", transcript, height=200)

        # Summarize with Ollama
        with st.spinner("Summarizing with AI..."):
            summary_response = ollama.chat(
                model="gemma3:4b",
                messages=[{
                    "role": "user",
                    "content": f"Please summarize the following transcript in a few clear bullet points:\n\n{transcript}"
                }]
            )
            summary = summary_response["message"]["content"]

        st.subheader("✨ AI Summary")
        st.write(summary)

        # Download transcript
        st.download_button(
            label="Download Transcript",
            data=transcript,
            file_name="transcript.txt",
            mime="text/plain"
        )