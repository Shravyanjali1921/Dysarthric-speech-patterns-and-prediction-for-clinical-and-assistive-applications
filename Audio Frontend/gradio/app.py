import numpy as np
import librosa
import joblib
import gradio as gr
import os

# ===============================
# Load Model
# ===============================
model_path = "MLP.pkl"

if not os.path.exists(model_path):
    raise Exception("Model file not found! Make sure MLP.pkl is inside /model folder")

model = joblib.load(model_path)

# ===============================
# Manual Labels (IMPORTANT)
# ===============================
# Use SAME order as training
categories = ["F_Con", "F_Dys", "M_Con", "M_Dys"]

# ===============================
# Feature Extraction
# ===============================
def extract_audio_features(audio, sr):
    try:
        if audio is None or len(audio) < 512:
            return None

        audio = np.nan_to_num(audio)

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=20)
        contrast = librosa.feature.spectral_contrast(y=audio, sr=sr, n_bands=3)
        zcr = librosa.feature.zero_crossing_rate(y=audio)
        rms = librosa.feature.rms(y=audio)

        features = np.hstack([
            np.mean(mfcc, axis=1),
            np.mean(chroma, axis=1),
            np.mean(mel, axis=1),
            np.mean(contrast, axis=1),
            np.mean(zcr),
            np.mean(rms)
        ])

        return features.reshape(1, -1)

    except Exception as e:
        return None

# ===============================
# Prediction Function
# ===============================
def predict_audio(file):

    if file is None:
        return "❌ No file uploaded"

    try:
        audio, sr = librosa.load(file, sr=16000)
    except:
        return "❌ Error loading audio file"

    feat = extract_audio_features(audio, sr)

    if feat is None:
        return "❌ Feature extraction failed"

    pred = model.predict(feat)[0]
    result = categories[pred]

    return f"✅ Predicted Class: {result}"

# ===============================
# Gradio UI
# ===============================
interface = gr.Interface(
    fn=predict_audio,
    inputs=gr.Audio(type="filepath"),
    outputs="text",
    title="🎤 Dysarthric Speech Classification",
    description="Upload a WAV audio file to predict speech category"
)

# ===============================
# Run App
# ===============================
if __name__ == "__main__":
    interface.launch()