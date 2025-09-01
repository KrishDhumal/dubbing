import os
import argparse
import subprocess
from faster_whisper import WhisperModel
from transformers import pipeline
from TTS.api import TTS
from moviepy.editor import VideoFileClip, AudioFileClip

# Language map (English to target)
EN_TO_TGT = {
    "mr": "Helsinki-NLP/opus-mt-en-mr",  # Marathi
    "ta": "Helsinki-NLP/opus-mt-en-ta",  # Tamil
    "te": "Helsinki-NLP/opus-mt-en-te",  # Telugu
}

def extract_audio(video_path, audio_path):
    subprocess.run(["ffmpeg", "-i", video_path, "-q:a", "0", "-map", "a", audio_path, "-y"])

def transcribe(audio_path):
    print("Transcribing audio...")
    model = WhisperModel("medium")
    segments, info = model.transcribe(audio_path)
    text = " ".join([seg.text for seg in segments])
    print(f"Detected language: {info.language}")
    return text, info.language

def translate_text(text, target_lang):
    print(f"Translating to {target_lang}...")
    model_name = EN_TO_TGT[target_lang]
    translator = pipeline("translation", model=model_name)
    return translator(text, max_length=512)[0]['translation_text']

def synthesize_voice(text, ref_audio, output_path):
    print("Synthesizing voice...")
    tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2")
    tts.tts_to_file(text=text, speaker_wav=ref_audio, language="en", file_path=output_path)

def mux_new_audio(video_path, audio_path, output_path):
    subprocess.run(["ffmpeg", "-i", video_path, "-i", audio_path, "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0", "-shortest", output_path, "-y"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--lang", required=True, choices=EN_TO_TGT.keys(), help="Target language")
    parser.add_argument("--ref", help="Path to reference audio for voice cloning")
    parser.add_argument("--out", default="output.mp4", help="Output video path")
    args = parser.parse_args()

    temp_audio = "temp_audio.wav"
    dubbed_audio = "dubbed.wav"

    extract_audio(args.video, temp_audio)
    text, detected_lang = transcribe(temp_audio)

    if detected_lang != "en":
        print("⚠️ Non-English detected — basic translation path only handles English. Extend script for multi-hop translation.")
        exit()

    translated_text = translate_text(text, args.lang)
    synthesize_voice(translated_text, args.ref if args.ref else temp_audio, dubbed_audio)
    mux_new_audio(args.video, dubbed_audio, args.out)

    print(f" Done! Dubbed video saved to {args.out}")
