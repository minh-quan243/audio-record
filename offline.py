import torch
import torchaudio
import warnings
import numpy as np

from pyannote.audio import Pipeline
from transformers import pipeline as hf_pipeline
from torchaudio.transforms import Resample

from noise_reduction import process
from llm_summary import summarize_transcript

warnings.filterwarnings("ignore")

# ==========================================
# CONFIG
# ==========================================

AUDIO_FILE = "meeting.wav"

TEST_SUMMARY_ONLY = True

PYANNOTE_MODEL = "pyannote_local_model/config.yaml"

WHISPER_MODEL = "vinai/PhoWhisper-medium"

TARGET_SR = 16000
MAX_CHUNK = 30

TRANSCRIPT_FILE = "transcript.txt"
SUMMARY_FILE = "summary.txt"

# ==========================================
# SUMMARY ONLY MODE
# ==========================================

if TEST_SUMMARY_ONLY:

    print("🧪 Running SUMMARY ONLY mode")

    transcript = []

    with open(TRANSCRIPT_FILE, "r", encoding="utf-8") as f:
        transcript = [line.strip() for line in f.readlines()]

    summary_text = summarize_transcript(transcript)

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("✅ Summary generated")

    exit()

# ==========================================
# LOAD MODELS
# ==========================================

print("⏳ Loading diarization model...")

diarization_pipeline = Pipeline.from_pretrained(PYANNOTE_MODEL)

print("⏳ Loading PhoWhisper...")

device_id = 0 if torch.cuda.is_available() else -1

transcriber = hf_pipeline(
    "automatic-speech-recognition",
    model=WHISPER_MODEL,
    device=device_id
)

if torch.cuda.is_available():
    diarization_pipeline.to(torch.device("cuda"))
    print("🚀 GPU detected")

# ==========================================
# LOAD AUDIO
# ==========================================

print("🎧 Loading audio...")

waveform, sr = torchaudio.load(AUDIO_FILE)

if waveform.shape[0] > 1:
    waveform = torch.mean(waveform, dim=0, keepdim=True)

print(np.max(np.abs(waveform.numpy())))

# ==========================================
# RESAMPLE
# ==========================================

if sr != TARGET_SR:

    print("🔄 Resampling audio...")

    resampler = Resample(orig_freq=sr, new_freq=TARGET_SR)

    waveform = resampler(waveform)

    sr = TARGET_SR

# ==========================================
# DIARIZATION
# ==========================================

print("🧠 Running speaker diarization...")

diarization = diarization_pipeline(AUDIO_FILE)

# ==========================================
# TRANSCRIPTION
# ==========================================

transcript = []

for turn, _, speaker in diarization.itertracks(yield_label=True):

    start = turn.start
    end = turn.end

    start_frame = int(start * sr)
    end_frame = int(end * sr)

    segment = waveform[:, start_frame:end_frame]

    duration = segment.shape[1] / sr

    texts = []

    # chunk nếu >30s
    for s in range(0, int(duration), MAX_CHUNK):

        e = min(s + MAX_CHUNK, duration)

        sf = int(s * sr)
        ef = int(e * sr)

        chunk = segment[:, sf:ef]

        audio_np = chunk.squeeze().numpy()

        # noise reduction
        clean_audio = process.process_audio_pipeline(
            audio_np,
            fs=sr
        )

        if len(clean_audio) == 0:
            continue

        result = transcriber({
            "array": clean_audio,
            "sampling_rate": sr
        })

        texts.append(result["text"])
    

    final_text = " ".join(texts).strip()

    if final_text:
        line = f"{speaker}: {final_text}"
        transcript.append(line)

        print(line)

# ==========================================
# SAVE TRANSCRIPT
# ==========================================

print("\n💾 Saving transcript...")

with open(TRANSCRIPT_FILE, "w", encoding="utf-8") as f:

    for line in transcript:
        f.write(line + "\n")

# ==========================================
# SUMMARY
# ==========================================

print("🧠 Generating summary...")

# full_text = " ".join(transcript)

summary_text=summarize_transcript(transcript)

with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
    f.write(summary_text)

print("\n✅ DONE")