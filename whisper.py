import torch

import gradio as gr
from transformers import pipeline
from transformers.pipelines.audio_utils import ffmpeg_read

import tempfile
import os

MODEL_NAME = "openai/whisper-large-v3"
BATCH_SIZE = 8

device = 0 if torch.cuda.is_available() else "cpu"

pipe = pipeline(
    task="automatic-speech-recognition",
    model=MODEL_NAME,
    chunk_length_s=30,
    device=device,
)

def transcribe(inputs, task, filename):
    if inputs is None:
        raise gr.Error("No audio file submitted! Please upload or record an audio file before submitting your request.")

    text = pipe(inputs, batch_size=BATCH_SIZE, generate_kwargs={"task": task}, return_timestamps=True)["text"]
    temp_dir = tempfile.mkdtemp()

    path = os.path.join(temp_dir, "output.txt")

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    return path

demo = gr.Interface(
    fn=transcribe,
    inputs=[
        gr.Audio(type="filepath"),
        gr.Radio(["transcribe", "translate"], label="Task", value="transcribe"),
    ], 
    outputs=gr.File(label="Download file"),
    title="Whisper Large V3: Transcribe Audio",
    description=(
        "Transcribe arbitrary length microphone or audio inputs with the click of a button on a file "
        f"using OpenAI Whisper checkpoint [{MODEL_NAME}](https://huggingface.co/{MODEL_NAME}) and "
        "🤗 Transformers."
    ),
    allow_flagging="never",
)

demo.launch()