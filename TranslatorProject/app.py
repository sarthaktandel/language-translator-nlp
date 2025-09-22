# app.py

import os
import gradio as gr
from transformers import pipeline

# IMPORTANT: Set the cache directory to be inside our project folder
os.environ['HF_HOME'] = './hf_cache'

# --- 1. MODEL LOADING ---
# This part loads the model. It runs only once when the script starts.
print("Loading the translation model...")
translator = pipeline(
    "translation",
    model="facebook/nllb-200-distilled-600M",
    torch_dtype="auto"
)
print("Model loaded successfully!")

# --- 2. TRANSLATION LOGIC ---
# A dictionary to map user-friendly names to the required model codes.
LANGUAGES = {
    "English": "eng_Latn",
    "Hindi": "hin_Deva",
    "Marathi": "mar_Deva",
}

# The function that will be called every time a user clicks "Submit".
def translate_text(text, source_lang, target_lang):
    if not text:
        return ""
    
    source_code = LANGUAGES[source_lang]
    target_code = LANGUAGES[target_lang]
    
    output = translator(text, src_lang=source_code, tgt_lang=target_code)
    return output[0]['translation_text']

# --- 3. WEB INTERFACE ---
# This part creates the Gradio user interface.
iface = gr.Interface(
    fn=translate_text,
    inputs=[
        gr.Textbox(lines=5, label="Text to Translate"),
        gr.Dropdown(list(LANGUAGES.keys()), label="Source Language"),
        gr.Dropdown(list(LANGUAGES.keys()), label="Target Language"),
    ],
    outputs=gr.Textbox(lines=5, label="Translated Text"),
    title="Language Translator",
    description="Translate between English, Hindi, and Marathi!"
)

# --- 4. LAUNCH THE APP ---
# This starts the web server and makes the app accessible.
iface.launch()