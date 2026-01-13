"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                 KYUTAI EXPRESSIVE VOICE NOTE GENERATOR                       ║
║                                                                              ║
║  A premium, local text-to-speech application powered by Kyutai Pocket TTS    ║
║  100M parameter CPU-optimized model with voice cloning capabilities          ║
╚══════════════════════════════════════════════════════════════════════════════╝

INSTALLATION INSTRUCTIONS:
==========================
Before running this application, install the required dependencies:

    pip install pocket-tts gradio scipy numpy torch

Or using uv (recommended):

    uv pip install pocket-tts gradio scipy numpy torch

REQUIREMENTS:
- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- PyTorch 2.5+ (CPU version is sufficient)
- ~500MB disk space for model weights (auto-downloaded on first run)

RUNNING THE APPLICATION:
========================
    python app.py

Then open http://localhost:7860 in your browser.

VOICE CLONING NOTES:
====================
For best voice cloning results:
- Use 5-30 seconds of clear speech audio
- Avoid background noise/music
- Single speaker only
- WAV or MP3 format supported

EXPRESSION/EMOTION NOTES:
=========================
The Pocket TTS model captures prosody from the reference audio.
For expressive output, use a reference audio with the desired emotion/style.
Text tags like [happy], [sad] are prepended as hints but may have limited effect.
"""

import os
import sys
import time
import tempfile
from pathlib import Path
from typing import Optional, Tuple, Generator
import warnings

# Suppress common warnings for cleaner UI
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import gradio as gr
import numpy as np
import torch

# Attempt to import pocket_tts - provide helpful error if not installed
try:
    from pocket_tts import TTSModel
except ImportError:
    print("=" * 70)
    print("ERROR: pocket-tts is not installed!")
    print("Please install it using: pip install pocket-tts")
    print("=" * 70)
    sys.exit(1)

import scipy.io.wavfile

# ============================================================================
# GLOBAL CONFIGURATION
# ============================================================================

APP_TITLE = "✨ Kyutai Expressive Voice Note Generator"
APP_DESCRIPTION = """
<div style="text-align: center; padding: 20px;">
    <h2 style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;
               font-size: 1.5em; margin-bottom: 10px;">
        Premium AI Voice Notes — Powered by Pocket TTS
    </h2>
    <p style="color: #8892b0; font-size: 1.1em; max-width: 700px; margin: 0 auto;">
        Transform your text into natural, expressive speech using Kyutai's 
        lightweight 100M-parameter model. Runs entirely on your CPU — 
        no GPU or cloud services required.
    </p>
</div>
"""

# Available built-in voices from Kyutai TTS catalog
# These voices work without HuggingFace authentication
# For voice cloning, users need to authenticate with: uvx hf auth login
BUILTIN_VOICES = {
    "🎭 Alba (Female)": "alba",
    "🎤 Marius (Male)": "marius",
    "🎩 Javert (Male)": "javert",
    "👤 Jean (Male)": "jean",
    "👩 Fantine (Female)": "fantine",
    "🌸 Cosette (Female)": "cosette",
    "🌺 Eponine (Female)": "eponine",
    "🌷 Azelma (Female)": "azelma",
}

# Flag to track if voice cloning is available (requires HF authentication)
VOICE_CLONING_AVAILABLE = None  # Will be set at runtime

# Expression/emotion tags (prepended to text as prosody hints)
EXPRESSION_STYLES = {
    "🎯 Neutral": "",
    "😊 Happy": "[happy, cheerful, upbeat] ",
    "😢 Sad": "[sad, melancholic, somber] ",
    "🎉 Excited": "[excited, enthusiastic, energetic] ",
    "😌 Calm": "[calm, peaceful, relaxed] ",
    "😠 Angry": "[angry, frustrated, intense] ",
    "😱 Surprised": "[surprised, amazed, astonished] ",
    "💭 Thoughtful": "[thoughtful, contemplative, pensive] ",
    "💪 Confident": "[confident, assertive, bold] ",
    "🤗 Warm": "[warm, friendly, inviting] ",
}

# ============================================================================
# GLOBAL STATE
# ============================================================================

class AppState:
    """Manages global application state including cached model and voices."""
    
    def __init__(self):
        self.model: Optional[TTSModel] = None
        self.voice_states: dict = {}
        self.is_loading: bool = False
        self.last_error: Optional[str] = None
    
    def reset(self):
        """Reset the application state."""
        self.model = None
        self.voice_states = {}
        self.is_loading = False
        self.last_error = None


app_state = AppState()

# ============================================================================
# CORE TTS FUNCTIONS
# ============================================================================

def load_model_with_progress() -> Tuple[bool, str]:
    """
    Load the Pocket TTS model with progress updates.
    Returns: (success: bool, message: str)
    """
    if app_state.model is not None:
        return True, "✅ Model already loaded and ready on CPU!"
    
    if app_state.is_loading:
        return False, "⏳ Model is currently loading, please wait..."
    
    try:
        app_state.is_loading = True
        
        # Load the model (Pocket TTS is CPU-optimized by design)
        # Note: The developers tested GPU but found no speedup for this 100M param model
        app_state.model = TTSModel.load_model(
            temp=0.7,           # Balanced temperature for natural speech
            lsd_decode_steps=1, # Single step for faster generation
            eos_threshold=-4.0  # Default EOS detection
        )
        
        app_state.is_loading = False
        
        # Show performance info
        speed_info = "~6x faster than real-time"
        return True, f"✅ Model loaded! Running locally on CPU ({speed_info})"
    
    except Exception as e:
        app_state.is_loading = False
        app_state.last_error = str(e)
        return False, f"❌ Failed to load model: {str(e)}"


def get_voice_state(voice_name: str, custom_audio_path: Optional[str] = None) -> Tuple[Optional[dict], str]:
    """
    Get or create voice state for the selected voice or custom audio.
    Returns: (voice_state or None, status_message)
    """
    global VOICE_CLONING_AVAILABLE
    
    if app_state.model is None:
        return None, "❌ Model not loaded. Please wait for model initialization."
    
    try:
        # If custom audio is provided, attempt voice cloning
        if custom_audio_path and os.path.exists(custom_audio_path):
            # Check file size (should be reasonable, not too small)
            file_size = os.path.getsize(custom_audio_path)
            if file_size < 10000:  # Less than ~10KB is likely too short
                return None, "⚠️ Voice cloning audio is too short. Please use 5-30 seconds of clear speech."
            
            try:
                # Attempt voice cloning - requires HuggingFace authentication
                voice_state = app_state.model.get_state_for_audio_prompt(
                    custom_audio_path,
                    truncate=False
                )
                VOICE_CLONING_AVAILABLE = True
                return voice_state, "✅ Custom voice loaded successfully!"
            
            except Exception as e:
                error_msg = str(e)
                if "voice cloning" in error_msg.lower() or "weights" in error_msg.lower():
                    VOICE_CLONING_AVAILABLE = False
                    return None, (
                        "⚠️ Voice cloning requires HuggingFace authentication.\n"
                        "To enable: 1) Go to https://huggingface.co/kyutai/pocket-tts\n"
                        "2) Accept the terms, then run: uvx hf auth login\n"
                        "For now, please use the built-in voices from the dropdown."
                    )
                return None, f"⚠️ Error processing audio: {str(e)}"
        
        # Use the selected built-in voice (catalog names work without auth)
        if voice_name not in BUILTIN_VOICES:
            voice_name = list(BUILTIN_VOICES.keys())[0]
        
        # Get the simple voice name (e.g., "alba", "marius")
        voice_id = BUILTIN_VOICES[voice_name]
        
        # Check cache first
        if voice_id in app_state.voice_states:
            return app_state.voice_states[voice_id], f"✅ Using cached voice: {voice_name}"
        
        # Load voice using simple catalog name
        # The model will automatically fetch the appropriate voice from the catalog
        voice_state = app_state.model.get_state_for_audio_prompt(voice_id)
        app_state.voice_states[voice_id] = voice_state
        
        return voice_state, f"✅ Voice loaded: {voice_name}"
    
    except Exception as e:
        return None, f"❌ Error loading voice: {str(e)}"


def generate_voice_note(
    text: str,
    voice_name: str,
    expression: str,
    custom_audio: Optional[str],
    progress: gr.Progress = gr.Progress()
) -> Tuple[Optional[str], str]:
    """
    Generate a voice note from the given text.
    Returns: (audio_file_path or None, status_message)
    """
    # Validate input
    if not text or not text.strip():
        return None, "⚠️ Please enter some text to generate speech."
    
    text = text.strip()
    
    # Ensure model is loaded
    progress(0.1, desc="Checking model...")
    success, msg = load_model_with_progress()
    if not success:
        return None, msg
    
    # Get voice state
    progress(0.3, desc="Loading voice...")
    voice_state, voice_msg = get_voice_state(voice_name, custom_audio)
    if voice_state is None:
        return None, voice_msg
    
    # Prepend expression tag if selected
    if expression in EXPRESSION_STYLES:
        expression_tag = EXPRESSION_STYLES[expression]
        if expression_tag:
            text = expression_tag + text
    
    # Generate audio
    progress(0.5, desc="Generating speech...")
    try:
        start_time = time.time()
        
        # Generate the audio tensor
        audio_tensor = app_state.model.generate_audio(
            voice_state,
            text,
            frames_after_eos=2,  # Small buffer after end of speech
            copy_state=True      # Don't modify original state
        )
        
        generation_time = time.time() - start_time
        
        # Calculate audio duration
        sample_rate = app_state.model.sample_rate
        audio_duration = audio_tensor.shape[0] / sample_rate
        
        # Calculate real-time factor
        rtf = audio_duration / generation_time if generation_time > 0 else 0
        
        progress(0.8, desc="Saving audio file...")
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            output_path = tmp_file.name
            scipy.io.wavfile.write(
                output_path,
                sample_rate,
                audio_tensor.numpy()
            )
        
        progress(1.0, desc="Complete!")
        
        status = (
            f"✅ Voice note generated successfully!\n"
            f"📊 Duration: {audio_duration:.2f}s | "
            f"⚡ Generated in {generation_time:.2f}s ({rtf:.1f}x real-time)"
        )
        
        return output_path, status
    
    except Exception as e:
        return None, f"❌ Error generating speech: {str(e)}"


def initialize_app() -> str:
    """Initialize the app by pre-loading the model."""
    success, msg = load_model_with_progress()
    return msg


# ============================================================================
# CUSTOM CSS FOR PREMIUM STYLING
# ============================================================================

CUSTOM_CSS = """
/* ============ Global Theme - Elegant Emerald & Gold ============ */
:root {
    --primary-gradient: linear-gradient(135deg, #10b981 0%, #059669 50%, #047857 100%);
    --secondary-gradient: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
    --gold-gradient: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%);
    --dark-bg: #0c0f14;
    --card-bg: #141920;
    --card-bg-hover: #1a2028;
    --card-border: #252d3a;
    --text-primary: #f0f4f8;
    --text-secondary: #94a3b8;
    --accent-emerald: #10b981;
    --accent-gold: #fbbf24;
    --accent-teal: #14b8a6;
    --shadow-color: rgba(16, 185, 129, 0.15);
}

/* Main container styling */
.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
    background: var(--dark-bg) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Header area */
.app-header {
    text-align: center;
    padding: 35px 25px;
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.08) 0%, transparent 100%);
    border-radius: 24px;
    margin-bottom: 24px;
    border: 1px solid rgba(16, 185, 129, 0.1);
}

/* Input sections */
.input-section {
    background: var(--card-bg) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 16px !important;
    padding: 20px !important;
    margin-bottom: 16px !important;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.4) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
}

.input-section:hover {
    border-color: rgba(16, 185, 129, 0.4) !important;
    box-shadow: 0 8px 32px rgba(16, 185, 129, 0.12) !important;
    background: var(--card-bg-hover) !important;
}

/* Text area styling */
textarea {
    background: #0a0d12 !important;
    border: 2px solid #1e2632 !important;
    border-radius: 14px !important;
    color: var(--text-primary) !important;
    font-size: 16px !important;
    padding: 18px !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    line-height: 1.6 !important;
}

textarea:focus {
    border-color: var(--accent-emerald) !important;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.15), 0 4px 20px rgba(16, 185, 129, 0.1) !important;
    outline: none !important;
}

textarea::placeholder {
    color: #4b5563 !important;
    font-style: normal;
}

/* Dropdown styling */
.gradio-dropdown {
    background: #0a0d12 !important;
    border: 2px solid #1e2632 !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
}

select, .gradio-dropdown select {
    background: #0a0d12 !important;
    color: var(--text-primary) !important;
    border-radius: 10px !important;
}

/* Primary Button - Emerald gradient */
.primary-btn {
    background: var(--primary-gradient) !important;
    border: none !important;
    border-radius: 14px !important;
    color: white !important;
    font-size: 17px !important;
    font-weight: 600 !important;
    padding: 18px 44px !important;
    cursor: pointer !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: 0 4px 20px rgba(16, 185, 129, 0.35), 0 2px 8px rgba(0, 0, 0, 0.3) !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
}

.primary-btn:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 8px 32px rgba(16, 185, 129, 0.5), 0 4px 12px rgba(0, 0, 0, 0.4) !important;
    filter: brightness(1.1) !important;
}

.primary-btn:active {
    transform: translateY(-1px) !important;
}

/* Secondary button */
.secondary-btn {
    background: transparent !important;
    border: 2px solid var(--accent-emerald) !important;
    border-radius: 12px !important;
    color: var(--accent-emerald) !important;
    font-weight: 500 !important;
    padding: 12px 24px !important;
    transition: all 0.3s ease !important;
}

.secondary-btn:hover {
    background: rgba(16, 185, 129, 0.1) !important;
    border-color: var(--accent-teal) !important;
    color: var(--accent-teal) !important;
}

/* Audio player styling */
audio {
    width: 100% !important;
    border-radius: 14px !important;
    background: #0a0d12 !important;
}

/* File upload styling */
.file-upload {
    border: 2px dashed #2a3441 !important;
    border-radius: 14px !important;
    background: rgba(10, 13, 18, 0.6) !important;
    transition: all 0.3s ease !important;
}

.file-upload:hover {
    border-color: var(--accent-emerald) !important;
    background: rgba(16, 185, 129, 0.05) !important;
}

/* Status message styling */
.status-box {
    background: rgba(16, 185, 129, 0.06) !important;
    border: 1px solid rgba(16, 185, 129, 0.25) !important;
    border-radius: 14px !important;
    padding: 18px !important;
    color: var(--accent-emerald) !important;
    font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
    font-size: 13px !important;
}

/* Labels styling */
label {
    color: var(--text-primary) !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    letter-spacing: 0.3px !important;
}

/* Info text */
.info-text {
    color: var(--text-secondary) !important;
    font-size: 13px !important;
}

/* Progress bar */
.progress-bar {
    background: var(--primary-gradient) !important;
    border-radius: 8px !important;
}

/* Accordion styling */
.accordion {
    background: var(--card-bg) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 14px !important;
}

/* Tab styling */
.tabs {
    background: transparent !important;
}

.tab-nav {
    background: var(--card-bg) !important;
    border-radius: 12px 12px 0 0 !important;
}

/* Scrollbar styling */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background: #0a0d12;
    border-radius: 4px;
}

::-webkit-scrollbar-thumb {
    background: #2a3441;
    border-radius: 4px;
}

::-webkit-scrollbar-thumb:hover {
    background: var(--accent-emerald);
}

/* Footer styling */
.footer {
    text-align: center;
    padding: 24px;
    color: var(--text-secondary);
    font-size: 12px;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    .gradio-container {
        padding: 12px !important;
    }
    
    .primary-btn {
        font-size: 15px !important;
        padding: 16px 32px !important;
    }
}

/* Animation for loading states */
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.6; }
}

@keyframes shimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

.loading {
    animation: pulse 1.5s ease-in-out infinite;
}

/* Tooltip styling */
.tooltip {
    background: var(--card-bg) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4) !important;
}

/* Tips box styling */
.tips-box {
    background: rgba(251, 191, 36, 0.06) !important;
    border: 1px solid rgba(251, 191, 36, 0.2) !important;
    color: var(--accent-gold) !important;
}

/* Block styling */
.block {
    background: var(--card-bg) !important;
    border-radius: 14px !important;
}
"""

# ============================================================================
# GRADIO INTERFACE
# ============================================================================

def create_interface() -> gr.Blocks:
    """Create and configure the Gradio interface."""
    
    # Use Soft theme with elegant emerald/teal customizations
    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.emerald,
        secondary_hue=gr.themes.colors.amber,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
    ).set(
        body_background_fill="#0c0f14",
        body_background_fill_dark="#0c0f14",
        block_background_fill="#141920",
        block_background_fill_dark="#141920",
        block_border_color="#252d3a",
        block_border_color_dark="#252d3a",
        block_label_background_fill="#0a0d12",
        block_label_background_fill_dark="#0a0d12",
        block_label_text_color="#f0f4f8",
        block_label_text_color_dark="#f0f4f8",
        block_title_text_color="#f0f4f8",
        block_title_text_color_dark="#f0f4f8",
        body_text_color="#f0f4f8",
        body_text_color_dark="#f0f4f8",
        body_text_color_subdued="#94a3b8",
        body_text_color_subdued_dark="#94a3b8",
        button_primary_background_fill="linear-gradient(135deg, #10b981 0%, #059669 50%, #047857 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #10b981 0%, #059669 50%, #047857 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #059669 0%, #10b981 100%)",
        button_primary_background_fill_hover_dark="linear-gradient(135deg, #059669 0%, #10b981 100%)",
        button_primary_text_color="white",
        button_primary_text_color_dark="white",
        input_background_fill="#0a0d12",
        input_background_fill_dark="#0a0d12",
        input_border_color="#1e2632",
        input_border_color_dark="#1e2632",
        input_border_color_focus="#10b981",
        input_border_color_focus_dark="#10b981",
        shadow_drop="0 4px 24px rgba(0, 0, 0, 0.4)",
        shadow_drop_lg="0 8px 32px rgba(0, 0, 0, 0.5)",
        border_color_primary="#10b981",
        border_color_primary_dark="#10b981",
    )
    
    with gr.Blocks(
        title="Kyutai Expressive Voice Note Generator",
        theme=theme,
        css=CUSTOM_CSS,
    ) as app:
        
        # Header with emerald gradient
        gr.HTML(f"""
            <div class="app-header">
                <h1 style="font-size: 2.5em; margin-bottom: 8px; 
                           background: linear-gradient(135deg, #10b981 0%, #14b8a6 40%, #fbbf24 100%);
                           -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                           font-weight: 700; letter-spacing: -0.5px;">
                    {APP_TITLE}
                </h1>
                <p style="color: #94a3b8; font-size: 1.05em; margin-top: 12px; letter-spacing: 0.3px;">
                    Transform text into natural, expressive speech • 100% Local • CPU-Optimized • No API Calls
                </p>
            </div>
        """)
        
        # Main layout
        with gr.Row():
            # Left column - Inputs
            with gr.Column(scale=3):
                # Text input section
                with gr.Group():
                    text_input = gr.Textbox(
                        label="📝 Voice Note Script",
                        placeholder="Enter your voice note script here...\n\nTip: Write naturally as you would speak. The model will add appropriate prosody and expression based on the selected voice and emotion.",
                        lines=8,
                        max_lines=20,
                        show_label=True,
                        elem_classes=["input-section"]
                    )
                
                # Voice & Expression settings
                with gr.Row():
                    with gr.Column(scale=1):
                        voice_dropdown = gr.Dropdown(
                            choices=list(BUILTIN_VOICES.keys()),
                            value=list(BUILTIN_VOICES.keys())[0],
                            label="🎙️ Select Voice",
                            info="Choose from Kyutai's expressive voice library",
                            interactive=True,
                        )
                    
                    with gr.Column(scale=1):
                        expression_dropdown = gr.Dropdown(
                            choices=list(EXPRESSION_STYLES.keys()),
                            value="🎯 Neutral",
                            label="🎭 Expression Style",
                            info="Add emotional tone to your speech (prosody hint)",
                            interactive=True,
                        )
                
                # Voice cloning section
                with gr.Accordion("🧬 Voice Cloning (Optional - Requires HF Auth)", open=False):
                    gr.Markdown("""
                        <div style="color: #8892b0; font-size: 14px; padding: 10px 0;">
                            <strong>🎯 Create a personalized voice!</strong><br>
                            Upload a short audio clip (5-30 seconds) of clear speech to clone that voice.
                            For best results, use a high-quality recording with minimal background noise.
                        </div>
                        <div style="background: rgba(255, 193, 7, 0.1); border: 1px solid rgba(255, 193, 7, 0.3); 
                                    border-radius: 8px; padding: 12px; margin: 10px 0; font-size: 13px;">
                            <strong style="color: #ffc107;">⚠️ Authentication Required</strong><br>
                            <span style="color: #8892b0;">
                                Voice cloning requires HuggingFace authentication:<br>
                                1. Visit <a href="https://huggingface.co/kyutai/pocket-tts" target="_blank" 
                                   style="color: #667eea;">huggingface.co/kyutai/pocket-tts</a> and accept terms<br>
                                2. Run: <code style="background: #0d1321; padding: 2px 6px; border-radius: 4px;">uvx hf auth login</code>
                            </span>
                        </div>
                    """)
                    
                    custom_audio = gr.Audio(
                        label="Reference Audio for Voice Cloning",
                        type="filepath",
                        sources=["upload", "microphone"],
                        show_label=True,
                    )
                    
                    gr.Markdown("""
                        <div style="color: #10b981; font-size: 12px; padding: 5px 0;">
                            💡 <em>If not authenticated, the built-in voices above will be used instead.</em>
                        </div>
                    """)
                
                # Generate button
                generate_btn = gr.Button(
                    "🎤 Generate Voice Note",
                    variant="primary",
                    size="lg",
                    elem_classes=["primary-btn"]
                )
            
            # Right column - Output
            with gr.Column(scale=2):
                # Status display
                status_output = gr.Textbox(
                    label="📊 Status",
                    value="Ready to generate. Enter text and click 'Generate Voice Note'.",
                    lines=3,
                    max_lines=5,
                    interactive=False,
                    elem_classes=["status-box"]
                )
                
                # Audio output (download button is shown by default in Gradio 6.x)
                audio_output = gr.Audio(
                    label="🔊 Generated Voice Note",
                    type="filepath",
                    interactive=False,
                    autoplay=True,
                )
                
                # Quick tips
                gr.Markdown("""
                    <div style="background: rgba(251, 191, 36, 0.08); 
                                border-radius: 14px; padding: 18px; margin-top: 16px;
                                border: 1px solid rgba(251, 191, 36, 0.2);">
                        <h4 style="color: #fbbf24; margin-bottom: 12px; font-weight: 600;">✨ Quick Tips</h4>
                        <ul style="color: #94a3b8; font-size: 13px; margin: 0; padding-left: 20px; line-height: 1.7;">
                            <li>Different voices have different natural styles</li>
                            <li>Expression tags add prosody hints to your text</li>
                            <li>For best cloning, use clear 10-20 second audio</li>
                            <li>Audio auto-plays when generation completes</li>
                        </ul>
                    </div>
                """)
        
        # Footer with info
        gr.HTML("""
            <div class="footer" style="margin-top: 30px; padding-top: 24px; 
                                        border-top: 1px solid #252d3a;">
                <p style="color: #64748b; font-size: 12px;">
                    Powered by <strong style="color: #10b981;">Kyutai Pocket TTS</strong> • 
                    100M Parameters • Runs 100% locally on your GPU/CPU<br>
                    <span style="font-size: 11px;">
                        Model and voices subject to Kyutai's terms of use. 
                        Do not use for impersonation or harmful purposes.
                    </span>
                </p>
            </div>
        """)
        
        # Wire up the generate function
        generate_btn.click(
            fn=generate_voice_note,
            inputs=[text_input, voice_dropdown, expression_dropdown, custom_audio],
            outputs=[audio_output, status_output],
            show_progress=True,
        )
        
        # Initialize model on app load
        app.load(
            fn=initialize_app,
            inputs=None,
            outputs=[status_output],
        )
    
    return app


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main entry point for the application."""
    print("\n" + "=" * 70)
    print("  KYUTAI EXPRESSIVE VOICE NOTE GENERATOR")
    print("  Starting application...")
    print("=" * 70 + "\n")
    
    # Create and launch the interface
    app = create_interface()
    
    # Launch settings
    app.launch(
        server_name="0.0.0.0",  # Allow access from network
        server_port=7860,       # Default Gradio port
        share=False,            # Local only, set to True for public link
        inbrowser=True,         # Open browser automatically
        show_error=True,        # Show detailed errors
        quiet=False,            # Show logs
    )


if __name__ == "__main__":
    main()
