# ✨ Kyutai Expressive Voice Note Generator

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![Gradio](https://img.shields.io/badge/Gradio-4.0%2B-orange?style=for-the-badge&logo=gradio)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Transform your text into natural, expressive speech using Kyutai's lightweight Pocket TTS model.**

[Features](#features) • [Installation](#installation) • [Usage](#usage) • [Voice Cloning](#voice-cloning) • [Screenshots](#screenshots)

</div>

---

## 🎯 Overview

A premium, local text-to-speech application powered by **Kyutai Pocket TTS** — a 100M parameter, CPU-optimized model that generates high-quality, expressive speech without requiring a GPU or cloud services.

## ✨ Features

- 🎙️ **8 Built-in Expressive Voices** - Choose from Kyutai's curated voice library
- 🧬 **Voice Cloning** - Clone any voice with just 5-30 seconds of audio
- 🎭 **10 Expression Styles** - Add emotional tone (happy, sad, excited, calm, etc.)
- 💻 **100% Local** - Runs entirely on your CPU, no cloud or GPU required
- ⚡ **Fast Generation** - ~6x real-time on modern CPUs
- 🎨 **Premium Dark UI** - Elegant, modern Gradio interface
- 🔊 **Auto-Playback** - Hear your voice note immediately
- 💾 **One-Click Download** - Save as WAV file

## 📋 Requirements

- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- PyTorch 2.5+ (CPU version is sufficient)
- ~500MB disk space for model weights (auto-downloaded on first run)

## 🚀 Installation

### Option 1: Using pip

```bash
# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Using uv (faster)

```bash
# Install uv if you haven't
pip install uv

# Install dependencies
uv pip install -r requirements.txt
```

### Option 3: Direct install

```bash
pip install pocket-tts gradio scipy numpy torch
```

## 🎮 Usage

### Starting the Application

```bash
python app.py
```

The application will:
1. Open your browser automatically at `http://localhost:7860`
2. Download the model on first run (~500MB, cached for future use)
3. Display the status when ready

### Generating Voice Notes

1. **Enter your text** in the large text box
2. **Select a voice** from the dropdown (or upload custom audio)
3. **Choose an expression** style (optional)
4. **Click "Generate Voice Note"**
5. **Listen** to the auto-playing audio
6. **Download** using the button if desired

## 🧬 Voice Cloning

Create a personalized voice by uploading a reference audio:

1. Click **"Voice Cloning (Optional)"** to expand
2. Upload or record **5-30 seconds** of clear speech
3. The custom voice will override the dropdown selection

### Tips for Best Results

- Use **high-quality audio** (minimize background noise)
- **Single speaker** only
- Clear, natural speech (not too fast/slow)
- WAV or MP3 format works best

## 🎭 Expression Styles

The model captures prosody from the reference audio. Expression tags add hints:

| Style | Effect |
|-------|--------|
| 🎯 Neutral | Natural, balanced tone |
| 😊 Happy | Cheerful, upbeat delivery |
| 😢 Sad | Melancholic, somber tone |
| 🎉 Excited | Enthusiastic, energetic |
| 😌 Calm | Peaceful, relaxed |
| 😠 Angry | Intense, frustrated |
| 😱 Surprised | Amazed, astonished |
| 💭 Thoughtful | Contemplative, pensive |
| 💪 Confident | Assertive, bold |
| 🤗 Warm | Friendly, inviting |

> **Note:** For stronger emotional effects, use a reference audio with the desired emotion.

## 🎙️ Available Voices

| Voice | Description |
|-------|-------------|
| Alba | Casual female voice |
| Marius | Male voice |
| Javert | Male voice |
| Jean | Male voice |
| Fantine | Female voice |
| Cosette | Expressive female voice |
| Eponine | Female voice |
| Azelma | Female voice |

## 🔧 Configuration

Edit these settings in `app.py`:

```python
# Server settings (in main() function)
app.launch(
    server_name="0.0.0.0",  # Change to "127.0.0.1" for localhost only
    server_port=7860,       # Change port if needed
    share=False,            # Set True for public Gradio link
    inbrowser=True,         # Auto-open browser
)

# Model settings (in load_model_with_progress())
TTSModel.load_model(
    temp=0.7,           # Higher = more variation (0.0-1.0)
    eos_threshold=-4.0  # End-of-speech detection sensitivity
)
```

## 📁 Project Structure

```
kyutai-voice-note-generator/
├── app.py              # Main application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## ⚠️ Important Notes

- **First Run:** Model download takes 1-2 minutes depending on connection
- **Memory:** Uses ~2GB RAM when model is loaded
- **CPU Cores:** Uses only 2 CPU cores for generation
- **Audio Format:** Outputs 24kHz WAV audio

## 📜 License & Terms

This application uses Kyutai Pocket TTS, which is subject to Kyutai's terms of use:

- ✅ Personal projects and experimentation
- ✅ Creating voice notes for legitimate purposes
- ❌ Voice impersonation without consent
- ❌ Generating harmful, fraudulent, or deceptive content
- ❌ Commercial use may require additional licensing

See [Kyutai's Prohibited Use Policy](https://github.com/kyutai-labs/pocket-tts#prohibited-use) for details.

## 🙏 Acknowledgments

- [Kyutai Labs](https://kyutai.org/) for the amazing Pocket TTS model
- [Gradio](https://gradio.app/) for the beautiful UI framework
- Voice samples from the [Kyutai TTS Voices](https://huggingface.co/kyutai/tts-voices) collection

---

<div align="center">
Made with ❤️ using Kyutai Pocket TTS
</div>
