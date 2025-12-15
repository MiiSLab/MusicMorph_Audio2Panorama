# Audio-Driven 360° Panoramic Scene Generator

An intelligent system that transforms audio input into immersive 360-degree panoramic environments. By bridging audio analysis, Large Language Models (LLMs), and Latent Diffusion Models, this system generates visual scenes that perfectly align with the atmosphere, style, and rhythm of the music.

## Visual Pamoramas by Music Genre
![Music Style to Panorama Demo](audio2pano.gif)

## Overview

This project aims to create a synesthetic experience where visual environments react to auditory stimuli. The system analyzes uploaded music tracks to extract core features (such as rhythm and genre), enriches these features into descriptive visual prompts using GPT-4, and finally generates high-fidelity 360° panoramic images using the Diffusion360 model.

Additionally, the system provides a **Scene Editing Module**, allowing users to manually input text to generate customized scenes or fine-tune the audio-generated results.

## Key Features

* **Audio-Reactive Visualization**: Automatically aligns visual aesthetics with music atmosphere using advanced audio feature extraction.
* **Intelligent Prompt Expansion**: Leverages GPT-4 to translate technical audio tags (e.g., "Pop", "Instrumental") into rich, narrative visual descriptions.
* **360° Immersion**: Generates seamless 360-degree panoramic images suitable for VR environments or panoramic viewers.
* **Customizable Scene Editing**: Supports direct text input for users to define specific scenes or modify generated concepts manually.



## System Workflow

The generation pipeline consists of three main stages:

### 1. Audio Analysis (M2D)
The system utilizes the **Masked Modeling Duo (M2D)** model to process the input audio.
* **Input**: Raw audio file.
* **Process**: Extracts key musical features including rhythm, melody, and timbre.
* **Output**: Classification of music style tags (e.g., *Pop, Jazz, Instrumental, Upbeat*).

### 2. Visual Conceptualization (GPT-4)
The extracted tags are passed to **GPT-4** for semantic expansion.
* **Input**: Music style tags + Optional user-defined text.
* **Process**: GPT-4 synthesizes the tags into a coherent, descriptive narrative suitable for image generation prompts.
* **Output**: A detailed text prompt describing a visual scene that matches the music's mood.

### 3. Panoramic Generation (Diffusion360)
The descriptive text is rendered into a visual scene using **SD-T2I-360PanoImage**.
* **Input**: Detailed text prompt from GPT-4.
* **Process**: The Diffusion360 model generates a latent representation of the scene and decodes it into a panoramic image.
* **Output**: A high-resolution 360° panoramic image.

## Technologies Used

* **[M2D (Masked Modeling Duo)](https://github.com/nttcslab/m2d)**: For self-supervised learning of audio representations and feature extraction.
* **OpenAI GPT-4**: For natural language processing and prompt engineering.
* **Diffusion360 (SD-T2I-360PanoImage)**: For text-to-image generation specialized in 360-degree equirectangular projection.

## Usage

1.  **Environment Setup**:
    ```bash
    pip install -r m2d/requirements.txt
    ```

2.  **Running the Generator**:
    ```bash
    python demo.py --input "your_audio_file.wav"
    ```

3.  **Custom Editing**:
    To generate a scene from text only:
    ```bash
    python demo.py --text "A futuristic cyberpunk city at sunset" --mode "text-only"
    ```