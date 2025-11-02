# 🧠 Text Summarization with T5-Base

A fine-tuned **T5-Base** model for automatic text summarization, trained on the CNN/DailyMail dataset. This project includes complete training pipeline and an interactive Gradio web interface for generating high-quality summaries.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Training](#training)
- [Evaluation](#evaluation)
- [Web Interface](#web-interface)
- [Results](#results)
- [Requirements](#requirements)
- [License](#license)

## 🎯 Overview

This project implements a state-of-the-art text summarization system using Google's **T5 (Text-to-Text Transfer Transformer)** model. The model is fine-tuned on news articles to generate concise, coherent summaries while preserving key information.

### Key Highlights:
- ✅ Fine-tuned T5-Base model with ~220M parameters
- ✅ Trained on CNN/DailyMail benchmark dataset
- ✅ ROUGE metric evaluation for quality assessment
- ✅ Interactive Gradio web app with customizable parameters
- ✅ GPU/CPU support with automatic device detection
- ✅ Configurable summary length and beam search

## ✨ Features

- **Pre-trained Foundation**: Built on T5-Base from Hugging Face Transformers
- **Custom Training Pipeline**: Complete training, validation, and testing workflow
- **ROUGE Evaluation**: Automatic quality assessment using ROUGE-1, ROUGE-2, and ROUGE-L metrics
- **Interactive UI**: User-friendly Gradio interface with:
  - Text input or file upload (.txt)
  - Adjustable summary length (Short/Medium/Detailed)
  - Beam search width control
  - Real-time ROUGE scores
  - Inference time tracking
- **Mixed Precision Training**: FP16 support for faster training on compatible GPUs

## 📊 Dataset

**CNN/DailyMail Dataset**
- Training samples: ~287K articles (5% sampled for quick experimentation)
- Validation samples: ~13K articles
- Test samples: ~11K articles
- Source: News articles with human-written highlights

The dataset contains news articles paired with multi-sentence summaries, ideal for abstractive summarization tasks.

## 🏗️ Model Architecture

- **Base Model**: `t5-base` (Google)
- **Type**: Sequence-to-Sequence Transformer
- **Input**: Text prefixed with "summarize: "
- **Output**: Generated summary
- **Max Input Length**: 512 tokens
- **Max Target Length**: 128 tokens

### Training Configuration:
```python
Batch Size: 4 (train/eval)
Learning Rate: 5e-5
Epochs: 3
Optimizer: AdamW
Gradient Accumulation: 4 steps
Beam Search: 4 beams (default)
```

## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (optional, for faster training)

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/UsmanAamir01/summary_generator_T5.git
cd summary_generator_T5
```

2. **Install dependencies**
```bash
pip install transformers datasets evaluate sentencepiece accelerate rouge_score streamlit gradio torch pandas
```

Or install all at once:
```bash
pip install -q transformers datasets evaluate sentencepiece accelerate rouge_score streamlit gradio
```

## 💻 Usage

### Quick Start with Pre-trained Model

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load model and tokenizer
model_path = "models/t5_summarization"  # Your trained model path
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

# Generate summary
text = "Your long article text here..."
input_text = "summarize: " + text
inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
summary_ids = model.generate(inputs["input_ids"], max_length=128, num_beams=4)
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
print(summary)
```

### Launch Web Interface

Run the Gradio app directly from the notebook or create a standalone Python script with the Gradio code.

The interface provides:
- **Text input** or **file upload** (.txt)
- **Preset length options**: Short (20-80 tokens), Medium (40-120 tokens), Detailed (60-180 tokens)
- **Beam width adjustment**: Control generation quality vs speed
- **ROUGE metrics**: Automatic evaluation against reference
- **Example prompts**: Pre-loaded examples for quick testing

## 🔧 Training

The training pipeline is organized in the Jupyter notebook `summarizationModel.ipynb`:

### Steps:

1. **Load Dataset**
   - Reads CNN/DailyMail CSV files
   - Samples 5% for quick experimentation (configurable)

2. **Preprocessing**
   - Tokenizes articles and summaries
   - Adds "summarize: " prefix for T5
   - Truncates to max lengths

3. **Training**
   - Fine-tunes T5-Base with Seq2SeqTrainer
   - Evaluates every 500 steps
   - Saves best model based on ROUGE-L score

4. **Saving**
   - Final model saved to `models/t5_summarization/`

### Modify Training Parameters:

Edit these variables in the notebook:
```python
MODEL_NAME = "t5-base"
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 128
TRAIN_BATCH = 4
NUM_EPOCHS = 3
LR = 5e-5
DATASET_SAMPLE_SIZE = 0.05  # Use 5% of data
```

## 📈 Evaluation

The model is evaluated using **ROUGE (Recall-Oriented Understudy for Gisting Evaluation)** metrics:

- **ROUGE-1**: Unigram overlap
- **ROUGE-2**: Bigram overlap  
- **ROUGE-L**: Longest common subsequence

Evaluation happens:
- During training (every 500 steps)
- On test set after training
- In real-time via Gradio interface

## 🖥️ Web Interface

The Gradio app provides an intuitive interface for summarization:

### Features:
- 📝 **Text Input**: Direct typing or paste
- 📂 **File Upload**: Upload `.txt` files
- ⚙️ **Customization**:
  - Summary length presets
  - Beam search width slider
- 📊 **Metrics Display**:
  - Generated summary
  - ROUGE scores
  - Inference time
- 💡 **Example Prompts**: Pre-loaded sample texts

### Launch Command:
```python
demo.launch(share=True)  # Creates public link for sharing
```

## 📦 Requirements

```
transformers>=4.30.0
datasets>=2.0.0
evaluate>=0.4.0
sentencepiece>=0.1.99
accelerate>=0.20.0
rouge_score>=0.1.2
gradio>=3.35.0
torch>=2.0.0
pandas>=1.3.0
```

## 🎯 Results

The model generates abstractive summaries that:
- Capture key information from source text
- Maintain coherence and readability
- Adapt length based on user preferences
- Achieve competitive ROUGE scores on test set

*Note: Exact metrics depend on training duration and dataset size used.*

## 🛠️ Project Structure

```
summary_generator_T5/
│
├── summarizationModel.ipynb    # Main training & inference notebook
├── models/
│   └── t5_summarization/       # Saved model directory
│       ├── config.json
│       ├── pytorch_model.bin
│       └── tokenizer files
└── README.md                   # This file
```

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests
- Improve documentation

## 📄 License

This project is open-source and available under the MIT License.

## 👨‍💻 Author

**Usman Aamir**  
GitHub: [@UsmanAamir01](https://github.com/UsmanAamir01)

## 🙏 Acknowledgments

- **Hugging Face** for Transformers library
- **Google** for T5 model architecture
- **CNN/DailyMail** dataset creators
- **Gradio** team for the web interface framework

---

**⭐ If you find this project helpful, please consider giving it a star!**
