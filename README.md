# NEWS_PULSE_AI
*Feel the Pulse. Understand the World.*

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://newspulse-intelligence.streamlit.app/)

**Explore the interactive news intelligence dashboard:**  
https://newspulse-intelligence.streamlit.app/

### Multilingual AI-Powered News Intelligence Platform

**Developed by Shubham Mathur**

![Python](https://img.shields.io/badge/Python-3776AB)
![NLP](https://img.shields.io/badge/NLP-8B5CF6)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![SQLite](https://img.shields.io/badge/SQLite-003B57)
![Gemini](https://img.shields.io/badge/Gemini-4285F4)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B)

## Project Overview

NEWS_PULSE_AI is an end-to-end multilingual news intelligence
platform integrating data collection, web scraping, data analysis,
NLP, transformer-based sentiment analysis, generative AI
summarization and interactive visualization.

## Project Highlights

| Metric | Result |
|---|---:|
| News metadata collected | 50 |
| Articles selected | 25 |
| Successful extractions | 18 |
| Extraction success rate | 72% |
| Languages processed | 7 |
| Sentiment predictions | 18 |
| Bilingual AI summaries | 18 |
| Weather and AQI records | 20 |
| Dashboard sections | 9 |

Dataset snapshot: 25 November 2026.

## System Architecture

![System Architecture](reports/figures/system_architecture.png)

## Key Features

- GDELT API-based news collection.
- Article extraction and failure tracking.
- Multilingual NLP and exploratory data analysis.
- Transformer-based sentiment classification.
- Original-language and English AI summaries.
- Weather and AQI analytics.
- SQLite database integration.
- Interactive Streamlit dashboard.
- Dynamic search and filtering.
- Original article links, including failed extractions.

## Model Performance Comparison

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| XLM-RoBERTa | 66.67% | 47.22% | 52.98% | 48.97% |
| mDeBERTa-v3 | 66.67% | 77.78% | 75.00% | 66.47% |

mDeBERTa-v3 was selected based on its higher macro F1-score.

Evaluation was exploratory and based on 18 AI-assisted
reference labels, not a large independent test dataset.

## Technology Stack

- Python, Pandas, NumPy
- Requests, BeautifulSoup, GDELT API
- PyTorch, Hugging Face Transformers
- Gemini API
- Matplotlib, Seaborn, Plotly
- SQLite, Streamlit
- Google Colab, Jupyter Notebook, VS Code

## Running the Dashboard

Install dependencies:

    pip install -r requirements.txt

Launch the application:

    streamlit run app.py

The dashboard displays previously processed results.
No GPU or Gemini API key is required for dashboard usage.

## Limitations and Future Scope

- Publisher access restrictions.
- Limited sentiment evaluation dataset.
- Potential factual inconsistencies in AI-generated summaries.
- Historical data snapshot.
- Future automated data collection and processing.
- Future GPU-assisted sentiment inference.
- Domain-specific model fine-tuning.

## Project Documentation

[Detailed Project Report](reports/final_project_report.md)

## Author

**Shubham Mathur**

Data Science | Machine Learning | NLP | Generative AI
