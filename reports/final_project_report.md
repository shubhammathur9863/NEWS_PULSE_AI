# NEWS\_PULSE\_AI

*Feel the Pulse. Understand the World.*

### Multilingual AI-Powered News Intelligence Platform

**Author:** Shubham Mathur

**Project Duration:** November 2026 – Present

**Dataset Snapshot:** 25 November 2026

**Project Type:** Data Science, NLP and Generative AI

---

## 1\. Project Overview

NEWS\_PULSE\_AI is an end-to-end multilingual news intelligence platform designed to collect, extract, analyse and summarise online news articles from multiple publishers.

The project addresses information overload, language barriers, unstructured news content and the difficulty of manually analysing large volumes of information.

Its primary objective is to transform raw news articles into structured, searchable and analytically useful information through data processing, pretrained AI models and interactive visualisation.

The current implementation uses real-world news collected on 25 November 2026 rather than a continuously updated production news service.

---

## 2\. System Architecture and Technology Stack

### Processing Pipeline

![NEWS\_PULSE\_AI System Architecture](figures/system_architecture.png)

The processing pipeline integrates news collection, article extraction, data preprocessing, multilingual NLP, sentiment research, AI summarisation, structured data extraction and SQLite database management.

A separate deployment database is designed to provide processed data to the interactive Streamlit dashboard.

### Technology Selection

| Technology | Purpose and Selection Reason |
| :---- | :---- |
| Python | Flexible ecosystem for data science and AI |
| GDELT API | Multilingual news metadata collection |
| Requests | HTTP requests and webpage retrieval |
| BeautifulSoup | HTML parsing and article extraction |
| Pandas | Data manipulation, cleaning and analysis |
| NumPy | Numerical operations and weighted aggregation |
| Matplotlib and Seaborn | Statistical visualisation |
| Plotly | Interactive visualisation |
| NLTK and multilingual NLP libraries | Language-specific tokenisation and lexical analysis |
| PyTorch | Transformer model inference |
| Hugging Face Transformers | Access to pretrained multilingual models |
| Scikit-learn | Classification evaluation metrics |
| Gemini API | Multilingual AI summarisation |
| SQLite | Lightweight relational data storage |
| Google Colab | Development and GPU-assisted experimentation |
| Streamlit | Interactive dashboard and application deployment |
| n8n | Workflow prototype; production automation deferred |
| GitHub | Version control and portfolio publishing |

---

## 3\. Data Collection and Article Extraction

News metadata was collected using the GDELT DOC API with India as the search query.

The API configuration included a 24-hour search window, JSON output, descending date ordering and a maximum of 50 metadata records.

### Extraction Results

| Metric | Result |
| :---- | ----: |
| Collected metadata records | 50 |
| Articles selected for extraction | 25 |
| Successfully extracted articles | 18 |
| Failed extractions | 7 |
| Extraction success rate | 72% |
| Extraction failure rate | 28% |

Article content was extracted using HTML parsing and paragraph-based extraction, with fallback logic for different webpage structures.

### Challenges and Solutions

- HTTP 403 errors occurred due to website access restrictions.  
- HTTP 429 errors occurred due to request rate limitations.  
- Request headers, delays and retries were attempted.  
- Website-specific extraction logic was introduced where needed.  
- Failed records were retained with their metadata and error information instead of being silently discarded.

Some access restrictions remained unresolved. The extraction pipeline does not attempt to bypass protected websites.

![Extraction Performance](figures/extraction_performance.png)

---

## 4\. Exploratory Data Analysis and NLP

Exploratory data analysis was performed to understand article length, paragraph distribution, language diversity, publisher distribution and relationships between numerical features.

### Language Distribution

| Language | Successfully Extracted Articles |
| :---- | ----: |
| English | 8 |
| Hindi | 4 |
| Nepali | 2 |
| Russian | 1 |
| Vietnamese | 1 |
| Chinese | 1 |
| French | 1 |
| Total | 18 |

### Key Observations

- Article lengths varied considerably across publishers.  
- The word-count distribution was right-skewed.  
- Long articles were retained because extreme article lengths do not necessarily indicate invalid data.  
- The dataset contained seven languages, requiring multilingual processing techniques.  
- Word count and paragraph count showed a positive relationship.

![Word Count Distribution](figures/article_wordcount_histogram.png)

![Article Length Outliers](figures/article_wordcount_boxplot.png)

![Language Distribution](figures/language_distribution.png)

![Correlation Analysis](figures/correlation_heatmap.png)

### Text Preprocessing

The preprocessing pipeline included:

- Removal of irrelevant promotional and boilerplate content.  
- Whitespace and formatting normalisation.  
- Duplicate content removal.  
- Language-specific tokenisation.  
- Stopword removal for lexical analysis.  
- Correction of identified character-encoding issues.  
- Manual correction of an identified metadata title mismatch.

A Chinese article contained incorrectly decoded characters. The encoding issue was corrected while preserving the original extracted content.

Tokenization and stopword removal were used for exploratory lexical analysis. Context-preserving cleaned text was retained for transformer inference and AI summarisation.

This avoided unnecessarily removing linguistic information required by contextual language models.

---

## 5\. SQLite Database Integration

SQLite was selected because it provides lightweight relational storage without requiring a separate database server.

It is suitable for the current dataset size and portfolio deployment requirements.

### Research Database Structure

| Table | Records | Purpose |
| :---- | ----: | :---- |
| articles | 25 | News metadata |
| article\_content | 25 | Extracted content, NLP results and extraction status |
| article\_sentiment | 18 | Final sentiment predictions |
| article\_summary | 18 | Original-language and English summaries |

### Database Relationships

| Parent Table | Related Table | Relationship |
| :---- | :---- | :---- |
| articles | article\_content | One to zero-or-one |
| articles | article\_sentiment | One to zero-or-one |
| articles | article\_summary | One to zero-or-one |

The article\_id field connects metadata, article content, sentiment predictions and summaries.

Primary keys, foreign keys, uniqueness constraints and validation checks were used to maintain data integrity.

UPSERT operations were implemented to update existing predictions without creating duplicate article records.

Database contents were verified through Python SQLite queries and a database viewer.

### Deployment Database

A separate SQLite database exporter has been prepared for the Streamlit application.

The deployment database is designed to contain:

| Table | Purpose |
| :---- | :---- |
| articles | News metadata |
| article\_content | Extraction statistics |
| article\_summary | Multilingual AI summaries |
| weather\_aqi | Structured weather and air quality records |
| snapshot\_metadata | Dataset export information |

The separation protects the original research database and avoids unnecessarily exposing full scraped article content, token data and research predictions.

The exporter still requires validation against the actual project database before public deployment.

---

## 6\. Multilingual Sentiment Analysis

### 6.1 Why Pretrained Transformers Instead of Traditional ML?

The dataset contained only 18 successfully extracted articles across seven languages.

This was insufficient for reliably training and independently evaluating a supervised multilingual sentiment classifier.

Traditional machine learning algorithms such as Logistic Regression, Naive Bayes and Support Vector Machines generally require labelled training data and numerical text representations such as TF-IDF.

Although these approaches can be effective, conventional bag-of-words and TF-IDF features have limitations in capturing contextual meaning and multilingual semantic relationships.

Training deep learning models from scratch was also considered impractical because of the limited dataset and computational resources.

Pretrained multilingual transformers were therefore selected to leverage linguistic representations learned during large-scale pretraining.

No task-specific model training or fine-tuning was performed.

Traditional ML models were not experimentally evaluated. Therefore, this project does not establish that transformers are universally superior to traditional ML approaches.

### 6.2 Models Evaluated

| Model | Approach |
| :---- | :---- |
| XLM-RoBERTa | Pretrained multilingual sentiment classification |
| mDeBERTa-v3 | Multilingual zero-shot classification using natural language inference |

XLM-RoBERTa checkpoint:

`cardiffnlp/twitter-xlm-roberta-base-sentiment`

mDeBERTa checkpoint:

`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`

XLM-RoBERTa was initially selected because it was already trained for multilingual sentiment classification.

However, its training domain is primarily social media text, which differs from long-form news articles.

mDeBERTa was introduced to evaluate an alternative multilingual zero-shot classification approach.

### 6.3 Token-Length Limitation and Chunking

Both models have a maximum input length of approximately 512 tokens, including required special tokens.

Direct truncation can discard important information from long news articles.

To address this limitation:

- Articles were divided into model-specific token chunks.  
- Each chunk was processed independently.  
- Chunk-level sentiment scores were combined.  
- Token-length-weighted averaging was used so that shorter chunks did not receive the same influence as longer chunks.

Weighted aggregation:

```
Final Score = Sum(Chunk Score × Chunk Token Count)
              / Sum(Chunk Token Count)
```

XLM-RoBERTa processed 60 chunks, while the complete mDeBERTa pipeline processed 73 chunks.

For mDeBERTa, complete article processing increased observed execution time from approximately 2.78 to 11.24 seconds in the experimental environment.

Two article predictions changed after complete article processing, producing 88.89% agreement with the truncated baseline.

Chunking improved article coverage but does not guarantee improved classification accuracy or complete preservation of cross-chunk context.

### 6.4 Evaluation Methodology

AI-assisted reference sentiment labels were prepared for the 18 articles.

The reference distribution was:

- Negative: 7 articles  
- Neutral: 8 articles  
- Positive: 3 articles

Accuracy, macro precision, macro recall, macro F1-score, confusion matrices and classification reports were used for model comparison.

Macro F1-score was considered important because it gives equal importance to each sentiment class despite unequal class frequencies.

### 6.5 Model Comparison

| Metric | XLM-RoBERTa | mDeBERTa |
| :---- | ----: | ----: |
| Accuracy | 66.67% | 66.67% |
| Macro Precision | 47.22% | 77.78% |
| Macro Recall | 52.98% | 75.00% |
| Macro F1-Score | 48.97% | 66.47% |

Although both models achieved identical accuracy, mDeBERTa performed better across the macro-averaged metrics.

XLM-RoBERTa did not correctly identify any positive reference articles.

mDeBERTa identified all three positive reference articles but showed a tendency to classify neutral articles as negative.

Its neutral-class recall was only 25%.

Therefore, mDeBERTa was selected provisionally as the final model for this project.

### 6.6 Final Sentiment Results

| Sentiment | Articles | Percentage |
| :---- | ----: | ----: |
| Negative | 12 | 66.67% |
| Positive | 4 | 22.22% |
| Neutral | 2 | 11.11% |

Average confidence score: 47.44%.

Confidence scores ranged from approximately 36.40% to 62.03%.

These relatively low scores indicate limited separation between predicted sentiment classes.

The confidence scores are uncalibrated and should not be interpreted as probabilities of prediction correctness.

The evaluation dataset is small, and the reference labels were generated using AI-assisted non-blind annotation.

Consequently, the results represent exploratory model comparison rather than independent evidence of generalisable classification performance.

Final mDeBERTa predictions were stored in SQLite. Alternative model predictions were retained in CSV files for reproducibility and comparison.

Sentiment analysis remains part of the project's research and evaluation notebooks but is excluded from the current public dashboard scope.

---

## 7\. AI-Powered Multilingual Summarisation

Gemini was used to generate concise summaries in both the original article language and English.

Model used:

`gemini-3.5-flash-lite`

Generative AI was selected because multilingual abstractive summarisation requires contextual understanding, information selection and coherent natural-language generation.

Training a dedicated summarisation model was outside the current dataset and computational scope.

### Implementation

- Successfully extracted and cleaned articles were retrieved from SQLite.  
- Structured prompts requested factual and neutral summaries.  
- Important dates, names and numerical values were preserved through explicit prompt instructions.  
- Structured JSON output was requested.  
- Retry logic was implemented for temporary API failures.  
- Generated summaries were reviewed for selected factual, numerical and translation inconsistencies.

### Results

| Metric | Result |
| :---- | ----: |
| Articles submitted for summarisation | 18 |
| Successfully generated summaries | 18 |
| Summarisation completion rate | 100% |
| Summary output languages | Original language and English |

The completion rate indicates successful generation, not factual accuracy.

Character-based compression analysis was performed to measure reductions in article length.

![Summary Text Reduction](figures/summary_text_reduction.png)

### Quality Verification and Corrections

| Article ID | Identified Issue | Action Taken |
| :---- | :---- | :---- |
| 5 | Incorrect chronological interpretation of crude oil prices | Corrected the ordering of reported price movements |
| 11 | Conflicting vacancy totals and application deadlines | Highlighted inconsistencies in both summaries |
| 13 | Incorrect conversion of 15,000 crore INR to 15 billion INR | Corrected the amount to 150 billion INR |

Article 11 contained a discrepancy between 200 announced vacancies and 171 vacancies listed across categories. The source also reported conflicting application deadlines.

These inconsistencies were retained transparently rather than inventing missing information.

The official recruitment information was not independently verified.

Article 13 also required correction of attribution to distinguish the author's opinion from a general analytical claim.

Temporary Gemini API errors were handled using retries.

Manual verification improves selected summaries, but does not guarantee complete factual accuracy.

No independent reference summaries were available for formal ROUGE-based evaluation.

---

## 8\. Structured Weather and AQI Data Extraction

A weather and air quality table was successfully extracted during the article extraction stage.

The resulting dataset contained 20 records and five columns:

- City  
- Temperature  
- Weather Condition  
- AQI  
- Air Quality

The extracted data was saved separately as:

`Data/processed/weather_aqi_2026-11-25.csv`

This demonstrates the extraction of structured information from news webpages in addition to unstructured article text.

### Database Integration and Visualisation

The prepared deployment exporter is designed to transfer the existing weather and AQI CSV records into the weather\_aqi table of the deployment SQLite database.

The original CSV and research database will remain unchanged.

Once the deployment snapshot is generated and validated, the Streamlit application can present:

- City-wise temperature information.  
- Weather conditions.  
- Air quality index values and ranges.  
- Air quality categories.  
- Interactive city filters and AQI charts.  
- Historical weather records.

The extracted values represent the dataset snapshot and are not live weather or AQI readings.

Generalised extraction of financial, recruitment and other numerical tables was deferred to future development.

---

## 9\. Major Technical Challenges and Solutions

| Challenge | Approach | Status |
| :---- | :---- | :---- |
| HTTP 403 access restrictions | Request headers and extraction alternatives | Partially unresolved |
| HTTP 429 rate limits | Request delays and retries | Partially unresolved |
| Inconsistent webpage structures | Fallback and website-specific extraction logic | Addressed for selected articles |
| Irrelevant and duplicate content | Boilerplate and duplicate removal | Addressed for identified cases |
| Multilingual encoding problems | Character-encoding correction | Identified issue corrected |
| Transformer input-length limitation | Token-based chunking | Addressed |
| Different chunk lengths | Token-weighted aggregation | Implemented |
| XLM-RoBERTa class imbalance | Alternative model evaluation | Partially addressed |
| Low sentiment confidence | Confidence analysis and transparent reporting | Unresolved model limitation |
| Temporary Gemini API errors | Retry mechanism | Observed failures recovered |
| Numerical translation errors | Manual source comparison | Identified errors corrected |
| Conflicting source information | Explicit discrepancy reporting | Official verification pending |
| SQLite viewer inconsistencies | Direct Python database verification | Database records verified |
| Limited computational resources | Pretrained inference and stored predictions | Current scope supported |
| Unavailable paid n8n access | Deferred production automation | Future development |

---

## 10\. Streamlit Dashboard

**Current Status: Application Code Prepared — Testing and Deployment Pending**

The dashboard is designed to present processed information through a colourful, interactive interface.

### Dashboard Features

| Section | Functionality |
| :---- | :---- |
| Overview | Project statistics and extraction performance |
| News Explorer | Article search, language and publisher filters |
| AI Summaries | Original-language and English summaries |
| Data Analytics | Interactive Plotly visualisations |
| NLP Insights | Word frequency, word clouds and lexical analysis |
| Weather and AQI | Interactive city-wise weather data |
| Database Explorer | Read-only table exploration and CSV downloads |
| About | Project architecture, methodology and limitations |

The dashboard is designed to read precomputed results from the separate deployment SQLite database.

It does not require transformer model inference, GPU resources or Gemini API calls during normal usage.

Sentiment analysis is retained as a research component and excluded from the current dashboard.

This design reduces computational requirements and avoids recurring inference costs during demonstration.

The dashboard will clearly identify the historical dataset snapshot and will not claim to provide live news.

Application testing, database compatibility verification and public deployment remain pending.

---

## 11\. Project Limitations

- The dataset contains only 25 selected articles, of which 18 were successfully extracted.  
- Website restrictions prevented complete data collection.  
- Extracted content may contain residual irrelevant text or incomplete article information.  
- The language distribution is uneven.  
- Sentiment evaluation uses a small, AI-assisted reference dataset rather than independent human annotations.  
- Transformer chunking may lose context between chunks.  
- Sentiment confidence scores are relatively low and uncalibrated.  
- Traditional ML baselines were not experimentally tested.  
- AI summaries may contain undetected factual inaccuracies.  
- Structured extraction is limited to the weather and AQI dataset.  
- SQLite is suitable for the current scope but may require replacement for high-concurrency production workloads.  
- Automated daily updates are not implemented.  
- Public deployment requires appropriate handling of copyrighted article content and sensitive credentials.

---

## 12\. Future Scope

| Improvement | Expected Benefit |
| :---- | :---- |
| Automated news collection using n8n or scheduled Python jobs | Regular data updates |
| Larger multilingual dataset | More representative analysis |
| Independent human-labelled evaluation dataset | More reliable model assessment |
| Traditional ML baseline comparison | Evidence-based algorithm comparison |
| Domain-specific transformer fine-tuning | Potential improvement in news sentiment classification |
| Confidence calibration | More meaningful uncertainty estimates |
| Overlapping chunks or long-context models | Better contextual preservation |
| Automated numerical and factual verification | Improved summary reliability |
| Topic modelling and news categorisation | Better information organisation |
| Semantic duplicate and event detection | Reduced repetitive news coverage |
| Generalised structured data extraction | Broader analytical capabilities |
| PostgreSQL and cloud infrastructure | Improved production scalability |
| Real-time sentiment inference | Continuously updated sentiment analysis |
| Personalised news recommendations | Improved user experience |

Production automation was deferred because the required execution environment and paid n8n access were not available within the current project scope.

The separation of the data processing pipeline, database exporter and dashboard provides a foundation for integrating scheduled data updates in future development.

---

## 13\. Conclusion

NEWS\_PULSE\_AI demonstrates an integrated approach to multilingual news intelligence using data collection, web scraping, exploratory data analysis, NLP, pretrained transformer models, generative AI and relational database management.

The project successfully extracted 18 of 25 selected articles, processed seven languages, compared two multilingual sentiment models and generated 18 multilingual summary records.

mDeBERTa was provisionally selected based on its higher macro F1-score of 66.47% on the project's reference dataset.

The project also demonstrated practical problem-solving through extraction failure tracking, multilingual encoding correction, token-based chunking, model comparison, API retry handling, manual summary verification, structured weather extraction and database integration.

A Streamlit application and deployment database exporter have been prepared to present the processed information through an interactive news intelligence dashboard.

The results should be interpreted within the limitations of the dataset, evaluation methodology and computational environment.

The project prioritises technical transparency, reproducibility and practical implementation over unsupported claims of production readiness or model accuracy.

---

**Developed by Shubham Mathur**

**NEWS\_PULSE\_AI — Feel the Pulse. Understand the World.**