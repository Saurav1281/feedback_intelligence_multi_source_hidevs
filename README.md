# Multi-Source Feedback Intelligence System

A production-style system to aggregate, analyze, and report on customer feedback from Google Play, App Store, and CSV files.

## Features
- **Multi-Source Aggregation**: Fetches reviews from Play Store API, App Store RSS, and CSV files with intelligent column mapping.
- **Sentiment Analysis**: Uses VADER for real-time sentiment scoring, labeling, and confidence calculation.
- **Topic Modeling**: LDA-based core theme extraction with pre-processing.
- **AI Engine (Groq/RAG)**: Strategic insights and interactive Q&A powered by Llama 3 via Groq.
- **Vector Search**: **FAISS-powered** semantic search with metadata filtering for fast retrieval.
- **Self-Evaluating RAG**: Built-in faithfulness checks for AI responses.
- **Professional Reporting**: One-click PDF report generation with prioritized issues.
- **Robustness**: Centralized logging, retry logic, and comprehensive error handling via decorators.

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Variables**:
   Create a `.env` file in the root directory:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

3. **Run the Dashboard**:
   ```bash
   streamlit run app.py
   ```

## Project Structure
- `app.py`: Main Streamlit dashboard with advanced filtering.
- `src/fetchers.py`: Data ingestion logic for multi-source support.
- `src/analyzer.py`: Sentiment, confidence, trends, and topic modeling.
- `src/vector_db.py`: FAISS vector database management.
- `src/ai_engine.py`: Groq integration, RAG, and self-evaluation.
- `src/reporter.py`: Professional PDF generation.
- `src/utils/logger.py`: Logging and retry decorators for production reliability.
- `data/`: Persistent vector DB storage.

## Testing
- Use the provided `data/feedback_data.csv` to test CSV uploads.
- Enter `com.whatsapp` (Google Play) and `123456789` (App Store) to test live ingestion.
