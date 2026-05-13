# LLM Gynaecological Prescription Pipeline

This project uses Large Language Models (LLMs) to classify gynaecological diagnostic queries and suggest priority levels according to regional protocols.

## Prerequisites

- [uv](https://github.com/astral-sh/uv) installed on your system.
- API Keys for **Groq** and/or **Google AI Studio (Gemini)**.

## Setup

1. **Clone the repository** (if not already done).
2. **Configure Environment Variables**:
   Create a `.env` file in the root directory:
   ```bash
   GROQ_API_KEY=your_groq_api_key_here
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```
3. **Initialize the environment**:
   ```bash
   uv sync
   ```

## Usage

You can run all scripts using `uv run`.

### 1. Data Preprocessing
Cleans and prepares the raw Excel dataset.
```bash
uv run src/preprocessing.py
```

### 2. LLM Classification
Runs the classification pipeline using the configured provider and condition.
```bash
uv run src/llm_classifier.py
```

### 3. Results Visualization
Generates a comparison chart of the experimental conditions.
```bash
uv run src/visualize_results.py
```

## Configuration

You can customize the pipeline in `config.py`:

- **PROVIDER**: Choose between `"groq"` or `"gemini"`.
- **CONDIZIONE**: Experimental condition (`"A"`, `"B"`, or `"C"`).
- **USE_BATCH**: Enable parallel processing (True/False).
- **SAMPLE_SIZE**: Number of rows to process (useful for testing).

## Results

Output files are stored in `data/results/`, categorized by experimental condition.
The comparison chart is saved as `data/results/confronto_condizioni.png`.
