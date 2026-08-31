# Energy Market Insight Agent

A Python-based LLM data pipeline that analyses energy-market information.

## What the project does

The project:

1. Loads and cleans structured energy-market data using pandas.
2. Calculates features such as wind-generation share.
3. Creates visualisations using Matplotlib and Seaborn.
4. Reads an unstructured energy-market bulletin.
5. Uses the Google Gemini API to extract structured events from the bulletin.
6. Compares the extracted information with numerical market data.
7. Generates an evidence-based JSON research report.

## Technologies used

- Python
- pandas
- Matplotlib
- Seaborn
- Google Gemini API
- JSON
- REST API requests

## How to run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Set the Gemini API key in PowerShell:

```powershell
$env:GEMINI_API_KEY="your-api-key"
```

Run the project:

```bash
python energy_agent.py
```

## Output files

The program produces:

- `energy_market_dashboard.png`
- `agent_report.json`

## Important limitation

The dataset is synthetic and is used for demonstration purposes. The project is a market research prototype, not an automated trading system.