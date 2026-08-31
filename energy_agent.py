import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Load the structured market data
data = pd.read_csv("market_data.csv")

# 2. Clean the data
data["timestamp"] = pd.to_datetime(data["timestamp"])
data = data.drop_duplicates()
data = data.sort_values("timestamp")

# 3. Create an additional useful feature
data["wind_share"] = data["wind_generation_mw"] / data["demand_mw"]

print("Market data loaded successfully:")
print(data)

# 4. Create visualisations
sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# Electricity and gas prices
axes[0, 0].plot(
    data["timestamp"],
    data["day_ahead_price_eur_mwh"],
    label="Electricity price"
)

axes[0, 0].plot(
    data["timestamp"],
    data["gas_price_eur_mwh"],
    label="Gas price"
)

axes[0, 0].set_title("Energy Price Movement")
axes[0, 0].set_ylabel("Price (EUR/MWh)")
axes[0, 0].legend()

# Demand and wind generation
axes[0, 1].plot(
    data["timestamp"],
    data["demand_mw"],
    label="Electricity demand"
)

axes[0, 1].plot(
    data["timestamp"],
    data["wind_generation_mw"],
    label="Wind generation"
)

axes[0, 1].set_title("Demand and Wind Generation")
axes[0, 1].set_ylabel("Energy (MW)")
axes[0, 1].legend()

# Wind generation versus electricity price
sns.scatterplot(
    data=data,
    x="wind_generation_mw",
    y="day_ahead_price_eur_mwh",
    ax=axes[1, 0]
)

axes[1, 0].set_title("Wind Generation vs Electricity Price")
axes[1, 0].set_xlabel("Wind generation (MW)")
axes[1, 0].set_ylabel("Electricity price (EUR/MWh)")

# Correlation heatmap
correlation_columns = [
    "demand_mw",
    "wind_generation_mw",
    "gas_price_eur_mwh",
    "day_ahead_price_eur_mwh",
    "temperature_c"
]

correlations = data[correlation_columns].corr()

sns.heatmap(
    correlations,
    annot=True,
    cmap="coolwarm",
    ax=axes[1, 1]
)

axes[1, 1].set_title("Market Data Correlations")

plt.tight_layout()
plt.savefig("energy_market_dashboard.png")

print("\nDashboard saved as energy_market_dashboard.png")

# 5. Read the unstructured market bulletin
bulletin = Path("market_bulletins.txt").read_text(encoding="utf-8")

print("\nMarket bulletin:")
print(bulletin)

# ---------------------------------------
# LLM-powered multi-step research agent
# ---------------------------------------

import os
import json
import requests


def ask_llm(prompt):
    """
    Sends a prompt from Python to Google Gemini
    and receives a structured JSON response.
    """

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print("\nNo Gemini API key found.")
        return None

    response = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent",
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json"
        },
        json={
            "contents": [
                {
                    "parts": [
                        {
                            "text": (
                                "Return only valid JSON. "
                                "Do not include markdown formatting.\n\n"
                                + prompt
                            )
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json"
            }
        },
        timeout=60
    )

    if response.status_code != 200:
        print("\nGemini API error:")
        print(response.text)
        return None

    result = response.json()

    text_answer = (
        result["candidates"][0]["content"]["parts"][0]["text"]
    )

    return json.loads(text_answer)


def energy_research_agent(bulletin, data):
    """
    Multi-step agent workflow:

    Step 1: Extract information from the bulletin.
    Step 2: Compare it with numerical market data.
    Step 3: Generate a research report.
    """

    # Step 1: Extract structured facts from unstructured text
    extracted_facts = ask_llm(
        f"""
        Read this market bulletin and extract the important events.

        Return JSON using this structure:

        {{
            "events": [
                {{
                    "category": "...",
                    "summary": "...",
                    "possible_effect": "...",
                    "confidence": 0.0
                }}
            ]
        }}

        Market bulletin:
        {bulletin}
        """
    )

    if extracted_facts is None:
        return

    # Step 2: Calculate numerical evidence from the CSV data
    numerical_evidence = {
        "average_demand_mw": round(data["demand_mw"].mean(), 2),
        "average_wind_generation_mw": round(
            data["wind_generation_mw"].mean(), 2
        ),
        "average_electricity_price": round(
            data["day_ahead_price_eur_mwh"].mean(), 2
        ),
        "wind_price_correlation": round(
            data["wind_generation_mw"].corr(
                data["day_ahead_price_eur_mwh"]
            ),
            2
        )
    }

    # Step 3: Ask the LLM to create a final evidence-based report
    final_report = ask_llm(
        f"""
        Create a short energy-market research report using the information below.

        Separate evidence from assumptions.

        Return JSON using this structure:

        {{
            "summary": "...",
            "evidence": ["...", "..."],
            "risks": ["...", "..."],
            "next_steps": ["...", "..."]
        }}

        Extracted bulletin facts:
        {json.dumps(extracted_facts, indent=2)}

        Numerical evidence:
        {json.dumps(numerical_evidence, indent=2)}
        """
    )

    if final_report is None:
        return

    complete_report = {
        "extracted_facts": extracted_facts,
        "numerical_evidence": numerical_evidence,
        "final_report": final_report
    }

    with open("agent_report.json", "w", encoding="utf-8") as file:
        json.dump(complete_report, file, indent=4)

    print("\nLLM agent completed successfully.")
    print("The report was saved as agent_report.json")


# Run the multi-step agent
energy_research_agent(bulletin, data)