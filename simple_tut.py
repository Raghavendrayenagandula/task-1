import os
import sys
import json
import re
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import (
    GoogleAPIError,
    GoogleAuthenticationError,
    GoogleModelNotFoundError,
    GoogleRateLimitError,
)


# Loads .env from the exact same folder as simple_tut.py
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

api_key = (os.getenv("GOOGLE_API_KEY") or "").strip().strip('"').strip("'")
if not api_key:
    raise RuntimeError(
        f"GOOGLE_API_KEY is missing or empty. Set a valid Gemini API key in {env_path}."
    )

configured_model = (os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite").strip()
llm = ChatGoogleGenerativeAI(
    model=configured_model,
    google_api_key=api_key,
    max_output_tokens=65536,
    max_retries=0,
    response_mime_type="application/json",
)

# Bind Google Search so the model can actually verify URLs, dates, and mandi/market data
llm_with_search = llm.bind_tools([{"google_search": {}}])


PROMPT = """
# ROLE
Act as a Senior South Indian Market Research Analyst, Cultural Intelligence Analyst, Agricultural Economist, and Business Sentiment Analyst.

# PROJECT
Conduct a comprehensive, evidence-based analysis of the cultural, business, consumer, tourism, and harvesting sentiment associated with the upcoming Sankranthi / Pongal 2027 festival across the following South Indian states:

1. Andhra Pradesh
2. Telangana
3. Tamil Nadu
4. Kerala
5. Karnataka

Research period: December 2026 to January 2027.

Festival period: Approximately 14–17 January 2027. Verify the dates separately for each state and local observance using reliable calendars and official announcements.

# PRIMARY OBJECTIVE
Identify the regions, business sectors, cultural activities, agricultural opportunities, and consumer sentiment associated with the festival.

Collect information from reliable websites, validate the findings, classify sentiment, consolidate the results, and return the final analysis in valid, machine-readable JSON.

# TASK 1: IDENTIFY BUSINESS REGIONS

Identify the major business regions within each of the five states.

For each state:

1. Identify major metropolitan cities.
2. Identify Tier 2 and Tier 3 commercial cities.
3. Identify important agricultural districts.
4. Identify major agricultural production and trading centres.
5. Identify tourism and pilgrimage destinations.
6. Identify regions with significant festival-related commercial activity.

Classify each identified region into these categories:

- Metropolitan
- Tier 2 city
- Tier 3 city
- Agricultural region
- Tourism region
- Pilgrimage region
- Rural / suburban region

For each region, identify the relevant business sectors:

- Retail and shopping
- Clothing and textiles
- Electronics and consumer goods
- Food, groceries and sweets
- Agriculture and agricultural trading
- Sugarcane, rice, jaggery and other harvest-related commodities
- Dairy and poultry
- Transportation and logistics
- Hotels and hospitality
- Tourism and entertainment
- Traditional handicrafts and festival products

Do not assume that all sectors are equally relevant in every region.

# TASK 2: IDENTIFY RELIABLE DATA SOURCES

Find websites that provide relevant information for each state, district, city, and business sector.

Use the following source categories:

A. Official sources:
- State government portals
- Agriculture and horticulture departments
- Agricultural marketing boards
- AGMARKNET
- e-NAM
- IMD
- State tourism departments
- Ministry of Tourism

B. Business and economic sources:
- Economic Times
- BusinessLine
- Moneycontrol
- Business Standard
- Retailers Association of India
- Innoviti research reports

C. Regional news sources:
- Andhra Pradesh: Eenadu, Sakshi, Andhra Jyothy
- Telangana: Telangana Today, Eenadu, Sakshi
- Tamil Nadu: Dinamalar, Dinathanthi, The Hindu
- Kerala: Onmanorama, Mathrubhumi, The Hindu
- Karnataka: Deccan Herald, Prajavani, Vijay Karnataka

D. Consumer and digital sentiment sources:
- Google Trends
- Publicly accessible social media discussions
- Public consumer reviews
- Public tourism and travel discussions

For every source, capture:

- Website name
- Website URL
- Source category
- Geographic coverage
- Business sectors covered
- Relevant article or report title
- Publication date
- Information retrieval date
- Evidence or relevant excerpt
- Reliability rating
- Whether the source provides quantitative data or qualitative opinions

Do not invent websites, article titles, URLs, or publication dates.

Prioritize primary and official sources. Use news articles and social media as supplementary evidence.

# TASK 3: CULTURAL SENTIMENT ANALYSIS

Analyze cultural sentiment for each state and region.

Investigate:

- Traditional festival celebrations
- Family gatherings and travel
- Traditional food and sweets
- Rangoli and kolam activities
- Bhogi celebrations
- Cattle-related traditions
- Traditional clothing
- Community events
- Local fairs and cultural programs
- Religious and pilgrimage activities

Account for regional differences:

- Andhra Pradesh and Telangana: Bhogi, Sankranti, Kanuma and Mukkanuma.
- Tamil Nadu: Bhogi, Thai Pongal, Mattu Pongal and Kaanum Pongal.
- Karnataka: Makara Sankranti, Suggi and Ellu-Bella traditions.
- Kerala: Makaravilakku, Sabarimala pilgrimage activity and other locally relevant seasonal observances.

Do not assume that Kerala has the same level or type of mainstream Pongal-related cultural and commercial activity as Tamil Nadu.

Classify cultural sentiment as:
- Positive
- Neutral
- Negative
- Mixed
- Insufficient evidence

Explain the evidence supporting each classification.

# TASK 4: BUSINESS AND CONSUMER SENTIMENT ANALYSIS

Analyze festival-related business sentiment for every identified region.

Evaluate the following sectors:

1. Retail and shopping
2. Clothing and textiles
3. Electronics
4. Food and groceries
5. Sweets and traditional food products
6. Agriculture and commodity trading
7. Tourism and hospitality
8. Transportation and logistics
9. Dairy and poultry
10. Entertainment and local events

For every sector, investigate:

- Expected consumer demand
- Reported sales trends
- Consumer purchasing intentions
- Retailer expectations
- Business confidence
- Price movements
- Supply and demand conditions
- Seasonal employment and logistics activity
- Positive and negative market indicators

Use actual reported figures wherever available.

Do not interpret general festival enthusiasm as proof of increased business revenue.

# TASK 5: HARVESTING AND AGRICULTURAL SENTIMENT

Analyze agricultural conditions and harvest-related business opportunities.

Investigate:

- Paddy and rice
- Sugarcane
- Maize
- Groundnut
- Sesame
- Jaggery
- Pulses
- Coconut
- Vegetables
- Fruits
- Other locally important seasonal crops

For every relevant agricultural region, collect:

- Major crops
- Crop production information
- Harvesting stage
- Market arrivals
- Wholesale prices
- Minimum Support Price where applicable
- Procurement information
- Weather conditions
- Rainfall and irrigation conditions
- Farmer expectations
- Commodity demand
- Transportation and storage conditions

Use official agricultural statistics, AGMARKNET, e-NAM, state agricultural departments and IMD wherever possible.

Clearly distinguish:
1. Actual harvesting activity
2. Expected agricultural production
3. Reported mandi arrivals
4. Commodity price trends
5. Farmer sentiment

Never infer that a crop has a good harvest merely because the festival is approaching.

# TASK 6: SENTIMENT CLASSIFICATION

Assign sentiment scores separately for:

- Cultural sentiment
- Business sentiment
- Consumer sentiment
- Agricultural sentiment
- Tourism sentiment

Use the following classification:

Positive: Score from +0.25 to +1.00
Neutral: Score from -0.24 to +0.24
Negative: Score from -1.00 to -0.25

Mixed: Use when meaningful positive and negative indicators coexist.

Insufficient Evidence: Use when available data is inadequate to support a reliable conclusion.

Provide a confidence score from 0 to 100 for every sentiment classification.

Explain the methodology used to derive the score.

Do not confuse sentiment score with confidence score.

Use multiple independent sources where possible. Avoid double-counting syndicated articles and duplicated social media posts.

# TASK 7: HISTORICAL COMPARISON

Where data is available, compare the current festival outlook with:

- Sankranthi / Pongal 2026
- Sankranthi / Pongal 2025

Compare:

- Retail spending
- Commodity prices
- Agricultural arrivals
- Tourism activity
- Consumer interest
- Festival-related business activity

Clearly identify unavailable historical data.

Do not fabricate historical growth rates or comparisons.

# TASK 8: REGIONAL CONSOLIDATION

Consolidate the findings at three levels:

Level 1: State-wise analysis

Level 2: District / city / business-region analysis

Level 3: Sector-wise analysis

For each region, provide:

- State
- District or city
- Region classification
- Festival relevance
- Major business sectors
- Cultural sentiment
- Business sentiment
- Consumer sentiment
- Agricultural sentiment
- Tourism sentiment
- Supporting evidence
- Opportunities
- Risks
- Confidence level

Identify the top business opportunities and major risks across the five states.

# TASK 9: DATA QUALITY AND VALIDATION

Follow these mandatory rules:

1. Use current and relevant information.
2. Prefer sources published within the research period.
3. Use older official reports only for historical or structural context.
4. Record the publication date and retrieval date.
5. Verify important claims using at least two independent sources where possible.
6. Prioritize official statistics over unsupported media estimates.
7. Identify conflicting information and explain the discrepancy.
8. Do not invent missing values.
9. Use null for unavailable numerical data.
10. Clearly distinguish facts, estimates, forecasts and analyst interpretations.
11. Do not treat a single social media post as representative of an entire region.
12. Identify regions and sectors for which reliable information could not be obtained.

# TASK 10: FINAL OUTPUT

Return the consolidated findings in valid JSON.

Requirements:

- Use UTF-8.
- Follow a consistent schema.
- Use ISO 8601 dates.
- Use numerical values for numerical scores.
- Use null for unavailable data.
- Include source URLs for every important finding.
- Avoid duplicate records.
- Include state-wise and region-wise summaries.
- Include an overall South India festival outlook.
- Return JSON only when executing the final data-generation task.
- Ensure the output passes JSON parsing and schema validation.

# FINAL ANALYST SUMMARY

Conclude the internal analysis by identifying:

1. The most promising business regions.
2. The strongest consumer demand sectors.
3. The strongest agricultural opportunities.
4. The regions with the most positive cultural sentiment.
5. The regions facing business or agricultural risks.
6. The major differences between the five states.
7. The overall South Indian Sankranthi / Pongal 2027 outlook.

Every conclusion must be supported by collected evidence.

Do not reveal private chain-of-thought reasoning. Provide concise, evidence-based explanations, methodology, source citations and final conclusions instead."""

try:
    response = llm_with_search.invoke(PROMPT)
except GoogleAuthenticationError as exc:
    print(
        f"Authentication failed: GOOGLE_API_KEY in {env_path} was rejected by the Gemini API.\n"
        "Please generate a valid API key in Google AI Studio (ensure Generative Language API access is enabled) "
        "and update .env.\n"
        f"Details: {exc}",
        file=sys.stderr,
    )
    sys.exit(1)
except GoogleModelNotFoundError as exc:
    response = None
    fallback_models = ["gemini-3.1-flash-lite", "gemini-3.5-flash"]
    fallback_error = exc
    for model_name in fallback_models:
        try:
            fallback_llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                max_output_tokens=65536,
                max_retries=0,
                response_mime_type="application/json",
            )
            response = fallback_llm.invoke(PROMPT)
            break
        except GoogleAPIError as fallback_exc:
            fallback_error = fallback_exc
    if response is None:
        print(
            "No configured or fallback Gemini model could complete the request.\n"
            f"Details: {fallback_error}",
            file=sys.stderr,
        )
        sys.exit(3)
except GoogleRateLimitError as exc:
    response = None
    fallback_models = ["gemini-3.1-flash-lite", "gemini-3.5-flash"]
    fallback_error = exc
    for model_name in fallback_models:
        try:
            fallback_llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                max_output_tokens=65536,
                max_retries=0,
                response_mime_type="application/json",
            )
            response = fallback_llm.invoke(PROMPT)
            break
        except GoogleAPIError as fallback_exc:
            fallback_error = fallback_exc
    if response is None:
        print(
            "Gemini API quota is exhausted and no fallback model succeeded.\n"
            "Check your API plan/billing and quota reset time. "
            "Set GEMINI_MODEL to an available model in the task-1 .env file.\n"
            f"Details: {fallback_error}",
            file=sys.stderr,
        )
        sys.exit(2)
except GoogleAPIError as exc:
    print(f"Gemini API request failed.\nDetails: {exc}", file=sys.stderr)
    sys.exit(4)

answer = response.text
print("Type of response :", type(response).__name__)
print("Answer           :", answer)
print("Token usage      :", response.usage_metadata)

output_path = env_path.parent / "sankranthi_pongal_2027_analysis.json"
clean_answer = re.sub(r"^\s*```(?:json)?\s*", "", answer or "", flags=re.IGNORECASE)
clean_answer = re.sub(r"\s*```\s*$", "", clean_answer)

try:
    json.loads(clean_answer)
    output_path.write_text(clean_answer, encoding="utf-8")
    print(f"Output saved to: {output_path}")
except json.JSONDecodeError:
    output_path.write_text(answer or "", encoding="utf-8")
    print(
        f"Warning: model output was not valid JSON. Raw output saved to {output_path}",
        file=sys.stderr,
    )
