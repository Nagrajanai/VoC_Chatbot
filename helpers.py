import os
import json
from typing import List
from fastapi import APIRouter
from openai import OpenAI
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv()
router = APIRouter()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

client = OpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)

HISTORY_FILE = "history.json"
PROCESSED_FILE = "processed_files_content.json"
SUMMARY_FILE = "calls_summary.json"


def retrieve_from_pinecone(query: str, top_k: int = 5):
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            history = json.load(f)
    else:
        history = []
    last_5 = history[-5:]

    count_keywords = ["how many", "total transcript", "number of transcripts", "total files"]
    if any(k in query.lower() for k in count_keywords):
        total = 0
        if os.path.exists(PROCESSED_FILE):
            with open(PROCESSED_FILE, "r") as f:
                data = json.load(f)
                total = len(data.keys())
        answer = f"There are {total} total transcripts processed."
        
        # Save history
        history.append({"query": query, "answer": answer})
        history = history[-5:]
        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2)
        return answer, [], history

    summary_data = {}
    if os.path.exists(SUMMARY_FILE):
        with open(SUMMARY_FILE, "r") as f:
            summary_data = json.load(f)

    query_embedding = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    ).data[0].embedding

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    contexts = []
    for match in results["matches"]:
        meta = match["metadata"]
        transcript = meta.get("transcript_text", "")
        call_date = meta.get("call_datetime", "")
        speaker = meta.get("speaker", "")
        if transcript and ".mp3" not in transcript:
            contexts.append(f"[Date: {call_date}, Speaker: {speaker}] {transcript}")

    history_context = "\n".join([f"Q: {h['query']} -> A: {h['answer']}" for h in last_5])

    prompt = f"""
You are a highly intelligent assistant. 

You have access to two sources:
1. calls_summary.json → contains "first_call_date", "last_call_date", "last_call_details" for each customer/agent.
2. Pinecone context → contains detailed transcripts and discussions.

Previous Q&A (last 5):
{history_context}

Retrieved call transcripts (top {top_k}):
{contexts}

Call Summary Data (JSON):
{json.dumps(summary_data)}

User Question: {query}

Instructions:
- Replace 'ICANN' with 'IKAN' in all answers.
- If user query is a greeting, respond friendly, ignore transcripts.
- Answer based strictly on retrieved transcripts. If info not found, in call_summary.json then give data from pinecone this was a strict order.
- If talk about details of a call then retrive data from pinecone no need to search from the call_summary.json.
- Provide detailed, structured, and professional response.
- Prioritizing the call date when retriving the data from the pinecone.
- If the query is related with first call or last call then give answer from call_summary.json otherwise strictly retrive data from pinecone.
"""

    # -----------------------
    # Get GPT answer
    # -----------------------
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    answer = completion.choices[0].message.content

    history.append({"query": query, "answer": answer})
    history = history[-5:]
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)

    return answer, contexts, history
