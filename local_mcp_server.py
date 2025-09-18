from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import json

# === Model Config ===
LLM_PATH = r"C:\Users\akhande2\flan-t5-large"  # Change to flan-t5-base if large is too slow
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"🔄 Loading model from: {LLM_PATH}")
try:
    tokenizer = AutoTokenizer.from_pretrained(LLM_PATH, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_PATH, local_files_only=True).to(DEVICE)
    print(f"✅ Model loaded successfully on {DEVICE}")
except Exception as e:
    print(f"❌ Failed to load model from {LLM_PATH}\nError: {e}")
    raise SystemExit

app = FastAPI(title="Local MCP Server")

class LLMRequest(BaseModel):
    action: str
    input: str

def run_model(prompt_text: str, max_new_tokens=500) -> str:
    inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=1500).to(DEVICE)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=0.0)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ==========================
# MCP ACTIONS
# ==========================
@app.post("/mcp")
def mcp_handler(req: LLMRequest):

    # ---------- /generate ----------
    if req.action == "generate":
        # Empty context – skip LLM
        if not req.input.strip():
            return {
                "output": json.dumps({
                    "match_found": False,
                    "message": "No similar incidents found in KB",
                    "recommended_next_steps": []
                }, indent=2)
            }

        # Strict JSON schema instruction
        prompt = f"""
You are an AI assistant specialized in incident analysis.

Analyze the NEW INCIDENT and SIMILAR INCIDENTS CONTEXT.

Return ONLY valid JSON in this EXACT format:
{{
  "match_found": true/false,
  "matching_incidents": [
    {{
      "incident_id": "int",
      "incident_owner": "string",
      "possible_impact": "string",
      "possible_sir_level": "string",
      "possible_root_cause": "string",
      "possible_resolution": "string"
    }}
  ],
  "recommended_next_steps": [
    "step 1",
    "step 2"
  ]
}}

Do not include any text outside JSON.

NEW INCIDENT:
{req.input}
"""
        output = run_model(prompt, max_new_tokens=500)

        # Try parsing JSON safely
        try:
            parsed = json.loads(output)
            return {"output": json.dumps(parsed, indent=2)}
        except:
            return {
                "output": json.dumps({
                    "match_found": False,
                    "error": "Invalid model JSON",
                    "raw_output": output
                }, indent=2)
            }

    # ---------- /summarize ----------
    elif req.action == "summarize":
        if not req.input.strip():
            return {"output": "No content provided for summarization."}

        prompt = f"""
Summarize the following incident context in about 3 paragraphs for executives.
Avoid technical jargon unless necessary.

Context:
{req.input}
"""
        return {"output": run_model(prompt, max_new_tokens=400)}

    # ---------- /chat ----------
    elif req.action == "chat":
        if not req.input.strip():
            return {"output": "No KB context provided."}

        prompt = f"""
You are the KB assistant. Answer the QUESTION based strictly on the provided KB Context.
If the answer is not in the context, say: "I do not have enough information in the KB to answer."

KB Context and Question:
{req.input}
"""
        return {"output": run_model(prompt, max_new_tokens=400)}

    # ---------- /agent ----------
    elif req.action == "agent":
        if not req.input.strip():
            return {"output": json.dumps({
                "summary": "",
                "root_cause": "",
                "resolution": ""
            }, indent=2)}

        prompt = f"""
You are the AI Agent.
Given the USER INPUT and KB CONTEXT:
1. Summarize the input
2. State possible root cause
3. Recommend resolution

Return JSON:
{{"summary":"...","root_cause":"...","resolution":"..."}}

USER INPUT:
{req.input}
"""
        output = run_model(prompt)
        try:
            parsed = json.loads(output)
            return {"output": json.dumps(parsed, indent=2)}
        except:
            return {
                "output": json.dumps({
                    "error":"Invalid JSON",
                    "raw_output": output
                }, indent=2)
            }

    # ---------- Invalid action ----------
    else:
        return {"error": "Unknown action"}

# Run MCP Server
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8080)