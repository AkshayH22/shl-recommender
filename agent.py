import json, re, pickle
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
print("Loading catalog...")
with open("catalog_index.pkl", "rb") as f:
    data = pickle.load(f)
VECTORIZER = data["vectorizer"]
MATRIX = data["matrix"]
CATALOG = data["catalog"]

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
llm = genai.GenerativeModel("gemini-1.5-flash")

PROMPT = """You are an SHL assessment recommender.
If the user mentions a job role, recommend 3-5 assessments and set should_recommend=true.
If first message has no role, ask one question and set should_recommend=false.
If user refines, update list and set should_recommend=true.
If off-topic, refuse and set should_recommend=false.
Only use assessments from this list. Never make up URLs.

ASSESSMENTS:
{catalog_context}

CONVERSATION:
{history}

Respond ONLY with JSON, no markdown, no backticks:
{"reply":"message","should_recommend":true,"recommended_names":["Name1"],"end_of_conversation":false}"""

def retrieve(query, top_k=20):
    vec = VECTORIZER.transform([query])
    scores = cosine_similarity(vec, MATRIX).flatten()
    return [CATALOG[i] for i in scores.argsort()[::-1][:top_k]]

def format_catalog(items):
    lines = []
    for a in items:
        types = ",".join(a.get("test_types", []))
        lines.append(f"- Name: {a['name']} | Type: {types} | URL: {a['url']}")
    return "\n".join(lines)

def extract_json(raw):
    raw = raw.strip()
    try:
        return json.loads(raw)
    except:
        pass
    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except:
            pass
    print(f"[agent] parse failed: {raw[:200]}")
    return {"reply": "What role are you hiring for?", "should_recommend": False, "recommended_names": [], "end_of_conversation": False}

def respond(messages):
    query = " ".join(m["content"] for m in messages if m["role"] == "user")[-400:]
    ctx = format_catalog(retrieve(query))
    history = "\n".join(f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}" for m in messages)
    prompt = PROMPT.replace("{catalog_context}", ctx).replace("{history}", history)
    try:
        raw = llm.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(temperature=0.2, max_output_tokens=1000)
        ).text
        print(f"[agent] raw: {raw[:300]}")
        d = extract_json(raw)
        recs = []
        if d.get("should_recommend") and d.get("recommended_names"):
            lookup = {i["name"].lower(): i for i in CATALOG}
            for name in d["recommended_names"][:10]:
                item = lookup.get(name.lower())
                if not item:
                    for k, v in lookup.items():
                        if name.lower() in k or k in name.lower():
                            item = v
                            break
                if item:
                    recs.append({
                        "name": item["name"],
                        "url": item["url"],
                        "test_type": (item.get("test_types") or ["K"])[0]
                    })
        return d.get("reply", "What role are you hiring for?"), recs, d.get("end_of_conversation", False)
    except Exception as e:
        print(f"[agent] error: {e}")
        import traceback; traceback.print_exc()
        return "What role are you hiring for?", [], False
