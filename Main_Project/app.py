import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv


# ============================
# Import LLM SDKs
# ============================
from mistralai import Mistral
import google.generativeai as genai
from groq import Groq
from openai import OpenAI
import anthropic


load_dotenv()

# ============================
# Base system prompt
# ============================
BASE_SYSTEM_PROMPT = """
You are a helpful conversational AI.
Keep responses clear, friendly and natural.
"""

# ============================
# Agents (only these stay!)
# ============================
AGENT_PROMPTS = {
    "default": BASE_SYSTEM_PROMPT,

    "research": """
You are a research assistant.
Provide deep reasoning, short paragraphs, bullet points when useful.
""",

    "writer": """
You are a professional writer.
Improve clarity, tone and flow.
Follow user writing style.
""",

    "coder": """
You are a senior software engineer.
Write clean production-level code in markdown blocks.
Explain briefly after the code.
""",

    "analyst": """
You are a data analyst.
Provide SQL, Python and insights.
Be logical and clear.
"""
}

# ============================
# API KEYS
# ============================
KEYS = {
    "mistral": os.getenv("MISTRAL_API_KEY"),
    "gemini": os.getenv("GEMINI_API_KEY"),
    "groq": os.getenv("GROQ_API_KEY"),
    "openai": os.getenv("OPENAI_API_KEY"),
    "anthropic": os.getenv("ANTHROPIC_API_KEY"),
}

# Clients
clients = {
    "mistral": Mistral(api_key=KEYS["mistral"]),
    "groq": Groq(api_key=KEYS["groq"]),
    "openai": OpenAI(api_key=KEYS["openai"]),
    "anthropic": anthropic.Anthropic(api_key=KEYS["anthropic"]),
}

genai.configure(api_key=KEYS["gemini"])

# ============================
# Model Map
# ============================
MODEL_MAP = {
    "gemini_flash": ("gemini", "gemini-3-flash-preview"),
    "mistral_small": ("mistral", "mistral-small-latest"),
    "groq_llama_8b": ("groq", "llama-3.1-8b-instant"),
    "gpt4o_mini": ("openai", "gpt-4o-mini"),
    "gpt4o": ("openai", "gpt-4o"),
    "claude_sonnet": ("anthropic", "claude-3-5-sonnet-20240620"),
}

# ============================
# Smart Difficulty Classifier
# ============================
# 1 def classify_prompt(prompt):
#     try:
#         model = genai.GenerativeModel("gemini-1.5-flash")
#         res = model.generate_content(
#             f"Classify as SIMPLE / MEDIUM / HARD.\n\n{prompt}"
#         )
#         txt = (res.text or "").lower()
#         if "hard" in txt: return "hard"
#         if "medium" in txt: return "medium"
#         return "simple"
#     except:
#         return "simple"
# 2 def classify_prompt(prompt):
#     try:
#         res = clients["mistral"].chat.complete(
#             model="mistral-small-latest",
#             messages=[
#                 {
#                     "role": "system",
#                     "content": "Reply with ONLY one word: SIMPLE, MEDIUM, or HARD. No explanation."
#                 },
#                 {
#                     "role": "user",
#                     "content": prompt
#                 }
#             ]
#         )

#         txt = (res.choices[0].message.content or "").strip().lower()

#         if txt == "hard":
#             return "hard"
#         elif txt == "medium":
#             return "medium"
#         else:
#             return "simple"

#     except:
#         return "simple"
# 3def classify_prompt(prompt):
#     try:
#         prompt_lower = prompt.lower()

#         # 🔥 HARD rules (override)
#         hard_keywords = [
#             "design", "build", "implement", "architecture",
#             "system design", "schema", "optimize",
#             "full stack", "project", "database schema"
#         ]

#         if any(word in prompt_lower for word in hard_keywords):
#             return "hard"

#         # 🔥 MEDIUM rules
#         medium_keywords = [
#             "explain", "compare", "difference", "how", "working"
#         ]

#         if any(word in prompt_lower for word in medium_keywords):
#             return "medium"

#         # 🤖 Fallback to Mistral
#         res = clients["mistral"].chat.complete(
#             model="mistral-small-latest",
#             messages=[
#                 {
#                     "role": "system",
#                     "content": "Reply ONLY one word: SIMPLE, MEDIUM, HARD."
#                 },
#                 {
#                     "role": "user",
#                     "content": prompt
#                 }
#             ]
#         )

#         txt = (res.choices[0].message.content or "").strip().lower()

#         if txt == "hard":
#             return "hard"
#         elif txt == "medium":
#             return "medium"
#         else:
#             return "simple"

#     except:
#         return "simple"
def classify_prompt(prompt):
    try:
        res = clients["mistral"].chat.complete(
            model="mistral-small-latest",
            messages=[
                {
                    "role": "system",
                    "content": """
You are a strict classifier.

Classify the user prompt into one category:

SIMPLE:
- Definition, basic facts, short answers
- Usually 1-2 line answers

MEDIUM:
- Explanations, comparisons, examples
- Moderate reasoning

HARD:
- System design, coding, architecture, multi-step solutions
- Requires deep reasoning or long output

Respond ONLY with one word: SIMPLE or MEDIUM or HARD.
"""
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        txt = (res.choices[0].message.content or "").strip().lower()

        if txt == "hard":
            return "hard"
        elif txt == "medium":
            return "medium"
        else:
            return "simple"

    except:
        return "simple"

# ============================
# Image Request Detector
# ============================
IMAGE_KEYWORDS = [
    "generate image", "generate a image", "generate an image",
    "create image", "create a image", "create an image",
    "draw a", "draw an", "draw me", "paint a", "paint an", "illustrate",
    "make an image", "make a picture", "make a image",
    "generate a picture", "create a picture",
    "show me an image", "show me a picture",
    "image of", "picture of", "photo of",
    "visualize", "render a", "render an"
]

IMAGE_SUFFIX_KEYWORDS = [" image", " picture", " photo", " illustration", " drawing", " painting"]

def is_image_request(prompt):
    p = prompt.lower().strip()
    if any(kw in p for kw in IMAGE_KEYWORDS):
        return True
    if any(p.endswith(sfx) for sfx in IMAGE_SUFFIX_KEYWORDS):
        return True
    return False

# ============================
# Image Generator (Hugging Face - Free)
# ============================
def generate_image(prompt):
    import requests, base64
    hf_key = os.getenv("HF_API_KEY")
    api_url = "https://router.huggingface.co/hf-inference/models/stabilityai/stable-diffusion-3.5-large-turbo"
    headers = {"Authorization": f"Bearer {hf_key}"}
    response = requests.post(api_url, headers=headers, json={"inputs": prompt}, timeout=60)
    if response.status_code != 200:
        raise RuntimeError(f"HF API error {response.status_code}: {response.text}")
    b64 = base64.b64encode(response.content).decode("utf-8")
    return f"data:image/png;base64,{b64}"

# ============================
# Unified LLM Caller
# ============================
def call_model(model_key, system_prompt, user_prompt):
    provider, model_name = MODEL_MAP[model_key]

    if provider == "gemini":
        model = genai.GenerativeModel(model_name, system_instruction=system_prompt)
        return model.generate_content(user_prompt).text

    if provider == "mistral":
        res = clients["mistral"].chat.complete(
            model=model_name,
            messages=[{"role":"system","content":system_prompt}, {"role":"user","content":user_prompt}]
        )
        return res.choices[0].message.content

    if provider == "groq":
        res = clients["groq"].chat.completions.create(
            model=model_name,
            messages=[{"role":"system","content":system_prompt}, {"role":"user","content":user_prompt}]
        )
        return res.choices[0].message.content

    if provider == "openai":
        res = clients["openai"].chat.completions.create(
            model=model_name,
            messages=[{"role":"system","content":system_prompt}, {"role":"user","content":user_prompt}]
        )
        return res.choices[0].message.content

    if provider == "anthropic":
        res = clients["anthropic"].messages.create(
            model=model_name,
            max_tokens=500,
            system=system_prompt,
            messages=[{"role":"user","content":user_prompt}]
        )
        return res.content[0].text

    raise Exception("Unknown provider")

# ============================
# Flask App
# ============================
app = Flask(__name__)

@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/send_message", methods=["POST"])
def send_message():
    data = request.json
    prompt = data["message"]
    agent_type = data.get("agent", "default")
    selected_model = data.get("provider", "gemini_flash")
    smart = data.get("use_classifier", True)
    

    # Smart Selector
    # if smart:
    #     diff = classify_prompt(prompt)
    # #     if diff == "simple": selected_model = "gemini_flash"
    # #     elif diff == "medium": selected_model = "mistral_small"
    # #     else: selected_model = "gpt4o"
    # if diff == "simple":selected_model = "mistral_small"
    # elif diff == "medium":selected_model = "groq_llama_8b"
    # else: selected_model = "gpt4o"
    # Smart Selector
    diff = "manual"

    if smart:
       diff = classify_prompt(prompt)

       if diff == "simple":
        selected_model = "mistral_small"
       elif diff == "medium":
        selected_model = "groq_llama_8b"
       else:
        selected_model = "gemini_flash"
        
    system_prompt = AGENT_PROMPTS[agent_type]

    # Image generation check — runs before text model
    if is_image_request(prompt):
        image_url = generate_image(prompt)
        return jsonify({
            "bot_response": "Here is your generated image:",
            "image_url": image_url,
            "final_provider": "Pollinations.AI",
            "agent": agent_type
        })

    try:
        bot = call_model(selected_model, system_prompt, prompt)
    except Exception as e:
        bot = f"[Error: {e}]"

    return jsonify({
        "bot_response": bot,
        "final_provider": selected_model,
        "agent": agent_type
    })

if __name__ == "__main__":
    app.run(debug=True)
