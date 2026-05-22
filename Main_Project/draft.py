import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from mistralai import Mistral
from google import genai

# Load env variables
load_dotenv()

# API keys
MISTRAL_KEY = os.getenv("MISTRAL_API_KEY")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

# Clients
mistral_client = Mistral(api_key=MISTRAL_KEY)
gemini_client = genai.Client(api_key=GEMINI_KEY)

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("app.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    model_provider = data.get("provider")
    user_message = data.get("message")

    if model_provider == "mistral":
        response = mistral_client.chat.complete(
            model="mistral-small-latest",  # or allow user selection
            messages=[{"role": "user", "content": user_message}]
        )
        reply = response.choices[0].message.content

    elif model_provider == "gemini":
        response = gemini_client.models.generate_content(
            model="gemini-1.5-flash",
            contents=user_message
        )
        reply = response.text

    else:
        reply = "Unknown model provider!"

    return jsonify({"response": reply})

if __name__ == "__main__":
    app.run(debug=True)
