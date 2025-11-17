from google.api_core import exceptions
import google.generativeai as genai
import os
from dotenv import load_dotenv
from flask import Flask, Response, render_template, request

load_dotenv()

api_key = os.environ.get("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY environment variable not set.")
genai.configure(api_key=api_key)

app = Flask(__name__)

model = None
chat = None


@app.before_request
def initialize_gemini():
    global model, chat
    if model is None:
        # Get supported models
        available_models = [
            m for m in genai.list_models()
            if "generateContent" in m.supported_generation_methods
        ]

        available_model_names = [m.name for m in available_models]

        # Choose best available model
        preferred_models = [
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-1.5-pro",
            "gemini-1.5-flash",
            "gemini-pro"
        ]

        model_name = None
        for m in preferred_models:
            full = f"models/{m}"
            if full in available_model_names:
                model_name = full
                break

        if not model_name:
            raise ValueError("No compatible Gemini model available.")

        print(f"Using model: {model_name}")

        # Creativity settings
        generation_config = {
            "temperature": 0.8,
        }

        model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=generation_config,
        )

        # Start the chat
        chat = model.start_chat(history=[
            {
                "role": "user",
                "parts": (
                    "You are a friendly and helpful assistant. "
                    "Use a conversational and natural tone."
                )
            },
            {
                "role": "model",
                "parts": "Sure! I'm here and ready to help. What's up?"
            }
        ])


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/favicon.ico")
def favicon():
    return "", 204


@app.route("/chat", methods=["POST"])
def handle_chat():
    user_message = request.json["message"]

    def stream_generator():
        try:
            response = chat.send_message(user_message, stream=True)
            for chunk in response:
                yield chunk.text
        except exceptions.ResourceExhausted:
            yield "Rate limit exceeded. Please wait and try again."
        except Exception as e:
            yield f"An error occurred: {e}"

    return Response(stream_generator(), mimetype="text/plain")


if __name__ == "__main__":
    app.run(debug=True)
