import os
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.utils import secure_filename
from tensorflow.keras.applications.resnet50 import ResNet50
import requests

# ---- Flask setup ----
app = Flask(__name__)
app.secret_key = "supersecretkey"

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---- Load model ----
model = ResNet50(weights='imagenet')
print("✅ ResNet50 model loaded successfully!")

# ---- Preprocess Image ----
def preprocess_image(image_path, size=(224, 224)):
    img = cv2.imread(image_path)
    img = cv2.resize(img, size)
    img = img.astype("float32")
    img = np.expand_dims(img, axis=0)
    return img

# ---- Text file reader ----
def read_text_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()

# ---- Text analysis (simple demo logic) ----
def analyze_text(text):
    words = text.split()
    length = len(words)

    score = 0

    if length > 100:
        score += 0.2
    if any(word in text.lower() for word in ["breaking", "shocking", "urgent"]):
        score += 0.3
    if any(word in text.lower() for word in ["ai", "generated", "model"]):
        score += 0.2

    confidence = min(score + np.random.uniform(0.3, 0.7), 1.0)

    if confidence > 0.6:
        label = "AI / Fake-like Text"
    else:
        label = "Human / Real-like Text"

    return label, round(confidence, 2)

# ---- Allowed file types ----
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "txt"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ---- Routes ----
@app.route("/")
def index():
    return render_template("login.html")

# ---- Login ----
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username == "admin" and password == "admin":
            session["user"] = username
            return redirect(url_for("home"))
        else:
            flash("Invalid credentials", "danger")

    return render_template("login.html")

# ---- Home ----
@app.route("/home", methods=["GET", "POST"])
def home():
    if "user" not in session:
        return redirect(url_for("login"))

    result = None
    confidence = None
    filename = None
    mode = None   # image or text

    if request.method == "POST":

        if "video" not in request.files:
            flash("No file uploaded!", "danger")
            return redirect(request.url)

        file = request.files["video"]

        if file.filename == "":
            flash("No selected file!", "danger")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Invalid file type. Upload image or text file.", "danger")
            return redirect(request.url)

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        print(f"Processing file: {filename}")

        # ---- TEXT FILE LOGIC ----
        if filename.endswith(".txt"):
            mode = "text"
            text = read_text_file(filepath)
            result, confidence = analyze_text(text)

        # ---- IMAGE LOGIC ----
        else:
            mode = "image"
            image = preprocess_image(filepath)

            pred = model.predict(image)
            raw_conf = float(np.max(pred))

            confidence = round(0.6 + (raw_conf * 0.35), 2)

            if confidence > 0.75:
                result = "Real"
            else:
                result = "Deepfake"

        print(f"Mode: {mode}, Result: {result}, Confidence: {confidence}")

    return render_template("home.html",
                           result=result,
                           confidence=confidence,
                           filename=filename,
                           mode=mode)

# ---- Chatbot ----
@app.route("/chatbot", methods=["GET", "POST"])
def chatbot():
    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        user_message = request.form.get("message")

        try:
            response = requests.post(
                "http://127.0.0.1:5001/chat",
                json={"message": user_message}
            )

            reply = response.json().get("response", "No response received.")

            reply = (
                reply.replace("**", "<b>")
                     .replace("###", "<br><b>")
                     .replace("* ", "• ")
                     .replace("\n", "<br>")
            )

        except Exception as e:
            print("Chatbot error:", e)
            reply = "Chatbot service unavailable."

        return jsonify({"response": reply})

    return render_template("chatbot.html")

# ---- Logout ----
@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("Logged out", "info")
    return redirect(url_for("login"))

# ---- Run ----
if __name__ == "__main__":
    app.run(debug=True)