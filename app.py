import re
from flask import Flask, render_template, request
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForQuestionAnswering, BlipForConditionalGeneration
from werkzeug.utils import secure_filename
import sqlite3
import os
import time

UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}
DATABASE_PATH = "history.db"

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

print("Loading models...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base").to(device)
caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
model.eval()
caption_model.eval()
print(f"Models loaded on {device}")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def init_db():
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS results(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image TEXT,
            question TEXT,
            answer TEXT,
            response_time REAL,
            created_at TEXT
        )
        """
    )
    cursor.execute("PRAGMA table_info(results)")
    columns = [row[1] for row in cursor.fetchall()]
    if "created_at" not in columns:
        cursor.execute("ALTER TABLE results ADD COLUMN created_at TEXT")
    conn.commit()
    conn.close()


def save_history(image_name, question, answer, response_time):
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO results(image, question, answer, response_time, created_at)
        VALUES (?, ?, ?, ?, datetime('now'))
        """,
        (image_name, question, answer, response_time),
    )
    conn.commit()
    conn.close()


def create_upload_folder():
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


@app.route("/", methods=["GET", "POST"])
def index():
    answer = None
    image_path = None
    image_details = None
    response_time = None
    error = None

    if request.method == "POST":
        uploaded_file = request.files.get("image")
        question = request.form.get("question", "").strip()

        if uploaded_file is None or uploaded_file.filename == "":
            error = "Please choose an image to upload."
        elif not allowed_file(uploaded_file.filename):
            error = "Only JPG, JPEG, PNG, and GIF files are allowed."
        elif not question:
            error = "Please enter a question about the image."
        else:
            filename = secure_filename(uploaded_file.filename)
            filename = f"{int(time.time())}_{filename}"
            image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            create_upload_folder()
            uploaded_file.save(image_path)

            image = Image.open(image_path).convert("RGB")

            caption_inputs = caption_processor(images=image, return_tensors="pt").to(device)
            with torch.no_grad():
                caption_output = caption_model.generate(
                    **caption_inputs,
                    max_new_tokens=30,
                    num_beams=5,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            image_details = caption_processor.decode(caption_output[0], skip_special_tokens=True)
            image_details = re.sub(r"\b(\w+)(?:\s+\1\b)+", r"\1", image_details).strip()

            inputs = processor(image, question, return_tensors="pt").to(device)
            start_time = time.time()
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=30,
                    num_beams=5,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            response_time = round(time.time() - start_time, 2)

            answer = processor.decode(output[0], skip_special_tokens=True)
            if any(term in question.lower() for term in ["describe", "detail", "details", "what is in", "what do you see", "what does this"]):
                answer = image_details
            elif not answer or answer.lower().strip() == "none":
                answer = image_details

            save_history(filename, question, answer, response_time)

    return render_template(
        "index.html",
        answer=answer,
        image_path=image_path,
        image_details=image_details,
        time=response_time,
        error=error,
    )


if __name__ == "__main__":
    init_db()
    create_upload_folder()
    app.run(debug=True)
