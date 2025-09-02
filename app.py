from flask import Flask, render_template, request, send_file
import cv2, os, uuid
import numpy as np
from lane_departure import detect_lanes   # reuse your pipeline

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["file"]
    filename = str(uuid.uuid4()) + "_" + file.filename
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    # if image
    if file.filename.lower().endswith((".jpg", ".png", ".jpeg")):
        img = cv2.imread(filepath)
        result, _, _ = detect_lanes(img)
        outpath = os.path.join(OUTPUT_FOLDER, "result_" + filename + ".jpg")
        cv2.imwrite(outpath, result)
        return send_file(outpath, mimetype="image/jpeg", as_attachment=True)

    # if video
    elif file.filename.lower().endswith((".mp4", ".avi")):
        cap = cv2.VideoCapture(filepath)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        outpath = os.path.join(OUTPUT_FOLDER, "result_" + filename + ".mp4")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(outpath, fourcc, fps, (w, h))
        prev_left, prev_right = None, None

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            result, prev_left, prev_right = detect_lanes(frame, prev_left, prev_right)
            out.write(result)

        cap.release()
        out.release()
        return send_file(outpath, mimetype="video/mp4", as_attachment=True)

    else:
        return "Unsupported file type", 400

if __name__ == "__main__":
    app.run(debug=True)
