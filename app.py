import os
import re
import sqlite3
import base64
from datetime import datetime

import cv2
import numpy as np

from flask import (
    Flask,
    request,
    render_template,
    jsonify,
    send_from_directory
)


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)


# ============================================================
# CONFIGURATION
# ============================================================

KNOWN_FACES_DIR = "known_faces"
DB_FILE = "attendance.db"

FACE_SIZE = (200, 200)

# Lower LBPH distance = better match
CONFIDENCE_THRESHOLD = 65


# ============================================================
# DATABASE (SQLite)
# ============================================================

def get_db_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():

    conn = get_db_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            check_in TEXT,
            check_out TEXT,
            UNIQUE(name, date)
        )
    """)

    conn.commit()
    conn.close()


# ============================================================
# FACE DETECTION
# ============================================================

CASCADE_PATH = os.path.join(
    cv2.data.haarcascades,
    "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(
    CASCADE_PATH
)


if face_cascade.empty():
    raise RuntimeError(
        "\nCould not load Haar Cascade.\n"
        f"Path: {CASCADE_PATH}\n\n"
        "Try reinstalling OpenCV with:\n"
        "pip uninstall opencv-python opencv-contrib-python -y\n"
        "pip install opencv-contrib-python\n"
    )


# ============================================================
# LBPH FACE RECOGNIZER
# ============================================================

recognizer = cv2.face.LBPHFaceRecognizer_create()

label_to_name = {}


# ============================================================
# DETECT FACE
# ============================================================

def detect_face(gray_img):

    faces = face_cascade.detectMultiScale(
        gray_img,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    if len(faces) == 0:
        return None

    # Get largest face
    x, y, w, h = max(
        faces,
        key=lambda f: f[2] * f[3]
    )

    face = gray_img[
        y:y + h,
        x:x + w
    ]

    face = cv2.resize(
        face,
        FACE_SIZE
    )

    return face


# ============================================================
# DECODE BASE64 IMAGE
# ============================================================

def decode_base64_image(data_url):

    try:

        header, encoded = data_url.split(",", 1)

        image_bytes = base64.b64decode(
            encoded
        )

        np_array = np.frombuffer(
            image_bytes,
            np.uint8
        )

        image = cv2.imdecode(
            np_array,
            cv2.IMREAD_COLOR
        )

        return image

    except Exception as e:

        print("[IMAGE ERROR]", e)

        return None


# ============================================================
# SAFE FILE NAME
# ============================================================

def safe_filename(name):

    name = name.strip().lower()

    name = name.replace(
        " ",
        "_"
    )

    return re.sub(
        r"[^a-z0-9_\-]",
        "",
        name
    )


# ============================================================
# GET REGISTERED PEOPLE
# ============================================================

def get_registered_people():

    os.makedirs(
        KNOWN_FACES_DIR,
        exist_ok=True
    )

    people = []

    for filename in os.listdir(
        KNOWN_FACES_DIR
    ):

        if filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            name = os.path.splitext(
                filename
            )[0]

            display_name = name.replace(
                "_",
                " "
            ).title()

            people.append({
                "name": display_name,
                "filename": filename,
                "image_url": f"/known_faces/{filename}"
            })

    return sorted(
        people,
        key=lambda person: person["name"].lower()
    )


# ============================================================
# SERVE REGISTERED IMAGES
# ============================================================

@app.route("/known_faces/<filename>")
def serve_known_face(filename):

    return send_from_directory(
        KNOWN_FACES_DIR,
        filename
    )


# ============================================================
# TRAIN FACE RECOGNIZER
# ============================================================

def train_from_known_faces():

    global label_to_name

    faces = []
    labels = []

    label_to_name = {}

    os.makedirs(
        KNOWN_FACES_DIR,
        exist_ok=True
    )

    files = [
        filename
        for filename in os.listdir(
            KNOWN_FACES_DIR
        )
        if filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        )
    ]

    files.sort()

    for index, filename in enumerate(files):

        name = os.path.splitext(
            filename
        )[0]

        image_path = os.path.join(
            KNOWN_FACES_DIR,
            filename
        )

        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            print(
                f"[WARNING] Cannot read: {filename}"
            )

            continue

        face = detect_face(
            image
        )

        if face is None:

            print(
                f"[WARNING] No face found in: {filename}"
            )

            continue

        faces.append(face)

        labels.append(index)

        label_to_name[index] = name

    if len(faces) > 0:

        recognizer.train(
            faces,
            np.array(labels)
        )

        print(
            "[INFO] Face recognizer trained."
        )

        print(
            "[INFO] Registered:",
            list(label_to_name.values())
        )

    else:

        print(
            "[INFO] No registered faces."
        )

    return len(faces)


# ============================================================
# GET TODAY'S ATTENDANCE
# ============================================================

def get_today_attendance():

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )

    conn = get_db_connection()

    rows = conn.execute(
        "SELECT name, date, check_in, check_out "
        "FROM attendance WHERE date = ? ORDER BY check_in",
        (today,)
    ).fetchall()

    conn.close()

    return [dict(row) for row in rows]


# ============================================================
# GET ALL ATTENDANCE RECORDS
# ============================================================

def get_all_attendance():

    conn = get_db_connection()

    rows = conn.execute(
        "SELECT id, name, date, check_in, check_out "
        "FROM attendance ORDER BY date DESC, check_in DESC"
    ).fetchall()

    conn.close()

    return [dict(row) for row in rows]


# ============================================================
# TODAY CHECKED-IN COUNT
# ============================================================

def get_today_checked_in_count():

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )

    conn = get_db_connection()

    row = conn.execute(
        "SELECT COUNT(DISTINCT name) AS count FROM attendance "
        "WHERE date = ? AND check_in IS NOT NULL AND check_in != ''",
        (today,)
    ).fetchone()

    conn.close()

    return row["count"] if row else 0


# ============================================================
# FIND TODAY'S RECORD
# ============================================================

def get_today_record(name):

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )

    conn = get_db_connection()

    row = conn.execute(
        "SELECT name, date, check_in, check_out FROM attendance "
        "WHERE name = ? AND date = ?",
        (name, today)
    ).fetchone()

    conn.close()

    return dict(row) if row else None


# ============================================================
# CHECK IN
# ============================================================

def check_in_person(name):

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )

    current_time = datetime.now().strftime(
        "%H:%M:%S"
    )

    existing = get_today_record(
        name
    )

    if existing:

        return {
            "success": False,
            "already_checked_in": True,
            "date": existing.get("date", today),
            "check_in": existing.get("check_in", ""),
            "check_out": existing.get("check_out", "")
        }

    conn = get_db_connection()

    conn.execute(
        "INSERT INTO attendance (name, date, check_in, check_out) "
        "VALUES (?, ?, ?, ?)",
        (name, today, current_time, "")
    )

    conn.commit()
    conn.close()

    return {
        "success": True,
        "already_checked_in": False,
        "date": today,
        "check_in": current_time,
        "check_out": ""
    }


# ============================================================
# CHECK OUT
# ============================================================

def check_out_person(name):

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )

    current_time = datetime.now().strftime(
        "%H:%M:%S"
    )

    conn = get_db_connection()

    row = conn.execute(
        "SELECT name, date, check_in, check_out FROM attendance "
        "WHERE name = ? AND date = ?",
        (name, today)
    ).fetchone()

    if row is None:

        conn.close()

        return {
            "status": "no_check_in"
        }

    check_in_time = row["check_in"] or ""
    check_out_time = row["check_out"] or ""

    if check_out_time:

        conn.close()

        return {
            "status": "already_checked_out",
            "date": today,
            "check_in": check_in_time,
            "check_out": check_out_time
        }

    conn.execute(
        "UPDATE attendance SET check_out = ? WHERE name = ? AND date = ?",
        (current_time, name, today)
    )

    conn.commit()
    conn.close()

    return {
        "status": "checked_out",
        "date": today,
        "check_in": check_in_time,
        "check_out": current_time
    }


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/records")
def records_page():

    return render_template(
        "records.html"
    )


@app.route("/api/records")
def api_records():

    records = get_all_attendance()

    return jsonify({
        "status": "ok",
        "count": len(records),
        "records": records
    })


@app.route("/")
def index():

    checked_in_count = (
        get_today_checked_in_count()
    )

    attendance = (
        get_today_attendance()
    )

    registered_people = (
        get_registered_people()
    )

    return render_template(
        "index.html",

        checked_in_count=checked_in_count,

        attendance=attendance,

        registered_people=registered_people,

        registered_count=len(registered_people)
    )


# ============================================================
# REGISTER PAGE
# ============================================================

@app.route("/register")
def register_page():

    registered_people = (
        get_registered_people()
    )

    return render_template(
        "register.html",

        registered_count=len(registered_people),

        registered_people=registered_people
    )


# ============================================================
# REGISTER USING CAMERA
# ============================================================

@app.route(
    "/register",
    methods=["POST"]
)
def register_submit():

    try:

        data = request.get_json()

        if not data:

            return jsonify({
                "status": "error",
                "message": "No data received."
            })

        name = data.get(
            "name",
            ""
        ).strip()

        image_data = data.get(
            "image",
            ""
        )

        if not name:

            return jsonify({
                "status": "error",
                "message": "Please enter your name."
            })

        if not image_data.startswith(
            "data:image"
        ):

            return jsonify({
                "status": "error",
                "message": "No image received."
            })

        filename = safe_filename(name)

        if not filename:

            return jsonify({
                "status": "error",
                "message":
                    "Please use a valid name."
            })

        # Prevent duplicate registration
        save_path = os.path.join(
            KNOWN_FACES_DIR,
            f"{filename}.jpg"
        )

        if os.path.exists(save_path):

            return jsonify({
                "status": "error",
                "message":
                    f"{name} is already registered."
            })

        frame = decode_base64_image(
            image_data
        )

        if frame is None:

            return jsonify({
                "status": "error",
                "message":
                    "Could not process camera image."
            })

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        face = detect_face(gray)

        if face is None:

            return jsonify({
                "status": "no_face",
                "message":
                    "No face detected. Face the camera and try again."
            })

        os.makedirs(
            KNOWN_FACES_DIR,
            exist_ok=True
        )

        cv2.imwrite(
            save_path,
            frame
        )

        trained_count = (
            train_from_known_faces()
        )

        return jsonify({

            "status":
                "registered",

            "name":
                name,

            "message":
                f"Registered {name} successfully!",

            "total_known":
                trained_count,

            "image_url":
                f"/known_faces/{filename}.jpg"
        })

    except Exception as e:

        print(
            "[REGISTER ERROR]",
            e
        )

        return jsonify({

            "status":
                "error",

            "message":
                f"Server error: {str(e)}"

        }), 500


# ============================================================
# REGISTER USING UPLOADED IMAGE
# ============================================================

@app.route(
    "/register_upload",
    methods=["POST"]
)
def register_upload():

    try:

        name = request.form.get(
            "name",
            ""
        ).strip()

        uploaded_file = request.files.get(
            "image"
        )

        # Validate name

        if not name:

            return jsonify({
                "status": "error",
                "message":
                    "Please enter the person's name."
            })

        # Validate file

        if not uploaded_file:

            return jsonify({
                "status": "error",
                "message":
                    "Please upload an image."
            })

        # Check file type

        allowed_extensions = {
            ".jpg",
            ".jpeg",
            ".png"
        }

        original_name = uploaded_file.filename

        extension = os.path.splitext(
            original_name
        )[1].lower()

        if extension not in allowed_extensions:

            return jsonify({
                "status": "error",
                "message":
                    "Please upload JPG, JPEG, or PNG image."
            })

        # Create safe filename

        filename = safe_filename(name)

        if not filename:

            return jsonify({
                "status": "error",
                "message":
                    "Please use a valid name."
            })

        save_path = os.path.join(
            KNOWN_FACES_DIR,
            f"{filename}.jpg"
        )

        # Prevent duplicate registration

        if os.path.exists(save_path):

            return jsonify({
                "status": "error",
                "message":
                    f"{name} is already registered."
            })

        # Read uploaded file

        file_bytes = uploaded_file.read()

        np_array = np.frombuffer(
            file_bytes,
            np.uint8
        )

        frame = cv2.imdecode(
            np_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:

            return jsonify({
                "status": "error",
                "message":
                    "Could not read the uploaded image."
            })

        # Convert to grayscale

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Detect face

        face = detect_face(gray)

        if face is None:

            return jsonify({
                "status": "no_face",
                "message":
                    "No face detected in the uploaded image. Please upload a clear face photo."
            })

        # Make directory

        os.makedirs(
            KNOWN_FACES_DIR,
            exist_ok=True
        )

        # Save image as JPG

        cv2.imwrite(
            save_path,
            frame
        )

        # Retrain recognizer

        trained_count = (
            train_from_known_faces()
        )

        return jsonify({

            "status":
                "registered",

            "name":
                name,

            "message":
                f"{name} registered successfully from uploaded image!",

            "total_known":
                trained_count,

            "image_url":
                f"/known_faces/{filename}.jpg"
        })

    except Exception as e:

        print(
            "[UPLOAD REGISTER ERROR]",
            e
        )

        return jsonify({

            "status":
                "error",

            "message":
                f"Server error: {str(e)}"

        }), 500


# ============================================================
# ATTENDANCE
# ============================================================

@app.route(
    "/attendance",
    methods=["POST"]
)
def attendance():

    try:

        data = request.get_json()

        if not data:

            return jsonify({
                "status":
                    "error",
                "message":
                    "No data received."
            })

        action = data.get(
            "action",
            ""
        ).lower()

        image_data = data.get(
            "image",
            ""
        )

        if action not in [
            "check_in",
            "check_out"
        ]:

            return jsonify({
                "status":
                    "error",
                "message":
                    "Invalid attendance action."
            })

        if not image_data.startswith(
            "data:image"
        ):

            return jsonify({
                "status":
                    "error",
                "message":
                    "No image received."
            })

        # Make sure recognizer has registered faces

        if not label_to_name:

            train_from_known_faces()

        if not label_to_name:

            return jsonify({
                "status":
                    "error",
                "message":
                    "No one is registered. Please register first."
            })

        # Decode image

        frame = decode_base64_image(
            image_data
        )

        if frame is None:

            return jsonify({
                "status":
                    "error",
                "message":
                    "Could not process camera image."
            })

        # Grayscale

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Detect face

        face = detect_face(gray)

        if face is None:

            return jsonify({
                "status":
                    "no_face",
                "message":
                    "No face detected. Please face the camera."
            })

        # Recognize

        label, distance = (
            recognizer.predict(face)
        )

        print(
            f"[FACE] label={label}, distance={distance}"
        )

        # Unknown face

        if distance >= CONFIDENCE_THRESHOLD:

            return jsonify({
                "status":
                    "unknown",

                "message":
                    "Face not recognized. Please register first."
            })

        # Get name

        name = label_to_name.get(
            label
        )

        if not name:

            return jsonify({
                "status":
                    "unknown",

                "message":
                    "Face not recognized."
            })

        # Confidence

        confidence = max(
            0,
            round(
                100 - distance,
                1
            )
        )

        # Find registered image

        registered_image = None

        for person in get_registered_people():

            person_name = (
                person["name"]
                .lower()
            )

            recognized_name = (
                name.replace(
                    "_",
                    " "
                ).lower()
            )

            if person_name == recognized_name:

                registered_image = (
                    person["image_url"]
                )

                break

        # ====================================================
        # CHECK IN
        # ====================================================

        if action == "check_in":

            result = check_in_person(
                name
            )

            if result[
                "already_checked_in"
            ]:

                return jsonify({

                    "status":
                        "already_checked_in",

                    "name":
                        name,

                    "confidence":
                        confidence,

                    "date":
                        result["date"],

                    "check_in":
                        result["check_in"],

                    "check_out":
                        result["check_out"],

                    "image_url":
                        registered_image,

                    "message":
                        f"{name} already checked in today."
                })

            return jsonify({

                "status":
                    "checked_in",

                "name":
                    name,

                "confidence":
                    confidence,

                "date":
                    result["date"],

                "check_in":
                    result["check_in"],

                "check_out":
                    "",

                "image_url":
                    registered_image,

                "message":
                    f"Welcome, {name}! Check-in recorded."
            })

        # ====================================================
        # CHECK OUT
        # ====================================================

        if action == "check_out":

            result = check_out_person(
                name
            )

            if result[
                "status"
            ] == "no_check_in":

                return jsonify({

                    "status":
                        "no_check_in",

                    "name":
                        name,

                    "confidence":
                        confidence,

                    "image_url":
                        registered_image,

                    "message":
                        f"{name} has not checked in today."
                })

            if result[
                "status"
            ] == "already_checked_out":

                return jsonify({

                    "status":
                        "already_checked_out",

                    "name":
                        name,

                    "confidence":
                        confidence,

                    "date":
                        result["date"],

                    "check_in":
                        result["check_in"],

                    "check_out":
                        result["check_out"],

                    "image_url":
                        registered_image,

                    "message":
                        f"{name} already checked out today."
                })

            return jsonify({

                "status":
                    "checked_out",

                "name":
                    name,

                "confidence":
                    confidence,

                "date":
                    result["date"],

                "check_in":
                    result["check_in"],

                "check_out":
                    result["check_out"],

                "image_url":
                    registered_image,

                "message":
                    f"Goodbye, {name}! Check-out recorded."
            })

    except Exception as e:

        print(
            "[ATTENDANCE ERROR]",
            e
        )

        return jsonify({

            "status":
                "error",

            "message":
                f"Server error: {str(e)}"

        }), 500


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    init_db()

    train_from_known_faces()

    print()
    print("=" * 60)
    print("AI ATTENDANCE SYSTEM (SQLite)")
    print("=" * 60)

    print(
        "Haar Cascade:",
        CASCADE_PATH
    )

    print(
        "Database:",
        DB_FILE
    )

    print(
        "Registered people:",
        len(label_to_name)
    )

    print(
        "Server:",
        "http://127.0.0.1:8000"
    )

    print("=" * 60)
    print()

    app.run(
        host="127.0.0.1",
        port=8000,
        debug=True,
        use_reloader=False
    )
