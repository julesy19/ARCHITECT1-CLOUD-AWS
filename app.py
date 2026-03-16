import os
import re
from pathlib import Path
from typing import List, Tuple

from flask import Flask, render_template, abort, send_from_directory
from PIL import Image, ImageOps, ImageFilter
import pytesseract

app = Flask(__name__)

# ---------------------------
# Configuration chemins
# ---------------------------
BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "documents"

# Chemin Tesseract (Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Si besoin :
# os.environ["TESSDATA_PREFIX"] = r"C:\Program Files\Tesseract-OCR\tessdata"


# ---------------------------
# Sécurité fichiers
# ---------------------------
def safe_path(filename: str) -> Path:
    candidate = (DOCS_DIR / filename).resolve()
    if DOCS_DIR.resolve() not in candidate.parents:
        abort(400, "Nom de fichier invalide")
    return candidate


def list_png_files() -> List[str]:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p.name for p in DOCS_DIR.glob("*.png"))


# ---------------------------
# Prétraitement IMAGE (RÉGLÉ)
# ---------------------------
def preprocess_for_ocr(img: Image.Image) -> Image.Image:
    # Niveaux de gris
    img = img.convert("L")

    # Agrandissement (clé pour OCR)
    img = img.resize((img.width * 2, img.height * 2))

    # Réduction bruit légère (sans casser les cercles)
    img = img.filter(ImageFilter.MedianFilter(size=3))

    # Amélioration contraste
    img = ImageOps.autocontrast(img)

    # Threshold MODÉRÉ (très important)
    threshold = 160
    img = img.point(lambda x: 0 if x < threshold else 255)

    return img


# ---------------------------
# OCR avec alignement (left)
# ---------------------------
def lines_with_left_from_image(img: Image.Image, lang: str):
    config = r'--oem 3 --psm 6 -c preserve_interword_spaces=1'
    data = pytesseract.image_to_data(
        img,
        lang=lang,
        config=config,
        output_type=pytesseract.Output.DICT
    )

    buckets = {}
    n = len(data["text"])

    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt:
            continue

        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1

        if conf != -1 and conf < 35:
            continue

        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        buckets.setdefault(key, {"words": [], "lefts": []})
        buckets[key]["words"].append(txt)
        buckets[key]["lefts"].append(int(data["left"][i]))

    rows = []
    for k in sorted(buckets.keys()):
        text = re.sub(r"\s+", " ", " ".join(buckets[k]["words"])).strip()
        if not text:
            continue
        left_avg = sum(buckets[k]["lefts"]) / len(buckets[k]["lefts"])
        rows.append((text, left_avg))

    return rows


# ---------------------------
# Détection options QCM
# ---------------------------
def is_option_line(s: str) -> bool:
    s = s.strip()

    if re.search(r"\(\s*[_xX ]\s*\)", s):
        return True
    if s.startswith(("□", "■", "•", "-", "◻", "◼", "▪", "▫")):
        return True
    if re.match(r"^[A-Da-d]\s*[\)\.\-]\s+\S", s):
        return True
    if re.match(r"^[1-9]\s*[\)\.\-]\s+\S", s):
        return True
    if re.match(r"^[a-z]\s+[A-ZÉÈÀÇ]", s):
        return True

    return False


def clean_option_line(s: str) -> str:
    s = s.strip()

    s = re.sub(r"^\(?\s*[_xX\]\)\[]+\s*\)?\s*", "", s)
    s = re.sub(r"^[□■◻◼▪▫•\-]+(\s+)?", "", s)
    s = re.sub(r"^[A-Da-d]\s*[\)\.\-]\s*", "", s)
    s = re.sub(r"^[1-9]\s*[\)\.\-]\s*", "", s)
    s = re.sub(r"^[a-z]\s+(?=[A-ZÉÈÀÇ])", "", s)

    return s.strip()


# ---------------------------
# Extraction Question / Réponses
# ---------------------------


def extract_question_answers(image_path: Path):
    img = Image.open(image_path)
    img = preprocess_for_ocr(img)

    rows = lines_with_left_from_image(img, "fra+eng")
    raw = "\n".join(t for t, _ in rows)

    # Nettoyage bruit
    noise = ("Nombre de bonnes réponses",)
    rows = [(t.strip(), l) for (t, l) in rows if t.strip() and not any(n.lower() in t.lower() for n in noise)]

    # -----------------------------
    # 1) DÉTECTER LA QUESTION
    # -----------------------------
    question_lines = []
    idx = 0

    for i, (t, _) in enumerate(rows):
        question_lines.append(t)
        # La question finit AVANT les phrases longues répétées
        if len(t) > 80:
            idx = i + 1
            break

    question = " ".join(question_lines).strip()

    # fallback si question trop courte
    if len(question) < 20 and len(rows) >= 2:
        question = " ".join(r[0] for r in rows[:2])

    # -----------------------------
    # 2) EXTRAIRE OPTIONS (BLOCS)
    # -----------------------------
    option_blocks = []
    current = []
    base_left = None

    for t, lft in rows[idx:]:
        if base_left is None:
            base_left = lft

        # nouvelle option si retour à l'alignement principal
        if abs(lft - base_left) <= 25 and len(t) > 30:
            if current:
                option_blocks.append(" ".join(current))
                current = []
            current.append(t)
        else:
            current.append(t)

    if current:
        option_blocks.append(" ".join(current))

    # -----------------------------
    # 3) NETTOYAGE FINAL
    # -----------------------------
    answers = []
    for o in option_blocks:
        c = clean_option_line(o)
        if len(c) > 20:
            answers.append(c)

    # -----------------------------
    # 4) FILET DE SÉCURITÉ
    # -----------------------------
    # Cas Well-Architected (options courtes)
    if not (2 <= len(answers) <= 6):
        candidates = [t for t, _ in rows if 3 <= len(t.split()) <= 6]
        if 2 <= len(candidates) <= 6:
            answers = candidates

    return question, answers, raw



# ---------------------------
# Routes Flask
# ---------------------------
@app.route("/")
def index():
    return render_template("index.html", files=list_png_files())


@app.route("/quiz/<filename>")
def quiz(filename):
    path = safe_path(filename)
    if not path.exists() or path.suffix.lower() != ".png":
        abort(404)

    question, answers, raw = extract_question_answers(path)

    return render_template(
        "quiz.html",
        filename=filename,
        question=question,
        answers=answers,
        raw_text=raw
    )


@app.route("/documents/<path:filename>")
def documents(filename):
    return send_from_directory(DOCS_DIR, filename)


# ---------------------------
# Lancement
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)
