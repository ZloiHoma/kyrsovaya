import os
import time
import traceback
from flask import Blueprint, request, send_from_directory

from core.shared import CV2, CV2_ERR, NP, jresp
from coursework.knowledge import expert_answer
from coursework.vision import analyze_photo, object_diff

TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
coursework_bp = Blueprint("coursework", __name__)

LAST_ANALYSIS = None
LAST_COMPARE = None


@coursework_bp.route("/")
def home():
    return send_from_directory(TEMPLATES_DIR, "coursework.html")


@coursework_bp.route("/api/analyze", methods=["POST"])
def api_analyze():
    global LAST_ANALYSIS
    path = None
    try:
        if "file" not in request.files:
            return jresp({"error": "Файл не получен"}, 400)
        f = request.files["file"]
        path = os.path.join("/tmp", "ba_" + str(int(time.time() * 1000)) + ".jpg")
        f.save(path)
        if CV2 is None or NP is None:
            raise RuntimeError("OpenCV или numpy не импортируются: " + str(CV2_ERR))
        image = CV2.imread(path)
        if image is None:
            raise RuntimeError("Не удалось прочитать изображение")
        res = analyze_photo(image, request.form.get("name", ""), request.form.get("comment", ""))
        LAST_ANALYSIS = res
        return jresp(res)
    except Exception as e:
        traceback.print_exc()
        return jresp({"error": str(e)}, 200)
    finally:
        if path and os.path.exists(path):
            os.remove(path)


@coursework_bp.route("/api/compare", methods=["POST"])
def api_compare():
    global LAST_COMPARE
    paths = []
    try:
        if "before" not in request.files or "after" not in request.files:
            return jresp({"error": "Нужны два файла: было и стало"}, 400)
        imgs = []
        for key in ("before", "after"):
            p = os.path.join("/tmp", "bc_" + key + "_" + str(int(time.time() * 1000)) + ".jpg")
            request.files[key].save(p)
            paths.append(p)
            im = CV2.imread(p)
            if im is None:
                raise RuntimeError("Не удалось прочитать изображение " + key)
            imgs.append(im)
        name = request.form.get("name", "")
        b = analyze_photo(imgs[0], name)
        a = analyze_photo(imgs[1], name)
        delta = a["readiness"] - b["readiness"]
        if delta >= 10:
            verdict = "Значительный прогресс: выполнен заметный объём отделочных работ."
        elif delta >= 3:
            verdict = "Умеренный прогресс: работы ведутся, темп средний."
        elif delta > -3:
            verdict = "Без существенных изменений: за период между снимками прогресс не зафиксирован."
        else:
            verdict = "Отрицательная динамика: возможен демонтаж или смена ракурса съёмки."
        diff = object_diff(b["objects"], a["objects"])
        res = {
            "before": b,
            "after": a,
            "delta": delta,
            "verdict": verdict,
            "diff": diff,
            "diff_text": diff["text"],
        }
        LAST_COMPARE = res
        return jresp(res)
    except Exception as e:
        traceback.print_exc()
        return jresp({"error": str(e)}, 200)
    finally:
        for p in paths:
            if os.path.exists(p):
                os.remove(p)


@coursework_bp.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.json or {}
    messages = data.get("messages", [])
    if not messages:
        return jresp({"error": "No message"}, 400)
    return jresp(expert_answer(messages[-1]["content"], LAST_ANALYSIS, LAST_COMPARE))
