from collections import Counter
import os
import sys
import time
import traceback
from flask import Blueprint, request, send_from_directory

from core.shared import BASE_DIR, CV2, CV2_ERR, encode_jpg, jresp
from labs.vision import LAB_MODEL_NAME, lab_detect_image

for _p in (BASE_DIR, os.getcwd()):
    if _p not in sys.path:
        sys.path.append(_p)

try:
    from labs.rag.rag_answer_lab import rag_answer
    RAG_ERR = None
except Exception as e:
    rag_answer = None
    RAG_ERR = str(e)

TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
labs_bp = Blueprint("labs", __name__)


@labs_bp.route("/labs")
def labs_home():
    return send_from_directory(TEMPLATES_DIR, "labs.html")


@labs_bp.route("/models", methods=["GET"])
@labs_bp.route("/api/models", methods=["GET"])
def list_models():
    return jresp({
        "object": "list",
        "data": [{
            "id": "local-rag-model",
            "name": "My Local RAG",
            "object": "model",
            "created": 1715600000,
            "owned_by": "local",
        }],
    })


@labs_bp.route("/api/labs/chat", methods=["POST"])
def api_labs_chat():
    data = request.json or {}
    messages = data.get("messages", [])
    if not messages:
        return jresp({"error": "No message"}, 400)
    if rag_answer is None:
        return jresp({"error": "rag_answer_lab не импортируется: " + str(RAG_ERR)}, 200)
    try:
        result = rag_answer(question=messages[-1]["content"], k=3)
        sources = [f"{t} (chunk {c})" for t, c, _, _ in result["context"]]
        return jresp({"answer": result["answer"], "sources": sources})
    except Exception as e:
        traceback.print_exc()
        return jresp({"error": str(e)}, 200)


@labs_bp.route("/api/vision", methods=["POST"])
def api_vision():
    path = None
    try:
        if "file" not in request.files:
            return jresp({"error": "Файл не получен"}, 400)
        f = request.files["file"]
        path = os.path.join("/tmp", "upload_" + str(int(time.time() * 1000)) + ".jpg")
        f.save(path)
        if CV2 is None:
            raise RuntimeError("OpenCV не импортируется: " + str(CV2_ERR))
        image = CV2.imread(path)
        if image is None:
            raise RuntimeError("Не удалось прочитать изображение (формат не поддержан)")
        objs = lab_detect_image(image, 0.25)
        return jresp({"objects": objs, "image_b64": encode_jpg(image), "model": LAB_MODEL_NAME})
    except Exception as e:
        traceback.print_exc()
        return jresp({"error": str(e)}, 200)
    finally:
        if path and os.path.exists(path):
            os.remove(path)


@labs_bp.route("/api/video", methods=["POST"])
def api_video():
    path = None
    try:
        if "file" not in request.files:
            return jresp({"error": "Файл не получен"}, 400)
        f = request.files["file"]
        path = os.path.join("/tmp", "video_" + str(int(time.time() * 1000)) + ".mp4")
        f.save(path)
        if CV2 is None:
            raise RuntimeError("OpenCV не импортируется: " + str(CV2_ERR))
        cap = CV2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError("Не удалось открыть видео (кодек не поддержан OpenCV)")
        fps = cap.get(CV2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(CV2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total / fps if fps else 0
        picked = []
        k = 6
        if total > k:
            for i in range(k):
                idx = int(total * (i + 0.5) / k)
                cap.set(CV2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok:
                    picked.append((idx / fps, frame))
        else:
            i = 0
            while len(picked) < k:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % 15 == 0:
                    picked.append((i / fps, frame))
                i += 1
        cap.release()
        out, counter = [], Counter()
        for t, frame in picked:
            h, w = frame.shape[:2]
            if w > 640:
                frame = CV2.resize(frame, (640, int(h * 640 / w)))
            objs = lab_detect_image(frame, 0.3)
            for o in objs:
                counter[o["ru"]] += 1
            out.append({"t": round(t, 1), "objects": objs, "image_b64": encode_jpg(frame, 80)})
        summary = [{"label": l, "ru": l, "count": c} for l, c in counter.most_common()]
        return jresp({"duration": duration, "frames": out, "summary": summary, "model": LAB_MODEL_NAME})
    except Exception as e:
        traceback.print_exc()
        return jresp({"error": str(e)}, 200)
    finally:
        if path and os.path.exists(path):
            os.remove(path)
