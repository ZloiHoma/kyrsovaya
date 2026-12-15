import base64
import json as JSON
import os
import signal
import subprocess
import threading
import time
import urllib.request
import zipfile
from flask import Response
from flask.json.provider import DefaultJSONProvider

VERSION = 'aisha-build-2026-12-10-4'

CV2 = None
CV2_ERR = None
try:
    import cv2 as CV2
except Exception as e:
    CV2_ERR = f"{type(e).__name__}: {e}"

NP = None
try:
    import numpy as NP
except Exception as e:
    NP = None
    CV2_ERR = CV2_ERR or f"numpy: {e}"

PIL_OK = True
try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    PIL_OK = False
    Image = ImageDraw = ImageFont = None

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
WEIGHTS = os.path.join(MODELS_DIR, 'yolov8n.pt')
WORLD_WEIGHTS = os.path.join(MODELS_DIR, 'yolov8s-worldv2.pt')
VOSK_DIR = os.path.join(MODELS_DIR, 'vosk-model-small-ru-0.22')
VOSK_URL = 'https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip'

OLLAMA_URL = os.environ.get('OLLAMA_URL', 'http://localhost:11434')
OLLAMA_MODEL = os.environ.get('OLLAMA_MODEL', 'qwen2.5:1.5b')

MODEL_STATE = {'status': 'loading', 'detail': 'Загрузка модели зрения…'}
YOLO_MODEL = None
NET_LOCK = threading.Lock()
LOAD_EVENT = threading.Event()
LOADING = False

WORLD_STATE = {'status': 'loading', 'detail': 'Загрузка open-vocabulary детектора…', 'model': None}
WORLD_MODEL = None
WORLD_EVENT = threading.Event()
WORLD_LOADING = False

DETECT_STATE = {'ultralytics': False, 'world': 'loading', 'coco': 'loading', 'note': ''}

VOSK_STATE = {'status': 'loading', 'detail': 'Загрузка модели речи…'}
VOSK_MODEL = None
VOSK_EVENT = threading.Event()
VOSK_LOADING = False

PROMPTS = [
    'wardrobe', 'cabinet', 'kitchen cabinet', 'dresser', 'bookcase', 'door', 'sofa',
    'armchair', 'chair', 'stool', 'bench', 'table', 'coffee table', 'desk', 'bed',
    'shelf', 'countertop', 'mirror', 'window', 'sink', 'toilet', 'refrigerator',
    'oven', 'microwave', 'tv', 'plant', 'nightstand', 'ottoman',
    'chandelier', 'ceiling lamp', 'pendant lamp', 'floor lamp', 'table lamp', 'light fixture',
]

FONT_PATHS = [
    '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
    '/System/Library/Fonts/Supplemental/Arial.ttf',
    '/System/Library/Fonts/Helvetica.ttc',
    '/Library/Fonts/Arial Unicode.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    'C:/Windows/Fonts/arial.ttf',
]
_FONT_CACHE = {}


def clean(o):
    if NP is not None and isinstance(o, NP.generic):
        return o.item()
    if NP is not None and isinstance(o, NP.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def _np_default(o):
    if NP is not None and isinstance(o, NP.generic):
        return o.item()
    if NP is not None and isinstance(o, NP.ndarray):
        return o.tolist()
    raise TypeError(f'Object of type {type(o).__name__} is not JSON serializable')


class NumpyJSONProvider(DefaultJSONProvider):
    def default(self, o):
        if NP is not None and isinstance(o, NP.generic):
            return o.item()
        if NP is not None and isinstance(o, NP.ndarray):
            return o.tolist()
        return super().default(o)


def jresp(obj, status=200):
    payload = JSON.dumps(clean(obj), default=_np_default, ensure_ascii=False)
    return Response(payload, status=status, mimetype='application/json')


def get_font(size):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    font = None
    if PIL_OK:
        for p in FONT_PATHS:
            try:
                font = ImageFont.truetype(p, size)
                break
            except Exception:
                continue
    _FONT_CACHE[size] = font
    return font


def encode_jpg(image, q=85):
    ok, buf = CV2.imencode('.jpg', image, [CV2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf).decode('utf-8') if ok else None


def ollama_status():
    try:
        with urllib.request.urlopen(OLLAMA_URL + '/api/tags', timeout=2) as r:
            JSON.loads(r.read().decode('utf-8'))
        return 'ready'
    except Exception:
        return 'off'


def free_port(port):
    try:
        out = subprocess.run(['lsof', '-ti', f'tcp:{port}'], capture_output=True, text=True).stdout.split()
        for pid in out:
            try:
                p = int(pid)
                if p != os.getpid():
                    os.kill(p, signal.SIGKILL)
            except Exception:
                continue
        if out:
            time.sleep(0.6)
    except Exception:
        pass


def _load_yolo():
    global YOLO_MODEL, LOADING
    try:
        MODEL_STATE['detail'] = 'Импорт библиотеки зрения…'
        from ultralytics import YOLO
        DETECT_STATE['ultralytics'] = True
        MODEL_STATE['detail'] = 'Загрузка весов…'
        model = YOLO(WEIGHTS if os.path.exists(WEIGHTS) else 'yolov8n.pt')
        MODEL_STATE['detail'] = 'Прогрев модели…'
        if NP is not None:
            model.predict(NP.zeros((320, 320, 3), NP.uint8), verbose=False)
        with NET_LOCK:
            YOLO_MODEL = model
        MODEL_STATE.update(status='ready', detail='Модель зрения готова')
        DETECT_STATE['coco'] = 'ready'
    except ImportError:
        DETECT_STATE['ultralytics'] = False
        DETECT_STATE['coco'] = 'error'
        DETECT_STATE['note'] = 'Библиотека ultralytics не установлена: мебель и шкафы не распознаются. Выполните pip install ultralytics и перезапустите сайт.'
        MODEL_STATE.update(status='error', detail='Установите ultralytics: pip install ultralytics')
    except Exception as e:
        DETECT_STATE['coco'] = 'error'
        MODEL_STATE.update(status='error', detail='Ошибка модели зрения: ' + str(e)[:160])
    finally:
        LOADING = False
        LOAD_EVENT.set()


def _start_load():
    global LOAD_EVENT, LOADING
    LOAD_EVENT = threading.Event()
    LOADING = True
    MODEL_STATE.update(status='loading', detail='Загрузка модели зрения…')
    threading.Thread(target=_load_yolo, daemon=True).start()


def get_model(timeout=8):
    if YOLO_MODEL is None:
        if MODEL_STATE['status'] == 'error' and not LOADING and DETECT_STATE['ultralytics']:
            _start_load()
        LOAD_EVENT.wait(timeout)
    with NET_LOCK:
        return YOLO_MODEL


def _load_world():
    global WORLD_MODEL, WORLD_LOADING
    try:
        WORLD_STATE['detail'] = 'Загрузка YOLO-World…'
        from ultralytics import YOLOWorld
        DETECT_STATE['ultralytics'] = True
        m = YOLOWorld(WORLD_WEIGHTS if os.path.exists(WORLD_WEIGHTS) else 'yolov8s-worldv2.pt')
        m.set_classes(PROMPTS)
        WORLD_STATE['detail'] = 'Прогрев open-vocabulary детектора…'
        if NP is not None:
            m.predict(NP.zeros((320, 320, 3), NP.uint8), verbose=False)
        WORLD_MODEL = m
        WORLD_STATE.update(status='ready', detail='YOLO-World готов', model='YOLO-World (шкафы, двери, мебель, люстры…)')
        DETECT_STATE['world'] = 'ready'
    except ImportError:
        DETECT_STATE['world'] = 'error'
        DETECT_STATE['ultralytics'] = False
        DETECT_STATE['note'] = 'Библиотека ultralytics не установлена: мебель и шкафы не распознаются. Выполните pip install ultralytics и перезапустите сайт.'
        WORLD_STATE.update(status='error', detail='ultralytics не установлен')
    except Exception as e:
        DETECT_STATE['world'] = 'error'
        WORLD_STATE.update(status='error', detail='YOLO-World недоступен: ' + str(e)[:140] + '. Используется резервный детектор.')
    finally:
        WORLD_LOADING = False
        WORLD_EVENT.set()


def _start_world():
    global WORLD_EVENT, WORLD_LOADING
    WORLD_EVENT = threading.Event()
    WORLD_LOADING = True
    WORLD_STATE.update(status='loading', detail='Загрузка open-vocabulary детектора…')
    threading.Thread(target=_load_world, daemon=True).start()


def get_world(timeout=8):
    if WORLD_MODEL is None:
        if WORLD_STATE['status'] == 'error' and not WORLD_LOADING:
            return None
        WORLD_EVENT.wait(timeout)
    return WORLD_MODEL


def _load_vosk():
    global VOSK_MODEL, VOSK_LOADING
    try:
        from vosk import Model
        if not os.path.isdir(VOSK_DIR):
            os.makedirs(MODELS_DIR, exist_ok=True)
            VOSK_STATE['detail'] = 'Скачивание модели речи…'
            zp = os.path.join(MODELS_DIR, 'vosk-ru.zip')
            req = urllib.request.Request(VOSK_URL, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=300) as r, open(zp, 'wb') as f:
                f.write(r.read())
            with zipfile.ZipFile(zp) as z:
                z.extractall(MODELS_DIR)
            os.remove(zp)
        VOSK_MODEL = Model(VOSK_DIR)
        VOSK_STATE.update(status='ready', detail='Модель речи готова')
    except ImportError:
        VOSK_STATE.update(status='error', detail='Офлайн-диктовка недоступна, используется распознавание в браузере')
    except Exception as e:
        VOSK_STATE.update(status='error', detail='Ошибка модели речи: ' + str(e)[:160])
    finally:
        VOSK_LOADING = False
        VOSK_EVENT.set()


def _start_vosk():
    global VOSK_EVENT, VOSK_LOADING
    VOSK_EVENT = threading.Event()
    VOSK_LOADING = True
    VOSK_STATE.update(status='loading', detail='Загрузка модели речи…')
    threading.Thread(target=_load_vosk, daemon=True).start()


def get_vosk(timeout=240):
    if VOSK_MODEL is None:
        if VOSK_STATE['status'] == 'error' and not VOSK_LOADING:
            _start_vosk()
        VOSK_EVENT.wait(timeout)
    if VOSK_MODEL is None:
        raise RuntimeError(VOSK_STATE['detail'] or 'Модель речи не загружена')
    return VOSK_MODEL


def start_models():
    _start_load()
    _start_world()
    _start_vosk()
