import json as JSON
import os
import time
import traceback
import wave
from flask import Flask, request

from core.shared import (
    CV2,
    CV2_ERR,
    DETECT_STATE,
    MODEL_STATE,
    VERSION,
    VOSK_STATE,
    WORLD_STATE,
    NumpyJSONProvider,
    free_port,
    get_vosk,
    jresp,
    ollama_status,
    start_models,
)
from coursework.routes import coursework_bp
from labs.routes import RAG_ERR, labs_bp, rag_answer

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024
app.json = NumpyJSONProvider(app)

app.register_blueprint(coursework_bp)
app.register_blueprint(labs_bp)


@app.route('/api/health', methods=['GET'])
def health():
    return jresp({
        'vision': MODEL_STATE,
        'world': WORLD_STATE,
        'speech': VOSK_STATE,
        'ollama': ollama_status(),
        'detect': DETECT_STATE,
        'version': VERSION,
        'rag': rag_answer is not None,
        'rag_error': RAG_ERR,
        'cv2_error': CV2_ERR,
    })


@app.route('/api/speech', methods=['POST'])
def api_speech():
    path = None
    try:
        if 'file' not in request.files:
            return jresp({'error': 'Файл не получен'}, 400)
        f = request.files['file']
        path = os.path.join('/tmp', 'speech_' + str(int(time.time() * 1000)) + '.wav')
        f.save(path)
        model = get_vosk()
        from vosk import KaldiRecognizer
        wf = wave.open(path, 'rb')
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
            wf.close()
            raise RuntimeError('Неверный формат аудио')
        rec = KaldiRecognizer(model, 16000)
        while True:
            data = wf.readframes(4000)
            if not data:
                break
            rec.AcceptWaveform(data)
        wf.close()
        return jresp({'text': JSON.loads(rec.FinalResult()).get('text', '')})
    except Exception as e:
        traceback.print_exc()
        return jresp({'error': str(e)}, 200)
    finally:
        if path and os.path.exists(path):
            os.remove(path)


@app.errorhandler(404)
def not_found(e):
    if request.path.startswith('/api'):
        return jresp({'error': 'Эндпоинт не найден: ' + request.path}, 404)
    return e


@app.errorhandler(413)
def too_big(e):
    return jresp({'error': 'Файл больше 64 МБ — выберите файл поменьше.'}, 413)


@app.errorhandler(500)
def internal_error(e):
    if request.path.startswith('/api'):
        return jresp({'error': 'Внутренняя ошибка сервера: ' + str(e)}, 500)
    return e


if __name__ == '__main__':
    start_models()
    free_port(3000)
    print('AishaAI (курсовой): http://localhost:3000  (сборка ' + VERSION + ')')
    print('My Local RAG (лабы): http://localhost:3000/labs')
    print('OpenCV:', 'ok' if CV2 else CV2_ERR)
    app.run(host='0.0.0.0', port=3000, threaded=True)
