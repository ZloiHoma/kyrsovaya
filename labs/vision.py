from core.shared import (
    CV2,
    MODEL_STATE,
    NP,
    PIL_OK,
    Image,
    ImageDraw,
    get_font,
    get_model,
)

LAB_MODEL_NAME = 'нейросеть распознавания объектов (80 классов)'
LAB_RU = {"person": "человек", "bicycle": "велосипед", "car": "машина", "motorcycle": "мотоцикл",
          "airplane": "самолёт", "bus": "автобус", "train": "поезд", "truck": "грузовик",
          "boat": "лодка", "traffic light": "светофор", "fire hydrant": "гидрант",
          "stop sign": "знак стоп", "parking meter": "паркомат", "bench": "скамейка",
          "bird": "птица", "cat": "кот", "dog": "собака", "horse": "лошадь", "sheep": "овца",
          "cow": "корова", "elephant": "слон", "bear": "медведь", "zebra": "зебра",
          "giraffe": "жираф", "backpack": "рюкзак", "umbrella": "зонт", "handbag": "сумка",
          "tie": "галстук", "suitcase": "чемодан", "frisbee": "фрисби", "skis": "лыжи",
          "snowboard": "сноуборд", "sports ball": "мяч", "kite": "воздушный змей",
          "baseball bat": "бита", "baseball glove": "перчатка", "skateboard": "скейтборд",
          "surfboard": "сёрфборд", "tennis racket": "ракетка", "bottle": "бутылка",
          "wine glass": "бокал", "cup": "чашка", "fork": "вилка", "knife": "нож",
          "spoon": "ложка", "bowl": "миска", "banana": "банан", "apple": "яблоко",
          "sandwich": "сэндвич", "orange": "апельсин", "broccoli": "брокколи",
          "carrot": "морковь", "hot dog": "хот-дог", "pizza": "пицца", "donut": "пончик",
          "cake": "торт", "chair": "стул", "couch": "диван", "potted plant": "растение",
          "bed": "кровать", "dining table": "стол", "toilet": "унитаз", "tv": "телевизор",
          "laptop": "ноутбук", "mouse": "мышь", "remote": "пульт", "keyboard": "клавиатура",
          "cell phone": "телефон", "microwave": "микроволновка", "oven": "духовка",
          "toaster": "тостер", "sink": "раковина", "refrigerator": "холодильник",
          "book": "книга", "clock": "часы", "vase": "ваза", "scissors": "ножницы",
          "teddy bear": "плюшевый мишка", "hair drier": "фен", "toothbrush": "зубная щётка"}
LAB_COLORS = [(236, 72, 153), (56, 189, 248), (244, 114, 182), (14, 165, 233),
              (190, 24, 93), (125, 211, 252), (219, 39, 119), (2, 132, 199)]


def lab_annotate(image, objs):
    h, w = image.shape[:2]
    for i, o in enumerate(objs):
        x1, y1, x2, y2 = o['box']
        CV2.rectangle(image, (x1, y1), (x2, y2), LAB_COLORS[i % len(LAB_COLORS)], 2)
    font = get_font(max(14, min(30, int(h * 0.035)))) if PIL_OK else None
    if font is not None:
        pil = Image.fromarray(CV2.cvtColor(image, CV2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil)
        for i, o in enumerate(objs):
            x1, y1, x2, y2 = o['box']
            text = f"{o['ru']} {int(o['conf'] * 100)}%"
            rgb = LAB_COLORS[i % len(LAB_COLORS)][::-1]
            bb = dr.textbbox((0, 0), text, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            ty = max(y1, th + 10)
            dr.rectangle([x1, ty - th - 10, x1 + tw + 10, ty], fill=rgb)
            dr.text((x1 + 5, ty - th - 6), text, font=font, fill=(255, 255, 255))
        image[:] = CV2.cvtColor(NP.array(pil), CV2.COLOR_RGB2BGR)
    else:
        for i, o in enumerate(objs):
            x1, y1, x2, y2 = o['box']
            text = f"{int(o['conf'] * 100)}%"
            (tw, th), _ = CV2.getTextSize(text, CV2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = max(y1, th + 8)
            CV2.rectangle(image, (x1, ty - th - 8), (x1 + tw + 6, ty), LAB_COLORS[i % len(LAB_COLORS)], -1)
            CV2.putText(image, text, (x1 + 3, ty - 5), CV2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def lab_detect_image(image, conf_min=0.25):
    model = get_model(240)
    if model is None:
        raise RuntimeError(MODEL_STATE['detail'] or 'Модель не загружена')
    h, w = image.shape[:2]
    results = model.predict(image, conf=conf_min, verbose=False)
    objs = []
    for r in results:
        for b in r.boxes:
            conf = float(b.conf[0])
            cls = int(b.cls[0])
            label = model.names.get(cls, str(cls))
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            x1 = max(0, min(w - 1, x1)); y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w - 1, x2)); y2 = max(0, min(h - 1, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            objs.append({'label': label, 'ru': LAB_RU.get(label, label),
                         'conf': round(conf, 2), 'box': [x1, y1, x2, y2]})
    objs.sort(key=lambda o: -o['conf'])
    if CV2 is not None:
        lab_annotate(image, objs)
    return objs


