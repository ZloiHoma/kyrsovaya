import time

from core.shared import (
    CV2,
    DETECT_STATE,
    NP,
    PIL_OK,
    Image,
    ImageDraw,
    encode_jpg,
    get_font,
    get_model,
    get_world,
)

SURF_RU = {'brick': 'кирпичная кладка', 'concrete': 'бетон и стяжка', 'plaster': 'штукатурка',
           'putty': 'шпаклёвка', 'painted': 'окрашенные поверхности', 'tile': 'плитка',
           'glass': 'остекление', 'wood': 'дерево и ламинат', 'other': 'не распознано'}
SURF_W = {'painted': 1.0, 'tile': 1.0, 'glass': 0.9, 'wood': 0.85, 'putty': 0.55,
          'plaster': 0.45, 'concrete': 0.25, 'brick': 0.2, 'other': 0.3}
SURF_COLOR = {'brick': (60, 76, 231), 'concrete': (100, 116, 139), 'plaster': (120, 140, 160),
              'putty': (156, 163, 175), 'painted': (96, 165, 250), 'tile': (180, 105, 255),
              'glass': (230, 180, 60), 'wood': (42, 120, 180), 'other': (148, 163, 184)}
RU_OBJ = {'wardrobe': 'шкаф', 'cabinet': 'тумба', 'kitchen cabinet': 'кухонный шкаф',
          'dresser': 'комод', 'bookcase': 'книжный шкаф', 'door': 'дверь', 'sofa': 'диван',
          'armchair': 'кресло', 'chair': 'стул', 'stool': 'табурет', 'bench': 'скамья',
          'table': 'стол', 'coffee table': 'журнальный стол', 'desk': 'письменный стол',
          'bed': 'кровать', 'shelf': 'полка', 'countertop': 'столешница', 'mirror': 'зеркало',
          'window': 'окно', 'sink': 'раковина', 'toilet': 'унитаз', 'refrigerator': 'холодильник',
          'oven': 'духовка', 'microwave': 'микроволновка', 'tv': 'телевизор', 'plant': 'растение',
          'nightstand': 'тумба прикроватная', 'ottoman': 'пуф',
          'chandelier': 'люстра', 'ceiling lamp': 'потолочный светильник',
          'pendant lamp': 'подвесной светильник', 'floor lamp': 'торшер',
          'table lamp': 'настольная лампа', 'light fixture': 'светильник'}
KIND = {}
for _k in ['wardrobe', 'cabinet', 'kitchen cabinet', 'dresser', 'bookcase', 'shelf', 'nightstand', 'countertop']:
    KIND[_k] = 'storage'
for _k in ['sofa', 'armchair', 'chair', 'stool', 'bench', 'table', 'coffee table', 'desk', 'bed', 'ottoman']:
    KIND[_k] = 'furniture'
for _k in ['door', 'window']:
    KIND[_k] = 'opening'
for _k in ['sink', 'toilet', 'refrigerator', 'oven', 'microwave']:
    KIND[_k] = 'fixture'
for _k in ['mirror', 'tv', 'plant']:
    KIND[_k] = 'decor'
for _k in ['chandelier', 'ceiling lamp', 'pendant lamp', 'floor lamp', 'table lamp', 'light fixture']:
    KIND[_k] = 'lighting'
COCO_MAP = {'chair': 'chair', 'couch': 'sofa', 'bed': 'bed', 'dining table': 'table', 'tv': 'tv',
            'laptop': 'desk', 'potted plant': 'plant', 'refrigerator': 'refrigerator',
            'microwave': 'microwave', 'oven': 'oven', 'sink': 'sink', 'toilet': 'toilet',
            'bench': 'bench', 'book': 'shelf', 'clock': 'decor', 'vase': 'decor'}
STAGES = ['Черновые работы', 'Отделочные работы', 'Финишная готовность']
STAGE_NORMS = {'Черновые работы': ['СП 70.13330.2012', 'СП 15.13330.2020', 'СП 63.13330.2018'],
               'Отделочные работы': ['СП 71.13330.2017', 'СП 29.13330.2011', 'СП 256.1325800.2016'],
               'Финишная готовность': ['СП 48.13330.2019', 'СП 68.13330.2017', 'ГОСТ 31937-2011']}


def thumb_of(overlay):
    h, w = overlay.shape[:2]
    tw = 320
    th = max(1, int(h * tw / w))
    return encode_jpg(CV2.resize(overlay, (tw, th)), 60)


def iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(min(aa, ab) + 1e-6)


def draw_boxes(im, items):
    if not items:
        return im
    font = get_font(max(14, min(26, int(im.shape[0] * 0.032)))) if PIL_OK else None
    cols = [(236, 72, 153), (14, 165, 233), (139, 92, 246), (16, 185, 129), (245, 158, 11), (236, 201, 75)]
    if font is not None:
        pil = Image.fromarray(CV2.cvtColor(im, CV2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil)
        for i, o in enumerate(items):
            x1, y1, x2, y2 = [int(v) for v in o['box']]
            col = cols[i % len(cols)]
            dr.rectangle([x1, y1, x2, y2], outline=col, width=3)
            text = o['ru'] + ' ' + str(int(o['conf'] * 100)) + '%'
            bb = dr.textbbox((0, 0), text, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            ty = max(y1, th + 10)
            dr.rectangle([x1, ty - th - 10, x1 + tw + 10, ty], fill=col)
            dr.text((x1 + 5, ty - th - 6), text, font=font, fill=(255, 255, 255))
        im[:] = CV2.cvtColor(NP.array(pil), CV2.COLOR_RGB2BGR)
    else:
        for i, o in enumerate(items):
            x1, y1, x2, y2 = [int(v) for v in o['box']]
            CV2.rectangle(im, (x1, y1), (x2, y2), cols[i % len(cols)], 2)
    return im


def has_crossbars(im, x1, y1, x2, y2, thr=80):
    roi = im[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    gray = CV2.cvtColor(roi, CV2.COLOR_BGR2GRAY)
    edges = CV2.Canny(gray, thr, thr * 3)
    lines = CV2.HoughLinesP(edges, 1, NP.pi / 180, threshold=20,
                            minLineLength=int(min(x2 - x1, y2 - y1) * 0.35), maxLineGap=6)
    if lines is None:
        return False
    h_count = 0
    v_count = 0
    for l in lines:
        lx1, ly1, lx2, ly2 = l[0]
        if abs(ly2 - ly1) < abs(lx2 - lx1) * 0.3:
            h_count += 1
        elif abs(lx2 - lx1) < abs(ly2 - ly1) * 0.3:
            v_count += 1
    return (h_count >= 1 and v_count >= 1) or h_count >= 2


def detect_structures(im):
    out = []
    H, W = im.shape[:2]
    area = float(H * W)
    hsv = CV2.cvtColor(im, CV2.COLOR_BGR2HSV)
    edges = CV2.Canny(CV2.GaussianBlur(im, (5, 5), 0), 50, 150)
    edges = CV2.dilate(edges, NP.ones((3, 3), NP.uint8))
    lines = CV2.HoughLinesP(edges, 1, NP.pi / 180, threshold=90,
                            minLineLength=int(H * 0.42), maxLineGap=14)
    verts = []
    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = [int(v) for v in l[0]]
            if abs(x1 - x2) < 8:
                verts.append((min(x1, x2), min(y1, y2), max(y1, y2)))
    verts.sort()
    for i in range(len(verts) - 1):
        xa, ya0, ya1 = verts[i]
        xb, yb0, yb1 = verts[i + 1]
        gap = xb - xa
        if 0.12 * W <= gap <= 0.45 * W and abs(ya0 - yb0) < 0.12 * H and abs(ya1 - yb1) < 0.12 * H:
            out.append({'en': 'door', 'ru': 'дверь', 'conf': 0.55, 'kind': 'opening',
                        'box': [int(xa), int(min(ya0, yb0)), int(xb), int(max(ya1, yb1))]})
    bright = ((hsv[:, :, 2] > 205) & (hsv[:, :, 1] < 45)).astype(NP.uint8) * 255
    bright = CV2.morphologyEx(bright, CV2.MORPH_CLOSE, NP.ones((9, 9), NP.uint8))
    cnts, _ = CV2.findContours(bright, CV2.RETR_EXTERNAL, CV2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        a = CV2.contourArea(c)
        if a < 0.015 * area or a > 0.6 * area:
            continue
        x, y, w, h = [int(v) for v in CV2.boundingRect(c)]
        ar = h / float(w)
        fill = a / float(w * h)
        if fill < 0.55 or not (0.4 <= ar <= 1.9):
            continue
        roi = im[y:y + h, x:x + w]
        roi_hsv = CV2.cvtColor(roi, CV2.COLOR_BGR2HSV)
        mean_v = float(roi_hsv[:, :, 2].mean())
        mean_s = float(roi_hsv[:, :, 1].mean())
        has_cross = has_crossbars(im, x, y, x + w, y + h, thr=70)
        is_high = (y + h) < H * 0.75
        is_blueish = mean_s < 30 and mean_v > 200
        if has_cross or (is_high and is_blueish and mean_v > 220):
            en = 'window'
            conf = 0.62 if has_cross else 0.55
        else:
            en = 'mirror'
            conf = 0.52
        out.append({'en': en, 'ru': RU_OBJ[en], 'conf': conf, 'kind': KIND[en],
                    'box': [x, y, x + w, y + h]})
    return out


def detect_objects(im):
    objs = []
    detector = 'геометрический детектор конструкций (мебель не распознаётся)'
    note = DETECT_STATE.get('note', '')
    w = get_world(8)
    if w is not None:
        try:
            res = w.predict(im, conf=0.18, verbose=False)
            for r in res:
                for b in r.boxes:
                    en = w.names.get(int(b.cls[0]), '')
                    if en not in RU_OBJ:
                        continue
                    x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                    objs.append({'en': en, 'ru': RU_OBJ[en], 'conf': round(float(b.conf[0]), 2),
                                 'kind': KIND[en], 'box': [x1, y1, x2, y2]})
            detector = 'YOLO-World (open-vocabulary): шкафы, двери, мебель, люстры, сантехника'
            note = ''
        except Exception:
            objs = []
    if not objs:
        c = get_model(8)
        if c is not None:
            try:
                res = c.predict(im, conf=0.25, verbose=False)
                seen = set()
                for r in res:
                    for b in r.boxes:
                        label = c.names.get(int(b.cls[0]), '')
                        en = COCO_MAP.get(label)
                        if not en or en in seen or en not in RU_OBJ:
                            continue
                        seen.add(en)
                        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                        objs.append({'en': en, 'ru': RU_OBJ[en], 'conf': round(float(b.conf[0]), 2),
                                     'kind': KIND[en], 'box': [x1, y1, x2, y2]})
                detector = 'YOLOv8 (COCO): мебель, сантехника + геометрия конструкций'
                note = ''
            except Exception:
                pass
    for s in detect_structures(im):
        if not any(o['ru'] == s['ru'] and iou(o['box'], s['box']) > 0.3 for o in objs):
            objs.append(s)
    kept = []
    for o in sorted(objs, key=lambda z: -z['conf']):
        if not any(iou(o['box'], k['box']) > 0.6 for k in kept):
            kept.append(o)
    return kept[:18], detector, note


def conclude(objects, fr, readiness):
    names = set(o['en'] for o in objects)
    ru_list = ', '.join(sorted(set(o['ru'] for o in objects))) or 'объекты не обнаружены'
    furn = sorted(set(o['ru'] for o in objects if o['kind'] in ('furniture', 'storage')))
    lights = sorted(set(o['ru'] for o in objects if o['kind'] == 'lighting'))
    room = 'помещение'
    implication = ''
    if ('kitchen cabinet' in names or 'countertop' in names) and ('sink' in names or 'refrigerator' in names):
        room = 'кухня'
        implication = 'Кухонный гарнитур и столешница на месте, сантехника и техника подключены — это признак завершённой отделки и эксплуатации помещения.'
    elif 'sink' in names and ('toilet' in names or 'mirror' in names):
        room = 'ванная комната'
        implication = 'Сантехника и зеркало установлены, значит облицовка и разводка завершены — помещение в финишной стадии.'
    elif 'bed' in names or ('wardrobe' in names and 'sofa' not in names):
        room = 'спальня'
        implication = 'Корпусная мебель и спальное место установлены — объект меблирован и находится в стадии эксплуатации.'
    elif 'sofa' in names or 'tv' in names:
        room = 'гостиная'
        implication = 'Мягкая мебель и техника на месте — помещение меблировано и эксплуатируется.'
    elif 'wardrobe' in names or 'cabinet' in names or 'shelf' in names or 'dresser' in names:
        room = 'помещение с корпусной мебелью'
        implication = 'Шкафы и полки установлены — черновые и отделочные работы завершены, идёт меблировка.'
    elif 'door' in names or 'window' in names:
        room = 'помещение с заполненными проёмами'
        implication = 'Двери и окна установлены — контур закрыт, отделка может быть завершена или продолжаться.'
    else:
        implication = 'Мебель, шкафы и сантехника не обнаружены: помещение не меблировано, стадия определяется по поверхностям.'
    furn_line = ('Мебель и шкафы распознаны: ' + ', '.join(furn) + '. ') if furn else 'Мебель и шкафы не распознаны. '
    light_line = ('Освещение установлено: ' + ', '.join(lights) + '. ') if lights else ''
    missing = []
    if room == 'кухня' and 'countertop' not in names:
        missing.append('установить столешницу и проверить примыкания к стене')
    if room == 'ванная комната' and 'mirror' not in names:
        missing.append('повесить зеркало и проверить герметичность примыканий')
    if 'door' in names:
        missing.append('проверить вертикаль коробок, зазоры полотна 3–4 мм и притвор по ГОСТ 475-2016')
    if 'wardrobe' in names or 'cabinet' in names or 'dresser' in names:
        missing.append('проверить вертикаль фасадов, зазоры 2–3 мм и крепление корпуса к стене по ГОСТ 16371-2014')
    if not ('door' in names or 'window' in names):
        missing.append('проверить заполнение дверных и оконных проёмов')
    if not lights:
        missing.append('проверить монтаж и подключение светильников/люстры')
    text = 'Распознано: ' + ru_list + '. ' + furn_line + light_line + 'По набору объектов это похоже на ' + room + '. ' + implication
    if missing:
        text += ' Что проверить дальше: ' + '; '.join(missing[:3]) + '.'
    return text, room


def object_diff(before_objs, after_objs):
    b = {}
    a = {}
    for o in before_objs:
        b[o['ru']] = o
    for o in after_objs:
        a[o['ru']] = o
    added = sorted(set(a) - set(b))
    removed = sorted(set(b) - set(a))
    parts = []
    if added:
        parts.append('Появилось: ' + ', '.join(added) + '.')
        furn_added = [r for r in added if a[r]['kind'] in ('furniture', 'storage')]
        if furn_added:
            parts.append('Мебель и шкафы появились (' + ', '.join(furn_added) + ') — помещение перешло в стадию меблировки или эксплуатации, это повышает готовность.')
        light_added = [r for r in added if a[r]['kind'] == 'lighting']
        if light_added:
            parts.append('Освещение установлено (' + ', '.join(light_added) + ') — электромонтаж завершён.')
        fix_added = [r for r in added if a[r]['kind'] == 'fixture']
        if fix_added:
            parts.append('Сантехника и техника появились (' + ', '.join(fix_added) + ') — подключения выполнены, финишная стадия.')
    if removed:
        parts.append('Исчезло из кадра: ' + ', '.join(removed) + ' — демонтировано, вынесено или осталось за кадром.')
    if not added and not removed:
        parts.append('Набор объектов не изменился: динамика готовности обусловлена только поверхностями.')
    return {'added': added, 'removed': removed, 'text': ' '.join(parts)}


def surface_analysis(im, fixtures=False):
    hsv = CV2.cvtColor(im, CV2.COLOR_BGR2HSV)
    H = hsv[:, :, 0].astype(int)
    S = hsv[:, :, 1].astype(int)
    V = hsv[:, :, 2].astype(int)
    gray = CV2.cvtColor(im, CV2.COLOR_BGR2GRAY).astype(float)
    mean = CV2.blur(gray, (9, 9))
    sq = CV2.blur(gray * gray, (9, 9))
    std = NP.sqrt(NP.maximum(sq - mean * mean, 0))
    low = std < 6
    med = (std >= 6) & (std < 14)
    high = std >= 14
    m = {}
    m['brick'] = ((H <= 18) | (H >= 170)) & (S > 60) & (V > 50) & (V < 230)
    m['wood'] = (H > 10) & (H <= 30) & (S > 40) & (S < 170) & (V > 70) & (V < 220) & ~m['brick']
    m['glass'] = (H > 85) & (H < 135) & (S > 25) & (V > 110)
    m['painted'] = low & (V > 150) & ((S > 25) | (V > 235)) & ~m['glass'] & ~m['brick'] & ~m['wood']
    m['putty'] = low & (S <= 25) & (V > 150) & (V <= 235) & ~m['painted']
    m['concrete'] = (S < 45) & (V >= 60) & (V <= 160) & (med | high) & ~m['brick']
    m['plaster'] = (S < 50) & (V > 120) & (V <= 200) & med & ~m['concrete'] & ~m['putty'] & ~m['painted']
    edges = CV2.Canny(CV2.GaussianBlur(im, (3, 3), 0), 60, 160)
    grid = NP.zeros(im.shape[:2], bool)
    for ksz in (33, 65, 129):
        kh = CV2.getStructuringElement(CV2.MORPH_RECT, (ksz // 2, 1))
        kv = CV2.getStructuringElement(CV2.MORPH_RECT, (1, ksz // 2))
        lines = CV2.morphologyEx(edges, CV2.MORPH_CLOSE, kh) | CV2.morphologyEx(edges, CV2.MORPH_CLOSE, kv)
        lines = CV2.dilate(lines, NP.ones((5, 5), NP.uint8)) > 0
        density = CV2.boxFilter(lines.astype(NP.float32), -1, (ksz, ksz))
        grid |= density > 0.03
    m['tile'] = (low | med) & grid & ~m['glass']
    if fixtures:
        sanitary = (S < 35) & (V > 110) & (low | med) & ~m['brick'] & ~m['wood'] & ~m['glass']
        m['tile'] |= sanitary
    order = ['brick', 'wood', 'glass', 'tile', 'painted', 'putty', 'plaster', 'concrete']
    assigned = NP.zeros(im.shape[:2], bool)
    fr = {}
    overlay = im.copy()
    total = float(im.shape[0] * im.shape[1])
    for k in order:
        mk = m[k] & ~assigned
        assigned |= mk
        fr[k] = float(mk.sum()) / total
        overlay[mk] = (0.55 * overlay[mk] + 0.45 * NP.array(SURF_COLOR[k])).astype(NP.uint8)
    fr['other'] = float((~assigned).sum()) / total
    overlay[~assigned] = (0.75 * overlay[~assigned] + 0.25 * NP.array(SURF_COLOR['other'])).astype(NP.uint8)
    return fr, overlay


def analyze_photo(image, name='', comment=''):
    h0, w0 = image.shape[:2]
    scale = 900.0 / max(h0, w0) if max(h0, w0) > 900 else 1.0
    im = CV2.resize(image, (int(w0 * scale), int(h0 * scale))) if scale != 1.0 else image.copy()
    objects, detector, detect_note = detect_objects(im)
    fixtures = sum(1 for o in objects if o['kind'] == 'fixture')
    furniture = sum(1 for o in objects if o['kind'] == 'furniture')
    storage = sum(1 for o in objects if o['kind'] == 'storage')
    openings = sum(1 for o in objects if o['kind'] == 'opening')
    decor = sum(1 for o in objects if o['kind'] == 'decor')
    lighting = sum(1 for o in objects if o['kind'] == 'lighting')
    fr, overlay = surface_analysis(im, fixtures=fixtures > 0)
    overlay = draw_boxes(overlay, objects)
    surface_score = 100.0 * sum(fr[k] * SURF_W[k] for k in SURF_W) / max(sum(fr.values()), 1e-6)
    finished_share = 100.0 * (fr['painted'] + fr['tile'] + fr['glass'] + fr['wood'])
    bonus = int(min(35, 6 * fixtures + 4 * storage + 3 * furniture + 2 * openings + 2 * lighting + decor))
    readiness = int(max(0, min(100, round(0.85 * surface_score + bonus))))
    if fixtures:
        readiness = max(readiness, 78)
    elif storage >= 2 and furniture >= 2 and lighting >= 1:
        readiness = max(readiness, 85)
    elif storage >= 2 and furniture >= 2:
        readiness = max(readiness, 82)
    elif furniture >= 3:
        readiness = max(readiness, 70)
    stage = STAGES[0] if readiness < 35 else STAGES[1] if readiness < 70 else STAGES[2]
    conclusion, room = conclude(objects, fr, readiness)
    recs = []
    raw = sorted([(k, fr[k]) for k in ('brick', 'concrete', 'plaster', 'putty')], key=lambda x: -x[1])
    if raw and raw[0][1] > 0.12:
        recs.append({'brick': 'Выполнить оштукатуривание кладки по маякам, затем шпаклёвка под финиш.',
                     'concrete': 'Проверить ровность и влажность стяжки, затем грунтование и финишное покрытие пола.',
                     'plaster': 'Шпаклёвка в 2 слоя со шлифовкой и грунтованием, затем окраска или обои.',
                     'putty': 'Шлифовка, грунтование и финишная окраска в 2 слоя.'}[raw[0][0]])
    if fr['painted'] + fr['tile'] < 0.25 and not fixtures and not storage:
        recs.append('Финишная отделка поверхностей не выполнена — запланировать малярные или плиточные работы.')
    if storage:
        recs.append('Корпусная мебель распознана (' + ', '.join(sorted(set(o['ru'] for o in objects if o['kind'] == 'storage'))) +
                    '): проверить вертикаль фасадов, зазоры и крепление к стене по ГОСТ 16371-2014.')
    if openings:
        recs.append('Проёмы заполнены (' + ', '.join(sorted(set(o['ru'] for o in objects if o['kind'] == 'opening'))) +
                    '): проверить вертикаль коробок и притвор по ГОСТ 475-2016 и ГОСТ 23166-2021.')
    if fixtures:
        recs.append('Сантехника и техника на месте: проверить подключения, опрессовку и герметичность примыканий.')
    if lighting:
        recs.append('Освещение распознано (' + ', '.join(sorted(set(o['ru'] for o in objects if o['kind'] == 'lighting'))) +
                    '): проверить крепление, заземление металлических корпусов и работу выключателей по ПУЭ.')
    if not objects:
        recs.append('Мебель, шкафы, двери, сантехника и освещение не обнаружены — объект не в стадии эксплуатации.')
    if detect_note:
        recs.append(detect_note)
    if comment:
        recs.append('Комментарий с объекта: ' + comment)
    return {'name': name or 'Объект без названия', 'comment': comment,
            'readiness': int(readiness), 'stage': stage, 'stage_index': int(STAGES.index(stage)),
            'surface_score': round(float(surface_score), 1), 'finished_share': round(float(finished_share), 1),
            'bonus': bonus, 'fractions': {k: round(float(v) * 100, 1) for k, v in fr.items()},
            'objects': objects, 'detector': detector, 'detect_note': detect_note,
            'room': room, 'conclusion': conclusion,
            'recommendations': recs, 'norms': STAGE_NORMS[stage],
            'overlay_b64': encode_jpg(overlay), 'original_b64': encode_jpg(im),
            'thumb_b64': thumb_of(overlay),
            'ts': time.strftime('%d.%m.%Y %H:%M')}


