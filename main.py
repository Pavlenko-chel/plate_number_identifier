import cv2
import torch
from ultralytics import YOLO
import easyocr
import psycopg2
from datetime import datetime, timedelta
import os
import argparse
import urllib.request

IMAGE_PATH = r'images/1565108338115153950.jpg'

PLATE_MODEL_URL = "https://github.com/Runoi/ANPR-System/blob/main/models/yolo/model/best.pt"
PLATE_MODEL_FILENAME = "best_anpr.pt"

VEHICLE_CONFIDENCE = 0.3
PLATE_CONFIDENCE = 0.3
OCR_CONFIDENCE = 0.3

DB_CONFIG = {
    'dbname': 'trucks',
    'user': 'postgres',
    'password': '111',
    'host': 'localhost',
    'port': '5432'
}

print("Загрузка моделей...")
vehicle_model = YOLO('yolo11s.pt')

def load_plate_model():

    if not os.path.exists(PLATE_MODEL_FILENAME):
        print(f"Скачивание модели номеров ANPR...")
        try:
            urllib.request.urlretrieve(PLATE_MODEL_URL, PLATE_MODEL_FILENAME)
            print(f"Модель скачана и сохранена как {PLATE_MODEL_FILENAME}")
        except Exception as e:
            raise RuntimeError(
                f"Не удалось скачать модель автоматически.\n"
            ) from e
    else:
        print(f"Используется локальная модель {PLATE_MODEL_FILENAME}")
    return YOLO(PLATE_MODEL_FILENAME)

plate_model = load_plate_model()

ocr_reader = easyocr.Reader(['ru'], gpu=torch.cuda.is_available())
print("Модели готовы к работе.")

def setup_database():
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS truck_plates (
            id SERIAL PRIMARY KEY,
            vehicle_type VARCHAR(50),
            license_plate TEXT,
            video_timestamp VARCHAR(100),
            source_type VARCHAR(30),
            source_path TEXT,
            detection_time TIMESTAMP
        );
    """)
    conn.commit()
    return conn

def save_to_db(conn, vehicle_type, plate_text, video_ts, source_type, source_path):
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO truck_plates (vehicle_type, license_plate, video_timestamp,
                                      source_type, source_path, detection_time)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (vehicle_type, plate_text, video_ts, source_type, source_path, datetime.now()))
    conn.commit()


def detect_and_read_plate(vehicle_crop):
    results = plate_model(vehicle_crop, conf=PLATE_CONFIDENCE, verbose=False)
    plate_text = ""

    for r in results:
        boxes = r.boxes
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                plate_crop = vehicle_crop[y1:y2, x1:x2]

                ocr_results = ocr_reader.readtext(plate_crop)
                for (bbox, text, prob) in ocr_results:
                    if prob > OCR_CONFIDENCE and len(text) > 4:
                        plate_text += text + ' '
    return plate_text.strip()

def process_frame(frame, conn, source_type, source_path=None, fps=None, frame_idx=0):
    if source_type == 'video_file' and fps and fps > 0:
        seconds = frame_idx / fps
        td = timedelta(seconds=seconds)
        ms = int((td.total_seconds() - int(td.total_seconds())) * 1000)
        video_ts = f"{int(td.total_seconds() // 3600):02}:{int((td.total_seconds() % 3600) // 60):02}:{int(td.total_seconds() % 60):02}.{ms:03}"
    else:
        video_ts = 'live' if source_type == 'ip_camera' else 'N/A'

    # 7 = грузовики
    detections = vehicle_model(frame, conf=VEHICLE_CONFIDENCE, classes=[7], verbose=False)
    for result in detections:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                truck_crop = frame[y1:y2, x1:x2]
                plate_text = detect_and_read_plate(truck_crop)

                if plate_text:
                    # Рамка
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, plate_text, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                    save_to_db(conn, 'truck', plate_text, video_ts, source_type, source_path)
                    print(f"Грузовик: {plate_text} | Тайм-код: {video_ts}")
    return frame

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Детекция грузовиков и номеров (ANPR YOLOv8)")
    parser.add_argument('--image', type=str, help='Путь к изображению')
    parser.add_argument('--video', type=str, help='Путь к видеофайлу или RTSP-потоку')
    args = parser.parse_args()

    conn = setup_database()
    print("БД готова.")

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Не удалось загрузить изображение: {args.image}")
        else:
            source_path = os.path.abspath(args.image)
            processed = process_frame(frame, conn, 'image', source_path)
            cv2.imshow('Truck & Plate Detection (ANPR)', processed)
            cv2.waitKey(0)
    elif args.video:
        source_path = args.video
        if source_path.startswith('rtsp://') or source_path.startswith('http://'):
            source_type = 'ip_camera'
            source_path_display = source_path
        else:
            source_type = 'video_file'
            source_path_display = os.path.abspath(source_path)

        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            print(f"Не удалось открыть источник: {source_path}")
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                processed = process_frame(frame, conn, source_type, source_path_display,
                                          fps=fps if fps > 0 else None, frame_idx=frame_idx)
                cv2.imshow('Truck & Plate Detection (ANPR) [Q - exit]', processed)
                frame_idx += 1
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            cap.release()
    else:
        if os.path.exists(IMAGE_PATH):
            print(f"Используется изображение по умолчанию: {IMAGE_PATH}")
            frame = cv2.imread(IMAGE_PATH)
            if frame is not None:
                processed = process_frame(frame, conn, 'image', os.path.abspath(IMAGE_PATH))
                cv2.imshow('Truck & Plate Detection (ANPR)', processed)
                cv2.waitKey(0)
        else:
            print("Укажите --image или --video. Примеры:")
            print("  python script.py --image truck.jpg")
            print("  python script.py --video road.mp4")
            print("  python script.py --video rtsp://login:password@192.168.1.100:554/stream")

    cv2.destroyAllWindows()
    conn.close()
    print("Готово.")