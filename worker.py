import json
import os
import time
import threading
from enum import Enum
from typing import Any, Dict, List

# --- ХАК ДЛЯ СТАБІЛЬНОСТІ: Читаємо RTSP тільки по TCP ---
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
import numpy as np
import pika
from ultralytics import YOLO

class State(Enum):
    IDLE = "idle"
    ACTIVE = "active"

class RabbitMQPublisher:
    def __init__(self, url: str, queue: str = "ai_results") -> None:
        self._url = url
        self._queue = queue
        self._connection = None
        self._channel = None

    def connect(self) -> None:
        params = pika.URLParameters(self._url)
        self._connection = pika.BlockingConnection(params)
        self._channel = self._connection.channel()
        self._channel.queue_declare(queue=self._queue, durable=False)

    def publish(self, message: dict[str, Any]) -> None:
        if self._channel is None or not self._connection.is_open:
            self.connect()
        body = json.dumps(message).encode("utf-8")
        self._channel.basic_publish(exchange="", routing_key=self._queue, body=body)

    def close(self) -> None:
        if self._connection and self._connection.is_open:
            self._connection.close()

class CameraStream:
    def __init__(self, cam_id: str, rtsp_url: str):
        self.cam_id = cam_id
        self.rtsp_url = rtsp_url
        self.cap = cv2.VideoCapture(rtsp_url)
        self.latest_frame = None
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._update_frame, daemon=True).start()

    def _update_frame(self):
        while self.running:
            if not self.cap.isOpened():
                time.sleep(1)
                self.cap = cv2.VideoCapture(self.rtsp_url)
                continue
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.latest_frame = frame
            else:
                print(f"[{self.cam_id}] ⚠️ Втрачено потік відео, перезапуск...")
                self.cap.release()
                time.sleep(1)

    def get_frame(self):
        with self.lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None

class BruteForceAnalyzer:
    IDLE_FPS = 2.0
    ACTIVE_FPS = 15.0
    COOLDOWN_SECONDS = 3.0
    WEAPON_MEMORY_SECONDS = 1.5  # Час "залипання" зброї в пам'яті

    def __init__(self, cameras_config: List[Dict[str, str]], amqp_url: str):
        print("[*] Ініціалізація BRUTE FORCE V8 (з Анти-Мерехтінням)...")
        print("1. Завантаження найновішої YOLO11 (Medium)...")
        self._model = YOLO("yolo11m.pt")

        # Створюємо фільтр жорсткого контрасту для темних і сірих зон
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

        self._publisher = RabbitMQPublisher(amqp_url) if amqp_url else None
        self.streams = {c["id"]: CameraStream(c["id"], c["url"]) for c in cameras_config}

        self.states = {c["id"]: State.IDLE for c in cameras_config}
        self.last_processed = {c["id"]: 0.0 for c in cameras_config}
        self.last_person_time = {c["id"]: 0.0 for c in cameras_config}

        # Пам'ять для згладжування зброї (Anti-Flickering)
        self.last_weapons = {c["id"]: [] for c in cameras_config}
        self.last_weapon_time = {c["id"]: 0.0 for c in cameras_config}

    def _enhance_image(self, frame):
        # Витягуємо метал із сірого фону
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        cl = self.clahe.apply(l_channel)
        merged = cv2.merge((cl, a, b))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def run(self) -> None:
        print(f"[*] Старт аналітики для {len(self.streams)} камер...")
        try:
            while True:
                now = time.time()
                for cam_id, stream in self.streams.items():
                    state = self.states[cam_id]
                    target_fps = self.ACTIVE_FPS if state == State.ACTIVE else self.IDLE_FPS

                    if now - self.last_processed[cam_id] < (1.0 / target_fps):
                        continue

                    raw_frame = stream.get_frame()
                    if raw_frame is None: continue
                    self.last_processed[cam_id] = now

                    enhanced_frame = raw_frame

                    # Шукаємо Людину(0) та Зброю: 42(fork), 43(knife), 44(spoon), 76(scissors)
                    results = self._model(enhanced_frame, classes=[0, 42, 43, 44, 76], conf=0.15, imgsz=640, verbose=False)

                    persons = []
                    weapons = []

                    for b in results[0].boxes:
                        cls_id = int(b.cls[0])
                        conf = float(b.conf[0])
                        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())

                        # ЛОГІКА ДЛЯ ЛЮДЕЙ
                        if cls_id == 0:
                            if conf > 0.40:
                                persons.append({
                                    "track_id": 1,
                                    "danger_level": 1,
                                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": round(conf, 2)},
                                    "keypoints": {},
                                    "action_state": "idle",
                                    "weapons": []
                                })
                        
                        # ЛОГІКА ДЛЯ ЗБРОЇ
                        elif cls_id in [42, 43, 44, 76]:
                            weapons.append({
                                "label": "weapon",
                                "hand": "unknown",
                                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": round(conf, 2)}
                            })

                    # --- ЛОГІКА ЗГЛАДЖУВАННЯ (АНТИ-БЛИМАННЯ) ---
                    if len(weapons) > 0:
                        # Бачимо зброю - оновлюємо пам'ять
                        self.last_weapons[cam_id] = weapons
                        self.last_weapon_time[cam_id] = now
                    else:
                        # Зброя змазалась, але 1.5 секунди ще не пройшло - беремо з пам'яті
                        if now - self.last_weapon_time[cam_id] < self.WEAPON_MEMORY_SECONDS:
                            weapons = self.last_weapons[cam_id]

                    # Збираємо фінальний пакет
                    if len(persons) > 0:
                        if len(weapons) > 0:
                            persons[0]["weapons"] = weapons
                            persons[0]["danger_level"] = 5

                        # Публікація в RabbitMQ
                        if self.states[cam_id] == State.IDLE:
                            print(f"[{cam_id}] 🟢 Движ! Перехід в ACTIVE.")
                            self.states[cam_id] = State.ACTIVE

                        self.last_person_time[cam_id] = now
                        event = {
                            "camera_id": cam_id,
                            "timestamp": now,
                            "persons": persons
                        }
                        if self._publisher:
                            self._publisher.publish(event)

                        log_msg = f"[{cam_id}] 📡 Відправлено: Людей: {len(persons)}"
                        if len(weapons) > 0:
                            log_msg += f" | 🔪 ЗБРОЯ: {len(weapons)} (Стабільна)"
                        print(log_msg)

                    else:
                        if self.states[cam_id] == State.ACTIVE and (now - self.last_person_time[cam_id]) >= self.COOLDOWN_SECONDS:
                            print(f"[{cam_id}] 🛑 Тишина. Перехід в IDLE.")
                            self.states[cam_id] = State.ACTIVE = State.IDLE

                time.sleep(0.01)
        finally:
            if self._publisher: self._publisher.close()

if __name__ == "__main__":
    CAMERAS_JSON = os.getenv("CAMERAS_CONFIG", '[{"id": "main", "url": "rtsp://192.168.0.103:8554/cam1"}]')
    AMQP_URL = os.getenv("AMQP_URL", "amqp://guest:guest@192.168.0.103:30572/")
    analyzer = BruteForceAnalyzer(json.loads(CAMERAS_JSON), AMQP_URL)
    analyzer.run()
