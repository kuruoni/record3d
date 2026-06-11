import numpy as np
from record3d import Record3DStream
import cv2
import av
import mediapipe as mp
from threading import Event
import os

class LidarFaceApp:
    def __init__(self, mode='live', file_path=None):
        """
        mode: 'live' (работа напрямую по кабелю) или 'offline' (чтение из файла .mp4)
        file_path: путь к файлу для offline режима
        """
        self.mode = mode
        self.file_path = file_path
        
        self.event = Event()
        self.session = None
        self.DEVICE_TYPE__TRUEDEPTH = 0
        self.DEVICE_TYPE__LIDAR = 1
        
        # Инициализируем нейросеть MediaPipe один раз для всего класса
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils

    def on_new_frame(self):
        """Вызывается автоматически при приходе нового кадра по кабелю"""
        self.event.set()

    def on_stream_stopped(self):
        print('Стрим по кабелю остановлен.')

    def connect(self, dev_idx=0):
        if self.mode == 'live':
            print('Ищу подключенные устройства Apple...')
            devs = Record3DStream.get_connected_devices()
            print(f"Найдено устройств: {len(devs)}")
            for dev in devs:
                print(f"\tID: {dev.product_id}\n\tUDID: {dev.udid}\n")

            if len(devs) <= dev_idx:
                raise RuntimeError(f"Не могу подключиться к устройству #{dev_idx}. Проверь кабель!")

            dev = devs[dev_idx]
            self.session = Record3DStream()
            self.session.on_new_frame = self.on_new_frame
            self.session.on_stream_stopped = self.on_stream_stopped
            self.session.connect(dev)
            print("Успешно подключено! Стрим пошел.")
        else:
            if not os.path.exists(self.file_path):
                raise FileNotFoundError(f"Файл не найден по пути: {self.file_path}")
            print(f"Офлайн-режим. Готов к чтению файла: {self.file_path}")

    def start_processing(self):
        # Открываем контекст детектора лиц MediaPipe
        with self.mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
            if self.mode == 'live':
                self._run_live_pipeline(face_detection)
            else:
                self._run_offline_pipeline(face_detection)

    def _run_live_pipeline(self, face_detection):
        print("Запуск обработки LIVE потока. Нажми 'q' в окне видео для выхода.")
        while True:
            self.event.wait() # Ждем кадр от айфона
            
            # В live-режиме Record3D отдает сырые матрицы раздельно!
            depth_raw = self.session.get_depth_frame() # Матрица float32 (дистанция в метрах)
            rgb_raw = self.session.get_rgb_frame()     # Матрица uint8 (цвета RGB)
            
            if depth_raw is None or rgb_raw is None:
                self.event.clear()
                continue

            # Зеркалим, если это фронталка TrueDepth (на Лидаре обычно не нужно, но оставим проверку)
            if self.session.get_device_type() == self.DEVICE_TYPE__TRUEDEPTH:
                depth_raw = cv2.flip(depth_raw, 1)
                rgb_raw = cv2.flip(rgb_raw, 1)

            # Создаем копию для OpenCV (он любит BGR формат)
            rgb_frame = cv2.cvtColor(rgb_raw, cv2.COLOR_RGB2BGR)
            
            # Ищем лица. На вход подаем rgb_raw, так как MediaPipe хочет чистый RGB
            results = face_detection.process(rgb_raw)

            if results.detections:
                for detection in results.detections:
                    self.mp_drawing.draw_detection(rgb_frame, detection)
                    
                    bboxC = detection.location_data.relative_bounding_box
                    ih, iw, _ = rgb_frame.shape
                    x_center = int((bboxC.xmin + bboxC.width / 2) * iw)
                    y_center = int((bboxC.ymin + bboxC.height / 2) * ih)
                    
                    if 0 <= x_center < iw and 0 <= y_center < ih:
                        # ВАЖНО: В live-режиме Record3D дает глубину СРАЗУ В МЕТРАХ (float32)!
                        distance_meters = depth_raw[y_center, x_center]
                        
                        cv2.circle(rgb_frame, (x_center, y_center), 5, (0, 255, 0), -1)
                        # Выводим расстояние в метрах с округлением до сантиметров
                        cv2.putText(rgb_frame, f"Dist: {distance_meters:.2f} m", (x_center, y_center - 20), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


            depth_vis = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            
            cv2.imshow('RGB - Face Tracker (LIVE)', rgb_frame)
            cv2.imshow('Depth - Map Sync (LIVE)', depth_vis)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            self.event.clear()
            
        cv2.destroyAllWindows()

    def _run_offline_pipeline(self, face_detection):
        print("Запуск обработки файла через PyAV...")
        container = av.open(self.file_path)
        
        for frame in container.decode(video=0):
            img = frame.to_ndarray(format='bgr24')
            
            h, w, _ = img.shape
            half_w = w // 2
            

            depth_frame = img[:, :half_w]
            rgb_frame = img[:, half_w:]
            
            depth_gray = cv2.cvtColor(depth_frame, cv2.COLOR_BGR2GRAY)
            rgb_converted = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2RGB)
            results = face_detection.process(rgb_converted)

            if results.detections:
                for detection in results.detections:
                    self.mp_drawing.draw_detection(rgb_frame, detection)
                    
                    bboxC = detection.location_data.relative_bounding_box
                    ih, iw, _ = rgb_frame.shape
                    x_center = int((bboxC.xmin + bboxC.width / 2) * iw)
                    y_center = int((bboxC.ymin + bboxC.height / 2) * ih)
                    
                    if 0 <= x_center < iw and 0 <= y_center < ih:
                        depth_value = depth_gray[y_center, x_center]
                        
                        cv2.circle(rgb_frame, (x_center, y_center), 5, (0, 255, 0), -1)
                        cv2.putText(rgb_frame, f"Depth Value: {depth_value}", (x_center, y_center - 20), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.circle(depth_gray, (x_center, y_center), 5, (255, 255, 255), -1)

            cv2.imshow('RGB - Face Tracker (Offline)', rgb_frame)
            cv2.imshow('Depth - Map Sync (Offline)', depth_gray)

            if cv2.waitKey(33) & 0xFF == ord('q'):
                break
                
        cv2.destroyAllWindows()
        print("Файл полностью обработан.")


if __name__ == '__main__':
    print("Выберите режим: live/offline")
    CURRENT_MODE = input()
    
    if CURRENT_MODE == 'live':
        app = LidarFaceApp(mode='live')
    elif CURRENT_MODE== 'offline':
        VIDEO_PATH = r"C:\Users\kurich\Downloads\record3d-master\record3d-master\data\scan1\scan.MP4"
        app = LidarFaceApp(mode='offline', file_path=VIDEO_PATH)
    else:
        print("Неверный режим, выберите live или offline")
        CURRENT_MODE = input()
    app.connect()
    app.start_processing()