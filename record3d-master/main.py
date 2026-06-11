import customtkinter as ctk
import cv2
import av
import mediapipe as mp
import numpy as np
import json
from PIL import Image, ImageTk
from record3d import Record3DStream
from threading import Event
import os

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class LidarUiApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("LiDAR Face Recognition & Depth Mapping System")
        self.geometry("1200x750")  # Немного увеличили высоту под ползунки
        self.resizable(False, False)

        self.mode = "offline"
        self.is_running = False
        self.video_iter = None
        self.container = None
        self.record3d_session = None
        self.live_event = Event()
        
        self.K_matrix = None

        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_detector = self.mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

        self._build_ui()

    def _build_ui(self):
        # 1. Левая панель управления (Sidebar)
        self.sidebar = ctk.CTkFrame(self, width=250, corner_radius=0)
        self.sidebar.pack(side="left", fill="y", padx=0, pady=0)

        self.logo_label = ctk.CTkLabel(self.sidebar, text="LiDAR CONTROL", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.pack(padx=20, pady=(20, 20))

        self.mode_label = ctk.CTkLabel(self.sidebar, text="Режим работы:")
        self.mode_label.pack(padx=20, pady=(10, 0), anchor="w")
        
        self.mode_switch = ctk.CTkSegmentedButton(self.sidebar, values=["Offline", "Live"], command=self._change_mode)
        self.mode_switch.set("Offline")
        self.mode_switch.pack(padx=20, pady=(5, 20), fill="x")

        self.path_label = ctk.CTkLabel(self.sidebar, text="Путь к файлу MP4:")
        self.path_label.pack(padx=20, pady=(10, 0), anchor="w")
        
        self.path_entry = ctk.CTkEntry(self.sidebar, placeholder_text="C:/data/scan.mp4")
        self.path_entry.insert(0, r"C:\Users\kurich\Downloads\record3d-master\record3d-master\data\scan1\scan.MP4")
        self.path_entry.pack(padx=20, pady=(5, 20), fill="x")

        # --- БЛОК КАЛИБРОВКИ ДЛЯ РЕЖИМА OFFLINE ---
        self.calib_frame = ctk.CTkLabel(self.sidebar, text="Калибровка сцены (м):", font=ctk.CTkFont(weight="bold"))
        self.calib_frame.pack(padx=20, pady=(10, 5), anchor="w")

        # Ползунок минимальной дальности (ближняя точка)
        self.lbl_min_d = ctk.CTkLabel(self.sidebar, text="Мин. глубина: 0.10 м", font=ctk.CTkFont(size=11))
        self.lbl_min_d.pack(padx=20, anchor="w")
        self.slider_min_d = ctk.CTkSlider(self.sidebar, from_=0.05, to=1.0, number_of_steps=19, command=self._update_slider_labels)
        self.slider_min_d.set(0.10)
        self.slider_min_d.pack(padx=20, pady=(0, 10), fill="x")

        # Ползунок максимальной дальности (расстояние до стены позади)
        self.lbl_max_d = ctk.CTkLabel(self.sidebar, text="Макс. глубина (стена): 2.00 м", font=ctk.CTkFont(size=11))
        self.lbl_max_d.pack(padx=20, anchor="w")
        # По умолчанию поставим 2.0 метра вместо прежних пяти
        self.slider_max_d = ctk.CTkSlider(self.sidebar, from_=1.0, to=5.0, number_of_steps=40, command=self._update_slider_labels)
        self.slider_max_d.set(2.00)
        self.slider_max_d.pack(padx=20, pady=(0, 20), fill="x")
        # ------------------------------------------

        self.btn_start = ctk.CTkButton(self.sidebar, text="ЗАПУСТИТЬ", fg_color="#2ecc71", hover_color="#27ae60", font=ctk.CTkFont(weight="bold"), command=self.start_processing)
        self.btn_start.pack(padx=20, pady=10, fill="x")

        self.btn_stop = ctk.CTkButton(self.sidebar, text="СТОП", fg_color="#e74c3c", hover_color="#c0392b", font=ctk.CTkFont(weight="bold"), command=self.stop_processing)
        self.btn_stop.pack(padx=20, pady=10, fill="x")
        self.btn_stop.configure(state="disabled")
        
        self.meta_label = ctk.CTkLabel(self.sidebar, text="Metadata: Ожидание...", text_color="#f39c12", font=ctk.CTkFont(size=12))
        self.meta_label.pack(padx=20, pady=(15, 0), anchor="w")

        # Экраны
        self.main_content = ctk.CTkFrame(self, fg_color="transparent")
        self.main_content.pack(side="right", fill="both", expand=True, padx=20, pady=20)

        self.screen_container = ctk.CTkFrame(self.main_content)
        self.screen_container.pack(fill="both", expand=True)

        self.rgb_wrapper = ctk.CTkFrame(self.screen_container)
        self.rgb_wrapper.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        self.lbl_rgb_title = ctk.CTkLabel(self.rgb_wrapper, text="RGB Face Tracker", font=ctk.CTkFont(weight="bold"))
        self.lbl_rgb_title.pack(pady=5)
        self.view_rgb = ctk.CTkLabel(self.rgb_wrapper, text="НЕТ СИГНАЛА", fg_color="black", width=430, height=500)
        self.view_rgb.pack(padx=10, pady=10, fill="both", expand=True)

        self.depth_wrapper = ctk.CTkFrame(self.screen_container)
        self.depth_wrapper.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        self.lbl_depth_title = ctk.CTkLabel(self.depth_wrapper, text="LiDAR Depth Map", font=ctk.CTkFont(weight="bold"))
        self.lbl_depth_title.pack(pady=5)
        self.view_depth = ctk.CTkLabel(self.depth_wrapper, text="НЕТ СИГНАЛА", fg_color="black", width=430, height=500)
        self.view_depth.pack(padx=10, pady=10, fill="both", expand=True)

        self.screen_container.grid_columnconfigure(0, weight=1)
        self.screen_container.grid_columnconfigure(1, weight=1)

        self.status_bar = ctk.CTkFrame(self.main_content, height=40, corner_radius=6)
        self.status_bar.pack(fill="x", pady=(10, 0))
        
        self.status_text = ctk.CTkLabel(self.status_bar, text="Статус: Готов к работе.", font=ctk.CTkFont(size=13))
        self.status_text.pack(side="left", padx=15)

        self.telemetry_text = ctk.CTkLabel(self.status_bar, text="Дистанция до лица: --", font=ctk.CTkFont(size=13, weight="bold"), text_color="#3498db")
        self.telemetry_text.pack(side="right", padx=15)

    def _update_slider_labels(self, *args):
        """Обновление подписей ползунков на ходу"""
        self.lbl_min_d.configure(text=f"Мин. глубина: {self.slider_min_d.get():.2f} м")
        self.lbl_max_d.configure(text=f"Макс. глубина (стена): {self.slider_max_d.get():.2f} м")

    def _change_mode(self, selected_mode):
        self.mode = selected_mode.lower()
        if self.mode == "live":
            self.path_entry.configure(state="disabled")
            self.slider_min_d.configure(state="disabled")
            self.slider_max_d.configure(state="disabled")
        else:
            self.path_entry.configure(state="normal")
            self.slider_min_d.configure(state="normal")
            self.slider_max_d.configure(state="normal")

    def _load_metadata(self, video_path):
        dir_name = os.path.dirname(video_path)
        meta_path = os.path.join(dir_name, "metadata.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, 'r') as f:
                    data = json.load(f)
                    if 'K' in data:
                        K = data['K']
                        self.K_matrix = np.array([
                            [K[0], K[1], K[2]],
                            [K[3], K[4], K[5]],
                            [K[6], K[7], K[8]]
                        ])
                        self.meta_label.configure(text="Metadata: Матрица K загружена", text_color="#2ecc71")
                        return True
            except Exception as e:
                self.meta_label.configure(text="Metadata: Ошибка чтения", text_color="#e74c3c")
        else:
            self.meta_label.configure(text="Metadata: Файл не найден", text_color="#e74c3c")
        return False

    def start_processing(self):
        self.is_running = True
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.mode_switch.configure(state="disabled")
        
        if self.mode == "offline":
            file_path = self.path_entry.get()
            if not os.path.exists(file_path):
                self.status_text.configure(text="Ошибка: Файл не найден!")
                self.stop_processing()
                return
            
            self._load_metadata(file_path)
            self.container = av.open(file_path)
            self.video_iter = self.container.decode(video=0)
            self.status_text.configure(text="Статус: Воспроизведение файла...")
            self._update_offline_frame()
        else:
            self.status_text.configure(text="Статус: Поиск iOS устройства по кабелю...")
            try:
                devs = Record3DStream.get_connected_devices()
                if not devs:
                    raise RuntimeError("Устройства не найдены.")
                self.record3d_session = Record3DStream()
                self.record3d_session.on_new_frame = lambda: self.live_event.set()
                self.record3d_session.connect(devs[0])
                
                intrinsic_raw = self.record3d_session.get_intrinsic_mat()
                self.K_matrix = np.array([[intrinsic_raw.fx, 0, intrinsic_raw.tx],
                                          [0, intrinsic_raw.fy, intrinsic_raw.ty],
                                          [0, 0, 1]])
                self.meta_label.configure(text="Metadata: Считано по USB", text_color="#2ecc71")
                
                self.status_text.configure(text="Статус: LIVE трансляция подключена.")
                self._update_live_frame()
            except Exception as e:
                self.status_text.configure(text=f"Ошибка подключения: {e}")
                self.stop_processing()

    def stop_processing(self):
        self.is_running = False
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.mode_switch.configure(state="normal")
        
        self.status_text.configure(text="Статус: Процесс остановлен.")
        self.telemetry_text.configure(text="Дистанция до лица: --")
        
        self.view_rgb.configure(text="НЕТ СИГНАЛА", image=None)
        self.view_depth.configure(text="НЕТ СИГНАЛА", image=None)
        
        if self.container:
            self.container.close()
            self.container = None
        if self.record3d_session:
            self.record3d_session = None

    def _process_core_logic(self, rgb_frame, depth_frame, is_live_data=False):
        h, w, _ = rgb_frame.shape
        rgb_converted = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2RGB)
        results = self.face_detector.process(rgb_converted)

        if results.detections:
            for detection in results.detections:
                self.mp_drawing.draw_detection(rgb_frame, detection)
                bboxC = detection.location_data.relative_bounding_box
                x_center = int((bboxC.xmin + bboxC.width / 2) * w)
                y_center = int((bboxC.ymin + bboxC.height / 2) * h)
                
                if 0 <= x_center < w and 0 <= y_center < h:
                    cv2.circle(rgb_frame, (x_center, y_center), 5, (0, 255, 0), -1)
                    
                    if is_live_data:
                        # По кабелю идут чистые физические метры без сжатия
                        distance_meters = depth_frame[y_center, x_center]
                        depth_vis = cv2.normalize(depth_frame, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                    else:
                        # ДИНАМИЧЕСКИЙ ПЕРЕСЧЕТ ИЗ СЛАЙДЕРОВ
                        depth_gray = cv2.cvtColor(depth_frame, cv2.COLOR_BGR2GRAY)
                        gray_val = depth_gray[y_center, x_center]
                        
                        max_val = self.slider_max_d.get()
                        min_val = self.slider_min_d.get()
                        
                        # Пересчитываем 0-255 яркости с учетом выставленных руками границ комнаты
                        ratio = gray_val / 255.0
                        distance_meters = max_val - ratio * (max_val - min_val)
                        depth_vis = depth_gray
                    
                    self.telemetry_text.configure(text=f"Дистанция до лица: {distance_meters:.2f} м")
                    cv2.circle(depth_vis, (x_center, y_center), 5, (255, 255, 255), -1)
                    return rgb_frame, depth_vis

        if is_live_data:
            depth_vis = cv2.normalize(depth_frame, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        else:
            depth_vis = cv2.cvtColor(depth_frame, cv2.COLOR_BGR2GRAY)
            
        return rgb_frame, depth_vis

    def _update_offline_frame(self):
        if not self.is_running:
            return

        try:
            frame = next(self.video_iter)
            img = frame.to_ndarray(format='bgr24')
            
            h, w, _ = img.shape
            half_w = w // 2
            
            depth_raw = img[:, :half_w]
            rgb_raw = img[:, half_w:]
            
            rgb_processed, depth_processed = self._process_core_logic(rgb_raw, depth_raw, is_live_data=False)
            self._display_images_in_ui(rgb_processed, depth_processed)
            
            self.after(33, self._update_offline_frame)
            
        except StopIteration:
            self.status_text.configure(text="Статус: Файл полностью обработан.")
            self.stop_processing()

    def _update_live_frame(self):
        if not self.is_running:
            return

        if self.live_event.is_set():
            depth_raw = self.record3d_session.get_depth_frame()
            rgb_raw = self.record3d_session.get_rgb_frame()

            if depth_raw is not None and rgb_raw is not None:
                rgb_frame = cv2.cvtColor(rgb_raw, cv2.COLOR_RGB2BGR)
                rgb_processed, depth_processed = self._process_core_logic(rgb_frame, depth_raw, is_live_data=True)
                self._display_images_in_ui(rgb_processed, depth_processed)
                
            self.live_event.clear()
            
        self.after(5, self._update_live_frame)

    def _display_images_in_ui(self, rgb_img, depth_img):
        rgb_ui = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
        depth_ui = cv2.cvtColor(depth_img, cv2.COLOR_GRAY2RGB)
        
        rgb_pil = Image.fromarray(cv2.resize(rgb_ui, (430, 500)))
        depth_pil = Image.fromarray(cv2.resize(depth_ui, (430, 500)))
        
        ctk_rgb_img = ctk.CTkImage(light_image=rgb_pil, dark_image=rgb_pil, size=(430, 500))
        ctk_depth_img = ctk.CTkImage(light_image=depth_pil, dark_image=depth_pil, size=(430, 500))
        
        self.view_rgb.configure(image=ctk_rgb_img, text="")
        self.view_depth.configure(image=ctk_depth_img, text="")
        self.view_rgb.image = ctk_rgb_img
        self.view_depth.image = ctk_depth_img

if __name__ == "__main__":
    app = LidarUiApp()
    app.mainloop()