import os
import cv2
import av

# 1. ЗАЖМИ SHIFT НА КЛАВИАТУРЕ
# 2. КЛИКНИ ПРАВОЙ КНОПКОЙ МЫШИ ПО ТВОЕМУ scan.mp4 
# 3. ВЫБЕРИ "КОПИРОВАТЬ КАК ПУТЬ"
# 4. ВСТАВЬ ЕГО СЮДА (оставь букву 'r' перед кавычками!)
FILE_PATH = r"C:\Users\kurich\Downloads\record3d-master\record3d-master\data\scan1\scan.MP4"

print("--- СТАРТ ЖЕСТКОЙ ДИАГНОСТИКИ ---")
print(f"Ищу файл: {FILE_PATH}")

if not os.path.exists(FILE_PATH):
    print("ОШИБКА: Файла не существует! Питон его не видит.")
    exit()

# Проверяем реальный размер файла
size_mb = os.path.getsize(FILE_PATH) / (1024 * 1024)
print(f"Размер файла: {size_mb:.2f} МБ")

if size_mb < 0.1:
    print("ОШИБКА: Файл пустой! Он весит меньше 100 килобайт. Видео битое.")
    exit()

print("Файл на месте и имеет вес. Пробуем выломать кадры через PyAV...")

try:
    container = av.open(FILE_PATH)
    frames_count = 0
    
    # Пытаемся декодировать первый видеопоток
    for frame in container.decode(video=0):
        frames_count += 1
        
        # Конвертируем сырой кадр сразу в понятный OpenCV формат матрицы (BGR)
        img = frame.to_ndarray(format='bgr24')
        
        cv2.imshow("TEST", img)
        
        # Ждем 33мс (имитация 30 FPS). Для закрытия нажми английскую 'q'
        if cv2.waitKey(33) & 0xFF == ord('q'):
            break
            
    print(f"--- УСПЕХ! Всего прочитано кадров: {frames_count} ---")
    cv2.destroyAllWindows()
except Exception as e:
    print(f"Критическая ошибка кодека: {e}")