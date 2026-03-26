FROM python:3.10-slim

WORKDIR /app

# СЛОЙ 1: Системні бібліотеки для OpenCV (щоб працювала робота з відео)
RUN apt-get update && apt-get install -y \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev wget \
    && rm -rf /var/lib/apt/lists/*

# СЛОЙ 2: Python бібліотеки (Кешується)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# СЛОЙ 3: Завантаження новітньої YOLO11 (Medium)
# Це реліз кінця 2024 року, вона набагато краще бачить дрібні деталі на мильному фоні
RUN wget -O yolo11m.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt

# СЛОЙ 4: Твій код. Змінюєш worker.py -> білд займає 1 секунду!
COPY worker.py .

# Запуск без буферизації виводу, щоб логі йшли миттєво
CMD ["python", "-u", "worker.py"]
