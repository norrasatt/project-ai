# นำเข้าโมดูล YOLO จากไลบรารี ultralytics สำหรับการทำ Object Detection
from ultralytics import YOLO
import os  # ใช้ตรวจสอบพาธไฟล์และโฟลเดอร์

# กำหนดพาธไปยังโฟลเดอร์ภาพสำหรับฝึกและตรวจสอบโมเดล
train_images = "datasets/train/images"
valid_images = "datasets/valid/images"

# ตรวจสอบว่ามีโฟลเดอร์ภาพสำหรับเทรนและวาลิเดชันอยู่จริงหรือไม่
print("✅ Train Images Exists:", os.path.exists(train_images))
print("✅ Valid Images Exists:", os.path.exists(valid_images))
print("📍 Current Directory:", os.getcwd())

# โหลดโมเดล YOLO เวอร์ชัน nano (yolov11n.pt)
model = YOLO("yolo11n.pt")

# เริ่มฝึกโมเดล โดยกำหนด:
# - ไฟล์ data.yaml ที่อธิบายพาธข้อมูลและรายชื่อพันธุ์สุนัข
# - จำนวนรอบการฝึก (epochs)
# - ขนาดของภาพที่ใช้ (imgsz)
# - อุปกรณ์ประมวลผล (device) เช่น GPU "0"
# - จำนวน workers สำหรับโหลดข้อมูล (ตั้งเป็น 0 เพื่อไม่ใช้ multiprocessing)
train_results = model.train(
    data="C:/yolo12345/datasets/data.yaml",
    epochs=100,
    imgsz=640,
    device="0",
    workers=0
)

# ประเมินผลโมเดลหลังการฝึกด้วยชุดข้อมูล validation
metrics = model.val()
