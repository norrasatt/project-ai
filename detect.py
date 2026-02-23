from ultralytics import YOLO

def main():
    model = YOLO('best.pt')

    results = model("test/images.jpg")
    results[0].show()

    metrics = model.val(data="C:/yolo12345/datasets/data.yaml")

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()  # <-- เพิ่มบรรทัดนี้เพื่อรองรับ Windows
    main()