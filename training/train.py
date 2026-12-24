from ultralytics import YOLO

model = YOLO("yolo26s-seg.pt")

results = model.train(
    data="/content/EcoVision_YOLO26_SAM3/data.yaml",
    epochs=50,
    imgsz=1024,
    batch=4,
    device=0,
    workers=2,
    patience=15,
    amp=True,
    cache=False,
    seed=42,
    save=True,
    save_period=10,
    project="/content/drive/MyDrive/EcoVision_Training",
    name="YOLO26s_SAM3_v1"
)
