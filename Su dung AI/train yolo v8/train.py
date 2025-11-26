from ultralytics import YOLO


model = YOLO("yolov8x.pt")

results = model.train(
        data="mydata.yaml",
        device = "0",
        epochs=100)
