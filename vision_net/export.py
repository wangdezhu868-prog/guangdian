"""Export with Ultralytics' public API and a fixed input shape for the car."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT/".config"))
os.environ.setdefault("YOLO_OFFLINE","true")
from ultralytics import YOLO

if __name__=="__main__":
    YOLO(str(ROOT/"xiangqi11n.pt")).export(format="onnx",imgsz=512,opset=17,
                                          dynamic=False,simplify=False,device="cpu")
