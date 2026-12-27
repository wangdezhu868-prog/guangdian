"""Fine-tune upstream (unmodified) YOLO11n Detect on 14 regulation labels."""
from pathlib import Path
import argparse
import os
import shutil

ROOT=Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT/".config"))
os.environ.setdefault("YOLO_OFFLINE","true")
(ROOT/".config"/"Ultralytics").mkdir(parents=True,exist_ok=True)
from ultralytics import YOLO


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"work"/"dataset"/"data.yaml")
    parser.add_argument("--weights",type=Path,default=ROOT/"yolo11n.pt")
    parser.add_argument("--epochs",type=int,default=40)
    parser.add_argument("--device",default="0")
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--workers",type=int,default=0)
    args=parser.parse_args()
    detector=YOLO(str(args.weights))
    detector.train(data=str(args.data.resolve()),device=args.device,imgsz=512,batch=args.batch,
                   epochs=args.epochs,workers=args.workers,optimizer="AdamW",lr0=.0015,lrf=.05,
                   mosaic=0.,mixup=0.,scale=.12,translate=.04,fliplr=0.,flipud=0.,hsv_h=.005,
                   hsv_s=.18,hsv_v=.15,amp=False,cache="ram",plots=False,seed=2026,
                   project=str(ROOT/"work"),name="train",exist_ok=True,verbose=False)
    shutil.copy2(detector.trainer.best,ROOT/"xiangqi11n.pt")


if __name__=="__main__":
    main()
