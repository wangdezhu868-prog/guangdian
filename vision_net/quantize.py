"""Static post-training QDQ INT8 using ONNX Runtime, calibrated on training images only."""
from pathlib import Path
import argparse
import cv2
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

ROOT=Path(__file__).resolve().parent


class Images(CalibrationDataReader):
    def __init__(self, paths):
        self.paths=iter(paths)

    def get_next(self):
        path=next(self.paths,None)
        if path is not None:
            import numpy as np
            image=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
            return {"images":cv2.dnn.blobFromImage(image,1/255,swapRB=True)}
        return None


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-images",type=Path,default=ROOT/"work"/"dataset"/"images"/"train")
    args=ap.parse_args()
    paths=sorted(args.train_images.glob("*.jpg"))[:48]
    if len(paths)<48: raise ValueError("Generate at least 48 training scenes for calibration")
    prepared=ROOT/"work"/"shape_inferred.onnx"
    quant_pre_process(str(ROOT/"xiangqi11n.onnx"),str(prepared),skip_symbolic_shape=True)
    quantize_static(str(prepared),str(ROOT/"xiangqi11n_int8.onnx"),Images(paths),
                    quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=["Conv"])
