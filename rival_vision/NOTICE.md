# 视觉模型来源

近摄批量棋种复核器沿用 [torchvision 的 MobileNetV3 实现](https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv3.py)，使用 Small 的前七个特征模块，宽度倍率 0.75。权重由本地字形和附件棋面图从头训练。便携包没有字体文件。授权与预训练条件分别按原资源核对。

对手车底中心网络在本地由合成数据训练。编码器初值取自 [torchvision ResNet18](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py) 官方权重 `resnet18-f37072fd.pth`，完整 SHA-256 为 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。附带本机 torchvision 0.28.0+cu126 的[软件许可原件](torchvision-LICENSE.txt)。预训练模型和数据集的使用条件应另行核对，软件许可只针对相应软件。

检测头和训练损失参考 [CenterNet 官方实现](https://github.com/xingyizhou/CenterNet) 的目标中心热图和回归设计。工程使用自己的地面点标注和轻量回归头。未使用 CenterNet 已训练权重。棋子检测沿用原工程 YOLO11n，来源和相关授权随原检测器保留。
