> 复现此项外部基线前，按下方链接取回原作者的模型和示例图，分别放到本目录的 vin-small.onnx 和 upstream-example.png。公开快照附评测器、原报告及许可文本。

# 公开象棋权重的直接迁移对照

取原作者 **VinXiangQi v1.4.0** 发行包 `VinXiangQi.v1.4.0.zip` 中的 `Models/小模型.onnx`，以 `vin-small.onnx` 保存。网络输入为 640 × 640，输出包含红黑各七种棋子和棋盘类别。权重大小 7,550,248 字节，SHA-256 为 `c51a772997ad1c44b360281363cd4138d86a3f5afcc424b00866397ee9a064d7`。原仓库许可证随附。作者的应用处理游戏画面。[官方发行包](https://github.com/Vincentzyx/VinXiangQi/releases/tag/v1.4.0) · [原版类别和阈值](https://github.com/Vincentzyx/VinXiangQi/blob/v1.4.0/VinXiangQi/YoloXiangQiModel.cs) · [原版示例](https://github.com/Vincentzyx/VinXiangQi/blob/v1.4.0/assets/image-20220711145437807.png)

运行 `python external_eval/evaluate.py`。Python 适配器用 ONNX Runtime 在 CPU 上执行整图前向，按 YOLOv5 的 objectness × 类别分数打分，OpenCV 做 NMS。舍去棋盘类别，允许棋子位于任意位置。将原版黑方类别映射到赛题乙方，使用 20 mm 配对半径核验棋心。示例截图只用于确认此配置能在来源域检出棋子。

| 分数阈值 | 作者截图检出框数 | 本题合成帧定位正确 | 本题合成帧阵营与棋种均正确 |
|---|---:|---:|---:|
| 0.70 | 32 | 27/32 | 6/32 |
| 0.25 | 33 | 32/32 | 6/32 |

本题对照为一幅未见字体黑底棋的合成散放图，足以说明在该帧上“能找到棋”与“能正确算分”的差距。跨局面、跨字体结果使用赛题微调权重另行测试。[数值记录](transfer.json)
