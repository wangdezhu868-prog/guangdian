# 赛题一车载视觉

从一张照片中找出可见棋子，给出每枚棋子的场地坐标、阵营、棋种和匹配质量。规则以所给通知 PDF 第 4–8 页（赛题一及附件）为依据。黑色是棋体颜色，阵营取决于红字或白字。棋种基础分依次为帅/将 10、车 5、马/炮 3、相/象和仕/士 2、兵/卒 1。

## 跑通示例

以下命令从项目根目录运行。识别只需要 NumPy 和 OpenCV，内置的 62 张字形掩模已经打包在 `vision/glyphs.npz` 中。当前环境已经实测可以直接运行。

```powershell
python vision/detect.py vision/example/camera.png --calibration vision/example/calibration.json --output vision/example/detections.json --overlay vision/example/recognition.jpg
python vision/test_detector.py
```

`camera.png` 是 32 枚棋子的合成相机图，`recognition.jpg` 在原图叠加棋心和识别结果，`truth.json` 列出生成时的真实位置。标记 `unknown` 表示本次读数留待下一次观察。要在新环境中安装运行依赖，可执行 `python -m pip install -r vision/requirements.txt`。

## 给自己的相机标定

1. 固定焦距、分辨率、安装角度。镜头畸变明显时，用相机内参对输入图像去畸变，取点和运行识别均使用同样的去畸变图像。
2. 将四个标记放在离地 **17 mm** 的同一平面上，使其围住准备使用的视野。相机看到的是棋子顶面，使用顶面标定可消除斜视时由厚度带来的平面偏差。记录图上像素中心和用尺测得的平面坐标。按顺时针或逆时针同一环绕顺序填入四对点，单位分别为像素和毫米。
3. 复制 `example/calibration.json`。填入实际解码图像的 `image_size_px`（宽、高）、`image_points` 和 `plane_points_mm`。识别限制在四点围成的区域，边缘截断的棋子会跳过。四点以外的区域需要下一帧观测。用四角之间单独测量的一个点检查位置误差，覆盖近端和远端各测一次。
4. 车载相机使用 `"frame": "robot"`。局部原点是底盘中心，车头为 +x，车右为 +y。世界原点取场地左上角，右为 +x，下为 +y。识别时用 `--pose 1500 1000 90` 传入该帧对应的车中心坐标和顺时针航向角（0° 时车头朝场地右端）。麦轮保持航向时仍需更新车中心坐标。示例的 `"frame": "field"` 适用于离线固定视角或已经知道当帧四点世界坐标的情况。
5. 换自己的图像路径运行同一个命令，同时保存叠图。调整曝光，使白字仍有笔画空隙、红字可与黑底分开。全部识别计算可以在车载机完成。

## 识别输出如何送给策略

`pieces[].x/y` 是棋心毫米坐标。`visible_polygon_mm` 标记此帧的有效标定区域。`id` 仅在当帧唯一。跟踪器使用每帧曝光时的车体位姿得到的棋心坐标重新关联；推过棋子后应重观测。

| 字段 | 含义 |
| --- | --- |
| `team`、`team_confidence` | red / white / unknown；从颜色像素量和两色占比计算 0–1 质量指标 |
| `kind`、`value` | king、rook、horse、cannon、elephant、advisor、pawn；拒识时输出 unknown 和 null |
| `kind_confidence`、`confidence` | 字形匹配质量、队色质量与字形质量的乘积。两者均为启发式指标，未经现场概率标定 |
| `match_similarity`、`match_margin` | 最佳模板相似度、最佳棋种与次佳棋种的差，用于检查拒识原因 |
| `image_xy` | 输入照片中的棋心像素，便于查看错检和漏检 |

程序按物理直径 67 mm 在校正后的图像上找圆，在黑底棋面上提取红字或白字并裁去装饰外圈，匹配多个角度、简繁字形及附件图示书法。模板相似度低于 0.78 或最佳棋种与次佳种的相似度差低于 0.022 时拒识。策略仍可使用已知阵营和棋心，把未知分值作为不确定量。计分由棋子所在区域、完整入区与接触地面的状态决定。单帧识别只读取棋种基础分。

台架或车载视频循环可以长驻一个识别器，避免逐帧重新加载模板。

```python
from vision.detect import Detector, read_json

detector = Detector(read_json("my_camera.json"))
# bgr_frame 来自同分辨率的 OpenCV 相机，pose 对应本帧曝光时刻
observation = detector.detect(bgr_frame, pose=(x_mm, y_mm, yaw_deg))
```


## 多帧记忆与推棋规划

`vision/tracking.py` 提供短时场地图。相机输出每一帧后可直接把更新结果交给整片推棋规划器。时间使用同一单调时钟的秒数。以下代码可在项目根目录执行。

```python
from vision.detect import Detector, read_image, read_json
from vision.tracking import PieceMap
from strategy import rank_sweeps

detector = Detector(read_json("vision/example/calibration.json"))
memory = PieceMap(ttl_s=2.0, gate_mm=85.0, miss_limit=2)
image = read_image("vision/example/camera.png")
for t in (0.0, 0.2):  # 离线示例重复读取一张图片；上车后每次输入新的曝光
    observation = detector.detect(image)
    state = memory.update(observation, now=t)
best = rank_sweeps(state["pieces"], "red", (850, 1650))[0]
print(best["action"], best["piece_ids"])
```

- 每局、每车建一份 `PieceMap`，新局或金球重新布棋时调用 `clear()`。同一曝光只调用一次 `update`。控制器在相邻曝光之间调用 `snapshot(now)` 可获得当前有效记忆。多相机同时曝光时，应先把重叠视野内的重复棋子合并，然后以共同时间戳送入。
- 跟踪器在场地坐标中做带距离门限的一对一近邻匹配。明确的异色禁止关联，棋种冲突降低匹配优先级。无歧义时，新帧虽然拒识，已有棋种仍可保留。当两个邻近候选的代价相差 8 mm 以内且已有标签不同，未知观测会保留为未知，避免把高分棋身份错误传递。
- `last_seen` 记录最近一次实见时间，`age_s` 是距今秒数，`observed` 标出当前时刻这一曝光的实见项。`visible_ids` 保存最近一次曝光中匹配或新建的轨迹编号。地图中的 ID 只标记本局短时轨迹。相机重新排序检测结果不影响已有轨迹 ID。
- 视野内漏检累计两次会移除该轨迹，再次看到可建立新轨迹。默认只在标定多边形向内缩进 33.5 mm 的区域累计漏检，以便处理边缘截断。有对车或推板遮挡掩模时，传入 `update(observation, now=t, visible=can_see_entire_disc)`，其中 `can_see_entire_disc(x, y)` 只对视野内整枚棋子可见的位置返回 True；传入的函数会接替默认多边形判断。图像模糊严重时可对该帧跳过更新。
- 视野外棋心暂存于最后位置。默认超过 2 s 没有实见就清除，在有效期内按时间、可见区漏检次数衰减质量。快速推行、拥挤交叉、相近字形或定位跳变可能造成断轨、交换编号或短时重复。用实测相邻曝光最大位移和定位误差调整 `gate_mm`，用对车改变棋局的速度调整 `ttl_s`。以数个相机帧重新确认临门高价值棋块，可以降低冲向已经被推走的棋块的机会。

运行 `python -m unittest vision.test_tracking` 可复查跨帧拒识、临时 ID 重排、近邻歧义、遮挡、边界、过期，并实际执行双帧识别到候选推道的串联。

## 实物字形录入

拿到同批棋子后，拍摄每队每种棋子的清晰个体，先做透视校正，按棋子外径紧裁为正方形。在 `my_templates/red/king/01.png`、`my_templates/white/king/01.png` 等目录放置照片，用 `--templates my_templates` 加入模板。文件夹名使用上表中的队色和棋种。模板旋转由程序处理，可优先收集差异较大的字样、磨损和曝光。另留一批不同姿态、远近和接触状态的照片作为测试集，同时统计漏检、错认和拒识。

## 已跑的基准

每组 6 个布局，种子 413–418，每个布局含 32 枚棋子，最后一局遮去一枚的字符。布局加入随机旋转、透视变换、明暗梯度、模糊和噪声。定位采用 20 mm 内的一对一匹配。

| 图像来源 | 检出并匹配 | 阵营正确（含一枚未知） | 有字棋子正确 / 拒识 / 错认 | 定位误差中位数 / P95 |
| --- | ---: | ---: | ---: | ---: |
| 未入库的仿宋字体 | 192 / 192 | 192 / 192 | 155 / 36 / 0 | 0.50 / 2.62 mm |
| 通知图示经过扰动（与模板同源） | 192 / 192 | 192 / 192 | 184 / 7 / 0 | 0.74 / 2.97 mm |

两组均拒识遮字的一枚棋子。这里的定位误差使用生成图像时的理想标定，摄像头实测还包含镜头、外参、车体位姿、运动模糊和遮挡的误差。完全遮住的棋子没有观测；程序也未从单目纹理判断棋子是否被叠在上层。真实精度须用本队相机和实物棋子测量。

复现合成基准需 Pillow，并在包含附件同源测试时安装 PyMuPDF。Windows 下默认使用仿宋，可用 `--font` 指定其他含中文字形的字体。执行：

```powershell
$notice = (Get-ChildItem -Filter '*.pdf' | Select-Object -First 1).FullName
python vision/demo.py --pdf $notice
```

具体数量在 `example/benchmark.json`。可用 `--seeds` 增加局数，`--out` 另存结果。仅需重制模板时运行 `python vision/build_templates.py $notice`，它读取通知第 8 页的图示，配合本机黑体和楷体生成简繁字形。可用 `--fonts` 更换生成字体。
