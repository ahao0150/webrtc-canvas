# WebRTC Canvas · 2048

让本地模型通过 WebRTC 看见浏览器中的 2048 棋盘，再通过 DataChannel 把方向键发回游戏。网页只发送游戏画布，不采集桌面、摄像头或麦克风。

| 运行模式 | Windows 启动脚本 | 本机入口 |
|---|---|---|
| JEPA 小模型，预测四个方向滑动后的视觉表征 | `start-jepa2048.cmd` | [JEPA 视觉模型](http://127.0.0.1:8767/2048/) |
| Qwen3-VL-2B-Instruct，连续追加画面和动作到 KV 缓存 | `start-vlm2048.cmd` | [通用视觉模型](http://127.0.0.1:8766/2048/) |
| 2048 专用策略，按方块底色识别棋盘 | `start2048.cmd` | [专用模型](http://127.0.0.1:8765/2048/) |

## 开始运行

在仓库根目录使用 Python 3.11 创建虚拟环境。以下命令适用于 Windows 和支持 CUDA 12.1 的 NVIDIA 显卡。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install numpy==1.26.4 aiortc==1.17.2 aiohttp==3.14.5
```

专用模型的权重随仓库提供，运行 `.\start2048.cmd` 即可。JEPA 也附带权重，额外安装 `.\.venv\Scripts\python.exe -m pip install Pillow` 后运行 `.\start-jepa2048.cmd`。通用模型需要额外安装依赖和下载约 4.26 GB 的权重，请按照[通用模型安装说明](experiments/webrtc-canvas-mvp/README.zh-CN.md#复现)配置后运行 `.\start-vlm2048.cmd`。

[JEPA 实验报告](experiments/webrtc-canvas-mvp/JEPA.md)包含视觉表征、训练参数、500 局同种子对照、旧模型截图标注和复现命令。

打开对应的本机入口，点击「让模型玩」。按方向键或滑动棋盘即可手动接管。三个服务都只监听本机回环地址。

## 连续视觉推理

[推理代码](experiments/webrtc-canvas-mvp/continuous_vlm.py)为每个连接维护独立的 KV 缓存。每轮只处理新增画面、提问和动作。通用模型从整张游戏画面做决策，默认在画面不变时排除已经尝试过的无效方向。使用 `.\start-vlm2048.cmd --allow-repeat` 可对照测试不排除方向时的表现。

查看[实测记录与复现步骤](experiments/webrtc-canvas-mvp/README.zh-CN.md)和[增量与整段推理对照脚本](experiments/webrtc-canvas-mvp/verify_vlm.py)。静态网页导出使用专用模型，在浏览器内运行。

## 项目来源

基于 [Interject Vision Replay 的 WebRTC 画布原型](https://github.com/ahao0150/interject-vision-replay/tree/1ef768b17131ae50e66016dac4f6706012257592/experiments/webrtc-canvas-mvp) 独立整理。代码沿用 [MIT 许可证](LICENSE)。[Qwen3-VL 模型权重](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)单独下载。
