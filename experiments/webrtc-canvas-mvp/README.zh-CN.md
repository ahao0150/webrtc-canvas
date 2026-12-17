# Interject 最小 WebRTC 画布原型

## Qwen3-VL 连续视觉推理

双击仓库根目录的 `start-vlm2048.cmd`，等终端打印启动地址后，打开 [本机通用模型版](http://127.0.0.1:8766/2048/) 点「让模型玩」。界面会显示 Qwen3-VL-2B、显卡、当前 KV 词元数、推理次数和最近一次推理耗时。按方向键或滑动棋盘可手动接管。暂停、重开和手动接管均关闭当前连接，再次托管从空缓存开始。

### 输入、缓存与决策

1. 浏览器发送 WebRTC 视频。服务端只处理每个新序号的稳定画面，滤掉重复帧和动画，裁掉序号条后把整张 RGB 棋盘缩放到 256×256。每张图由 Qwen3-VL 自带的视觉编码器产生 64 个视觉词元。此路径不加载专用权重，不读取棋盘数组、格子颜色表、合法方向、分数或 DOM。
2. `continuous_vlm.py` 使用 Transformers 4.57.3 的原生模型前向接口。首轮预填系统指令，之后只追加新图像、问题、模型选出的单字动作和结束标记。每个连接独享一个 `DynamicCache`。物理写入位置由实际缓存长度决定，三轴旋转位置由新增片段的局部坐标和会话逻辑位置决定。
3. 窗口上限是 16384 个词元。超限时保留系统指令，按完整轮次淘汰最早的图像和回答，后续绝对位置继续递增。截断后并不等价于无限上下文。服务端的 `/stats/{id}` 保存最近 256 次决策的新增长度、淘汰量、缓存长度、四个方向的原始分数和实际动作。文本和视觉前向共用缓存，视频接收仍在异步进行。
4. `vlm2048.py` 只允许输出左、右、上、下四个词元之一。整幅缩略图基本没变时，提示模型上次移动无效，默认排除该画面已经试过的无效方向。未使用搜索、固定走法或备用策略。执行 `start-vlm2048.cmd --allow-repeat` 可关闭排除规则，始终在四方向中取最高分。连续 12 次未移动会暂停，避免反复占用 GPU。

### 复现

本机已配置好依赖和权重。新机器请先按下文准备 Python 3.11、CUDA 版 PyTorch、NumPy、WebRTC 和测试依赖，再在仓库根目录运行以下命令。权重只需下载一次，放在 Git 忽略的 `.runtime` 目录。本机运行强制从本地加载。

```powershell
.\.venv\Scripts\python.exe -m pip install transformers==4.57.3 tokenizers==0.22.1 huggingface_hub==0.36.2 Pillow
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-2B-Instruct', revision='89644892e4d85e24eaac8bacfd4f463576704203', local_dir='.runtime/Qwen3-VL-2B-Instruct', allow_patterns=['*.safetensors','*.json','*.txt'])"
Get-FileHash .runtime\Qwen3-VL-2B-Instruct\model.safetensors -Algorithm SHA256
.\start-vlm2048.cmd
```

官方 [模型仓库](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) 的 BF16 权重共 4255140312 字节，校验值为 `7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0`。

另开终端测试。浏览器脚本仅在测试时固定随机种子、读取界面并保存截图。结束服务后再做离线数值对照，避免同时加载两份权重。

```powershell
Set-Location experiments\webrtc-canvas-mvp
..\..\.venv\Scripts\python.exe -m unittest discover
..\..\.venv\Scripts\python.exe bench2048.py --vlm --seed 4097 --steps 500 --out ../../.runtime/vlm-final
# 在服务终端按 Ctrl+C 后运行
..\..\.venv\Scripts\python.exe verify_vlm.py ../../.runtime/vlm-final
```

`verify_vlm.py` 将采集的若干画布图片组成独立测试序列，对照整段重算与增量计算的三轴位置和动作分数，另在同一份首轮缓存上仅更换图片。整段重算不参与实际决策。BF16 分数可能存在舍入差异。

### RTX 3060 12 GB 实测

以下为快速档两次独立的完整对局。均以空缓存开始，直到自然结束都没有淘汰旧轮次。每次发出一个动作会做两次模型前向，第一次处理新画面并取四个方向的分数，第二次把实际动作和结束标记追加到 KV。表内“决策”按动作计。“改选”指排除已失败方向后确实改变了模型首选的次数。

| 随机种子 | 决策 | 有效步 | 改选 | 得分 | 最大方块 | 最终 KV 词元 | 决策耗时中位数 | 总耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4097 | 101 | 79 | 1 | 576 | 64 | 8321 | 201 ms | 37.69 秒 |
| 2048 | 112 | 85 | 2 | 536 | 32 | 9257 | 194 ms | 39.70 秒 |

两局的 PyTorch 峰值已分配显存最高为 5160.5 MiB，不含桌面和驱动占用。种子 4097 的四帧独立对照中，三轴位置完全相同，增量与整段均选择右、下、右、下，四方向原始分数最大绝对差为 0.75。相同首轮 KV 下仅替换后续图片，动作可由右变为下。

关闭无效方向排除的对照局中，种子 4097 在 11 个有效步后连续 12 次未移动，触发暂停。该实验验证了连续视觉输入及缓存复用，模型仍容易重复走法，不能据此推断稳定胜率。原有私有在线网页和 8765 端口仍使用专用模型。

## 2048 专用模型对局

在本机已配置的目录中双击仓库根目录的 `start2048.cmd`，打开 [2048 网页](http://127.0.0.1:8765/2048/) 点「让模型玩」。方向键或滑动会接管游戏。慢速、标准、快速三档随时可切换。重新开始会清空本局，最高分保存在当前浏览器。原版音视频测试仍在 [根路径](http://127.0.0.1:8765/)。

本机服务只监听回环地址。2048 使用单条视频轨，网页把 640×640 棋盘及 24 像素序号条发给 aiortc。序号条只表示本次观察的编号和反码，动画期间置零。服务端按固定网格采样方块底色，将颜色量化成 16 类，用三层全连接网络给四个方向打分，动作经 DataChannel 返回。若新一帧的棋盘未变，就尝试下一候选方向。服务端不接收棋盘数组、分数或合法动作列表，也不采集桌面。该模型只适配此网页的布局和配色。

### 环境和复现

已验证 Windows、Python 3.11.9、PyTorch 2.4.1+cu121、NumPy 1.26.4、aiortc 1.17.2、aiohttp 3.14.5、Playwright 1.62.0 和 Chrome。已在根目录的 `.venv` 复用这台机器现有的 PyTorch、NumPy、Playwright。服务启动时会显示实际设备，CUDA 不可用时会回退到 CPU。

换到其他机器时，可在仓库根目录用 Python 3.11 创建独立环境。下列命令针对 NVIDIA 显卡。运行网页只需要前四条。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install numpy==1.26.4 aiortc==1.17.2 aiohttp==3.14.5
.\start2048.cmd
# 另开终端运行测试，需安装 Chrome 及 Node.js
.\.venv\Scripts\python.exe -m pip install playwright==1.62.0
Set-Location experiments\webrtc-canvas-mvp
node --test board2048.test.js
..\..\.venv\Scripts\python.exe -m unittest test_protocol test_2048
..\..\.venv\Scripts\python.exe bench2048.py --seed 4097 --steps 3000 --out ../../.runtime/rtc-full
..\..\.venv\Scripts\python.exe native_bench.py --out ../../.runtime/native-final.json
```

权重已附带。在实验目录执行 `python train2048.py` 会用 Node.js 的 `teacher2048.js` 生成 24 万条固定种子模拟样本，重新训练并覆盖 `policy2048.bin`。训练时使用启发式搜索给出动作标签，运行时只使用训练好的网络。最后 5% 的样本用于比对方向，匹配率不代表游戏胜率。

### 独立网页

在实验目录执行 `python play2048.py --export ../../.runtime/web` 可将 7 个文件导出到静态站点目录。再运行 `python -m http.server 8800 --bind 127.0.0.1 --directory ../../.runtime/web`，打开 [独立网页](http://127.0.0.1:8800/) 即可验证。这个版本直接在浏览器内从 Canvas 取色并运行相同的权重，既不访问本机显卡服务，也无需上传画面。请通过 HTTP 或 HTTPS 加载。

### 本机实测

种子 4097，Chrome 158 无头模式，速度选「快速」。两版均在 234 个有效步后自然结束，得 2836 分，最大方块 256。本机 WebRTC 版接收 650 帧视频，执行 242 次 CUDA 推理并返回 242 条指令，耗时 39.27 秒。独立网页耗时 33.27 秒。另用种子 2048 验证前 100 步，两版均得 1116 分，最大方块 128。以上是固定对局实测，未验证稳定合成 2048。

## 上游原始测试

**画布视频和合成音频分别走 WebRTC RTP；服务端解码后小批送给 Agent；点击与 Enter 通过独立 DataChannel 回来，只改变测试画布。** 不采集屏幕、麦克风、摄像头，也不会控制电脑。默认没有模型、GPU、密钥和外部服务。

## 复跑

建议 Python 3.12：

```bash
python -m pip install -r requirements.txt
python server.py
```

用 Chrome / Edge 打开 http://127.0.0.1:8765，点「运行测试」。动作会在画布上高亮，下方记录真实送达的动作和音视频计数。画面和音频均为合成夹具，音频不接扬声器。

无需浏览器的真实编解码、回传及像素验证：

```bash
python native_bench.py
```

## 社区接模型的入口

读 `agent.py` 里的 `Media / Batch / Click / Key`。每个连接创建一个 Agent，`async decide(batch)` 能拿到实际像素帧、PCM 及时间戳，按需自行维护上下文并返回动作：

```bash
python server.py --agent my_agent:Agent
```

两条轨道的 PTS 不能直接互比；服务端给的是单轨 PTS 加统一到达时钟。动作附带画布版本；前后端都检查类型、版本或坐标，客户端拒绝过期和重复动作。推理较慢时应放到工作线程/进程，接收队列有上限，过载会丢旧待处理帧并记数。**这个版不声称实现在线模型 KV**。HTTP 仅供本地信令和测量；本机使用，不对公网部署。
