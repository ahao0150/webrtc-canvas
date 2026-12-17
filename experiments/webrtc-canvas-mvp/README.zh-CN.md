# Interject 最小 WebRTC 画布原型

## 2048 模型对局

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
