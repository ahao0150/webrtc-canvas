"""两种本地模型共用的动作白名单和图像序号。"""
import numpy as np

KEYS = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")


def revision(frame):
    """画面下沿为 16 位序号及其反码。0 表示动画或暂停，不携带游戏信息。"""
    if (frame.width, frame.height) != (640, 664):
        return 0
    y = frame.planes[0]
    if frame.format.name not in ("yuv420p", "yuvj420p"):
        return 0
    pixels = np.frombuffer(y, dtype=np.uint8).reshape(-1, y.line_size)
    bits = pixels[646:658, :640].reshape(12, 32, 20)[:, :, 5:15].mean(axis=(0, 2))
    if np.any((bits > 65) & (bits < 190)):
        return 0
    flags = bits > 128
    if np.any(flags[:16] == flags[16:]):
        return 0
    return int.from_bytes(np.packbits(flags[:16], bitorder="little"), "little")
