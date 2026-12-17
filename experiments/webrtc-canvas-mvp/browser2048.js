"use strict";

// 在线版只取 Canvas 像素，复用本机 PyTorch 导出的三层全连接网络。
window.createDriver = async function (board, palette, onAction) {
  const ctx = board.getContext("2d");
  const rgb = palette.map(hex => hex.slice(1).match(/../g).map(x => parseInt(x, 16)));
  const keys = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"];
  let weights, last, attempt, timer;

  function predict(rev) {
    const x = new Float32Array(256);
    const pixels = ctx.getImageData(0, 0, 640, 640).data;
    const tiles = [];
    for (let i = 0; i < 16; i++) {
      const p = ((Math.floor(i / 4) * 160 + 28) * 640 + (i % 4) * 160 + 80) * 4;
      const distance = rgb.map(([r, g, b]) =>
        (pixels[p] - r) ** 2 + (pixels[p + 1] - g) ** 2 + (pixels[p + 2] - b) ** 2);
      const id = distance.indexOf(Math.min(...distance));
      x[16 * i + id] = 1;
      tiles.push(id);
    }
    let offset = 0;
    function linear(input, size, relu) {
      const y = new Float32Array(size);
      const bias = offset + input.length * size;
      for (let i = 0; i < size; i++) {
        let val = weights[bias + i];
        for (let j = 0; j < input.length; j++) val += input[j] * weights[offset++];
        y[i] = relu ? Math.max(val, 0) : val;
      }
      offset += size;
      return y;
    }
    const logits = linear(linear(linear(x, 192, true), 128, true), 4, false);
    const order = [0, 1, 2, 3].sort((a, b) => logits[b] - logits[a]);
    const signature = tiles.join(",");
    attempt = last === signature ? (attempt + 1) % 4 : 0;
    last = signature;
    onAction({type: "key", key: keys[order[attempt]], rev});
  }

  return {
    label: "浏览器内推理",
    async start() {
      last = null;
      if (!weights) {
        const r = await fetch("policy2048.bin");
        if (!r.ok) throw Error("模型下载失败，请重试");
        const data = await r.arrayBuffer();
        if (data.byteLength !== 298256) throw Error("模型文件不完整");
        weights = new Float32Array(data);
      }
    },
    close() { clearTimeout(timer); },
    observe(rev) {
      clearTimeout(timer);
      if (rev) timer = setTimeout(() => predict(rev), 0);
    }
  };
};
