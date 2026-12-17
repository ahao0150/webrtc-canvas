"use strict";

(async () => {
  const $ = id => document.getElementById(id);
  const canvas = $("board"), ctx = canvas.getContext("2d", {alpha:false, willReadFrequently:true});
  const icons = {ArrowLeft:"←", ArrowRight:"→", ArrowUp:"↑", ArrowDown:"↓"};
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const palette = await (await fetch("palette2048.json")).json();
  const ink = "#142e49";
  let game, driver, best = 0, over = false, active = false, epoch = 0;
  let speed = 480, rev = 0, pending = 0, timeout, next, animation, started, stalled = 0;
  const history = [];
  try { best = Number(localStorage.getItem("best2048")) || 0; } catch {}

  function box(x, y, w, h, color) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 15);
    ctx.fill();
  }

  function tile(x, y, value, scale = 1) {
    const level = Math.min(15, Math.log2(value));
    ctx.save();
    ctx.translate(x * 160 + 80, y * 160 + 80);
    ctx.scale(scale, scale);
    box(-74, -74, 148, 148, ink);
    box(-70, -70, 140, 140, palette[level]);
    box(-70, -70, 140, 140, "#142e4938");
    box(-70, -70, 140, 132, palette[level]);
    box(-70, -70, 140, 128, "#ffffff65");
    box(-70, -64, 140, 126, palette[level]);
    ctx.fillStyle = level >= 12 ? "#fff" : ink;
    const size = [0, 88, 78, 63, 50, 40, 33][String(value).length];
    ctx.font = "900 " + size + "px Arial, sans-serif";
    ctx.textAlign = "center";
    const text = ctx.measureText(value);
    ctx.fillText(value, 0, (text.actualBoundingBoxAscent - text.actualBoundingBoxDescent) / 2 - 3, 132);
    ctx.restore();
  }

  function grid() {
    ctx.fillStyle = "#769caa";
    ctx.fillRect(0, 0, 640, 640);
    for (let i = 0; i < 16; i++) {
      const x = i % 4 * 160 + 6, y = (i >> 2) * 160 + 6;
      box(x, y, 148, 148, "#557c90");
      box(x, y + 5, 148, 143, palette[0]);
    }
  }

  function render() {
    grid();
    game.cells.forEach((v, i) => { if (v) tile(i % 4, i >> 2, v); });
  }

  function animate(prev, trace, done) {
    const duration = reduce.matches ? 0 : active && speed < 200 ? 66 : 143;
    const start = performance.now();
    const destinations = trace.map(([, to]) => to);
    function frame(now) {
      const t = (now - start) / duration;
      if (!duration || t >= 1) {
        render();
        done();
        return;
      }
      grid();
      if (t < .6) {
        const a = 1 - (1 - t / .6) ** 2;
        for (const [from, to] of trace) {
          tile(from % 4 * (1 - a) + to % 4 * a, (from >> 2) * (1 - a) + (to >> 2) * a, prev.cells[from]);
        }
      } else {
        const a = (t - .6) / .4;
        game.cells.forEach((v, i) => {
          if (!v) return;
          const merged = destinations.indexOf(i) !== destinations.lastIndexOf(i);
          const scale = merged ? 1 + .07 * Math.sin(a * Math.PI) : destinations.includes(i) ? 1 : .5 + .5 * a;
          tile(i % 4, i >> 2, v, scale);
        });
      }
      animation = requestAnimationFrame(frame);
    }
    frame(start);
  }

  function update(gain = 0) {
    $("score").textContent = game.score;
    $("moves").textContent = game.moves;
    if (game.score > best) {
      best = game.score;
      try { localStorage.setItem("best2048", best); } catch {}
    }
    $("best").textContent = best;
    $("history").replaceChildren(...Array.from({length:5}, (_, i) => {
      const span = document.createElement("span");
      span.textContent = history[i + history.length - 5] || "";
      return span;
    }));
    if (gain && !reduce.matches) {
      $("gain").textContent = "+" + gain;
      $("gain").animate([{opacity:1}, {opacity:0, transform:"translateY(-28px)"}], 500);
    }
    canvas.setAttribute("aria-label", "2048 棋盘，" + game.cells.map(v => v || "空").join("，"));
  }

  function stop(message = "已暂停") {
    active = false;
    epoch++;
    pending = 0;
    clearTimeout(timeout);
    clearTimeout(next);
    cancelAnimationFrame(animation);
    driver?.close();
    document.body.classList.remove("running");
    $("status").textContent = message;
    $("action").textContent = message === "已暂停" ? "继续托管" : "让模型玩";
    $("toggle").disabled = over || !driver;
    render();
  }

  function error(message) {
    stop("未连接");
    $("error").textContent = message;
    $("error").hidden = false;
  }

  function observe() {
    if (!active) return;
    if (rev === 65535) return stop();
    started = performance.now();
    pending = ++rev;
    timeout = setTimeout(() => error("未收到模型动作，请检查连接后重试"), driver.vlm ? 45000 : 10000);
    driver.observe(rev);
  }

  function move(key, automatic = false) {
    if (over || !Object.hasOwn(icons, key)) return;
    if (!automatic && active) stop();
    const trace = [];
    const prev = game;
    game = Board2048.move(prev, key, Math.random, trace);
    if (prev === game) {
      if (automatic) {
        if (++stalled >= 12) {
          stop();
          $("error").textContent = "模型连续 12 次没能移动方块。可手动走一步后继续。";
          $("error").hidden = false;
          return;
        }
        $("status").textContent = "重试中";
        next = setTimeout(observe, 50);
      }
      return;
    }
    stalled = 0;
    if (automatic) $("status").textContent = "运行中";
    else $("error").hidden = true;
    cancelAnimationFrame(animation);
    history.push(icons[key]);
    if (history.length > 5) history.shift();
    update(game.score - prev.score);
    over = Board2048.isOver(game.cells);
    if (over) {
      stop("已结束");
      $("summary").textContent = game.moves + " 步 · " + game.score + " 分 · 最大方块 " + Math.max(...game.cells);
      $("over").hidden = false;
      return;
    }
    animate(prev, trace, () => {
      if (automatic && active) next = setTimeout(observe, Math.max(0, speed - (performance.now() - started)));
    });
  }

  function receive(a) {
    if (!active || !pending || a.rev !== pending || a.type !== "key" || !Object.hasOwn(icons, a.key)) return;
    pending = 0;
    clearTimeout(timeout);
    driver.observe(0);
    move(a.key, true);
  }

  function reset() {
    game = Board2048.create();
    over = false;
    history.length = 0;
    $("over").hidden = $("error").hidden = true;
    stop("待命");
    driver?.clearStats?.();
    update();
  }

  reset();
  $("again").onclick = $("reset").onclick = reset;
  $("reset").disabled = false;
  $("toggle").onclick = async () => {
    if (active) return stop();
    cancelAnimationFrame(animation);
    render();
    const session = ++epoch;
    rev = stalled = 0;
    active = true;
    $("error").hidden = true;
    $("action").textContent = "暂停模型";
    $("status").textContent = "连接中";
    document.body.classList.add("running");
    timeout = setTimeout(() => error("启动超时，请重试"), 15000);
    try {
      await driver.start();
      if (session !== epoch) return;
      clearTimeout(timeout);
      $("status").textContent = "运行中";
      observe();
    } catch (e) {
      if (session === epoch) error(e.message);
    }
  };

  document.querySelectorAll(".speed button").forEach(btn => {
    btn.onclick = () => {
      speed = Number(btn.dataset.speed);
      for (const other of btn.parentElement.children) other.setAttribute("aria-pressed", other === btn);
    };
  });
  window.addEventListener("keydown", e => {
    if (e.altKey || e.metaKey || e.ctrlKey || !Object.hasOwn(icons, e.key)) return;
    e.preventDefault();
    move(e.key);
  });
  let touch;
  canvas.onpointerdown = e => {
    if (!e.isPrimary) return;
    canvas.setPointerCapture(e.pointerId);
    touch = e;
  };
  canvas.onpointerup = e => {
    if (!touch || touch.pointerId !== e.pointerId) return;
    const dx = e.clientX - touch.clientX, dy = e.clientY - touch.clientY;
    touch = null;
    if (Math.max(Math.abs(dx), Math.abs(dy)) < 18) return;
    move(Math.abs(dx) > Math.abs(dy) ? dx > 0 ? "ArrowRight" : "ArrowLeft" : dy > 0 ? "ArrowDown" : "ArrowUp");
  };
  canvas.onpointercancel = () => { touch = null; };
  window.addEventListener("pagehide", () => { if (active) stop(); });
  try {
    driver = await window.createDriver(canvas, palette, receive, error);
    $("device").textContent = driver.label;
    $("toggle").disabled = over;
  } catch {
    $("device").textContent = "不可用";
    error("无法载入模型，仍可手动操作");
  }
})().catch(e => {
  document.getElementById("error").hidden = false;
  document.getElementById("error").textContent = "加载失败 · " + e.message;
});
