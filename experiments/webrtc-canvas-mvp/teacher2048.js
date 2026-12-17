// 离线生成训练样本。每条 17 字节，前 16 字节为行优先的方块等级，末字节为动作。
"use strict";
const {writeFileSync} = require("node:fs");
const Board = require("./board2048.js");
const dirs = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"];
const snake = [12, 13, 14, 15, 11, 10, 9, 8, 4, 5, 6, 7, 3, 2, 1, 0];
const weights = snake.map((_, i) => 0.8 ** i);

function value(cells) {
  let score = 0;
  for (let i = 0; i < 16; i++) {
    const tile = cells[snake[i]];
    score += tile ? tile * weights[i] : 1.5;
  }
  return score;
}

// 枚举各空格出现 2 后的最佳下一步，用平均值估计收益。实战仍按原规则随机生成 2 或 4。
function lookahead(cells) {
  const now = value(cells);
  let sum = 0, count = 0;
  for (let i = 0; i < 16; i++) {
    if (cells[i]) continue;
    cells[i] = 2;
    let best = -Infinity;
    for (const dir of dirs) {
      const next = Board.slide(cells, dir);
      if (next.changed) best = Math.max(best, value(next.cells));
    }
    cells[i] = 0;
    sum += best === -Infinity ? now - 300 : best;
    count++;
  }
  return 0.5 * now + sum / count;
}

const [file, rows] = process.argv.slice(2);
const size = Number(rows);
if (!file || !Number.isSafeInteger(size) || size < 1) {
  throw new Error("用法：node teacher2048.js 输出文件 样本数");
}
let seed = 2048;
const rng = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2 ** 32;
const data = Buffer.alloc(size * 17);
const results = {};
let game = Board.create(rng);
for (let offset = 0; offset < data.length;) {
  let best = -Infinity, action;
  const legal = [];
  for (let i = 0; i < dirs.length; i++) {
    const next = Board.slide(game.cells, dirs[i]);
    if (!next.changed) continue;
    legal.push(i);
    const score = lookahead(next.cells);
    if (score > best) {
      best = score;
      action = i;
    }
  }
  if (!legal.length) {
    const tile = Math.max(...game.cells);
    results[tile] = (results[tile] || 0) + 1;
    game = Board.create(rng);
    continue;
  }
  for (const tile of game.cells) data[offset++] = tile ? Math.log2(tile) : 0;
  data[offset++] = action;
  // 探索只影响后续局面，当前标签始终是教师动作。
  if (rng() < 0.05) action = legal[Math.floor(rng() * legal.length)];
  game = Board.move(game, dirs[action], rng);
}
writeFileSync(file, data);
console.log({rows: size, bytes: data.length, finishedByMaxTile: results});
