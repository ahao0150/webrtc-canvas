// 每个种子独立一条随机序列。只把棋面发给渲染端，不给模型合法动作或得分。
"use strict";
const board = require("./board2048.js");
const input = require("node:readline").createInterface({input: process.stdin});
const dirs = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"];
function create(seed) {
  let s = seed;
  const rng = () => (s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 2 ** 32;
  return {seed, rng, state: board.create(rng), invalid: 0};
}
let games, active;

function observe() {
  console.log(JSON.stringify(active.map(g => g.state.cells.map(v => v ? Math.log2(v) : 0))));
}
input.on("line", line => {
  if (!games) {
    active = games = JSON.parse(line).map(create);
    return observe();
  }
  const orders = JSON.parse(line);
  active = active.filter((game, i) => {
    for (const dir of orders[i]) {
      const next = board.move(game.state, dirs[dir], game.rng);
      if (next !== game.state) {
        game.state = next;
        return !board.isOver(next.cells);
      }
      game.invalid++;
    }
    throw Error("非终局的四个方向均无法移动");
  });
  observe();
  if (!active.length) {
    console.log(JSON.stringify(games.map(({seed, state, invalid}) => ({
      seed, score: state.score, moves: state.moves, max_tile: Math.max(...state.cells), invalid
    }))));
    input.close();
  }
});
