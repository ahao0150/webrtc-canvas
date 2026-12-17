"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const Board = require("./board2048.js");

const pad = (...values) => values.concat(Array(16 - values.length).fill(0));

test("普通浏览器脚本和 CommonJS 使用相同接口", () => {
  const window = {};
  vm.runInNewContext(fs.readFileSync(require.resolve("./board2048.js"), "utf8"), {window});
  assert.deepEqual(Object.keys(window.Board2048), Object.keys(Board));
  assert.equal(window.Board2048.create(() => 0).cells.length, 16);
});

test("初始两个格子不重叠，随机值在 0.9 处分界", () => {
  const rolls = [0, 0.899, 0, 0.9];
  assert.deepEqual(Board.create(() => rolls.shift()), {cells: pad(2, 4), score: 0, moves: 0});
});

test("水平合并从目标边开始，跨空格配对，每个方块只合并一次", () => {
  const cells = Object.freeze(pad(2, 2, 2, 2, 2, 2, 4, 0, 8, 0, 8, 8));
  assert.deepEqual(Board.slide(cells, "ArrowLeft"), {
    cells: pad(4, 4, 0, 0, 4, 4, 0, 0, 16, 8, 0, 0), gain: 28, changed: true
  });
  assert.deepEqual(Board.slide(cells, "ArrowRight"), {
    cells: pad(0, 0, 4, 4, 0, 0, 4, 4, 0, 0, 8, 16), gain: 28, changed: true
  });
});

test("上下移动按列独立合并", () => {
  const cells = pad(0, 4, 2, 8, 0, 0, 2, 8, 0, 4, 2, 16);
  assert.deepEqual(Board.slide(cells, "ArrowUp"), {
    cells: pad(0, 8, 4, 16, 0, 0, 2, 16), gain: 28, changed: true
  });
  assert.deepEqual(Board.slide(cells, "ArrowDown"), {
    cells: pad(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 16, 0, 8, 4, 16), gain: 28, changed: true
  });
});

test("非法和无效移动不改变状态，也不消耗随机数", () => {
  const state = Board.create(() => 0);
  for (const dir of ["Enter", null, "ArrowUp"]) {
    assert.equal(Board.move(state, dir, () => assert.fail("意外生成方块")), state);
  }
});

test("仅平移也计一步且生成一个方块，原状态保持不变", () => {
  const state = Object.freeze({cells: Object.freeze(pad(2, 4)), score: 8, moves: 3});
  assert.deepEqual(Board.move(state, "ArrowRight", () => 0), {
    cells: pad(2, 0, 2, 4), score: 8, moves: 4
  });
});

test("合成 2048 后加分并能继续游戏", () => {
  const state = {cells: pad(1024, 1024), score: 320, moves: 200};
  const next = Board.move(state, "ArrowLeft", () => 0);
  assert.deepEqual(next, {cells: pad(2048, 2), score: 2368, moves: 201});
  assert.deepEqual(Board.legal(next.cells), ["ArrowRight", "ArrowDown"]);
  assert.equal(Board.isOver(next.cells), false);
});

test("满盘且没有相邻同值才结束", () => {
  const cells = [2, 4, 2, 4, 4, 2, 4, 2, 2, 4, 2, 4, 4, 2, 4, 2];
  assert.equal(Board.isOver(cells), true);
  assert.deepEqual(Board.legal(cells), []);
  cells[0] = 4;
  cells[4] = 8;
  assert.equal(Board.isOver(cells), false);
  assert.deepEqual(Board.legal(cells), ["ArrowLeft", "ArrowRight"]);
});
