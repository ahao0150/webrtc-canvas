(function () {
  "use strict";

  const directions = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"];

  function spawn(cells, rng) {
    const empty = [];
    cells.forEach((value, i) => { if (!value) empty.push(i); });
    const index = empty[Math.floor(rng() * empty.length)];
    cells[index] = rng() < 0.9 ? 2 : 4;
  }

  function create(rng = Math.random) {
    const cells = Array(16).fill(0);
    spawn(cells, rng);
    spawn(cells, rng);
    return {cells, score: 0, moves: 0};
  }

  function slide(cells, dir, trace) {
    if (!directions.includes(dir)) return {cells, gain: 0, changed: false};
    const vertical = dir === "ArrowUp" || dir === "ArrowDown";
    const reverse = dir === "ArrowRight" || dir === "ArrowDown";
    const next = Array(16).fill(0);
    let gain = 0;
    for (let line = 0; line < 4; line++) {
      // 从移动方向的终点开始读取和写入，四个方向共用一次合并规则。
      const index = offset => {
        const pos = reverse ? 3 - offset : offset;
        return vertical ? pos * 4 + line : line * 4 + pos;
      };
      const values = [], sources = [];
      for (let i = 0; i < 4; i++) {
        const value = cells[index(i)];
        if (value) {
          values.push(value);
          if (trace) sources.push(index(i));
        }
      }
      let write = 0;
      for (let i = 0; i < values.length; i++) {
        let value = values[i];
        if (trace) trace.push([sources[i], index(write)]);
        if (value === values[i + 1]) {
          if (trace) trace.push([sources[i + 1], index(write)]);
          value *= 2;
          gain += value;
          i++;
        }
        next[index(write++)] = value;
      }
    }
    return {cells: next, gain, changed: next.some((v, i) => v !== cells[i])};
  }

  function move(state, dir, rng = Math.random, trace) {
    const {cells, gain, changed} = slide(state.cells, dir, trace);
    if (!changed) return state;
    spawn(cells, rng);
    return {cells, score: state.score + gain, moves: state.moves + 1};
  }

  function legal(cells) {
    return directions.filter(dir => slide(cells, dir).changed);
  }

  function isOver(cells) {
    return !directions.some(dir => slide(cells, dir).changed);
  }

  const api = {create, move, isOver, legal, slide};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else window.Board2048 = api;
})();
