// Checks that predict.js reproduces the Python/LightGBM predictions exactly.
// Usage: node parity_test.js <model.json> <cases.json>
"use strict";

const fs = require("fs");
const path = require("path");
const { predictTrees, estimate } = require(path.join(__dirname, "predict.js"));

const [modelPath, casesPath] = process.argv.slice(2);
const model = JSON.parse(fs.readFileSync(modelPath, "utf8"));
const cases = JSON.parse(fs.readFileSync(casesPath, "utf8"));

let worstTree = 0;
for (const kind of ["point", "lo", "hi"]) {
  cases.vectors.forEach((x, i) => {
    const got = predictTrees(model.trees[kind], x.map((v) => (v === null ? NaN : v)));
    worstTree = Math.max(worstTree, Math.abs(got - cases.expected[kind][i]));
  });
}

let worstPrice = 0;
for (const c of cases.inputs) {
  const r = estimate(model, c.input);
  for (const k of ["price", "lo", "hi"]) {
    worstPrice = Math.max(worstPrice, Math.abs(r[k] - c[k]) / c[k]);
  }
}

const ok = worstTree < 1e-9 && worstPrice < 1e-9;
console.log(JSON.stringify({
  vectors: cases.vectors.length, inputs: cases.inputs.length,
  max_abs_diff_log: worstTree, max_rel_diff_price: worstPrice, ok,
}));
process.exit(ok ? 0 : 1);
