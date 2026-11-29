// Apartment price estimator: walks exported LightGBM trees.
// Works in the browser (inlined into index.html) and in Node (parity test).
//
// Compact tree format produced by etn/export.py:
//   leaf:     a number (leaf value)
//   internal: [feature, threshold, defaultLeft, missingType, left, right]
//             threshold is a number for "<=" splits or an array of category codes
//             for categorical "==" splits. missingType: 0 = None, 1 = Zero, 2 = NaN.

"use strict";

function walkTree(node, x) {
  while (typeof node !== "number") {
    const [f, thr, defaultLeft, missingType, left, right] = node;
    let v = x[f];
    let goLeft;
    if (Array.isArray(thr)) {
      // categorical: NaN or negative goes right, listed category goes left
      goLeft = !Number.isNaN(v) && v >= 0 && thr.includes(Math.trunc(v));
    } else if (missingType === 2 && Number.isNaN(v)) {
      goLeft = defaultLeft;
    } else if (missingType === 1 && (Number.isNaN(v) || v === 0)) {
      goLeft = defaultLeft;
    } else {
      if (Number.isNaN(v)) v = 0;
      goLeft = v <= thr;
    }
    node = goLeft ? left : right;
  }
  return node;
}

function predictTrees(trees, x) {
  let sum = 0;
  for (const t of trees) sum += walkTree(t, x);
  return sum;
}

function featureVector(model, input) {
  const ko = model.ko[input.ko];
  if (!ko) throw new Error(`Neznana katastrska občina: ${input.ko}`);
  const lega = model.lega.indexOf(input.lega);
  if (lega < 0) throw new Error(`Neznana lega: ${input.lega}`);
  const starost = Math.max(0, model.refYear - input.letoIzgradnje);
  // order must match model.features
  const values = {
    ko: ko.code, ko_e: ko.e, ko_n: ko.n, lega,
    povrsina: input.povrsina, starost,
    n_parking: input.parking ? 1 : 0, n_garaza: input.garaza ? 1 : 0, n_shramb: 0,
    novogradnja: input.novogradnja ? 1 : 0, ima_zemljisce: 0,
  };
  return model.features.map((f) => values[f]);
}

// Reasons the estimate is less reliable, as language-neutral codes; the page words them.
function warnings(model, input, price) {
  const w = [];
  const ko = model.ko[input.ko];
  if (ko.count < model.rareKoMin) w.push({ code: "rareKo", label: ko.label, count: ko.count });
  if (input.novogradnja) w.push({ code: "newBuild" });
  if (input.povrsina > 100) w.push({ code: "large" });
  if (price >= model.luxuryThreshold) w.push({ code: "luxury" });
  if (model.refYear - input.letoIzgradnje > 100) w.push({ code: "old" });
  if (["mansarda", "klet", "drugo"].includes(input.lega)) w.push({ code: "position" });
  return w;
}

function estimate(model, input) {
  const x = featureVector(model, input);
  const logIdx = Math.log(model.indexNow);
  const rel = predictTrees(model.trees.point, x);
  let lo = predictTrees(model.trees.lo, x) - model.cqrMargin;
  let hi = predictTrees(model.trees.hi, x) + model.cqrMargin;
  lo = Math.min(lo, rel);
  hi = Math.max(hi, rel);
  const toPrice = (r) => Math.exp(r + logIdx) * input.povrsina;
  const price = toPrice(rel);
  return {
    price, lo: toPrice(lo), hi: toPrice(hi),
    pricePerM2: price / input.povrsina,
    warnings: warnings(model, input, price),
  };
}

if (typeof module !== "undefined") {
  module.exports = { walkTree, predictTrees, featureVector, estimate };
}
