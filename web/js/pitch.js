import { textOn } from "./teams.js";

// A pitch seen from the main stand, split into home, draw and away by their chances.
// Everything is placed in pitch units (u along the length, v from the far side to the near
// side, h upwards) and projected, so straight lines on the grass stay straight on screen.

const SVG = "http://www.w3.org/2000/svg";
const WIDTH = 1000;
const HEIGHT = 362;
const NEAR = { half: 490, y: 352 };
const FAR = { half: 345, y: 44 };
const BOARD = 46;          // height of the boards on the far side, before perspective
const TWEEN_MS = 620;

const DEPTH = NEAR.half / FAR.half - 1;
const DROP = (NEAR.y - FAR.y) / (1 - FAR.half / NEAR.half);

function project(u, v, h = 0) {
  const z = 1 + (1 - v) * DEPTH;
  return [WIDTH / 2 + ((u - 0.5) * 2 * NEAR.half) / z, NEAR.y - DROP + (DROP - h) / z];
}

const path = (points, close = true) =>
  points.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("") + (close ? "Z" : "");

const floor = (u0, u1, v0 = 0, v1 = 1) =>
  path([project(u0, v0), project(u1, v0), project(u1, v1), project(u0, v1)]);

const board = (u0, u1) =>
  path([project(u0, 0, BOARD), project(u1, 0, BOARD), project(u1, 0), project(u0, 0)]);

function arc(u, v, from, to) {
  const points = [];
  for (let i = 0; i <= 40; i += 1) {
    const a = from + ((to - from) * i) / 40;
    points.push(project(u + (9.15 / 105) * Math.cos(a), v + (9.15 / 68) * Math.sin(a)));
  }
  return path(points, false);
}

// Real markings, scaled from a 105 x 68 metre pitch.
function markings() {
  const across = (metres) => [0.5 - metres / 136, 0.5 + metres / 136];
  const [bigTop, bigLow] = across(40.3);
  const [smallTop, smallLow] = across(18.3);
  const big = 16.5 / 105;
  const small = 5.5 / 105;
  const spot = 11 / 105;
  const reach = Math.acos(5.5 / 9.15);
  return [
    floor(0, 1),
    path([project(0.5, 0), project(0.5, 1)], false),
    arc(0.5, 0.5, 0, Math.PI * 2),
    floor(0, big, bigTop, bigLow), floor(1 - big, 1, bigTop, bigLow),
    floor(0, small, smallTop, smallLow), floor(1 - small, 1, smallTop, smallLow),
    arc(spot, 0.5, -reach, reach), arc(1 - spot, 0.5, Math.PI - reach, Math.PI + reach),
  ].join("");
}

function goal(u, back) {
  const [top, low] = [0.5 - 7.32 / 136, 0.5 + 7.32 / 136];
  const h = 34;
  return path([project(u, low), project(u, low, h), project(u, top, h), project(u, top)], false) +
    path([project(u, low, h), project(u + back, low), project(u + back, top), project(u, top, h)], false);
}

function node(tag, attrs, ...children) {
  const el = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  el.append(...children);
  return el;
}

let serial = 0;

export function createPitch() {
  const id = `pitch-${(serial += 1)}`;
  const lines = markings();
  const defs = node("defs", {},
    node("pattern", { id: `${id}-led`, width: 7, height: 7, patternUnits: "userSpaceOnUse" },
      node("circle", { cx: 3.5, cy: 3.5, r: 2.3, fill: "#fff" })),
    node("mask", { id: `${id}-mask`, maskUnits: "userSpaceOnUse", x: 0, y: 0, width: WIDTH, height: HEIGHT },
      node("rect", { width: WIDTH, height: HEIGHT, fill: `url(#${id}-led)` })));
  const root = node("svg", { class: "pitch", viewBox: `0 0 ${WIDTH} ${HEIGHT}`, "aria-hidden": "true" }, defs);

  // each territory carries its own copy of the markings, in a colour that shows on it
  const zones = ["home", "draw", "away"].map((key) => {
    const clip = node("path", {});
    defs.append(node("clipPath", { id: `${id}-${key}` }, clip));
    const fill = node("path", { class: `zone ${key}` });
    const marks = node("path", { class: "marks", d: lines, "clip-path": `url(#${id}-${key})` });
    const led = node("path", { class: `led ${key}`, mask: `url(#${id}-mask)` });
    return { key, clip, fill, marks, led };
  });
  root.append(...zones.map((z) => z.led), ...zones.map((z) => z.fill));
  for (let i = 1; i < 14; i += 2) {
    root.append(node("path", { class: "mown", d: floor(i / 14, (i + 1) / 14) }));
  }
  root.append(...zones.map((z) => z.marks));

  // a dark line under a light dashed one, so it shows on any kit colour
  const market = [0, 1].map(() => ["market-base", "market-line"].map((name) => node("path", { class: name })));
  root.append(...market.flat(), node("path", { class: "goal", d: goal(0, -0.018) + goal(1, 0.018) }));

  let at = [1 / 3, 2 / 3];   // where home ends and away begins
  let frame = 0;

  function place([a, b]) {
    at = [a, b];
    const spans = { home: [0, a], draw: [a, b], away: [b, 1] };
    for (const z of zones) {
      const d = floor(...spans[z.key]);
      z.clip.setAttribute("d", d);
      z.fill.setAttribute("d", d);
      z.led.setAttribute("d", board(...spans[z.key]));
    }
  }
  place(at);

  return {
    node: root,
    show(probs, kit, odds, animate) {
      for (const z of zones) {
        if (z.key === "draw") continue;
        z.fill.style.fill = kit[z.key];
        z.led.style.fill = kit[z.key];
        z.marks.style.stroke = textOn(kit[z.key]);
      }
      market.forEach((pair, i) => {
        const u = odds && (i === 0 ? odds.home : 1 - odds.away);
        for (const line of pair) {
          line.toggleAttribute("hidden", !odds);
          if (odds) line.setAttribute("d", path([project(u, 0), project(u, 1)], false));
        }
      });

      cancelAnimationFrame(frame);
      const from = at;
      const to = [probs.home, 1 - probs.away];
      if (!animate) {
        place(to);
        return;
      }
      const began = performance.now();
      const tick = (now) => {
        const t = Math.min(1, Math.max(0, now - began) / TWEEN_MS);
        const ease = 1 - (1 - t) ** 4;
        place(to.map((end, i) => from[i] + (end - from[i]) * ease));
        if (t < 1) frame = requestAnimationFrame(tick);
      };
      frame = requestAnimationFrame(tick);
    },
  };
}
