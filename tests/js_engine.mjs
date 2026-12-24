// Steps the browser copy of the game with the actions and start state given on stdin and prints its frames.
import { readFileSync } from "node:fs";

const html = readFileSync(new URL("../web/play.html", import.meta.url), "utf8");
const code = html.slice(html.indexOf("const S = 48"), html.indexOf("function draw"));
const Breakout = new Function(`${code}; return Breakout;`)();
const input = JSON.parse(readFileSync(0, "utf8"));
const g = new Breakout();
Object.assign(g, input.state);
const frames = [Array.from(g.frame()).join("")];
for (const a of input.actions) { g.step(a); frames.push(Array.from(g.frame()).join("")); }
process.stdout.write(JSON.stringify(frames));
