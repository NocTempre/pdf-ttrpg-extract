/**
 * Runs the wall tracer of the foundryvtt-acks-extras module on one gray render.
 *
 * `node walltrace.mjs <wall-trace.mjs>`: standard input holds one line of JSON,
 * `{width, height, scale, extraction, settings: [{mode, threshold}, ...]}`,
 * then the render, a byte of gray a pixel. Standard output is
 * `{version, traces: [{mode, threshold, walls, digest} | {mode, threshold, error}]}`:
 * a `walls` block given in `extraction` is traced once as it stands when
 * `settings` is null, else each setting is laid over it. Nothing is written to
 * disk: the render is a book's page.
 */
import { pathToFileURL } from "node:url";
import path from "node:path";

const { traceWalls, WALL_TRACE_VERSION } = await import(pathToFileURL(path.resolve(process.argv[2])).href);
const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const all = Buffer.concat(chunks);
const cut = all.indexOf(10);
const { width, height, scale, extraction, settings } = JSON.parse(all.subarray(0, cut).toString("utf8"));
const image = { gray: new Uint8Array(all.subarray(cut + 1)), width, height };
const traces = [];
for (const s of settings ?? [{}]) {
  const walls = { ...extraction.walls, ...s };
  const named = { mode: walls.mode, threshold: walls.threshold };
  try {
    const made = traceWalls(image, { ...extraction, walls }, scale);
    traces.push({ ...named, walls: made.walls, digest: made.digest });
  } catch (error) {
    traces.push({ ...named, error: String(error?.message ?? error).slice(0, 200) });
  }
}
process.stdout.write(JSON.stringify({ version: WALL_TRACE_VERSION, traces }));
