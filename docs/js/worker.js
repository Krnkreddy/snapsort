import * as ort from "../vendor/ort.wasm.min.mjs";

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;
const sessions = {};

function load(name) {
  sessions[name] ??= ort.InferenceSession.create(
    new URL(`../models/${name}.onnx`, import.meta.url).href, { executionProviders: ["wasm"] });
  return sessions[name];
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      const session = await load(data.model);
      if (!data.pixels) return self.postMessage({ id: data.id });
      const t0 = performance.now();
      const out = await session.run({ image: new ort.Tensor("float32", data.pixels, [1, 3, 32, 32]) });
      const cam = out.cam && { data: out.cam.data, size: out.cam.dims[2] };
      self.postMessage({ id: data.id, logits: Array.from(out.logits.data), cam, ms: performance.now() - t0 });
    } catch (e) {
      delete sessions[data.model];
      self.postMessage({ id: data.id, error: String(e?.message ?? e) });
    }
  });
};
