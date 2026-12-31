import { prepareFieldLines, type FieldLine, type FieldLineRequest, type FieldLineSetup } from "../lib/fieldLines";

export type FieldLineMessage =
  | { kind: "setup"; setup: FieldLineSetup; lines: number }
  | { kind: "line"; line: FieldLine }
  | { kind: "done"; ms: number };

// The page stops the worker to cancel, so there is one request for each worker
self.onmessage = (event: MessageEvent<FieldLineRequest>) => {
  const post = (message: FieldLineMessage) => self.postMessage(message);
  const start = performance.now();
  const { setup, trace, lines } = prepareFieldLines(event.data);
  post({ kind: "setup", setup, lines });
  for (let k = 0; k < lines; k++) post({ kind: "line", line: trace(k) });
  post({ kind: "done", ms: performance.now() - start });
};
