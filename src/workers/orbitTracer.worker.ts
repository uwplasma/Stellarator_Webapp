/// <reference lib="webworker" />

import { runFieldLineTrace, type FieldLineTraceRequest } from "../lib/fieldLineStepper";

interface OrbitWorkerMsg {
  requestId: number;
  request: FieldLineTraceRequest;
}

self.onmessage = (ev: MessageEvent<OrbitWorkerMsg>) => {
  const { requestId, request } = ev.data;
  const result = runFieldLineTrace(request);
  self.postMessage({ requestId, result });
};
