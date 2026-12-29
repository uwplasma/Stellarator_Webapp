/// <reference lib="webworker" />

import { solveRegcoilCoils, type CoilSolveInput } from "../lib/coilSolver";

interface CoilWorkerRequest {
  requestId: number;
  input: CoilSolveInput;
}

self.onmessage = (ev: MessageEvent<CoilWorkerRequest>) => {
  const { requestId, input } = ev.data;
  try {
    const result = solveRegcoilCoils(input);
    self.postMessage({ requestId, result });
  } catch (err) {
    self.postMessage({
      requestId,
      result: {
        status: "infeasible",
        reason: err instanceof Error ? err.message : "Coil solver encountered an unexpected error",
      },
    });
  }
};
