/// <reference lib="webworker" />

import { solveRegcoilCoils, type CoilSolveInput } from "../lib/coilSolver";
import { solveFieldJetCoils, type FieldJetCoilInput } from "../lib/fieldJetCoilSolver";

type CoilWorkerRequest =
  | {
      requestId: number;
      method?: "regcoil";
      input: CoilSolveInput;
    }
  | {
      requestId: number;
      method: "field-jet";
      fieldJetInput: FieldJetCoilInput;
    };

self.onmessage = (ev: MessageEvent<CoilWorkerRequest>) => {
  const msg = ev.data;
  try {
    if (msg.method === "field-jet") {
      const result = solveFieldJetCoils(msg.fieldJetInput, (best, order) =>
        self.postMessage({ requestId: msg.requestId, method: "field-jet", order, partial: best })
      );
      self.postMessage({ requestId: msg.requestId, method: "field-jet", result });
      return;
    }
    const result = solveRegcoilCoils(msg.input);
    self.postMessage({ requestId: msg.requestId, method: "regcoil", result });
  } catch (err) {
    self.postMessage({
      requestId: msg.requestId,
      method: msg.method ?? "regcoil",
      result: {
        status: "infeasible",
        reason: err instanceof Error ? err.message : "Coil solver encountered an unexpected error",
      },
    });
  }
};
