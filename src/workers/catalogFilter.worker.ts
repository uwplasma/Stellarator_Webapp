/// <reference lib="webworker" />

import {
  runCatalogFilter,
  computeParetoFrontier,
  type CatalogFilterQuery,
  type ColumnStore,
} from "../lib/catalogFilterKernel";

type IncomingMsg =
  | {
      type: "init";
      rowCount: number;
      ids?: Int32Array;
      nfp: Uint8Array;
      columns: Record<string, Float32Array>;
    }
  | {
      type: "add_column";
      name: string;
      data: Float32Array;
    }
  | {
      type: "filter";
      requestId: number;
      query: CatalogFilterQuery;
      xAxis: string;
      yAxis: string;
      colorAxis: string;
      showPareto: boolean;
      paretoMaxX: boolean;
      paretoMaxY: boolean;
      page: number;
      pageSize: number;
    };

let store: ColumnStore | null = null;

self.onmessage = (ev: MessageEvent<IncomingMsg>) => {
  const msg = ev.data;
  if (msg.type === "init") {
    store = {
      rowCount: msg.rowCount,
      ids: msg.ids,
      nfp: msg.nfp,
      columns: { ...msg.columns },
    };
    self.postMessage({ type: "ready", rowCount: msg.rowCount });
    return;
  }

  if (msg.type === "add_column") {
    if (store) {
      store.columns[msg.name] = msg.data;
      self.postMessage({ type: "column_added", name: msg.name });
    }
    return;
  }

  if (msg.type === "filter" && store) {
    const t0 = performance.now();
    const res = runCatalogFilter(store, msg.query);
    const total = res.totalMatched;

    const start = Math.max(0, msg.page * msg.pageSize);
    const end = Math.min(total, start + msg.pageSize);
    const pageRows: Array<Record<string, number>> = [];

    for (let k = start; k < end; k++) {
      const idx = res.matchedIndices[k];
      const row: Record<string, number> = {
        id: store.ids ? store.ids[idx] : idx + 1,
        nfp: store.nfp[idx],
      };
      for (const [colName, arr] of Object.entries(store.columns)) {
        row[colName] = arr[idx];
      }
      pageRows.push(row);
    }

    // Build compact flat scatter buffers for smooth canvas rendering (up to all 245k points).
    const xArr = store.columns[msg.xAxis] ?? store.columns.beta;
    const yArr = store.columns[msg.yAxis] ?? store.columns.iota;
    const cArr = msg.colorAxis === "nfp" ? null : store.columns[msg.colorAxis] ?? null;
    const xAbs = msg.xAxis === "iota" && msg.query.iotaMode === "abs";
    const yAbs = msg.yAxis === "iota" && msg.query.iotaMode === "abs";
    const cAbs = msg.colorAxis === "iota" && msg.query.iotaMode === "abs";

    const scatterX = new Float32Array(total);
    const scatterY = new Float32Array(total);
    const scatterC = new Float32Array(total);
    const scatterNfp = new Uint8Array(total);
    const scatterIds = new Int32Array(total);

    for (let k = 0; k < total; k++) {
      const idx = res.matchedIndices[k];
      const xv = xArr[idx];
      const yv = yArr[idx];
      scatterX[k] = xAbs ? Math.abs(xv) : xv;
      scatterY[k] = yAbs ? Math.abs(yv) : yv;
      scatterNfp[k] = store.nfp[idx];
      scatterIds[k] = store.ids ? store.ids[idx] : idx + 1;
      if (cArr) {
        const cv = cArr[idx];
        scatterC[k] = cAbs ? Math.abs(cv) : cv;
      } else {
        scatterC[k] = store.nfp[idx];
      }
    }

    let paretoX = new Float32Array(0);
    let paretoY = new Float32Array(0);
    if (msg.showPareto && total > 0) {
      const frontier = computeParetoFrontier(
        res.matchedIndices,
        xArr,
        yArr,
        xAbs,
        yAbs,
        msg.paretoMaxX,
        msg.paretoMaxY
      );
      paretoX = new Float32Array(frontier.length);
      paretoY = new Float32Array(frontier.length);
      for (let i = 0; i < frontier.length; i++) {
        const rIdx = frontier[i];
        paretoX[i] = xAbs ? Math.abs(xArr[rIdx]) : xArr[rIdx];
        paretoY[i] = yAbs ? Math.abs(yArr[rIdx]) : yArr[rIdx];
      }
    }

    const elapsedMs = performance.now() - t0;
    self.postMessage(
      {
        type: "filtered",
        requestId: msg.requestId,
        totalMatched: total,
        nfpCounts: res.nfpCounts,
        pageRows,
        scatterX,
        scatterY,
        scatterC,
        scatterNfp,
        scatterIds,
        paretoX,
        paretoY,
        elapsedMs,
      },
      [
        scatterX.buffer,
        scatterY.buffer,
        scatterC.buffer,
        scatterNfp.buffer,
        scatterIds.buffer,
        paretoX.buffer,
        paretoY.buffer,
      ]
    );
  }
};
