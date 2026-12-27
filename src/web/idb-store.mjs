/**
 * IndexedDB Checkpoint & Plasticity Store (`web/idb-store.mjs`).
 *
 * Persists loaded `.npz` tensor checkpoints, online `ΔW` / Sleep-Consolidated weights,
 * and game Elo ladders across browser refreshes without any backend server.
 * Falls back cleanly to an in-memory `Map` under headless Node tests.
 */

const DB_NAME = "kindera_webgpu_store_v1";
const STORE_TENSORS = "checkpoints";
const STORE_KV = "metadata";

const memoryFallback = new Map();

function hasIndexedDB() {
  return typeof indexedDB !== "undefined" && indexedDB !== null;
}

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_TENSORS)) {
        db.createObjectStore(STORE_TENSORS);
      }
      if (!db.objectStoreNames.contains(STORE_KV)) {
        db.createObjectStore(STORE_KV);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function idbSet(storeName, key, value) {
  if (!hasIndexedDB()) {
    memoryFallback.set(`${storeName}::${key}`, value);
    return true;
  }
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, "readwrite");
    tx.objectStore(storeName).put(value, key);
    tx.oncomplete = () => { db.close(); resolve(true); };
    tx.onerror = () => { db.close(); reject(tx.error); };
  });
}

export async function idbGet(storeName, key) {
  if (!hasIndexedDB()) {
    return memoryFallback.get(`${storeName}::${key}`) ?? null;
  }
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, "readonly");
    const req = tx.objectStore(storeName).get(key);
    req.onsuccess = () => { db.close(); resolve(req.result ?? null); };
    req.onerror = () => { db.close(); reject(req.error); };
  });
}

export async function saveCheckpointToIdb(meta, tensors, shapes) {
  const keys = Object.keys(tensors);
  if (!hasIndexedDB()) {
    for (const k of keys) memoryFallback.set(`${STORE_TENSORS}::tensor::${k}`, tensors[k]);
    memoryFallback.set(`${STORE_KV}::active_checkpoint_meta`, { ...meta, keys, shapes, savedAt: Date.now() });
    return true;
  }
  // Reuse ONE IndexedDB connection and yield between tensors so multi-hundred-MB background persistence never stalls the UI!
  const db = await openDb();
  try {
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE_TENSORS, "readwrite");
        tx.objectStore(STORE_TENSORS).put(tensors[k], `tensor::${k}`);
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => reject(tx.error);
      });
      if (typeof window !== "undefined" && (i & 1) === 1) {
        await new Promise((r) => setTimeout(r, 0));
      }
    }
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_KV, "readwrite");
      tx.objectStore(STORE_KV).put({ ...meta, keys, shapes, savedAt: Date.now() }, "active_checkpoint_meta");
      tx.oncomplete = () => resolve(true);
      tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
  return true;
}

export async function savePlasticityTensorsToIdb(plasticTensors) {
  const names = Object.keys(plasticTensors);
  for (const k of names) {
    await idbSet(STORE_TENSORS, `tensor::${k}`, plasticTensors[k]);
  }
  const meta = await idbGet(STORE_KV, "active_checkpoint_meta");
  if (meta) {
    meta.lastConsolidatedAt = Date.now();
    meta.consolidatedTensors = Array.from(new Set([...(meta.consolidatedTensors || []), ...names]));
    await idbSet(STORE_KV, "active_checkpoint_meta", meta);
  }
  return { saved_tensors: names, timestamp_ms: Date.now() };
}

export async function loadCheckpointFromIdb(onProgress = null) {
  const meta = await idbGet(STORE_KV, "active_checkpoint_meta");
  if (!meta || !Array.isArray(meta.keys) || !meta.keys.length) return null;
  const tensors = {};
  for (let i = 0; i < meta.keys.length; i++) {
    const k = meta.keys[i];
    const arr = await idbGet(STORE_TENSORS, `tensor::${k}`);
    if (!arr) return null;
    tensors[k] = arr instanceof Float32Array ? arr : new Float32Array(arr);
    if (typeof onProgress === "function") {
      onProgress({ loaded: i + 1, total: meta.keys.length, name: k });
    }
  }
  return { meta, tensors, shapes: meta.shapes };
}
