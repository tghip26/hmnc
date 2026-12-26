/**
 * Firebase Cloud Firestore Client & Realtime Repository
 *
 * Connects automatically when NEXT_PUBLIC_FIREBASE_* env vars are provided
 * (Vercel Environment Variables or .env.local), and also supports runtime
 * configuration via localStorage for instant demos. Falls back cleanly to
 * local browser storage when unconfigured so UI never crashes.
 */

import { initializeApp, getApps, deleteApp, FirebaseApp } from "firebase/app";
import {
  getFirestore,
  Firestore,
  collection,
  addDoc,
  deleteDoc,
  doc,
  onSnapshot,
  query,
  orderBy,
  limit,
} from "firebase/firestore";
import { DatasetRecord, ExperimentRecord, PredictionLogRecord } from "./types";

export interface FirebaseConfigInput {
  apiKey: string;
  authDomain: string;
  projectId: string;
  storageBucket: string;
  messagingSenderId: string;
  appId: string;
}

const RUNTIME_CFG_KEY = "epu_bdl_firebase_config_v1";
const LOCAL_EXP_KEY = "epu_bdl_local_experiments_v1";
const LOCAL_DS_KEY = "epu_bdl_local_datasets_v1";
const LOCAL_PRED_KEY = "epu_bdl_local_predictions_v1";

let appInstance: FirebaseApp | null = null;
let dbInstance: Firestore | null = null;
let activeProjectId: string | null = null;

function readEnvConfig(): FirebaseConfigInput | null {
  const apiKey = process.env.NEXT_PUBLIC_FIREBASE_API_KEY;
  const projectId = process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID;
  if (!apiKey || !projectId || apiKey.includes("your_")) return null;
  return {
    apiKey,
    authDomain: process.env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN || `${projectId}.firebaseapp.com`,
    projectId,
    storageBucket: process.env.NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET || `${projectId}.firebasestorage.app`,
    messagingSenderId: process.env.NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID || "",
    appId: process.env.NEXT_PUBLIC_FIREBASE_APP_ID || "",
  };
}

function readRuntimeConfig(): FirebaseConfigInput | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(RUNTIME_CFG_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as FirebaseConfigInput;
    if (parsed.apiKey && parsed.projectId) return parsed;
  } catch {
    return null;
  }
  return null;
}

export function getFirebaseStatus(): {
  connected: boolean;
  source: "env" | "runtime" | "local_fallback";
  projectId: string | null;
} {
  const envCfg = readEnvConfig();
  if (envCfg) return { connected: true, source: "env", projectId: envCfg.projectId };
  const rtCfg = readRuntimeConfig();
  if (rtCfg) return { connected: true, source: "runtime", projectId: rtCfg.projectId };
  return { connected: false, source: "local_fallback", projectId: null };
}

export function getDb(): Firestore | null {
  const cfg = readEnvConfig() || readRuntimeConfig();
  if (!cfg) return null;
  if (dbInstance && activeProjectId === cfg.projectId) return dbInstance;
  try {
    if (getApps().length > 0) {
      appInstance = getApps()[0];
    } else {
      appInstance = initializeApp(cfg);
    }
    dbInstance = getFirestore(appInstance);
    activeProjectId = cfg.projectId;
    return dbInstance;
  } catch (err) {
    console.error("Firebase init failed:", err);
    return null;
  }
}

export async function saveRuntimeFirebaseConfig(cfg: FirebaseConfigInput): Promise<boolean> {
  if (typeof window === "undefined") return false;
  try {
    if (appInstance) {
      await deleteApp(appInstance);
      appInstance = null;
      dbInstance = null;
      activeProjectId = null;
    }
    window.localStorage.setItem(RUNTIME_CFG_KEY, JSON.stringify(cfg));
    const db = getDb();
    return db !== null;
  } catch {
    return false;
  }
}

export async function clearRuntimeFirebaseConfig(): Promise<void> {
  if (typeof window === "undefined") return;
  window.localStorage.removeItem(RUNTIME_CFG_KEY);
  if (appInstance) {
    try {
      await deleteApp(appInstance);
    } catch {
      // ignore
    }
  }
  appInstance = null;
  dbInstance = null;
  activeProjectId = null;
}

// ---------------------------------------------------------------------------
// Generic LocalStorage Fallback Helpers
// ---------------------------------------------------------------------------

function readLocal<T>(key: string): T[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T[]) : [];
  } catch {
    return [];
  }
}

function writeLocal<T>(key: string, items: T[]): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(key, JSON.stringify(items));
  window.dispatchEvent(new CustomEvent("epu-local-db-update", { detail: key }));
}

// ---------------------------------------------------------------------------
// Experiments Collection CRUD
// ---------------------------------------------------------------------------

export function subscribeExperiments(
  callback: (items: ExperimentRecord[]) => void,
  onError?: (err: string) => void
): () => void {
  const db = getDb();
  if (db) {
    const q = query(collection(db, "experiments"), orderBy("createdAt", "desc"), limit(50));
    return onSnapshot(
      q,
      (snap) => {
        const list: ExperimentRecord[] = snap.docs.map((d) => ({
          id: d.id,
          ...(d.data() as Omit<ExperimentRecord, "id">),
        }));
        callback(list);
      },
      (err) => {
        onError?.(err.message);
        callback(readLocal<ExperimentRecord>(LOCAL_EXP_KEY));
      }
    );
  }
  callback(readLocal<ExperimentRecord>(LOCAL_EXP_KEY));
  const handler = () => callback(readLocal<ExperimentRecord>(LOCAL_EXP_KEY));
  window.addEventListener("epu-local-db-update", handler);
  return () => window.removeEventListener("epu-local-db-update", handler);
}

export async function addExperiment(record: Omit<ExperimentRecord, "id">): Promise<string> {
  const db = getDb();
  if (db) {
    const ref = await addDoc(collection(db, "experiments"), record);
    return ref.id;
  }
  const id = `local-exp-${Date.now()}`;
  const items = [{ id, ...record }, ...readLocal<ExperimentRecord>(LOCAL_EXP_KEY)];
  writeLocal(LOCAL_EXP_KEY, items);
  return id;
}

export async function removeExperiment(id: string): Promise<void> {
  const db = getDb();
  if (db && !id.startsWith("local-")) {
    await deleteDoc(doc(db, "experiments", id));
    return;
  }
  const items = readLocal<ExperimentRecord>(LOCAL_EXP_KEY).filter((x) => x.id !== id);
  writeLocal(LOCAL_EXP_KEY, items);
}

// ---------------------------------------------------------------------------
// Datasets Collection CRUD
// ---------------------------------------------------------------------------

export function subscribeDatasets(
  callback: (items: DatasetRecord[]) => void,
  onError?: (err: string) => void
): () => void {
  const db = getDb();
  if (db) {
    const q = query(collection(db, "datasets"), orderBy("createdAt", "desc"), limit(30));
    return onSnapshot(
      q,
      (snap) => {
        const list: DatasetRecord[] = snap.docs.map((d) => ({
          id: d.id,
          ...(d.data() as Omit<DatasetRecord, "id">),
        }));
        callback(list);
      },
      (err) => {
        onError?.(err.message);
        callback(readLocal<DatasetRecord>(LOCAL_DS_KEY));
      }
    );
  }
  callback(readLocal<DatasetRecord>(LOCAL_DS_KEY));
  const handler = () => callback(readLocal<DatasetRecord>(LOCAL_DS_KEY));
  window.addEventListener("epu-local-db-update", handler);
  return () => window.removeEventListener("epu-local-db-update", handler);
}

export async function addDataset(record: Omit<DatasetRecord, "id">): Promise<string> {
  const db = getDb();
  if (db) {
    const ref = await addDoc(collection(db, "datasets"), record);
    return ref.id;
  }
  const id = `local-ds-${Date.now()}`;
  const items = [{ id, ...record }, ...readLocal<DatasetRecord>(LOCAL_DS_KEY)];
  writeLocal(LOCAL_DS_KEY, items);
  return id;
}

export async function removeDataset(id: string): Promise<void> {
  const db = getDb();
  if (db && !id.startsWith("local-")) {
    await deleteDoc(doc(db, "datasets", id));
    return;
  }
  const items = readLocal<DatasetRecord>(LOCAL_DS_KEY).filter((x) => x.id !== id);
  writeLocal(LOCAL_DS_KEY, items);
}

// ---------------------------------------------------------------------------
// Predictions Collection CRUD
// ---------------------------------------------------------------------------

export function subscribePredictions(
  callback: (items: PredictionLogRecord[]) => void,
  onError?: (err: string) => void
): () => void {
  const db = getDb();
  if (db) {
    const q = query(collection(db, "predictions"), orderBy("createdAt", "desc"), limit(50));
    return onSnapshot(
      q,
      (snap) => {
        const list: PredictionLogRecord[] = snap.docs.map((d) => ({
          id: d.id,
          ...(d.data() as Omit<PredictionLogRecord, "id">),
        }));
        callback(list);
      },
      (err) => {
        onError?.(err.message);
        callback(readLocal<PredictionLogRecord>(LOCAL_PRED_KEY));
      }
    );
  }
  callback(readLocal<PredictionLogRecord>(LOCAL_PRED_KEY));
  const handler = () => callback(readLocal<PredictionLogRecord>(LOCAL_PRED_KEY));
  window.addEventListener("epu-local-db-update", handler);
  return () => window.removeEventListener("epu-local-db-update", handler);
}

export async function addPredictionLog(record: Omit<PredictionLogRecord, "id">): Promise<string> {
  const db = getDb();
  if (db) {
    const ref = await addDoc(collection(db, "predictions"), record);
    return ref.id;
  }
  const id = `local-pred-${Date.now()}`;
  const items = [{ id, ...record }, ...readLocal<PredictionLogRecord>(LOCAL_PRED_KEY)];
  writeLocal(LOCAL_PRED_KEY, items);
  return id;
}

export async function removePredictionLog(id: string): Promise<void> {
  const db = getDb();
  if (db && !id.startsWith("local-")) {
    await deleteDoc(doc(db, "predictions", id));
    return;
  }
  const items = readLocal<PredictionLogRecord>(LOCAL_PRED_KEY).filter((x) => x.id !== id);
  writeLocal(LOCAL_PRED_KEY, items);
}
