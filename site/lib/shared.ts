import type { Feature, Geometry, MultiLineString, Position } from "geojson";
import { isCategory, type Category } from "./palette";
import { tileUrl, tilesHttpUrl } from "./tiles";

// The map's one set of shapes for every era (pipeline `sfzmaps districts --shared`). Each lot
// and district line is stored once with a number, and a small table says what that number looks
// like in each year, so switching year changes no geometry and fetches nothing.
// shared/districts.json names the current files.

export const SHARED_SOURCE = "dist-shared";
const MANIFEST_VERSION = 2;
export const NO_VALUE = 255;

export type SharedManifest = {
  /** MapLibre source URL of the shapes. */
  url: string;
  table: string;
  cards: string;
  categories: Category[];
  lots: number;
  lineSets: number;
  /** Series, in the table's order. */
  eras: string[];
};

/** The shapes and the table, ready to draw. */
export type SharedDistricts = SharedManifest & {
  /** Each era's category number per lot, then each era's 0/1 per line set. */
  values: Uint8Array;
};

/** The pointer file's contents, or null for anything this version of the site can't use. */
export function parseManifest(json: unknown): SharedManifest | null {
  const m = json as Record<string, unknown> | null;
  if (m?.version !== MANIFEST_VERSION) return null;
  const { archive, table, cards, categories, lots, lineSets, eras } = m;
  if (typeof archive !== "string" || typeof table !== "string" || typeof cards !== "string") return null;
  if (!Array.isArray(categories) || !categories.every(isCategory)) return null;
  if (!Array.isArray(eras) || !eras.every((e) => typeof e === "string")) return null;
  if (typeof lots !== "number" || typeof lineSets !== "number") return null;
  return { url: tileUrl(archive), table, cards, categories, lots, lineSets, eras };
}

/** Bytes of a .gz file. A host may already have unpacked it in transit, so check rather than assume. */
export async function gunzipped(bytes: ArrayBuffer): Promise<Uint8Array> {
  const head = new Uint8Array(bytes, 0, Math.min(2, bytes.byteLength));
  if (head[0] !== 0x1f || head[1] !== 0x8b) return new Uint8Array(bytes);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function fetchGz(path: string): Promise<Uint8Array> {
  const r = await fetch(tilesHttpUrl(path));
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return gunzipped(await r.arrayBuffer());
}

let districts: Promise<SharedDistricts | null> | null = null;

/** The shared districts if all of them are really there; else null, and the map shows only scans. */
export function loadSharedDistricts(): Promise<SharedDistricts | null> {
  districts ??= fetchSharedDistricts();
  return districts;
}

async function fetchSharedDistricts(): Promise<SharedDistricts | null> {
  try {
    const r = await fetch(tilesHttpUrl("shared/districts.json"));
    if (!r.ok) return null;
    const manifest = parseManifest(await r.json());
    if (!manifest) return null;
    const probe = await fetch(manifest.url.replace(/^pmtiles:\/\//, ""), { headers: { Range: "bytes=0-6" } });
    if (!probe.ok) return null;
    const values = await fetchGz(manifest.table);
    if (values.length !== manifest.eras.length * (manifest.lots + manifest.lineSets)) return null;
    return { ...manifest, values };
  } catch {
    return null;
  }
}

/** A lot number's category in an era, or null if that era's map doesn't cover it. */
export function lotCategory(shared: SharedDistricts, eraIndex: number, lot: number): Category | null {
  const n = shared.values[eraIndex * shared.lots + lot];
  return n === NO_VALUE || n === undefined ? null : (shared.categories[n] ?? null);
}

type EraCards = {
  code: (number | null)[];
  height: (number | null)[];
  confidence: (number | null)[];
  /** Why a lot shows other than its code, by lot number (parks shown as public). */
  notes?: Record<string, number>;
};
export type LotCards = { blklot: string[]; strings: string[]; eras: Record<string, EraCards> };

export type LotCard = { blklot: string; code?: string; height_code?: string; confidence?: number; note?: string };

/** What a lot's card shows for one series. */
export function lotCard(cards: LotCards, series: string, lot: number): LotCard {
  const era = cards.eras[series];
  const text = (n: number | null | undefined) => (n == null ? undefined : cards.strings[n]);
  return {
    blklot: cards.blklot[lot],
    code: text(era?.code[lot]),
    height_code: text(era?.height[lot]),
    confidence: era?.confidence[lot] ?? undefined,
    note: text(era?.notes?.[lot]),
  };
}

const byBlklotCache = new WeakMap<LotCards, Map<string, number[]>>();

function lotsForBlklot(cards: LotCards, blklot: string): number[] {
  let index = byBlklotCache.get(cards);
  if (!index) {
    index = new Map();
    for (let i = 0; i < cards.blklot.length; i++) {
      const b = cards.blklot[i];
      const list = index.get(b);
      if (list) list.push(i);
      else index.set(b, [i]);
    }
    byBlklotCache.set(cards, index);
  }
  return index.get(blklot) ?? [];
}

/**
 * Which shared-archive shape indices to outline when `lot` is clicked in `eraIndex`:
 * - If the parcel is split into multiple historic pieces in the archive, and ALL active pieces of its
 *   `blklot` share the same code and category in the viewed era (e.g. viewing a 1960-split lot in 1948),
 *   return all of those pieces so the map outlines the full `blklot`.
 * - If the pieces have different codes in the viewed era, return only `[lot]` (the clicked half).
 */
export function outlineLots(shared: SharedDistricts, cards: LotCards, eraIndex: number, lot: number): number[] {
  const blklot = cards.blklot[lot];
  if (!blklot) return [lot];
  const peers = lotsForBlklot(cards, blklot).filter((j) => lotCategory(shared, eraIndex, j) !== null);
  if (peers.length <= 1) return [lot];
  const era = cards.eras[shared.eras[eraIndex]];
  const wantCode = era?.code[lot] ?? null;
  const wantCat = lotCategory(shared, eraIndex, lot);
  const allSame = peers.every((j) => (era?.code[j] ?? null) === wantCode && lotCategory(shared, eraIndex, j) === wantCat);
  return allSame ? peers : [lot];
}

function ringList(geometry: Geometry): Position[][] {
  if (geometry.type === "Polygon") return geometry.coordinates;
  if (geometry.type === "MultiPolygon") return geometry.coordinates.flat();
  return [];
}

/**
 * Build GeoJSON features for the selected-lot outline layer. When outlining multiple touching pieces of the
 * same `blklot` (because all halves share one code in the viewed year), splits collinear segments at shared
 * T-junction / Steiner vertices and drops any interior edge shared between two distinct piece IDs so only
 * the full `blklot` perimeter is drawn without phantom internal seams.
 */
export function outlineFeatures(items: { id: number; geometry: Geometry }[]): Feature[] {
  const distinctIds = new Set(items.map((x) => x.id));
  if (distinctIds.size <= 1) {
    return items.map((x) => ({ type: "Feature", properties: {}, geometry: x.geometry }));
  }
  const EPS = 1e-6;
  const keyPt = (p: Position) => `${Math.round(p[0] * 1e6)},${Math.round(p[1] * 1e6)}`;

  // Collect all unique vertices across all pieces so T-junctions split abutting long edges cleanly
  const vertsMap = new Map<string, Position>();
  const rawSegs: { id: number; a: Position; b: Position }[] = [];
  for (const item of items) {
    for (const ring of ringList(item.geometry)) {
      for (let k = 0; k + 1 < ring.length; k++) {
        const a = ring[k];
        const b = ring[k + 1];
        const ka = keyPt(a);
        const kb = keyPt(b);
        if (ka === kb) continue;
        vertsMap.set(ka, a);
        vertsMap.set(kb, b);
        rawSegs.push({ id: item.id, a, b });
      }
    }
  }
  const allVerts = Array.from(vertsMap.values());

  const owners = new Map<string, Set<number>>();
  const segs: { key: string; a: Position; b: Position }[] = [];
  const addSub = (id: number, p: Position, q: Position) => {
    const kp = keyPt(p);
    const kq = keyPt(q);
    if (kp === kq) return;
    const key = kp < kq ? `${kp}|${kq}` : `${kq}|${kp}`;
    let set = owners.get(key);
    if (!set) {
      set = new Set();
      owners.set(key, set);
      segs.push({ key, a: p, b: q });
    }
    set.add(id);
  };

  for (const { id, a, b } of rawSegs) {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const len2 = dx * dx + dy * dy;
    const len = Math.sqrt(len2);
    if (len < EPS) continue;
    const minX = Math.min(a[0], b[0]) - EPS;
    const maxX = Math.max(a[0], b[0]) + EPS;
    const minY = Math.min(a[1], b[1]) - EPS;
    const maxY = Math.max(a[1], b[1]) + EPS;

    const splits: { t: number; p: Position }[] = [];
    for (const v of allVerts) {
      if (v[0] < minX || v[0] > maxX || v[1] < minY || v[1] > maxY) continue;
      const vx = v[0] - a[0];
      const vy = v[1] - a[1];
      const t = (vx * dx + vy * dy) / len2;
      if (t <= EPS / len || t >= 1 - EPS / len) continue;
      const perp = Math.abs(vx * dy - vy * dx) / len;
      if (perp <= EPS) splits.push({ t, p: v });
    }
    if (!splits.length) {
      addSub(id, a, b);
    } else {
      splits.sort((u, v) => u.t - v.t);
      let prev = a;
      for (const s of splits) {
        addSub(id, prev, s.p);
        prev = s.p;
      }
      addSub(id, prev, b);
    }
  }

  const coords = segs.filter((s) => (owners.get(s.key)?.size ?? 0) === 1).map((s) => [s.a, s.b]);
  if (!coords.length) return [];
  const geom: MultiLineString = { type: "MultiLineString", coordinates: coords };
  return [{ type: "Feature", properties: {}, geometry: geom }];
}

const cardsCache = new Map<string, Promise<LotCards>>();
/** Lot cards are only needed once someone clicks a lot, so they load then. A failure can be retried. */
export function loadLotCards(path: string): Promise<LotCards> {
  let p = cardsCache.get(path);
  if (!p) {
    p = fetchGz(path).then((b) => JSON.parse(new TextDecoder().decode(b)) as LotCards);
    p.catch(() => cardsCache.delete(path));
    cardsCache.set(path, p);
  }
  return p;
}
