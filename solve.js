// A faster drop-in for makefun-diff 1.0.0: run(input) returns exactly make.fun's own patch
// of { old, new }, as one string. Same algorithm and tie-break as the reference
// (vendor/makefun-diff/index.js in the kit), made fast:
//   - lines are interned to small integers once per case (one shared Map), so the hot
//     loop compares ints, never strings; a line's identity is its text plus whether it
//     ends with "\n" (interned lines all end with "\n"; the at most two bare last lines
//     get the distinct negative ids -1 / -2, shared when the two bare lines are equal).
//   - Myers's greedy search runs on ONE flat Int32Array trace (layer d at
//     (d*(d+3))>>1, diagonal k at slot (k+d)>>1, grown by doubling from 16,384
//     ints), with a sliding window (each step loads one previous-layer value,
//     the other is carried), the end check hoisted out of the inner loop (only
//     diagonal n-m can reach the end), and sentinel-terminated id arrays so
//     the snake needs no bounds checks; the edit script is recovered by
//     backtracking the trace with the same tie-break (deletion when both reach
//     the same point).
//   - the patch is built as array pieces joined once, with no per-line concatenation.
// Nothing is cached from one case to the next: every local is per run() call.

/** The kept lines a hunk shows before and after each change run. */
const CONTEXT = 3;

/** Run kinds. */
const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/**
 * Tokenize one text into line ids. `map` is the case's shared intern table for
 * lines that end with "\n" (key: the line without its "\n", value: a non-negative
 * id). Returns the ids, the split parts, a has-newline flag per line, and the
 * index of the bare last line (-1 when the text ends with "\n" or is empty).
 * The bare line's id is left as -1 here and fixed by run() once both texts are
 * known (the two bare lines share an id only when they are the same string).
 */
function tokenize(text, map) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const count = last + (parts[last] !== '' ? 1 : 0);
  const ids = new Int32Array(count);
  const hasNL = new Uint8Array(count);
  for (let i = 0; i < last; i++) {
    const part = parts[i];
    let id = map.get(part);
    if (id === undefined) {
      id = map.size;
      map.set(part, id);
    }
    ids[i] = id;
    hasNL[i] = 1;
  }
  let bare = -1;
  if (parts[last] !== '') {
    bare = last;
    ids[last] = -1; // placeholder, fixed by run()
  }
  return { ids, parts, hasNL, bare };
}

/**
 * Myers's greedy search on a[0..n) into b[0..m), where a[n] = -3 and b[m] = -4
 * are sentinels (distinct from every real line id, which is >= -2), so the snake
 * needs no bounds checks. Returns the edit runs [{ kind, count }] in order.
 * The forward pass keeps ONE flat Int32Array trace: layer d starts at
 * off(d) = (d*(d+3))>>1 and holds d+2 slots (diagonal k at slot (k+d)>>1,
 * slot d+1 is the -1 sentinel for "no path"), grown by doubling from 16,384
 * ints; the loop still walks -d..d and prunes no edge diagonal. The script is
 * recovered by backtracking those layers with the reference's own rule
 * (deletion when both reach the same point; source x < n for a deletion,
 * source y < m for an insertion; unreachable (d,k) is -1).
 */
function myersRuns(a, n, b, m) {
  const off = (d) => (d * (d + 3)) >> 1;
  let cap = 1 << 20; // 1M ints: covers D up to ~1400 with no growth
  let trace = new Int32Array(cap);
  // d = 0: the snake from (0, 0). Layer 0: slot 0 is diagonal 0, slot 1 sentinel.
  let x = 0;
  let y = 0;
  while (a[x] === b[y]) {
    x++;
    y++;
  }
  trace[0] = x;
  trace[1] = -1;
  if (x === n && y === m) return [];
  const kEnd = n - m;
  const absKEnd = kEnd < 0 ? -kEnd : kEnd;
  let D = -1;
  const maxD = n + m;
  for (let d = 1; d <= maxD; d++) {
    const o = off(d);
    const po = off(d - 1);
    const need = o + d + 2;
    if (need > cap) {
      let ncap = cap;
      while (ncap < need) ncap <<= 1;
      const nt = new Int32Array(ncap);
      nt.set(trace.subarray(0, o));
      trace = nt;
      cap = ncap;
    }
    trace[o + d + 1] = -1; // sentinel slot of this layer
    let xd = -1; // V[d-1][k-1] for k = -d: no such diagonal
    let k = -d;
    for (let j = 0; j <= d; j++) {
      const xi = trace[po + j]; // V[d-1][k+1]; j = d reads this layer's sentinel
      // canDel: xd is -1 (no path) or in [0, n]; (xd >>> 0) < n is exactly that.
      const canDel = (xd >>> 0) < n;
      const canIns = xi >= 0 && xi - (k + 1) < m;
      if (canDel || canIns) {
        let nx;
        // Further into the old text wins; the deletion when both reach one point.
        if (canDel && (!canIns || xd + 1 >= xi)) nx = xd + 1;
        else nx = xi;
        let ny = nx - k;
        while (a[nx] === b[ny]) {
          nx++;
          ny++;
        }
        trace[o + j] = nx;
      } else {
        trace[o + j] = -1;
      }
      xd = xi; // next diagonal's deletion source is this one's insertion source
      k += 2;
    }
    // Only diagonal kEnd can reach the end, so check it once per d.
    if (d >= absKEnd && ((kEnd + d) & 1) === 0) {
      const jEnd = (kEnd + d) >> 1;
      if (trace[o + jEnd] === n) {
        D = d;
        break;
      }
    }
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Backtrack: from (n, m), each step recovers the d-th edit from layer d-1 and
  // the snake between that edit and the current point, all as reversed runs.
  const rev = [];
  const pushRev = (kind, count) => {
    if (count === 0) return;
    const last = rev[rev.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else rev.push({ kind, count });
  };
  x = n;
  y = m;
  for (let d = D; d >= 1; d--) {
    const k = x - y;
    const po = off(d - 1);
    const jDel = (k + d - 2) >> 1; // diagonal k-1 in layer d-1
    const jIns = (k + d) >> 1; // diagonal k+1 in layer d-1
    const xd = jDel < 0 ? -1 : trace[po + jDel];
    const xi = trace[po + jIns];
    const canDel = (xd >>> 0) < n;
    const canIns = xi >= 0 && xi - (k + 1) < m;
    let del;
    let px;
    let py;
    if (canDel && (!canIns || xd + 1 >= xi)) {
      del = true;
      px = xd;
      py = xd - (k - 1);
    } else {
      del = false;
      px = xi;
      py = xi - (k + 1);
    }
    pushRev(KEEP, x - (px + (del ? 1 : 0))); // the snake
    pushRev(del ? DELETE : INSERT, 1);
    x = px;
    y = py;
  }
  pushRev(KEEP, x); // the opening snake (x === y here)
  rev.reverse();
  return rev;
}

/** make.fun's own patch of input.old into input.new, as one string. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const map = new Map();
  const A = tokenize(input.old, map);
  const B = tokenize(input.new, map);
  const a = A.ids;
  const b = B.ids;
  const n = a.length;
  const m = b.length;
  // The bare last lines: one id when the two bare lines are the same string,
  // two distinct negative ids otherwise (never colliding with interned ids >= 0).
  if (A.bare >= 0 || B.bare >= 0) {
    if (A.bare >= 0 && B.bare >= 0 && A.parts[A.bare] === B.parts[B.bare]) {
      a[A.bare] = -1;
      b[B.bare] = -1;
    } else {
      if (A.bare >= 0) a[A.bare] = -1;
      if (B.bare >= 0) b[B.bare] = -2;
    }
  }
  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;
  const n2 = n - prefix - suffix;
  const m2 = m - prefix - suffix;

  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  if (n2 > 0 || m2 > 0) {
    // Sentinel-terminated copies of the middle region (a[n2] = -3, b[m2] = -4:
    // distinct from every real line id, which is >= -2), so the snake needs no
    // bounds checks.
    const midA = new Int32Array(n2 + 1);
    midA.set(a.subarray(prefix, prefix + n2));
    midA[n2] = -3;
    const midB = new Int32Array(m2 + 1);
    midB.set(b.subarray(prefix, prefix + m2));
    midB[m2] = -4;
    const mid = myersRuns(midA, n2, midB, m2);
    for (const r of mid) {
      const last = runs[runs.length - 1];
      if (last !== undefined && last.kind === r.kind) last.count += r.count;
      else runs.push(r);
    }
  }
  if (suffix > 0) {
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === KEEP) last.count += suffix;
    else runs.push({ kind: KEEP, count: suffix });
  }

  // The change runs: each a stretch of deletions and insertions between two kept
  // lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }
  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  const aParts = A.parts;
  const bParts = B.parts;
  const aNL = A.hasNL;
  const bNL = B.hasNL;
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) {
        out.push('=', aParts[at], aNL[at] ? '\n' : '\n%\n');
      }
      for (let i = 0; i < c.dels; i++) {
        const idx = c.o + i;
        out.push('-', aParts[idx], aNL[idx] ? '\n' : '\n%\n');
      }
      for (let i = 0; i < c.ins; i++) {
        const idx = c.p + i;
        out.push('+', bParts[idx], bNL[idx] ? '\n' : '\n%\n');
      }
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) {
      out.push('=', aParts[at], aNL[at] ? '\n' : '\n%\n');
    }
  }
  return out.join('');
}
