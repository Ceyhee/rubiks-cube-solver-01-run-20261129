// Rubik's Cube 6-view two-phase solver for make.fun rubiks-cube-solver-01.
// Derived in part from cubejs 1.3.2 / make.fun two-phase 1.0.0 (MIT; see LICENSE and NOTICE).
// Improvements:
// - 16-fold D4h symmetry-reduced FlipSlice x Twist Phase 1 pruning table (64,430 x 2,187 = 140.9M states,
//   4-bit packed 70.5 MB, exact BFS depths 0..8, 9 for >=9) — eliminates almost all Phase 1 dead ends
// - 6-view search (3 axes via S_URF3 conjugation x normal & inverse cubes), interleaved by Phase 1 depth
// - Compact 10-move Phase 2 tables, queue-based BFS, NEXT1_LAST restriction, incremental Phase 2 coords
// - Fixed deterministic per-view node budget (never reads wall clock or Math.random())

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- Cube model

const FACES = 'URFDLB';
const [URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB] = [0, 1, 2, 3, 4, 5, 6, 7];
const [UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const f = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET: number[][] = [
  [f('U', 9), f('R', 1), f('F', 3)], [f('U', 7), f('F', 1), f('L', 3)],
  [f('U', 1), f('L', 1), f('B', 3)], [f('U', 3), f('B', 1), f('R', 3)],
  [f('D', 3), f('F', 9), f('R', 7)], [f('D', 1), f('L', 9), f('F', 7)],
  [f('D', 7), f('B', 9), f('L', 7)], [f('D', 9), f('R', 9), f('B', 7)],
];
const EDGE_FACELET: number[][] = [
  [f('U', 6), f('R', 2)], [f('U', 8), f('F', 2)], [f('U', 4), f('L', 2)], [f('U', 2), f('B', 2)],
  [f('D', 6), f('R', 8)], [f('D', 2), f('F', 8)], [f('D', 4), f('L', 8)], [f('D', 8), f('B', 8)],
  [f('F', 6), f('R', 4)], [f('F', 4), f('L', 6)], [f('B', 6), f('L', 4)], [f('B', 4), f('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

interface CubieState {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
}

interface SymState extends CubieState {
  isMirror: boolean;
}

const BASIC: readonly CubieState[] = [
  { cp: [UBR, URF, UFL, ULB, DFR, DLF, DBL, DRB], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [UB, UR, UF, UL, DR, DF, DL, DB, FR, FL, BL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [DFR, UFL, ULB, URF, DRB, DLF, DBL, UBR], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [FR, UF, UL, UB, BR, DF, DL, DB, DR, FL, BL, UR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [UFL, DLF, ULB, UBR, URF, DFR, DBL, DRB], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [UR, FL, UL, UB, DR, FR, DL, DB, UF, DF, BL, BR], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [URF, UFL, ULB, UBR, DLF, DBL, DRB, DFR], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [UR, UF, UL, UB, DF, DL, DB, DR, FR, FL, BL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [URF, ULB, DBL, UBR, DFR, UFL, DLF, DRB], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [UR, UF, BL, UB, DR, DF, FL, DB, FR, UL, DL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [URF, UFL, UBR, DRB, DFR, DLF, ULB, DBL], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [UR, UF, UL, BR, DR, DF, DL, BL, FR, FL, UB, DB], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// 120-degree diagonal rotation S_URF3: Sinv * (U,R,F,D,L,B) * S = (R,F,U,L,B,D)
const S_URF3: CubieState = {
  cp: [0, 4, 5, 1, 3, 7, 6, 2],
  co: [1, 2, 1, 2, 2, 1, 2, 1],
  ep: [1, 8, 5, 9, 3, 11, 7, 10, 0, 4, 6, 2],
  eo: [1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1],
};

class Cube {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];

  constructor(o?: CubieState) {
    this.cp = o ? o.cp.slice() : [0, 1, 2, 3, 4, 5, 6, 7];
    this.co = o ? o.co.slice() : [0, 0, 0, 0, 0, 0, 0, 0];
    this.ep = o ? o.ep.slice() : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    this.eo = o ? o.eo.slice() : [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  }

  clone(): Cube {
    return new Cube(this);
  }

  cornerMultiply(m: CubieState): this {
    const cp = new Array<number>(8);
    const co = new Array<number>(8);
    for (let to = 0; to < 8; to++) {
      const from = m.cp[to];
      cp[to] = this.cp[from];
      co[to] = (this.co[from] + m.co[to]) % 3;
    }
    this.cp = cp;
    this.co = co;
    return this;
  }

  edgeMultiply(m: CubieState): this {
    const ep = new Array<number>(12);
    const eo = new Array<number>(12);
    for (let to = 0; to < 12; to++) {
      const from = m.ep[to];
      ep[to] = this.ep[from];
      eo[to] = (this.eo[from] + m.eo[to]) % 2;
    }
    this.ep = ep;
    this.eo = eo;
    return this;
  }

  multiply(m: CubieState): this {
    return this.cornerMultiply(m).edgeMultiply(m);
  }

  inverse(): Cube {
    const r = new Cube();
    for (let i = 0; i < 8; i++) {
      r.cp[this.cp[i]] = i;
      r.co[this.cp[i]] = (3 - this.co[i]) % 3;
    }
    for (let i = 0; i < 12; i++) {
      r.ep[this.ep[i]] = i;
      r.eo[this.ep[i]] = this.eo[i];
    }
    return r;
  }

  turn(m: number): this {
    const face = BASIC[(m / 3) | 0];
    for (let k = 0; k <= m % 3; k++) this.cornerMultiply(face).edgeMultiply(face);
    return this;
  }

  apply(moves: number[]): this {
    for (let i = 0; i < moves.length; i++) this.turn(moves[i]);
    return this;
  }

  isSolved(): boolean {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }

  toFacelets(): string {
    const out = new Array<string>(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
    for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + this.co[i]) % 3]] = CORNER_COLOR[this.cp[i]][n];
    for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + this.eo[i]) % 2]] = EDGE_COLOR[this.ep[i]][n];
    return out.join('');
  }

  static fromFacelets(s: string): Cube | null {
    if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
    for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
    const c = new Cube();
    const seenC = new Set<number>();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
      if (ori === 3) return null;
      const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
      const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
      const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
      if (j < 0 || seenC.has(j)) return null;
      seenC.add(j);
      c.cp[i] = j;
      c.co[i] = ori;
    }
    const seenE = new Set<number>();
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELET[i][0]];
      const b = s[EDGE_FACELET[i][1]];
      let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
      let o = 0;
      if (j < 0) {
        j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
        o = 1;
      }
      if (j < 0 || seenE.has(j)) return null;
      seenE.add(j);
      c.ep[i] = j;
      c.eo[i] = o;
    }
    if (c.toFacelets() !== s) return null;
    return c;
  }
}

const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------------------------------------------------------------- Coordinates

const Cnk = (n: number, k: number): number => {
  if (n < k) return 0;
  if (k > n / 2) k = n - k;
  let s = 1;
  for (let i = n, j = 1; i !== n - k; i--, j++) {
    s *= i;
    s /= j;
  }
  return s;
};
const factorial = (n: number): number => {
  let r = 1;
  for (let i = 2; i <= n; i++) r *= i;
  return r;
};
const rotateLeft = (a: number[], l: number, r: number): void => {
  const t = a[l];
  for (let i = l; i < r; i++) a[i] = a[i + 1];
  a[r] = t;
};
const rotateRight = (a: number[], l: number, r: number): void => {
  const t = a[r];
  for (let i = r; i > l; i--) a[i] = a[i - 1];
  a[l] = t;
};

interface CoordCodec {
  set(cube: Cube, index: number): Cube;
  get(cube: Cube): number;
}

function permutationIndex(corners: boolean, start: number, end: number, fromEnd = false): CoordCodec {
  const maxOur = end - start;
  const maxB = factorial(maxOur + 1);
  const maxAll = corners ? 7 : 11;
  const our = new Array<number>(maxOur + 1).fill(0);
  return {
    set(cube: Cube, index: number): Cube {
      for (let i = 0; i <= maxOur; i++) our[i] = i + start;
      let b = index % maxB;
      let a = (index / maxB) | 0;
      const perm = corners ? cube.cp : cube.ep;
      for (let i = 0; i <= maxAll; i++) perm[i] = -1;
      for (let j = 1; j <= maxOur; j++) {
        let k = b % (j + 1);
        b = (b / (j + 1)) | 0;
        while (k > 0) {
          rotateRight(our, 0, j);
          k--;
        }
      }
      let x = maxOur;
      if (fromEnd) {
        for (let j = 0; j <= maxAll; j++) {
          const c = Cnk(maxAll - j, x + 1);
          if (a - c >= 0) {
            perm[j] = our[maxOur - x];
            a -= c;
            x--;
          }
        }
      } else {
        for (let j = maxAll; j >= 0; j--) {
          const c = Cnk(j, x + 1);
          if (a - c >= 0) {
            perm[j] = our[x];
            a -= c;
            x--;
          }
        }
      }
      return cube;
    },
    get(cube: Cube): number {
      const perm = corners ? cube.cp : cube.ep;
      for (let i = 0; i <= maxOur; i++) our[i] = -1;
      let a = 0;
      let b = 0;
      let x = 0;
      if (fromEnd) {
        for (let j = maxAll; j >= 0; j--) {
          if (start <= perm[j] && perm[j] <= end) {
            a += Cnk(maxAll - j, x + 1);
            our[maxOur - x] = perm[j];
            x++;
          }
        }
      } else {
        for (let j = 0; j <= maxAll; j++) {
          if (start <= perm[j] && perm[j] <= end) {
            a += Cnk(j, x + 1);
            our[x] = perm[j];
            x++;
          }
        }
      }
      for (let j = maxOur; j >= 0; j--) {
        let k = 0;
        while (our[j] !== start + j) {
          rotateLeft(our, 0, j);
          k++;
        }
        b = (j + 1) * b + k;
      }
      return a * maxB + b;
    },
  };
}

const getTwistArr = (co: number[] | Int8Array): number => {
  let v = 0;
  for (let i = 0; i < 7; i++) v = 3 * v + co[i];
  return v;
};
const setTwistArr = (co: number[] | Int8Array, t: number): void => {
  let p = 0;
  for (let i = 6; i >= 0; i--) {
    const o = t % 3;
    t = (t / 3) | 0;
    co[i] = o;
    p += o;
  }
  co[7] = (3 - (p % 3)) % 3;
};
const getFlipArr = (eo: number[] | Int8Array): number => {
  let v = 0;
  for (let i = 0; i < 11; i++) v = 2 * v + eo[i];
  return v;
};
const setFlipArr = (eo: number[] | Int8Array, fl: number): void => {
  let p = 0;
  for (let i = 10; i >= 0; i--) {
    const o = fl & 1;
    fl >>>= 1;
    eo[i] = o;
    p += o;
  }
  eo[11] = p & 1;
};
const getSliceArr = (ep: number[] | Int8Array): number => {
  let a = 0;
  let x = 0;
  for (let j = 11; j >= 0; j--) {
    if (ep[j] >= 8) {
      a += Cnk(11 - j, x + 1);
      x++;
    }
  }
  return a;
};
const setSliceArr = (ep: number[] | Int8Array, s: number): void => {
  for (let i = 0; i < 12; i++) ep[i] = 0;
  let x = 3;
  for (let j = 0; j < 12; j++) {
    const c = Cnk(11 - j, x + 1);
    if (s >= c) {
      ep[j] = 8 + (3 - x);
      s -= c;
      x--;
    }
  }
};

const COORD: Record<string, CoordCodec> = {
  twist: {
    set(cube: Cube, twist: number): Cube { setTwistArr(cube.co, twist); return cube; },
    get(cube: Cube): number { return getTwistArr(cube.co); },
  },
  flip: {
    set(cube: Cube, flip: number): Cube { setFlipArr(cube.eo, flip); return cube; },
    get(cube: Cube): number { return getFlipArr(cube.eo); },
  },
  URFtoDLF: permutationIndex(true, 0, 5),
  URtoUL: permutationIndex(false, 0, 2),
  UBtoDF: permutationIndex(false, 3, 5),
  URtoDF: permutationIndex(false, 0, 5),
  FRtoBR: permutationIndex(false, 8, 11, true),
};

const cornerParity = (cube: Cube): number => {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (cube.cp[j] > cube.cp[i]) s++;
  return s & 1;
};

// ---------------------------------------------------------------- D4h Symmetries

function makeSym(faceMap: Record<string, string>, isMirror: boolean): SymState {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let from = 0; from < 8; from++) {
    const mapped = [...CORNER_COLOR[from]].map((c) => faceMap[c]);
    const m0 = mapped[0];
    const m1 = isMirror ? mapped[2] : mapped[1];
    const m2 = isMirror ? mapped[1] : mapped[2];
    for (let to = 0; to < 8; to++) {
      const target = CORNER_COLOR[to];
      for (let ori = 0; ori < 3; ori++) {
        if (target[ori] === m0 && target[(ori + 1) % 3] === m1 && target[(ori + 2) % 3] === m2) {
          cp[to] = from;
          co[to] = ori;
        }
      }
    }
  }
  for (let from = 0; from < 12; from++) {
    const mapped = [...EDGE_COLOR[from]].map((c) => faceMap[c]);
    for (let to = 0; to < 12; to++) {
      const target = EDGE_COLOR[to];
      if (target[0] === mapped[0] && target[1] === mapped[1]) { ep[to] = from; eo[to] = 0; }
      if (target[0] === mapped[1] && target[1] === mapped[0]) { ep[to] = from; eo[to] = 1; }
    }
  }
  return { cp, co, ep, eo, isMirror };
}

function mulSym(a: SymState, b: SymState): SymState {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let to = 0; to < 8; to++) {
    const from = b.cp[to];
    cp[to] = a.cp[from];
    const aco = b.isMirror ? (3 - a.co[from]) % 3 : a.co[from];
    co[to] = (aco + b.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = b.ep[to];
    ep[to] = a.ep[from];
    eo[to] = (a.eo[from] + b.eo[to]) & 1;
  }
  return { cp, co, ep, eo, isMirror: a.isMirror !== b.isMirror };
}

function invSym(s: SymState): SymState {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    cp[s.cp[i]] = i;
    co[s.cp[i]] = s.isMirror ? s.co[i] : (3 - s.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[s.ep[i]] = i;
    eo[s.ep[i]] = s.eo[i];
  }
  return { cp, co, ep, eo, isMirror: s.isMirror };
}

// ---------------------------------------------------------------- Tables

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_FRtoBR = 11880;
const N_SLICE1 = 495;
const N_SLICE2 = 24;
const N_URFtoDLF = 20160;
const N_URtoDF = 20160;
const N_URtoUL = 1320;
const N_UBtoDF = 1320;
const N_PARITY = 2;
const N_FS = N_SLICE1 * N_FLIP;
const N_FS_SYM = 64430;

const PARITY_MOVE = new Uint8Array([
  1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1,
  0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0,
]);

// Phase 2 moves: U(0), U2(1), U'(2), R2(4), F2(7), D(9), D2(10), D'(11), L2(13), B2(16)
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const MOVES2_FACE = new Int8Array(MOVES2.map((m) => (m / 3) | 0));
const MOVES2_PARITY = new Uint8Array([1, 0, 1, 0, 0, 1, 0, 1, 0, 0]);
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;

const NEXT1: Int8Array[] = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let face = 0; face < 6; face++) {
    if (last === 6 || (face !== last && face !== last - 3)) {
      for (let p = 0; p < 3; p++) out.push(face * 3 + p);
    }
  }
  return Int8Array.from(out);
});

const NEXT1_LAST: Int8Array[] = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let face = 0; face < 6; face++) {
    if (last === 6 || (face !== last && face !== last - 3)) {
      for (let p = 0; p < 3; p++) {
        const m = face * 3 + p;
        if (!IN_MOVES2[m]) out.push(m);
      }
    }
  }
  return Int8Array.from(out);
});

const NEXT2: Int8Array[] = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let k = 0; k < 10; k++) {
    const face = MOVES2_FACE[k];
    if (last === 6 || (face !== last && face !== last - 3)) out.push(k);
  }
  return Int8Array.from(out);
});

let twistMove: Uint16Array = new Uint16Array(0);
let flipMove: Uint16Array = new Uint16Array(0);
let frtobrMove: Uint16Array = new Uint16Array(0);
let sliceMove: Uint16Array = new Uint16Array(0);
let urftodlfMove: Uint16Array = new Uint16Array(0);
let urtoulMove: Uint16Array = new Uint16Array(0);
let ubtodfMove: Uint16Array = new Uint16Array(0);
let urftodlfMove2: Uint16Array = new Uint16Array(0);
let urtodfMove2: Uint16Array = new Uint16Array(0);
let slice2Move: Uint8Array = new Uint8Array(0);
let mergeTable: Int32Array = new Int32Array(0);

let fsToSym: Int32Array = new Int32Array(0);
let twistConj: Uint16Array = new Uint16Array(0);
let flipSliceTwistPrun: Uint8Array = new Uint8Array(0); // 4-bit packed: exact 0..8, 9 for >=9
let sliceTwistPrun: Uint8Array = new Uint8Array(0);
let sliceFlipPrun: Uint8Array = new Uint8Array(0);

let sliceURFtoDLFParityPrun: Uint8Array = new Uint8Array(0);
let sliceURtoDFParityPrun: Uint8Array = new Uint8Array(0);

let tablesReady = false;

function buildMoveTable18(corners: boolean, coord: string, size: number): Uint16Array {
  const table = new Uint16Array(size * 18);
  const cube = new Cube();
  const codec = COORD[coord];
  for (let i = 0; i < size; i++) {
    codec.set(cube, i);
    const base = i * 18;
    for (let j = 0; j < 6; j++) {
      const face = BASIC[j];
      if (corners) {
        for (let k = 0; k < 3; k++) {
          cube.cornerMultiply(face);
          table[base + j * 3 + k] = codec.get(cube);
        }
        cube.cornerMultiply(face);
      } else {
        for (let k = 0; k < 3; k++) {
          cube.edgeMultiply(face);
          table[base + j * 3 + k] = codec.get(cube);
        }
        cube.edgeMultiply(face);
      }
    }
  }
  return table;
}

function buildMoveTable10(corners: boolean, coord: string, size: number): Uint16Array {
  const table = new Uint16Array(size * 10);
  const cube = new Cube();
  const codec = COORD[coord];
  for (let i = 0; i < size; i++) {
    codec.set(cube, i);
    const base = i * 10;
    let idx = 0;
    for (let j = 0; j < 6; j++) {
      const face = BASIC[j];
      const isUD = j === 0 || j === 3;
      if (corners) {
        cube.cornerMultiply(face);
        if (isUD) table[base + idx++] = codec.get(cube);
        cube.cornerMultiply(face);
        table[base + idx++] = codec.get(cube);
        cube.cornerMultiply(face);
        if (isUD) table[base + idx++] = codec.get(cube);
        cube.cornerMultiply(face);
      } else {
        cube.edgeMultiply(face);
        if (isUD) table[base + idx++] = codec.get(cube);
        cube.edgeMultiply(face);
        table[base + idx++] = codec.get(cube);
        cube.edgeMultiply(face);
        if (isUD) table[base + idx++] = codec.get(cube);
        cube.edgeMultiply(face);
      }
    }
  }
  return table;
}

function initTables(): void {
  if (tablesReady) return;

  twistMove = buildMoveTable18(true, 'twist', N_TWIST);
  flipMove = buildMoveTable18(false, 'flip', N_FLIP);
  frtobrMove = buildMoveTable18(false, 'FRtoBR', N_FRtoBR);
  urftodlfMove = buildMoveTable18(true, 'URFtoDLF', N_URFtoDLF);
  urtoulMove = buildMoveTable18(false, 'URtoUL', N_URtoUL);
  ubtodfMove = buildMoveTable18(false, 'UBtoDF', N_UBtoDF);

  sliceMove = new Uint16Array(N_SLICE1 * 18);
  for (let s = 0; s < N_SLICE1; s++) {
    const src = s * 24 * 18;
    const dst = s * 18;
    for (let m = 0; m < 18; m++) sliceMove[dst + m] = (frtobrMove[src + m] / 24) | 0;
  }

  urftodlfMove2 = new Uint16Array(N_URFtoDLF * 10);
  for (let i = 0; i < N_URFtoDLF; i++) {
    const src = i * 18;
    const dst = i * 10;
    for (let k = 0; k < 10; k++) urftodlfMove2[dst + k] = urftodlfMove[src + MOVES2[k]];
  }
  urtodfMove2 = buildMoveTable10(false, 'URtoDF', N_URtoDF);
  slice2Move = new Uint8Array(N_SLICE2 * 10);
  for (let s = 0; s < N_SLICE2; s++) {
    const src = s * 18;
    const dst = s * 10;
    for (let k = 0; k < 10; k++) slice2Move[dst + k] = frtobrMove[src + MOVES2[k]];
  }

  // Merge table (URtoUL x UBtoDF -> URtoDF)
  mergeTable = new Int32Array(336 * 336);
  const a = new Cube();
  const b = new Cube();
  for (let x = 0; x < 336; x++) {
    COORD.URtoUL.set(a, x);
    for (let y = 0; y < 336; y++) {
      COORD.UBtoDF.set(b, y);
      let ok = true;
      for (let i = 0; i < 8; i++) {
        if (a.ep[i] !== -1) {
          if (b.ep[i] !== -1) {
            ok = false;
            break;
          }
          b.ep[i] = a.ep[i];
        }
      }
      mergeTable[x * 336 + y] = ok ? COORD.URtoDF.get(b) : -1;
    }
  }

  // Build 16 D4h symmetries
  const S_F2 = makeSym({ U: 'D', D: 'U', R: 'L', L: 'R', F: 'F', B: 'B' }, false);
  const S_U4 = makeSym({ U: 'U', D: 'D', F: 'L', L: 'B', B: 'R', R: 'F' }, false);
  const S_LR2 = makeSym({ U: 'U', D: 'D', F: 'F', B: 'B', R: 'L', L: 'R' }, true);
  const ID: SymState = {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    isMirror: false,
  };
  const SYMS: SymState[] = [];
  let cur = ID;
  for (let f2 = 0; f2 < 2; f2++) {
    let c2 = cur;
    for (let u4 = 0; u4 < 4; u4++) {
      let c3 = c2;
      for (let lr = 0; lr < 2; lr++) {
        SYMS.push(c3);
        c3 = mulSym(c3, S_LR2);
      }
      c2 = mulSym(c2, S_U4);
    }
    cur = mulSym(cur, S_F2);
  }
  const SYMS_INV = SYMS.map(invSym);
  const symKey = (s: SymState): string => `${s.cp}|${s.co}|${s.ep}|${s.eo}|${s.isMirror}`;
  const symKeyMap = new Map(SYMS.map((s, i) => [symKey(s), i]));
  const symInv = new Int8Array(16);
  for (let i = 0; i < 16; i++) symInv[i] = symKeyMap.get(symKey(SYMS_INV[i])) ?? 0;

  // twistConj[t * 16 + s]
  twistConj = new Uint16Array(N_TWIST * 16);
  const tmpC: SymState = {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: new Array<number>(8),
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    isMirror: false,
  };
  for (let t = 0; t < N_TWIST; t++) {
    setTwistArr(tmpC.co, t);
    for (let s = 0; s < 16; s++) {
      const r = mulSym(mulSym(SYMS_INV[s], tmpC), SYMS[s]);
      twistConj[(t << 4) | s] = getTwistArr(r.co);
    }
  }

  // FlipSlice equivalence classes (64,430 classes)
  fsToSym = new Int32Array(N_FS).fill(-1);
  const classRep = new Int32Array(N_FS_SYM);
  const selfSym = new Uint16Array(N_FS_SYM);
  let numClasses = 0;

  const epBuf = new Int8Array(12);
  const eoBuf = new Int8Array(12);
  const repBuf = new Int8Array(12);
  const reoBuf = new Int8Array(12);

  for (let sl = 0; sl < N_SLICE1; sl++) {
    setSliceArr(epBuf, sl);
    for (let fl = 0; fl < N_FLIP; fl++) {
      const fs = (sl << 11) | fl;
      if (fsToSym[fs] !== -1) continue;
      const cid = numClasses++;
      classRep[cid] = fs;
      setFlipArr(eoBuf, fl);
      let mask = 0;
      for (let s = 0; s < 16; s++) {
        const S = SYMS[s];
        const Si = SYMS_INV[s];
        for (let to = 0; to < 12; to++) {
          const mid = S.ep[to];
          const e = epBuf[mid];
          repBuf[to] = Si.ep[e];
          reoBuf[to] = (Si.eo[e] + eoBuf[mid] + S.eo[to]) & 1;
        }
        const nsl = getSliceArr(repBuf);
        const nf = getFlipArr(reoBuf);
        const nfs = (nsl << 11) | nf;
        if (nfs === fs) mask |= 1 << s;
        if (fsToSym[nfs] === -1) fsToSym[nfs] = (cid << 4) | symInv[s];
      }
      selfSym[cid] = mask;
    }
  }

  // Temporary flipSliceMove for BFS
  const flipSliceMove = new Int32Array(N_FS_SYM * 18);
  for (let cid = 0; cid < N_FS_SYM; cid++) {
    const fs = classRep[cid];
    const sb = (fs >>> 11) * 18;
    const fb = (fs & 2047) * 18;
    const dst = cid * 18;
    for (let m = 0; m < 18; m++) {
      flipSliceMove[dst + m] = fsToSym[(sliceMove[sb + m] << 11) | flipMove[fb + m]];
    }
  }

  // 4-bit packed flipSliceTwistPrun (depths 0..8 exact, 9 for >=9)
  const N_PRUN = N_FS_SYM * N_TWIST;
  flipSliceTwistPrun = new Uint8Array((N_PRUN + 1) >>> 1).fill(0x99);
  const prun = flipSliceTwistPrun;
  const q = new Int32Array(1_000_000); // depths 0..7 have 851,311 states
  let head = 0;
  let tail = 0;
  prun[0] = (prun[0] & 0xf0) | 0; // setP(0, 0)
  q[tail++] = 0;

  while (head < tail) {
    const idx = q[head++];
    const d = (idx & 1) ? (prun[idx >>> 1] >>> 4) : (prun[idx >>> 1] & 15);
    const nd = d + 1;
    const t = idx % N_TWIST;
    const c = (idx / N_TWIST) | 0;
    const cb = c * 18;
    const tb = t * 18;
    for (let m = 0; m < 18; m++) {
      const mv = flipSliceMove[cb + m];
      const nc = mv >>> 4;
      const nt = twistConj[(twistMove[tb + m] << 4) | (mv & 15)];
      const nidx = nc * N_TWIST + nt;
      const nb = nidx >>> 1;
      const curV = (nidx & 1) ? (prun[nb] >>> 4) : (prun[nb] & 15);
      if (curV === 9) {
        if (nidx & 1) prun[nb] = (prun[nb] & 0x0f) | (nd << 4);
        else prun[nb] = (prun[nb] & 0xf0) | nd;
        if (nd < 8) q[tail++] = nidx;
        const mask = selfSym[nc];
        if (mask !== 1) {
          const ntb = nt << 4;
          const ncb = nc * N_TWIST;
          for (let s = 1; s < 16; s++) {
            if ((mask >>> s) & 1) {
              const sidx = ncb + twistConj[ntb | s];
              const sb2 = sidx >>> 1;
              const sv = (sidx & 1) ? (prun[sb2] >>> 4) : (prun[sb2] & 15);
              if (sv === 9) {
                if (sidx & 1) prun[sb2] = (prun[sb2] & 0x0f) | (nd << 4);
                else prun[sb2] = (prun[sb2] & 0xf0) | nd;
                if (nd < 8) q[tail++] = sidx;
              }
            }
          }
        }
      }
    }
  }

  // L2-cache pre-filter pruning tables (1 MB each, avoids 70 MB DRAM misses in Phase 1)
  {
    const size = N_TWIST * N_SLICE1;
    sliceTwistPrun = new Uint8Array(size).fill(255);
    sliceTwistPrun[0] = 0;
    const q2 = new Int32Array(size);
    let h2 = 0;
    let t2 = 0;
    q2[t2++] = 0;
    while (h2 < t2) {
      const idx = q2[h2++];
      const nd = sliceTwistPrun[idx] + 1;
      const slice = idx % N_SLICE1;
      const twist = (idx / N_SLICE1) | 0;
      const tb = twist * 18;
      const sb = slice * 18;
      for (let m = 0; m < 18; m++) {
        const nxt = twistMove[tb + m] * N_SLICE1 + sliceMove[sb + m];
        if (sliceTwistPrun[nxt] === 255) {
          sliceTwistPrun[nxt] = nd;
          q2[t2++] = nxt;
        }
      }
    }
  }
  {
    const size = N_FLIP * N_SLICE1;
    sliceFlipPrun = new Uint8Array(size).fill(255);
    sliceFlipPrun[0] = 0;
    const q2 = new Int32Array(size);
    let h2 = 0;
    let t2 = 0;
    q2[t2++] = 0;
    while (h2 < t2) {
      const idx = q2[h2++];
      const nd = sliceFlipPrun[idx] + 1;
      const slice = idx % N_SLICE1;
      const flip = (idx / N_SLICE1) | 0;
      const fb = flip * 18;
      const sb = slice * 18;
      for (let m = 0; m < 18; m++) {
        const nxt = flipMove[fb + m] * N_SLICE1 + sliceMove[sb + m];
        if (sliceFlipPrun[nxt] === 255) {
          sliceFlipPrun[nxt] = nd;
          q2[t2++] = nxt;
        }
      }
    }
  }

  // Phase 2 pruning tables (reuse q, size 1,000,000 > 967,680)
  {
    const size = N_URFtoDLF * N_SLICE2 * N_PARITY;
    sliceURFtoDLFParityPrun = new Uint8Array(size).fill(255);
    sliceURFtoDLFParityPrun[0] = 0;
    head = 0;
    tail = 0;
    q[tail++] = 0;
    while (head < tail) {
      const idx = q[head++];
      const nd = sliceURFtoDLFParityPrun[idx] + 1;
      const parity = idx & 1;
      const cs = idx >>> 1;
      const slice = cs % N_SLICE2;
      const c = (cs / N_SLICE2) | 0;
      const cb = c * 10;
      const sb = slice * 10;
      for (let k = 0; k < 10; k++) {
        const nxt = ((urftodlfMove2[cb + k] * N_SLICE2 + slice2Move[sb + k]) << 1) | (parity ^ MOVES2_PARITY[k]);
        if (sliceURFtoDLFParityPrun[nxt] === 255) {
          sliceURFtoDLFParityPrun[nxt] = nd;
          q[tail++] = nxt;
        }
      }
    }
  }

  {
    const size = N_URtoDF * N_SLICE2 * N_PARITY;
    sliceURtoDFParityPrun = new Uint8Array(size).fill(255);
    sliceURtoDFParityPrun[0] = 0;
    head = 0;
    tail = 0;
    q[tail++] = 0;
    while (head < tail) {
      const idx = q[head++];
      const nd = sliceURtoDFParityPrun[idx] + 1;
      const parity = idx & 1;
      const cs = idx >>> 1;
      const slice = cs % N_SLICE2;
      const c = (cs / N_SLICE2) | 0;
      const cb = c * 10;
      const sb = slice * 10;
      for (let k = 0; k < 10; k++) {
        const nxt = ((urtodfMove2[cb + k] * N_SLICE2 + slice2Move[sb + k]) << 1) | (parity ^ MOVES2_PARITY[k]);
        if (sliceURtoDFParityPrun[nxt] === 255) {
          sliceURtoDFParityPrun[nxt] = nd;
          q[tail++] = nxt;
        }
      }
    }
  }

  tablesReady = true;
}

// ---------------------------------------------------------------- 6-View Search

const AXIS_UNMAP: readonly (readonly number[])[] = [
  [0, 1, 2, 3, 4, 5],
  [2, 0, 1, 5, 3, 4],
  [1, 2, 0, 4, 5, 3],
];

const S_URF3_CUBE = new Cube(S_URF3);
const S_URF3_INV = S_URF3_CUBE.inverse();

function conjugateAxis(cube: Cube, axis: number): Cube {
  if (axis === 0) return cube.clone();
  if (axis === 1) return S_URF3_INV.clone().multiply(cube).multiply(S_URF3_CUBE);
  return S_URF3_CUBE.clone().multiply(cube).multiply(S_URF3_INV);
}

function unmapSolution(moves: number[], axis: number, isInverse: boolean): number[] {
  const fmap = AXIS_UNMAP[axis];
  const n = moves.length;
  const out = new Array<number>(n);
  if (!isInverse) {
    for (let i = 0; i < n; i++) {
      const m = moves[i];
      out[i] = fmap[(m / 3) | 0] * 3 + (m % 3);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const m = moves[n - 1 - i];
      out[i] = fmap[(m / 3) | 0] * 3 + (2 - (m % 3));
    }
  }
  return out;
}

interface ViewState {
  axis: number;
  isInv: boolean;
  flip0: number;
  twist0: number;
  slice0: number;
  frtobr0: number;
  parity0: number;
  urftodlf0: number;
  urtoul0: number;
  ubtodf0: number;
  doneD1: number;
}

interface CubeState {
  id: string;
  cube: Cube;
  views: ViewState[];
  best: number[] | null;
  bestLen: number;
}

function makeView(cube: Cube, axis: number, isInv: boolean): ViewState {
  const frtobr0 = COORD.FRtoBR.get(cube);
  return {
    axis,
    isInv,
    flip0: COORD.flip.get(cube),
    twist0: COORD.twist.get(cube),
    slice0: (frtobr0 / 24) | 0,
    frtobr0,
    parity0: cornerParity(cube),
    urftodlf0: COORD.URFtoDLF.get(cube),
    urtoul0: COORD.URtoUL.get(cube),
    ubtodf0: COORD.UBtoDF.get(cube),
    doneD1: -1,
  };
}

function makeCubeState(id: string, origCube: Cube): CubeState {
  const invCube = origCube.inverse();
  const solved = origCube.isSolved();
  return {
    id,
    cube: origCube,
    views: [
      makeView(origCube, 0, false),
      makeView(invCube, 0, true),
      makeView(conjugateAxis(origCube, 1), 1, false),
      makeView(conjugateAxis(invCube, 1), 1, true),
      makeView(conjugateAxis(origCube, 2), 2, false),
      makeView(conjugateAxis(invCube, 2), 2, true),
    ],
    best: solved ? [] : null,
    bestLen: solved ? 0 : 23,
  };
}

function searchCubePass(state: CubeState, nodesPerView: number, targetLen = 14): void {
  if (state.bestLen <= targetLen || nodesPerView <= 0) return;

  const views = state.views;
  let best = state.best;
  let bestLen = state.bestLen;

  const path = new Int8Array(64);
  const stUrftodlf = new Int32Array(32);
  const stFrtobr = new Int32Array(32);
  const stParity = new Uint8Array(32);
  const stUrtoul = new Int32Array(32);
  const stUbtodf = new Int32Array(32);

  let curView: ViewState = views[0];
  let curLimit = 0;
  let curSpent = 0;
  let stopView = false;
  let validCorner = 0;
  let validEdge = 0;

  const prun = flipSliceTwistPrun;
  const viewSpent = new Int32Array(6);

  function phase2(
    depth: number,
    togo: number,
    urtodf: number,
    urftodlf: number,
    slice2: number,
    parity: number,
    last: number,
  ): boolean {
    if (++curSpent > curLimit) {
      stopView = true;
      return false;
    }
    const next = NEXT2[last];
    const togo1 = togo - 1;
    const cb = urftodlf * 10;
    const eb = urtodf * 10;
    const sb = slice2 * 10;
    if (togo1 === 0) {
      for (let k = 0; k < next.length; k++) {
        const m2 = next[k];
        const ns = slice2Move[sb + m2];
        if (ns !== 0) continue;
        const nc = urftodlfMove2[cb + m2];
        if (nc !== 0) continue;
        const ne = urtodfMove2[eb + m2];
        if (ne !== 0) continue;
        if ((parity ^ MOVES2_PARITY[m2]) !== 0) continue;
        path[depth] = MOVES2[m2];
        return true;
      }
      return false;
    }
    for (let k = 0; k < next.length; k++) {
      const m2 = next[k];
      const np = parity ^ MOVES2_PARITY[m2];
      const ns = slice2Move[sb + m2];
      const nc = urftodlfMove2[cb + m2];
      if (sliceURFtoDLFParityPrun[((nc * N_SLICE2 + ns) << 1) | np] > togo1) continue;
      const ne = urtodfMove2[eb + m2];
      if (sliceURtoDFParityPrun[((ne * N_SLICE2 + ns) << 1) | np] > togo1) continue;
      path[depth] = MOVES2[m2];
      if (phase2(depth + 1, togo1, ne, nc, ns, np, MOVES2_FACE[m2])) return true;
      if (stopView) return false;
    }
    return false;
  }

  function startPhase2(d1: number): void {
    const maxD2 = bestLen - 1 - d1;
    if (maxD2 < 0) return;

    let urftodlf = stUrftodlf[validCorner];
    let frtobr = stFrtobr[validCorner];
    let parity = stParity[validCorner];
    for (let i = validCorner; i < d1; i++) {
      const m = path[i];
      urftodlf = urftodlfMove[urftodlf * 18 + m];
      frtobr = frtobrMove[frtobr * 18 + m];
      parity = PARITY_MOVE[parity * 18 + m];
      stUrftodlf[i + 1] = urftodlf;
      stFrtobr[i + 1] = frtobr;
      stParity[i + 1] = parity;
    }
    validCorner = d1;

    const d2c = sliceURFtoDLFParityPrun[((urftodlf * N_SLICE2 + frtobr) << 1) | parity];
    if (d2c > maxD2) return;

    let urtoul = stUrtoul[validEdge];
    let ubtodf = stUbtodf[validEdge];
    for (let i = validEdge; i < d1; i++) {
      const m = path[i];
      urtoul = urtoulMove[urtoul * 18 + m];
      ubtodf = ubtodfMove[ubtodf * 18 + m];
      stUrtoul[i + 1] = urtoul;
      stUbtodf[i + 1] = ubtodf;
    }
    validEdge = d1;

    const urtodf = mergeTable[urtoul * 336 + ubtodf];
    const d2e = sliceURtoDFParityPrun[((urtodf * N_SLICE2 + frtobr) << 1) | parity];
    const d2min = d2c > d2e ? d2c : d2e;
    if (d2min > maxD2) return;

    if (d2min === 0) {
      best = unmapSolution(Array.from(path.subarray(0, d1)), curView.axis, curView.isInv);
      bestLen = d1;
      return;
    }

    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, urtodf, urftodlf, frtobr, parity, last)) {
        best = unmapSolution(Array.from(path.subarray(0, d1 + d2)), curView.axis, curView.isInv);
        bestLen = d1 + d2;
        return;
      }
      if (stopView) return;
    }
  }

  function phase1(depth: number, togo: number, flip: number, twist: number, slice: number, last: number): void {
    if (++curSpent > curLimit) {
      stopView = true;
      return;
    }
    const togo1 = togo - 1;
    const fb = flip * 18;
    const tb = twist * 18;
    const sb = slice * 18;

    if (togo1 === 0) {
      const next = NEXT1_LAST[last];
      for (let k = 0; k < next.length; k++) {
        const m = next[k];
        if (sliceMove[sb + m] !== 0) continue;
        if (twistMove[tb + m] !== 0) continue;
        if (flipMove[fb + m] !== 0) continue;
        path[depth] = m;
        if (validCorner > depth) validCorner = depth;
        if (validEdge > depth) validEdge = depth;
        startPhase2(depth + 1);
        if (stopView || bestLen <= targetLen) return;
      }
      return;
    }

    const next = NEXT1[last];
    if (togo1 <= 6) {
      for (let k = 0; k < next.length; k++) {
        const m = next[k];
        const ns = sliceMove[sb + m];
        const nt = twistMove[tb + m];
        if (sliceTwistPrun[nt * N_SLICE1 + ns] > togo1) continue;
        const nf = flipMove[fb + m];
        if (sliceFlipPrun[nf * N_SLICE1 + ns] > togo1) continue;
        const fs = fsToSym[(ns << 11) | nf];
        const pidx = (fs >>> 4) * N_TWIST + twistConj[(nt << 4) | (fs & 15)];
        const h = (pidx & 1) ? (prun[pidx >>> 1] >>> 4) : (prun[pidx >>> 1] & 15);
        if (h > togo1) continue;
        path[depth] = m;
        if (validCorner > depth) validCorner = depth;
        if (validEdge > depth) validEdge = depth;
        phase1(depth + 1, togo1, nf, nt, ns, (m / 3) | 0);
        if (stopView || bestLen <= targetLen) return;
      }
    } else if (togo1 <= 8) {
      for (let k = 0; k < next.length; k++) {
        const m = next[k];
        const ns = sliceMove[sb + m];
        const nf = flipMove[fb + m];
        const nt = twistMove[tb + m];
        const fs = fsToSym[(ns << 11) | nf];
        const pidx = (fs >>> 4) * N_TWIST + twistConj[(nt << 4) | (fs & 15)];
        const h = (pidx & 1) ? (prun[pidx >>> 1] >>> 4) : (prun[pidx >>> 1] & 15);
        if (h > togo1) continue;
        path[depth] = m;
        if (validCorner > depth) validCorner = depth;
        if (validEdge > depth) validEdge = depth;
        phase1(depth + 1, togo1, nf, nt, ns, (m / 3) | 0);
        if (stopView || bestLen <= targetLen) return;
      }
    } else {
      for (let k = 0; k < next.length; k++) {
        const m = next[k];
        const ns = sliceMove[sb + m];
        const nf = flipMove[fb + m];
        const nt = twistMove[tb + m];
        path[depth] = m;
        if (validCorner > depth) validCorner = depth;
        if (validEdge > depth) validEdge = depth;
        phase1(depth + 1, togo1, nf, nt, ns, (m / 3) | 0);
        if (stopView || bestLen <= targetLen) return;
      }
    }
  }

  let minD1 = 23;
  for (let v = 0; v < 6; v++) if (views[v].doneD1 + 1 < minD1) minD1 = views[v].doneD1 + 1;

  for (let d1 = minD1; d1 < bestLen && bestLen > targetLen; d1++) {
    let anyActive = false;
    for (let v = 0; v < 6 && bestLen > targetLen; v++) {
      const view = views[v];
      if (d1 <= view.doneD1) continue;
      if (viewSpent[v] >= nodesPerView) continue;
      if (d1 >= bestLen) break;

      const fs0 = fsToSym[(view.slice0 << 11) | view.flip0];
      const pidx0 = (fs0 >>> 4) * N_TWIST + twistConj[(view.twist0 << 4) | (fs0 & 15)];
      const h0 = (pidx0 & 1) ? (prun[pidx0 >>> 1] >>> 4) : (prun[pidx0 >>> 1] & 15);
      if (h0 > d1) {
        view.doneD1 = d1;
        anyActive = true;
        continue;
      }

      anyActive = true;
      curView = view;
      curLimit = nodesPerView;
      curSpent = viewSpent[v];
      stopView = false;

      stUrftodlf[0] = view.urftodlf0;
      stFrtobr[0] = view.frtobr0;
      stParity[0] = view.parity0;
      stUrtoul[0] = view.urtoul0;
      stUbtodf[0] = view.ubtodf0;
      validCorner = 0;
      validEdge = 0;

      if (d1 === 0) {
        startPhase2(0);
      } else {
        phase1(0, d1, view.flip0, view.twist0, view.slice0, 6);
      }
      viewSpent[v] = curSpent;
      if (!stopView) view.doneD1 = d1;
    }
    if (!anyActive) break;
  }

  state.best = best;
  state.bestLen = bestLen;
}

function ensureSolved(state: CubeState): void {
  if (state.best !== null) return;
  // Guaranteed fallback: extend view 0 until first solution <= 22
  searchCubePass(state, Number.MAX_SAFE_INTEGER, 22);
}

// ---------------------------------------------------------------- Entrypoint

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const PASS1_NODES_PER_VIEW = 150_000;
const EXTRA_PASS_BUDGETS = [20_000_000, 24_000_000];

initTables();

const ids = process.argv.length > 2 ? process.argv.slice(2) : readdirSync(I).sort();
const states: CubeState[] = ids.map((id) => {
  const cube = Cube.fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
  return makeCubeState(id, cube);
});

// Pass 1: uniform initial search across all cubes
for (const st of states) {
  searchCubePass(st, PASS1_NODES_PER_VIEW, 14);
}

// Passes 2 & 3: concentrate remaining budget on cubes with the longest current solutions
for (const passBudget of EXTRA_PASS_BUDGETS) {
  const weights = states.map((st) => {
    if (st.bestLen <= 15) return 0;
    if (st.bestLen === 16) return 1;
    if (st.bestLen === 17) return 3;
    if (st.bestLen === 18) return 8;
    return 14;
  });
  const totalWeight = weights.reduce((a, b) => a + b, 0);
  if (totalWeight === 0) break;
  for (let i = 0; i < states.length; i++) {
    if (weights[i] === 0) continue;
    const nodesPerView = Math.floor((passBudget * (weights[i] / totalWeight)) / 6);
    searchCubePass(states[i], nodesPerView, 14);
  }
}

for (const st of states) {
  ensureSolved(st);
  mkdirSync(join(O, st.id), { recursive: true });
  writeFileSync(join(O, st.id, 'solution.txt'), (st.best ?? []).map(moveName).join(' ') + '\n');
}
