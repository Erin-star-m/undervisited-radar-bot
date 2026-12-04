// Undervisited Radar: rank the next Roblox breakout (make.fun program/v1).
// One snapshot in, one ranked shortlist out. Deterministic, stdlib only.
//
// Model: L2-regularized logistic regression fitted on the 12 public practice
// snapshots (68 breakouts among 2,325 eligible games). Features are per-game
// time-series shape, staying power and feasibility; a snapshot-level drift
// gate decides whether the week is a no-breakout week (empty list is the
// only passing answer there). See README.md for the design notes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Fitted weights (standardized logistic regression, lambda=2.0).
// Feature order: log r3, slope_act, slope_act^2, favr*10, sess/10,
// log days_since_release, act/10, spike, launch, log cover,
// log last_ratio, cv, log last2, sess_clipped/10.
const W = [0.551420, 0.641178, 0.082715, 0.277826, 0.067097, -0.092391, 0.225109, -0.797980, 0.021994, 0.510878, 0.414000, -0.268588, 0.343135, 0.225722];
const B = -4.416104;
const MU = [4.712229, 0.017618, 0.006842, 0.524672, 1.389871, 3.572775, 1.193161, 0.095484, 0.143656, -1.061428, 0.103397, 0.473953, 0.154918, 1.371815];
const SD = [1.546112, 0.080817, 0.013589, 0.298470, 0.774814, 1.581743, 0.402776, 0.293882, 0.350740, 1.621902, 0.602565, 0.528077, 0.980956, 0.725248];

const GATE_DRIFT = 1.07; // below this, the week looks like a no-breakout week: answer []
const PICK_P = 0.235; // include a pick only when its breakout probability is at least this.
// Measured on the 12 practice snapshots (kit checker, exact DCG) and confirmed
// by leave-one-snapshot-out refits: 0.235 beats 0.20 (mean breakout-case score
// 0.650 vs 0.590 in-sample, 0.594 vs 0.550 out-of-sample) by dropping marginal
// picks that are wrong more often than right; 0.25+ starts dropping real
// breakouts (p03, p06). All 12 practice cases still pass at 0.235 (92/100).
const AGE_CUTOFF = 60; // no practice breakout was older than 59 days (68 breakouts,
// max age 59); the 60-70 band holds 58 eligible games in practice and none
// of them reaches even p=0.20, so it contributes only false-positive risk.
// Tightened from 70 after measuring: identical practice scores (92/100),
// strictly less room for an old-game false pick on unseen weeks.
const MAX_PICKS = 10;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function median(a: number[]): number {
  const s = [...a].sort((x, y) => x - y);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function pstdev(a: number[]): number {
  const n = a.length;
  if (n === 0) return 0;
  const m = a.reduce((x, y) => x + y, 0) / n;
  return Math.sqrt(a.reduce((x, y) => x + (y - m) * (y - m), 0) / n);
}

function mean(a: number[]): number {
  return a.length === 0 ? 0 : a.reduce((x, y) => x + y, 0) / a.length;
}

// Least-squares slope of y against 0..n-1.
function slopeOf(ys: number[]): number {
  const n = ys.length;
  if (n < 2) return 0;
  const mx = (n - 1) / 2;
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}

function features(g: Game): number[] {
  const d = g.daily_visits;
  const nz = d.filter((x) => x > 0);
  const act = nz.length;
  const last3 = d.slice(-3);
  const last7 = d.slice(-7);
  const r3 = mean(last3);
  const r7 = mean(last7);
  const med7 = median(last7);
  // Log-linear slope over the active days only (zeros would fake a steep ramp).
  const ys = nz.map((x) => Math.log(x + 1));
  const slAct = ys.length >= 3 ? slopeOf(ys) : 0;
  const slc = Math.max(-0.1, Math.min(0.5, slAct));
  // A one-day spike that fades: huge max day against a low 7-day median.
  const spike = act > 5 && Math.max(...d) > 4 * Math.max(med7, 1) ? 1 : 0;
  const launch = act <= 5 ? 1 : 0;
  const need = 100000 - g.visits;
  const cover = Math.log(Math.max((r3 * 300) / Math.max(need, 1), 1e-3));
  const lastRatio = Math.log(Math.max(d[d.length - 1] / Math.max(r7, 1), 0.01));
  const cv = r7 > 0 ? pstdev(last7) / r7 : 0;
  const last2 = d.length >= 2 ? Math.log(Math.max(d[d.length - 1], 1) / Math.max(d[d.length - 2], 1)) : 0;
  const sessC = Math.min(g.avg_session_min, 30) / 10;
  return [
    Math.log(r3 + 1),
    slc,
    slc * slc,
    (g.favorites / Math.max(g.visits, 1)) * 10,
    g.avg_session_min / 10,
    Math.log(g.days_since_release),
    act / 10,
    spike,
    launch,
    cover,
    lastRatio,
    cv,
    last2,
    sessC,
  ];
}

function breakoutP(g: Game): number {
  const x = features(g);
  let z = B;
  for (let i = 0; i < W.length; i++) z += W[i] * ((x[i] - MU[i]) / SD[i]);
  const zc = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-zc));
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const files = readdirSync(inputDir).filter((f) => f.endsWith('.in')).sort();
  if (files.length === 0) return;
  const inFile = files[0];
  const id = inFile.slice(0, -3);
  const snap = JSON.parse(readFileSync(join(inputDir, inFile), 'utf8') as string);
  const games: Game[] = Array.isArray(snap.games) ? snap.games : [];

  // Snapshot-level drift: total platform daily visits, second half vs first half.
  // Viral weeks drift up, quiet weeks drift down, no-breakout weeks weakest.
  const n = games.length > 0 ? games[0].daily_visits.length : 0;
  const h = Math.floor(n / 2);
  let first = 0;
  let second = 0;
  for (const g of games) {
    const d = g.daily_visits;
    for (let i = 0; i < d.length; i++) {
      if (i < h) first += d[i];
      else second += d[i];
    }
  }
  const drift = second / Math.max(first, 1);

  let ranked: string[] = [];
  if (drift >= GATE_DRIFT) {
    const scored = games
      .filter((g) => g.visits < 25000 && g.days_since_release <= AGE_CUTOFF)
      .map((g) => ({ id: String(g.id), p: breakoutP(g) }))
      .filter((s) => s.p >= PICK_P)
      .sort((a, b) => (b.p - a.p !== 0 ? b.p - a.p : a.id < b.id ? -1 : 1))
      .slice(0, MAX_PICKS);
    ranked = scored.map((s) => s.id);
  }

  mkdirSync(outputDir, { recursive: true });
  writeFileSync(join(outputDir, `${id}.out`), `${JSON.stringify({ ranked })}\n`, 'utf8');
}

main();
