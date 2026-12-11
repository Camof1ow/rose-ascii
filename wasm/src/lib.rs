//! The bridal bouquet of `3d.html`, ported to Rust for WebAssembly.
//!
//! Rust builds the bouquet as 3D points, projects and lights them into a grid of cells, and picks a
//! letter and a colour for each cell. The page only paints the cells, handles input and adds the
//! background specks. Floating-point steps follow the JS version operation by operation (same seeded
//! random numbers, `Math.round` and `Math.hypot` semantics), so both produce the same frame.

use std::cell::RefCell;
use std::f64::consts::PI;

const TAU: f64 = PI * 2.0;
type V3 = [f64; 3];

// ---------- palettes ----------
// Indices into the page's colour list. Order and lengths match the page's `pal(...)` calls.
const P_IVORY: i8 = 0;
const P_BLUSH: i8 = 1;
const P_CHAMP: i8 = 2;
const P_BURG: i8 = 3;
const P_FOLIAGE: i8 = 4;
const P_EUC: i8 = 5;
const P_SATIN: i8 = 6;
const P_PEARL: i8 = 7;
const P_BREATH: i8 = 8;
const P_STEM: i8 = 9;
const PAL_LEN: [usize; 11] = [7, 7, 7, 7, 5, 6, 6, 3, 3, 5, 3];
const PAL_OFFSET: [usize; 11] = [0, 7, 14, 21, 28, 33, 39, 45, 48, 51, 56];
const ROSE_PALS: [i8; 4] = [P_IVORY, P_BLUSH, P_CHAMP, P_BURG];
const RAMP: &[u8] = b" .:-=+*#%@";

fn is_point_pal(p: i8) -> bool {
    p == P_PEARL || p == P_BREATH
}

fn color_of(p: i8, s: f64) -> i16 {
    let len = PAL_LEN[p as usize];
    let i = (s * len as f64).floor().min(len as f64 - 1.0).max(0.0) as usize;
    (PAL_OFFSET[p as usize] + i) as i16
}

// ---------- helpers (JS semantics) ----------
fn clamp01(v: f64) -> f64 {
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

fn ease(v: f64) -> f64 {
    let v = clamp01(v);
    v * v * (3.0 - 2.0 * v)
}

/// `Math.round`: ties go towards +infinity.
fn js_round(x: f64) -> f64 {
    let f = x.floor();
    if x - f >= 0.5 {
        f + 1.0
    } else {
        f
    }
}

/// V8's `Math.hypot` for three arguments: scale by the largest, then a compensated sum.
fn hypot3(a: f64, b: f64, c: f64) -> f64 {
    let mut vals = [0.0f64; 3];
    let mut max = 0.0f64;
    let mut nan = false;
    for (slot, v) in vals.iter_mut().zip([a, b, c]) {
        if v.is_nan() {
            nan = true;
        } else {
            *slot = v.abs();
            if *slot > max {
                max = *slot;
            }
        }
    }
    if max == f64::INFINITY {
        return f64::INFINITY;
    }
    if nan {
        return f64::NAN;
    }
    if max == 0.0 {
        return 0.0;
    }
    let (mut sum, mut comp) = (0.0f64, 0.0f64);
    for v in vals {
        let n = v / max;
        let summand = n * n - comp;
        let pre = sum + summand;
        comp = (pre - sum) - summand;
        sum = pre;
    }
    sum.sqrt() * max
}

fn norm(v: V3) -> V3 {
    let mut l = hypot3(v[0], v[1], v[2]);
    if l == 0.0 || l.is_nan() {
        l = 1.0;
    }
    [v[0] / l, v[1] / l, v[2] / l]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn add(a: V3, b: V3, s: f64) -> V3 {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

fn on_sphere(tilt: f64, around: f64) -> V3 {
    [tilt.sin() * around.sin(), tilt.cos(), tilt.sin() * around.cos()]
}

/// Columns X, Y, Z of a frame whose Y axis points along d.
fn frame_along(d: V3) -> [V3; 3] {
    let d = norm(d);
    let x = norm(cross(d, if d[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] }));
    [x, d, cross(x, d)]
}

fn bezier(a: V3, b: V3, c: V3, s: f64) -> V3 {
    let m = 1.0 - s;
    let f = |j: usize| m * m * a[j] + 2.0 * m * s * b[j] + s * s * c[j];
    [f(0), f(1), f(2)]
}

/// The page's fixed-seed generator, so the bouquet is the same in both versions.
struct Rng(f64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = (self.0 * 16807.0) % 2147483647.0;
        self.0 / 2147483647.0
    }
}

// ---------- geometry ----------
/// Points with normals. a: shading baked into the shape; q: reveal parameter (drawn when q <= limit).
#[derive(Default)]
struct Geo {
    p: Vec<f32>,
    n: Vec<f32>,
    a: Vec<f32>,
    q: Vec<f32>,
}

impl Geo {
    /// Sample f(u, v) on an nu x nv grid (u 0..1, v -1..1); normals from neighbouring samples.
    fn grid(
        &mut self,
        nu: usize,
        nv: usize,
        f: impl Fn(f64, f64) -> V3,
        a: impl Fn(f64, f64) -> f64,
        q: impl Fn(f64, f64) -> f64,
    ) -> &mut Self {
        let uv = |i: usize, j: usize| {
            let u = i as f64 / (nu - 1) as f64;
            let v = if nv > 1 { -1.0 + 2.0 * j as f64 / (nv - 1) as f64 } else { 0.0 };
            (u, v)
        };
        let mut pts = Vec::with_capacity(nu * nv);
        for i in 0..nu {
            for j in 0..nv {
                let (u, v) = uv(i, j);
                pts.push(f(u, v));
            }
        }
        let at = |ii: isize, jj: isize| {
            let ii = ii.clamp(0, nu as isize - 1) as usize;
            let jj = jj.clamp(0, nv as isize - 1) as usize;
            pts[ii * nv + jj]
        };
        for i in 0..nu {
            for j in 0..nv {
                let (ii, jj) = (i as isize, j as isize);
                let du = add(at(ii + 1, jj), at(ii - 1, jj), -1.0);
                let dv = add(at(ii, jj + 1), at(ii, jj - 1), -1.0);
                let (u, v) = uv(i, j);
                let p = pts[i * nv + j];
                let n = norm(cross(du, dv));
                self.p.extend(p.map(|x| x as f32));
                self.n.extend(n.map(|x| x as f32));
                self.a.push(a(u, v) as f32);
                self.q.push(q(u, v) as f32);
            }
        }
        self
    }

    fn point(&mut self, p: V3, n: V3, a: f64, q: f64) {
        self.p.extend(p.map(|x| x as f32));
        self.n.extend(n.map(|x| x as f32));
        self.a.push(a as f32);
        self.q.push(q as f32);
    }

    fn count(&self) -> usize {
        self.a.len()
    }
}

fn konst(c: f64) -> impl Fn(f64, f64) -> f64 {
    move |_, _| c
}

const GOLDEN: f64 = 2.39996;

/// A rose, base at the origin, opening along +y; `step` is the opening 0..=30 (bud .. full bloom).
/// Petals are curved sheets set round the axis at the golden angle. style 0: cupped garden rose,
/// many short petals; style 1: classic rose, fewer petals with tips that roll outward.
fn rose_geo(step: usize, style: usize) -> Geo {
    let o = step as f64 / 30.0;
    let mut geo = Geo::default();
    let classic = style == 1;
    let petals = if classic { 11 } else { 17 };
    let lean_max = if classic { 1.05 } else { 0.8 };
    let curl_max = if classic { 1.3 } else { 0.45 };
    for j in 0..petals {
        let layer = j as f64 / (petals - 1) as f64;
        let phi = j as f64 * GOLDEN;
        let l = (0.07 + 0.12 * layer) * (0.78 + 0.22 * o);
        let span = PI * if classic { 1.25 - 0.55 * layer } else { 1.05 - 0.45 * layer };
        let r0 = 0.006 + 0.024 * layer * (0.4 + 0.6 * o);
        let lean = 0.05 + (0.1 + lean_max * layer.powf(1.2)) * o;
        let curl = (0.2 + curl_max * layer) * o;
        geo.grid(
            13,
            15,
            |u, v| {
                let tilt = lean + curl * u * u / 2.0;
                let rad = r0 + l * u * tilt.sin() + v * v * u * 0.012 * o;
                let half = span / 2.0 * (0.5 + 0.5 * (PI * 1f64.min(0.15 + u)).sin());
                let ang = phi + v * half;
                [rad * ang.cos(), l * u * tilt.cos() - v * v * u * 0.008, rad * ang.sin()]
            },
            |u, _| (0.5 + 0.5 * layer) * (0.8 + 0.2 * u),
            konst(0.0),
        );
    }
    geo
}

/// Five green sepals under each flower and the round hip the petals sit in; `step` 0..=10.
fn sepal_geo(step: usize) -> Geo {
    let o = step as f64 / 10.0;
    let mut geo = Geo::default();
    for k in 0..5 {
        let phi = k as f64 * TAU / 5.0 + 0.4;
        let bend = 0.45 + 1.5 * o;
        geo.grid(
            10,
            5,
            |u, v| {
                let len = 0.11 * u;
                let w = 0.22 * (PI * 1f64.min(0.1 + u * 0.9)).sin() * (1.0 - 0.5 * u);
                let rad = 0.012 + len * bend.sin();
                let ang = phi + v * w;
                [rad * ang.cos(), 0.01 + len * bend.cos(), rad * ang.sin()]
            },
            konst(0.85),
            konst(0.0),
        );
    }
    geo.grid(
        8,
        10,
        |u, v| {
            let th = PI * (0.5 + 0.5 * u);
            let ph = v * PI;
            [0.028 * th.sin() * ph.cos(), 0.012 + 0.03 * th.cos(), 0.028 * th.sin() * ph.sin()]
        },
        konst(0.8),
        konst(0.0),
    );
    geo
}

/// A round eucalyptus leaf whose stalk end sits at `root` (on its sprig), pointing along `out`.
fn euc_leaf(geo: &mut Geo, root: V3, out: V3, len: f64, twist: f64, q: f64) {
    let o = norm(out);
    let s = norm(cross(o, [0.0, 1.0, 0.0]));
    let u_ax = cross(s, o);
    let w = len * 0.42;
    geo.grid(
        9,
        7,
        |u, v| {
            let half = w * 0f64.max((PI * u).sin()).sqrt();
            let side = v * half;
            let lift = -u * u * 0.03;
            let sx = s[0] * twist.cos() + u_ax[0] * twist.sin();
            let sy = s[1] * twist.cos() + u_ax[1] * twist.sin();
            let sz = s[2] * twist.cos() + u_ax[2] * twist.sin();
            [
                root[0] + o[0] * u * len + sx * side + u_ax[0] * lift,
                root[1] + o[1] * u * len + sy * side + u_ax[1] * lift,
                root[2] + o[2] * u * len + sz * side + u_ax[2] * lift,
            ]
        },
        |_, v| 0.75 + 0.25 * (1.0 - v.abs()),
        konst(q),
    );
}

// ---------- the bouquet ----------
const DOME: V3 = [0.0, -0.1, 0.0];
const DOME_R: f64 = 0.6;
const RINGS: [(f64, usize); 4] = [(0.0, 1), (0.44, 6), (0.88, 12), (1.3, 16)];
const COLOUR_CYCLE: [usize; 14] = [0, 1, 2, 0, 3, 2, 1, 0, 2, 1, 3, 0, 2, 1];
const HANDLE_TOP: f64 = -0.42;
const HANDLE_BOTTOM: f64 = -1.05;
const HANDLE_R: f64 = 0.1;
const IDENT: [V3; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const ORIGIN: V3 = [0.0, 0.0, 0.0];
const EDGE_GAP: f64 = 0.03;

#[derive(Clone)]
struct Rose {
    dir: V3,
    ring: f64,
    base: V3,
    frame: [V3; 3],
    pal: i8,
    style: usize,
    size: f64,
    delay: f64,
    open_max: f64,
}

struct Scene {
    roses: Vec<Rose>,
    euc: Geo,
    breath: Geo,
    handle: Geo,
    pearls: Geo,
    stems: Geo,
    rose_stems: Geo,
    bow: Geo,
    rose_cache: Vec<Option<Geo>>,
    sepal_cache: Vec<Option<Geo>>,
    // camera and lights
    eye: V3,
    fwd: V3,
    right: V3,
    up: V3,
    view: V3,
    key: V3,
    half: V3,
    back: V3,
}

impl Scene {
    fn new() -> Self {
        let mut rng = Rng(7.0);

        // one rose on top, rings of 6, 12 and 16 round it, each facing out of the dome
        let mut roses: Vec<Rose> = Vec::new();
        for (ring, &(tilt, count)) in RINGS.iter().enumerate() {
            for i in 0..count {
                let around = (i as f64 + (ring % 2) as f64 * 0.5) / count as f64 * TAU + ring as f64 * 0.3;
                let t_jit = (rng.next() - 0.5) * 0.12;
                let a_jit = (rng.next() - 0.5) * 0.12;
                let dir = on_sphere(tilt + t_jit, around + a_jit);
                let c = COLOUR_CYCLE[(roses.len() * 5 + ring) % COLOUR_CYCLE.len()];
                // heads sit at different depths, so the dome is layered rather than one smooth shell
                let base = add(DOME, dir, DOME_R - 0.09 + 0.15 * rng.next());
                let size = (if c == 3 { 0.76 } else { 0.8 }) * (0.8 + 0.38 * rng.next());
                let delay = rng.next();
                let open_max = if rng.next() < 0.12 { 0.5 } else { 1.0 };
                roses.push(Rose {
                    dir,
                    ring: ring as f64,
                    base,
                    frame: frame_along(dir),
                    pal: ROSE_PALS[c],
                    style: if c == 3 { 1 } else { 0 },
                    size,
                    delay,
                    open_max,
                });
            }
        }
        // buds on their own stems, poking out a little above the open roses
        for i in 0..9 {
            let tilt = 0.25 + rng.next() * 1.0;
            let around = rng.next() * TAU;
            let dir = on_sphere(tilt, around);
            let c = COLOUR_CYCLE[(i * 3 + 1) % COLOUR_CYCLE.len()];
            let base = add(DOME, dir, DOME_R + 0.05 + 0.08 * rng.next());
            let size = 0.58 + 0.14 * rng.next();
            let delay = rng.next();
            let open_max = 0.12 + 0.22 * rng.next();
            roses.push(Rose {
                dir,
                ring: js_round(tilt / 0.44),
                base,
                frame: frame_along(dir),
                pal: ROSE_PALS[c],
                style: 1,
                size,
                delay,
                open_max,
            });
        }

        // baby's breath: little white florets over the dome
        let mut breath = Geo::default();
        for _ in 0..170 {
            let tilt = (1.0 - rng.next() * 1.05).acos();
            let d = on_sphere(tilt, rng.next() * TAU);
            for _ in 0..3 {
                let j = [(rng.next() - 0.5) * 0.04, (rng.next() - 0.5) * 0.04, (rng.next() - 0.5) * 0.04];
                let p = add(add(DOME, d, DOME_R + 0.05 + rng.next() * 0.04), j, 1.0);
                let a = 0.8 + 0.2 * rng.next();
                let q = rng.next();
                breath.point(p, d, a, q);
            }
        }

        // handle: stems bound in satin ribbon, a column of pearls down the front
        let mut handle = Geo::default();
        handle.grid(
            40,
            48,
            |u, v| {
                let y = HANDLE_TOP + (HANDLE_BOTTOM - HANDLE_TOP) * u;
                let r = HANDLE_R * (1.0 - 0.12 * u);
                let a = v * PI;
                [r * a.sin(), y, r * a.cos()]
            },
            |u, v| 0.82 + 0.18 * ((u * 9.0 + v * 0.5) * TAU).cos(),
            |u, _| 1.0 - u,
        );
        let mut pearls = Geo::default();
        for i in 0..7 {
            let y = HANDLE_TOP - 0.06 - i as f64 * 0.075;
            let r = HANDLE_R * (1.0 - 0.12 * (HANDLE_TOP - y) / (HANDLE_TOP - HANDLE_BOTTOM)) + 0.012;
            pearls.grid(
                5,
                6,
                |u, v| {
                    let th = u * PI;
                    let ph = v * PI;
                    [0.012 * th.sin() * ph.cos(), y + 0.012 * th.cos(), r + 0.012 * th.sin() * ph.sin()]
                },
                konst(1.0),
                konst(1.0 - (y - HANDLE_BOTTOM) / (HANDLE_TOP - HANDLE_BOTTOM)),
            );
        }
        // the cut stems below the ribbon
        let mut stems = Geo::default();
        for _ in 0..26 {
            let a = rng.next() * TAU;
            let r = rng.next().sqrt() * 0.075;
            let (x, z) = (r * a.sin(), r * a.cos());
            let lean = (rng.next() - 0.5) * 0.03;
            let thick = 0.009 * (0.7 + 0.6 * rng.next());
            stems.grid(
                16,
                5,
                |u, v| {
                    let y = HANDLE_BOTTOM + 0.02 - u * 0.36;
                    let ang = v * PI;
                    [x + lean * u + thick * ang.sin(), y, z + thick * ang.cos()]
                },
                konst(0.9),
                |u, _| 1.0 - u * 0.1,
            );
        }
        // every rose on its own stem, fanning out from where the ribbon ties the bunch
        let mut rose_stems = Geo::default();
        for (i, r) in roses.iter().enumerate() {
            let thick = 0.011 * (0.7 + 0.6 * rng.next());
            let fi = i as f64;
            let a = [0.035 * (fi * 2.4).cos(), HANDLE_TOP + 0.02, 0.035 * (fi * 2.4).sin()];
            let c = add(r.base, r.dir, -0.01);
            let b = [c[0] * 0.3, a[1] + (c[1] - a[1]) * 0.6, c[2] * 0.3];
            rose_stems.grid(
                34,
                5,
                |u, v| {
                    let p = bezier(a, b, c, u);
                    let t = norm(add(bezier(a, b, c, 1f64.min(u + 0.01)), bezier(a, b, c, 0f64.max(u - 0.01)), -1.0));
                    let side = frame_along(t);
                    let ang = v * PI;
                    let rad = thick * (1.15 - 0.3 * u);
                    add(add(p, side[0], rad * ang.cos()), side[2], rad * ang.sin())
                },
                konst(0.9),
                |u, _| u,
            );
        }

        // eucalyptus: thin sprigs from the tie, each with round leaves in pairs along it and one at the tip
        let mut euc = Geo::default();
        for i in 0..10 {
            let around = i as f64 / 10.0 * TAU + rng.next() * 0.3;
            let tilt = 1.55 + rng.next() * 0.3;
            let a = [0.03 * around.cos(), HANDLE_TOP + 0.03, 0.03 * around.sin()];
            let c = add(DOME, on_sphere(tilt, around), DOME_R + 0.1 + rng.next() * 0.08);
            let b = [c[0] * 0.35, a[1] + (c[1] - a[1]) * 0.7, c[2] * 0.35];
            euc.grid(
                24,
                4,
                |u, v| {
                    let p = bezier(a, b, c, u);
                    let t = norm(add(bezier(a, b, c, 1f64.min(u + 0.01)), bezier(a, b, c, 0f64.max(u - 0.01)), -1.0));
                    let side = frame_along(t);
                    let ang = v * PI;
                    add(add(p, side[0], 0.006 * ang.cos()), side[2], 0.006 * ang.sin())
                },
                konst(0.8),
                |u, _| u,
            );
            for (s, sgn) in [(0.5, 1.0), (0.5, -1.0), (0.75, 1.0), (0.75, -1.0)] {
                let p = bezier(a, b, c, s);
                let t = norm(add(bezier(a, b, c, s + 0.01), bezier(a, b, c, s - 0.01), -1.0));
                let perp = norm(cross(t, [0.0, 1.0, 0.0]));
                let radial = norm([p[0], 0.0, p[2]]);
                let len = 0.08 + rng.next() * 0.04;
                let twist = (rng.next() - 0.5) * 0.8;
                let out = [perp[0] * sgn + radial[0] * 0.6, -0.3, perp[2] * sgn + radial[2] * 0.6];
                euc_leaf(&mut euc, p, out, len, twist, s);
            }
            let tip = norm(add(c, bezier(a, b, c, 0.99), -1.0));
            let len = 0.07 + rng.next() * 0.03;
            let twist = (rng.next() - 0.5) * 0.8;
            euc_leaf(&mut euc, c, tip, len, twist, 1.0);
        }

        // the bow at the top of the handle: two loops, a knot and two long tails
        let bc: V3 = [0.0, HANDLE_TOP - 0.04, HANDLE_R + 0.04];
        let mut bow = Geo::default();
        for sgn in [-1.0f64, 1.0] {
            bow.grid(
                36,
                6,
                |u, v| {
                    let a = u * TAU;
                    let x = sgn * 0.19 * (1.0 - a.cos()) / 2.0 * 1.4;
                    let y = 0.085 * a.sin() * (0.6 + 0.4 * (1.0 - a.cos()) / 2.0);
                    [bc[0] + x, bc[1] + y + 0.025 * (1.0 - a.cos()) / 2.0, bc[2] + v * 0.045 - 0.02 * (1.0 - a.cos()) / 2.0]
                },
                |u, _| 0.85 + 0.15 * (u * TAU).cos(),
                konst(0.98),
            );
            bow.grid(
                40,
                6,
                |u, v| {
                    let th = sgn * 0.35 + u * 1.3 * sgn; // the tail twists as it falls
                    let px = bc[0] + sgn * (0.02 + 0.22 * u.powf(0.8));
                    let py = bc[1] - 0.02 - 0.85 * u;
                    let pz = bc[2] + 0.02 - 0.05 * u;
                    [px + v * 0.042 * th.cos(), py, pz + v * 0.042 * th.sin()]
                },
                konst(0.9),
                |u, _| u,
            );
        }
        bow.grid(
            8,
            8,
            |u, v| {
                let th = u * PI;
                let ph = v * PI;
                [bc[0] + 0.03 * th.sin() * ph.cos(), bc[1] + 0.025 * th.cos(), bc[2] + 0.015 + 0.02 * th.sin() * ph.sin()]
            },
            konst(1.0),
            konst(0.98),
        );

        let eye: V3 = [0.0, 0.35, 4.6];
        let target: V3 = [0.0, -0.42, 0.0];
        let fwd = norm(add(target, eye, -1.0));
        let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        let view = [-fwd[0], -fwd[1], -fwd[2]];
        let key = norm([-0.6, 0.7, 0.55]);
        let half = norm(add(key, view, 1.0));
        let back = norm([0.5, 0.3, -0.8]); // a thin warm rim light from behind

        Scene {
            roses,
            euc,
            breath,
            handle,
            pearls,
            stems,
            rose_stems,
            bow,
            rose_cache: (0..62).map(|_| None).collect(),
            sepal_cache: (0..11).map(|_| None).collect(),
            eye,
            fwd,
            right,
            up,
            view,
            key,
            half,
            back,
        }
    }

    fn ensure_rose(&mut self, open: f64, style: usize) -> usize {
        let step = js_round(open * 30.0) as usize;
        let idx = style * 31 + step;
        if self.rose_cache[idx].is_none() {
            self.rose_cache[idx] = Some(rose_geo(step, style));
        }
        idx
    }

    fn ensure_sepal(&mut self, open: f64) -> usize {
        let step = js_round(open * 10.0) as usize;
        if self.sepal_cache[step].is_none() {
            self.sepal_cache[step] = Some(sepal_geo(step));
        }
        step
    }
}

// ---------- the cell grid ----------
struct Grid {
    cols: usize,
    rows: usize,
    w: f64,
    h: f64,
    cw: f64,
    ch: f64,
    foc0: f64,
    depth: Vec<f32>,
    shade: Vec<f32>,
    pal: Vec<i8>,
    id: Vec<i16>,
    chars: Vec<u8>,
    colors: Vec<i16>,
}

/// The turned, zoomed and moved view for one frame.
struct View {
    sw: [f64; 9],
    foc: f64,
    pan_x: f64,
    pan_y: f64,
    zoom: f64,
}

/// Draw geo placed by frame f (columns) scaled by s at offset t, then turned, into the grid.
#[allow(clippy::too_many_arguments)]
fn draw(g: &mut Grid, sc: &Scene, v: &View, geo: &Geo, f: &[V3; 3], s: f64, t: V3, pal: i8, q_max: f64, gloss: f64, id: i16) {
    let [x_ax, y_ax, z_ax] = *f;
    let sw = &v.sw;
    let (eye, fwd, right, up, view) = (sc.eye, sc.fwd, sc.right, sc.up, sc.view);
    for i in 0..geo.count() {
        if geo.q[i] as f64 > q_max {
            continue;
        }
        let i3 = i * 3;
        let (lx, ly, lz) = (geo.p[i3] as f64, geo.p[i3 + 1] as f64, geo.p[i3 + 2] as f64);
        let mx = t[0] + s * (lx * x_ax[0] + ly * y_ax[0] + lz * z_ax[0]);
        let my = t[1] + s * (lx * x_ax[1] + ly * y_ax[1] + lz * z_ax[1]);
        let mz = t[2] + s * (lx * x_ax[2] + ly * y_ax[2] + lz * z_ax[2]);
        let wx = sw[0] * mx + sw[1] * my + sw[2] * mz;
        let wy = sw[3] * mx + sw[4] * my + sw[5] * mz;
        let wz = sw[6] * mx + sw[7] * my + sw[8] * mz;
        let (rx, ry, rz) = (wx - eye[0], wy - eye[1], wz - eye[2]);
        let cz = rx * fwd[0] + ry * fwd[1] + rz * fwd[2];
        let x = ((g.w / 2.0 + v.pan_x + (rx * right[0] + ry * right[1] + rz * right[2]) / cz * v.foc) / g.cw).floor();
        let y = ((g.h * 0.5 + v.pan_y - (rx * up[0] + ry * up[1] + rz * up[2]) / cz * v.foc) / g.ch).floor();
        if !(x >= 0.0 && y >= 0.0 && x < g.cols as f64 && y < g.rows as f64) {
            continue;
        }
        let k = y as usize * g.cols + x as usize;
        if cz >= g.depth[k] as f64 {
            continue;
        }
        let (nlx, nly, nlz) = (geo.n[i3] as f64, geo.n[i3 + 1] as f64, geo.n[i3 + 2] as f64);
        let bx = nlx * x_ax[0] + nly * y_ax[0] + nlz * z_ax[0];
        let by = nlx * x_ax[1] + nly * y_ax[1] + nlz * z_ax[1];
        let bz = nlx * x_ax[2] + nly * y_ax[2] + nlz * z_ax[2];
        let mut nx = sw[0] * bx + sw[1] * by + sw[2] * bz;
        let mut ny = sw[3] * bx + sw[4] * by + sw[5] * bz;
        let mut nz = sw[6] * bx + sw[7] * by + sw[8] * bz;
        let mut back = 1.0;
        if nx * view[0] + ny * view[1] + nz * view[2] < 0.0 {
            // both sides of a petal are lit
            nx = -nx;
            ny = -ny;
            nz = -nz;
            back = 0.75;
        }
        let lam = 0f64.max(nx * sc.key[0] + ny * sc.key[1] + nz * sc.key[2]);
        let rim = 0f64.max(nx * sc.back[0] + ny * sc.back[1] + nz * sc.back[2]) * 0.25;
        let spec = 0f64.max(nx * sc.half[0] + ny * sc.half[1] + nz * sc.half[2]).powf(24.0);
        g.depth[k] = cz as f32;
        g.pal[k] = pal;
        g.id[k] = id;
        g.shade[k] = ((0.22 + 0.78 * lam + rim) * geo.a[i] as f64 * back + gloss * spec) as f32;
    }
}

fn render(sc: &mut Scene, g: &mut Grid, v: &View, t: f64) {
    g.depth.fill(f32::INFINITY);
    g.pal.fill(-1);
    g.id.fill(-1);
    let base = ease(t / 1.2); // ribbon, bow and stems rise first
    draw(g, sc, v, &sc.stems, &IDENT, 1.0, ORIGIN, P_STEM, base * 1.1, 0.2, 200);
    draw(g, sc, v, &sc.handle, &IDENT, 1.0, ORIGIN, P_SATIN, base * 1.05, 0.5, 201);
    draw(g, sc, v, &sc.pearls, &IDENT, 1.0, ORIGIN, P_PEARL, base * 1.05, 0.8, 202);
    draw(g, sc, v, &sc.bow, &IDENT, 1.0, ORIGIN, P_SATIN, ease((t - 0.6) / 0.8) * 1.01, 0.5, 203);
    draw(g, sc, v, &sc.rose_stems, &IDENT, 1.0, ORIGIN, P_STEM, ease((t - 0.8) / 1.2) * 1.01, 0.2, 207);
    draw(g, sc, v, &sc.euc, &IDENT, 1.0, ORIGIN, P_EUC, ease((t - 1.0) / 1.4) * 1.01, 0.15, 205);
    for i in 0..sc.roses.len() {
        let r = sc.roses[i].clone();
        // buds pop on ring by ring from the top, then open in the same order
        let appear = ease((t - 1.7 - r.ring * 0.35 - r.delay * 0.3) / 0.35);
        if appear <= 0.0 {
            continue;
        }
        let open = ease((t - 2.6 - r.ring * 0.55 - r.delay * 0.6) / 2.6) * r.open_max;
        let size = r.size * (0.55 + 0.45 * appear);
        let si = sc.ensure_sepal(open);
        let ri = sc.ensure_rose(0.15 + 0.85 * open, r.style);
        let id = (i + 1) as i16;
        let sc_ref: &Scene = sc;
        draw(g, sc_ref, v, sc_ref.sepal_cache[si].as_ref().unwrap(), &r.frame, size, r.base, P_FOLIAGE, 1.0, 0.1, id);
        let gloss = if r.style == 1 { 0.15 } else { 0.25 };
        draw(g, sc_ref, v, sc_ref.rose_cache[ri].as_ref().unwrap(), &r.frame, size, r.base, r.pal, 1.0, gloss, id);
    }
    draw(g, sc, v, &sc.breath, &IDENT, 1.0, ORIGIN, P_BREATH, ease((t - 5.2) / 1.2) * 1.01, 0.3, 206);

    // fill single-cell gaps between samples of the same surface
    let cols = g.cols;
    for y in 1..g.rows.saturating_sub(1) {
        for x in 1..cols - 1 {
            let k = y * cols + x;
            if g.pal[k] >= 0 {
                continue;
            }
            for (a, b) in [(k - 1, k + 1), (k - cols, k + cols)] {
                if g.pal[a] >= 0
                    && g.id[a] == g.id[b]
                    && g.pal[b] >= 0
                    && !is_point_pal(g.pal[a])
                    && (g.depth[a] as f64 - g.depth[b] as f64).abs() < EDGE_GAP
                {
                    g.depth[k] = ((g.depth[a] as f64 + g.depth[b] as f64) / 2.0) as f32;
                    g.shade[k] = ((g.shade[a] as f64 + g.shade[b] as f64) / 2.0) as f32;
                    g.pal[k] = g.pal[a];
                    g.id[k] = g.id[a];
                    break;
                }
            }
        }
    }
}

fn slope_char(dx: f64, dy: f64) -> u8 {
    if dx.abs() < 0.45 * dy.abs() {
        b'|'
    } else if dy.abs() < 0.45 * dx.abs() {
        b'-'
    } else if dx * dy < 0.0 {
        b'/'
    } else {
        b'\\'
    }
}

fn compose(g: &mut Grid, v: &View, t: f64) {
    let (cols, rows) = (g.cols, g.rows);
    let mut chars = std::mem::take(&mut g.chars);
    let mut colors = std::mem::take(&mut g.colors);
    chars.fill(0);
    colors.fill(-1);
    let depth = |k: usize| g.depth[k] as f64;
    // a neighbour counts as "behind" if it is empty, farther away, or another object level with or
    // behind this one (so touching roses still get a line between them)
    let far = |k2: usize, z: f64, id: i16| {
        if g.pal[k2] < 0 {
            1e9
        } else if g.id[k2] != id && depth(k2) > z - 0.01 {
            z + 0.3
        } else {
            depth(k2)
        }
    };
    for y in 0..rows {
        for x in 0..cols {
            let k = y * cols + x;
            let p = g.pal[k];
            if p < 0 {
                continue;
            }
            let mut s2 = g.shade[k] as f64;
            if is_point_pal(p) {
                // pearls and baby's breath: round dots that glint
                let tw = (t * 2.3 + x as f64 * 1.7 + y as f64 * 0.9).sin();
                chars[k] = if p == P_PEARL || tw <= 0.8 { b'o' } else { b'*' };
                colors[k] = color_of(p, 1f64.min(s2 + if tw > 0.8 { 0.3 } else { 0.0 }));
                continue;
            }
            let z = depth(k);
            let id = g.id[k];
            let l = if x > 0 { far(k - 1, z, id) } else { 1e9 };
            let r = if x < cols - 1 { far(k + 1, z, id) } else { 1e9 };
            let u = if y > 0 { far(k - cols, z, id) } else { 1e9 };
            let d = if y < rows - 1 { far(k + cols, z, id) } else { 1e9 };
            // a real step, not just a surface sloping away; inner petal outlines need a bigger step
            // when zoomed out, or a small rose turns into hatching
            let gap = |k2: usize| if g.id[k2] == id { EDGE_GAP * 1f64.max(1.8 / v.zoom) } else { EDGE_GAP };
            let jump = |a: f64, b: f64, k2: usize| a - z > gap(k2) && (b - z > gap(k2) || a - z > 2.5 * (z - b).abs());
            let edge = (x > 0 && jump(l, r, k - 1))
                || (x < cols - 1 && jump(r, l, k + 1))
                || (y > 0 && jump(u, d, k - cols))
                || (y < rows - 1 && jump(d, u, k + cols));
            if edge {
                // outline where a surface stands in front of what is behind it
                let c = |w: f64| w.min(z + 0.3);
                chars[k] = slope_char(-(c(d) - c(u)) / g.ch, (c(r) - c(l)) / g.cw);
                s2 = 1f64.min(s2 + 0.15);
            } else {
                // just behind the edge of another rose: a dark gap, the shadow it casts
                let near = |k2: usize| g.pal[k2] >= 0 && g.id[k2] != id && depth(k2) < z - 0.005;
                if (x > 0 && near(k - 1)) || (x < cols - 1 && near(k + 1)) || (y > 0 && near(k - cols)) || (y < rows - 1 && near(k + cols)) {
                    s2 *= 0.35;
                }
                let last = (RAMP.len() - 1) as f64;
                chars[k] = RAMP[js_round(s2 * last).min(last).max(1.0) as usize];
            }
            colors[k] = color_of(p, s2);
        }
    }
    g.chars = chars;
    g.colors = colors;
}

// ---------- exports ----------
thread_local! {
    static STATE: RefCell<Option<(Scene, Grid)>> = const { RefCell::new(None) };
}

/// Size the grid: cols x rows cells of cw x ch px in a w x h px view; foc0 is the unzoomed focal length.
#[no_mangle]
pub extern "C" fn resize(cols: u32, rows: u32, w: f64, h: f64, cw: f64, ch: f64, foc0: f64) {
    STATE.with(|st| {
        let mut st = st.borrow_mut();
        let scene = match st.take() {
            Some((scene, _)) => scene,
            None => Scene::new(),
        };
        let n = cols as usize * rows as usize;
        let grid = Grid {
            cols: cols as usize,
            rows: rows as usize,
            w,
            h,
            cw,
            ch,
            foc0,
            depth: vec![f32::INFINITY; n],
            shade: vec![0.0; n],
            pal: vec![-1; n],
            id: vec![-1; n],
            chars: vec![0; n],
            colors: vec![-1; n],
        };
        *st = Some((scene, grid));
    });
}

/// Render the frame at time t (s) for the given turn, tilt, zoom and pan; fills chars and colors.
#[no_mangle]
pub extern "C" fn frame(t: f64, auto_turn: f64, yaw: f64, pitch: f64, zoom: f64, pan_x: f64, pan_y: f64) {
    STATE.with(|st| {
        let mut st = st.borrow_mut();
        let Some((scene, grid)) = st.as_mut() else { return };
        let a = auto_turn + yaw;
        let b = pitch + 0.03 * (t * 0.5).sin();
        let (ca, sa, cb, sb) = (a.cos(), a.sin(), b.cos(), b.sin());
        let view = View {
            sw: [ca, 0.0, sa, sb * sa, cb, -sb * ca, -cb * sa, sb, cb * ca], // Rx(b) * Ry(a), row-major
            foc: grid.foc0 * zoom,
            pan_x,
            pan_y,
            zoom,
        };
        render(scene, grid, &view, t);
        compose(grid, &view, t);
    });
}

/// One ASCII byte per cell, 0 where nothing is drawn.
#[no_mangle]
pub extern "C" fn chars_ptr() -> *const u8 {
    STATE.with(|st| st.borrow().as_ref().map_or(std::ptr::null(), |(_, g)| g.chars.as_ptr()))
}

/// One colour index per cell (into the page's colour list), -1 where nothing is drawn.
#[no_mangle]
pub extern "C" fn colors_ptr() -> *const i16 {
    STATE.with(|st| st.borrow().as_ref().map_or(std::ptr::null(), |(_, g)| g.colors.as_ptr()))
}
