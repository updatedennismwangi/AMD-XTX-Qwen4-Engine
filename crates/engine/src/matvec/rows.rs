//! Which shapes run on a rows-walking kernel (`kernels/mvr_*.comp`, `mvd_*.comp`) instead of the skeleton,
//! and the shape knobs of every mat-vec kernel ([`Shapes`]).

use gguf::GgmlType;
use gpu::kernels;

/// Shape knobs of the mat-vec kernels. [`Shapes::from_env`] is what the engine runs: the defaults below
/// unless an environment variable says otherwise (A/B runs and sweeps; `--test matvec mv_shapes` walks
/// them in one process). None of them changes a result bit except where noted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shapes {
    /// `MVR=0`: routed experts on the skeleton (sums in another order).
    pub mvr: bool,
    /// Rows per workgroup of `mvr_iq4_xs` and `mvr_q4_k` (`MVR_RPG` sets both, `MVR_RPG_IQ4` /
    /// `MVR_RPG_Q4K` one).
    pub mvr_rpg: [u32; 2],
    /// One workgroup serves every window column that picked an expert (`inc/expert_slots.glsl`; the
    /// kernels at `NCOL` = columns pick a row walk for one or two columns by the hit count,
    /// `inc/mvr_*_walk.glsl`). The shared read is the same bits (`mv_cols`). It was off in the old
    /// UD-IQ4_XS tuning (TODO K3: +0.1 … +0.2 ms at 3 columns); with Ora 3.5bpw, depth 3 and the
    /// 16-row Q5_K shape it measures +0.4 … +0.9 % on the code workload. `MVR_DEDUP=0` restores the
    /// old one-column-per-workgroup form.
    pub dedup: bool,
    /// Codebook lookup of `mvr_iq4_xs` (`MVR_LUT`, TODO K10): 0 = the constant array, which the compiler
    /// puts in memory (one vector memory load per weight), 1 = in workgroup-shared memory (default: 8.4 →
    /// 7.2 µs per gate matrix in cold chains, a 3-column window −2.7 … −3.0 %), 2 = a shared table of all
    /// 256 bytes, both nibbles per lookup (fewer instructions, but slower than 1 at 2+ slots). The same
    /// bits in every form.
    pub mvr_lut: u32,
    /// `MVR_Q4B=0`: `mvr_q4_k` extracts each nibble before converting it instead of masking a word's four
    /// at once and converting bytes (TODO K10). The same bits.
    pub mvr_q4b: bool,
    /// `MVD`: whether the Q5_K dense shapes run on a rows-walking kernel — unset or `1` = yes,
    /// `0` = none (the skeleton, which sums in another order), else a list of types (`q5_k`).
    pub mvd_q5_k: bool,
    /// Rows per workgroup of `mvd_q5_k` (`MVD_RPG`; the kernel keeps its partial sums of at most 32
    /// iterations of 4 row streams). 16 is the measured Ora 3.5bpw default: 64 rows leave only two
    /// workgroups per CU on the 12,288-row GDN projection, 16 fills the grid (+3.7 % decode on the
    /// 31K code workload; the bits are unchanged).
    pub mvd_rpg: u32,
    /// Wave size of every mat-vec pipeline (`MV_WAVE`: 32 or 64). The kernels reduce inside 32-lane
    /// halves either way.
    pub wave: u32,
    /// Wave size of `mvd_q5_k` (`MVD_WAVE`) where it is not [`Shapes::wave`].
    pub mvd_wave: Option<u32>,
    /// `MV_WG`: threads per workgroup of the skeleton (64, 128 or 256) instead of its rule.
    pub wg: Option<u32>,
    /// `MV_RULES`: skeleton shapes for single matrices, `type/K/rows=lanes x threads` separated by
    /// commas (`q8_0/2048/8192=32x256,f32/2048/256=16x64`), instead of `default_lpr` and the workgroup
    /// rule. Other lanes per row sum in another order.
    pub rules: [Option<Rule>; 8],
    /// `MV_NARROW` (same syntax as `MV_RULES`): from `narrow_cols` columns on (`MV_NARROW_COLS`, default
    /// 4) these skeleton shapes run with the lanes and threads named here, each lane standing in for the
    /// lanes of the shape's own form (`VLPR` in `inc/matvec.glsl`): the same bits as at fewer columns.
    /// The lanes must divide the own form's lanes.
    pub narrow: [Option<Rule>; 4],
    pub narrow_cols: u32,
}

/// The default of [`Shapes::narrow`] (TODO K5, second run: −1.1 … −2.0 % of a 4-column window; `attn_q` 16 →
/// 4 lanes, the Q8_0 matrices with K 2048 and 512 rows 32 → 8, the shared down 8 → 4). `MV_NARROW=` (empty)
/// turns it off.
const NARROW: [Option<Rule>; 4] = [
    q8_rule(2048, 8192, 4, 256),
    q8_rule(2048, 512, 8, 64),
    q8_rule(512, 2048, 4, 256),
    None,
];

const fn q8_rule(k: u64, rows: u32, lpr: u32, wg: u32) -> Option<Rule> {
    Some(Rule {
        ty: GgmlType::Q8_0,
        k,
        rows,
        lpr,
        wg,
    })
}

/// A skeleton shape for one matrix shape ([`Shapes::rules`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    pub ty: GgmlType,
    pub k: u64,
    pub rows: u32,
    /// Lanes per row.
    pub lpr: u32,
    /// Threads per workgroup.
    pub wg: u32,
}

/// Parses an `MV_RULES` / `MV_NARROW` list (`type/K/rows=lanes x threads`, comma-separated).
pub fn parse_rules<const N: usize>(list: &str) -> [Option<Rule>; N] {
    let mut rules = [None; N];
    let num = |v: &str| -> u32 { v.parse().unwrap_or_else(|_| panic!("MV_RULES: {v}")) };
    for (i, item) in list.split(',').filter(|i| !i.is_empty()).enumerate() {
        let (shape, form) = item
            .split_once('=')
            .unwrap_or_else(|| panic!("MV_RULES: {item}"));
        let s: Vec<&str> = shape.split('/').collect();
        let (lpr, wg) = form
            .split_once('x')
            .unwrap_or_else(|| panic!("MV_RULES: {item}"));
        assert_eq!(s.len(), 3, "MV_RULES: {item}");
        let ty = (crate::matvec::TYPES.into_iter())
            .find(|t| t.to_string().eq_ignore_ascii_case(s[0]))
            .unwrap_or_else(|| panic!("MV_RULES: type {}", s[0]));
        let r = Rule {
            ty,
            k: num(s[1]) as u64,
            rows: num(s[2]),
            lpr: num(lpr),
            wg: num(wg),
        };
        assert!(
            matches!(r.lpr, 4 | 8 | 16 | 32) && matches!(r.wg, 64 | 128 | 256),
            "MV_RULES: {item}"
        );
        *rules.get_mut(i).expect("MV_RULES / MV_NARROW: too many") = Some(r);
    }
    rules
}

fn env_u32(name: &str) -> Option<u32> {
    std::env::var(name)
        .ok()
        .map(|v| v.parse().unwrap_or_else(|_| panic!("{name}={v}")))
}

impl Shapes {
    pub const DEFAULT: Shapes = Shapes {
        mvr: true,
        mvr_rpg: [32, 64],
        dedup: true,
        mvr_lut: 1,
        mvr_q4b: true,
        mvd_q5_k: true,
        mvd_rpg: 16,
        wave: 32,
        mvd_wave: None,
        wg: None,
        rules: [None; 8],
        narrow: NARROW,
        narrow_cols: 4,
    };

    /// The defaults with the environment's overrides, read once per process.
    pub fn from_env() -> Shapes {
        static ENV: std::sync::OnceLock<Shapes> = std::sync::OnceLock::new();
        *ENV.get_or_init(|| {
            let d = Shapes::DEFAULT;
            let mvd = std::env::var("MVD").ok();
            let mvd_on = |ty: &str| match mvd.as_deref() {
                None | Some("1") => true,
                Some(list) => list.split(',').any(|t| t == ty),
            };
            let both = env_u32("MVR_RPG");
            let s = Shapes {
                mvr: std::env::var("MVR").map_or(true, |v| v != "0"),
                mvr_rpg: [
                    env_u32("MVR_RPG_IQ4").or(both).unwrap_or(d.mvr_rpg[0]),
                    env_u32("MVR_RPG_Q4K").or(both).unwrap_or(d.mvr_rpg[1]),
                ],
                dedup: std::env::var("MVR_DEDUP").map_or(d.dedup, |v| v != "0"),
                mvr_lut: env_u32("MVR_LUT").unwrap_or(d.mvr_lut),
                mvr_q4b: std::env::var("MVR_Q4B").map_or(d.mvr_q4b, |v| v != "0"),
                mvd_q5_k: mvd_on("q5_k"),
                mvd_rpg: env_u32("MVD_RPG").unwrap_or(d.mvd_rpg),
                wave: env_u32("MV_WAVE").unwrap_or(d.wave),
                mvd_wave: env_u32("MVD_WAVE"),
                wg: env_u32("MV_WG"),
                rules: parse_rules(&std::env::var("MV_RULES").unwrap_or_default()),
                narrow: std::env::var("MV_NARROW").map_or(d.narrow, |v| parse_rules(&v)),
                narrow_cols: env_u32("MV_NARROW_COLS").unwrap_or(d.narrow_cols),
            };
            s.check();
            s
        })
    }

    /// Panics on a shape a kernel cannot take.
    pub fn check(&self) {
        let s = self;
        // `mvr_iq4_xs` keeps the partial sums of at most 32 iterations of 4 row streams
        assert!(
            (4..=128).contains(&s.mvr_rpg[0]),
            "MVR_RPG_IQ4 {}",
            s.mvr_rpg[0]
        );
        assert!(s.mvr_lut <= 2, "MVR_LUT {}", s.mvr_lut);
        assert!(
            (16..=2048).contains(&s.mvr_rpg[1]),
            "MVR_RPG_Q4K {}",
            s.mvr_rpg[1]
        );
        assert!(
            (4..=128).contains(&s.mvd_rpg) && s.mvd_rpg.is_multiple_of(4),
            "MVD_RPG {}",
            s.mvd_rpg
        );
        assert!(matches!(s.wave, 32 | 64), "MV_WAVE {}", s.wave);
        assert!(
            matches!(s.mvd_wave, None | Some(32 | 64)),
            "MVD_WAVE {:?}",
            s.mvd_wave
        );
        assert!(
            matches!(s.wg, None | Some(64 | 128 | 256)),
            "MV_WG {:?}",
            s.wg
        );
    }

    /// The skeleton shape `MV_RULES` names for a matrix shape, if any.
    pub(super) fn rule(&self, ty: GgmlType, k: u64, rows: u32) -> Option<Rule> {
        (self.rules.iter().flatten().copied()).find(|r| (r.ty, r.k, r.rows) == (ty, k, rows))
    }

    /// The narrower skeleton shape `MV_NARROW` names for a matrix shape at `cols` columns, if any.
    pub(super) fn narrow(&self, ty: GgmlType, k: u64, rows: u32, cols: u32) -> Option<Rule> {
        (self.narrow.iter().flatten().copied())
            .find(|r| (r.ty, r.k, r.rows) == (ty, k, rows))
            .filter(|_| cols >= self.narrow_cols)
    }

    /// The rows-walking kernel for a routed-expert shape, with its rows per workgroup and the form of
    /// its decoder (its constant 1: [`Shapes::mvr_lut`] or [`Shapes::mvr_q4b`]).
    pub(super) fn rows_kernel(
        &self,
        ty: GgmlType,
        k: u64,
        rows: u32,
    ) -> Option<(&'static str, &'static [u8], u32, u32)> {
        if !self.mvr {
            return None;
        }
        match (ty, k) {
            (GgmlType::IQ4_XS, 2048) if rows >= 64 => Some((
                "mvr_iq4_xs",
                kernels::MVR_IQ4_XS,
                self.mvr_rpg[0],
                self.mvr_lut,
            )),
            (GgmlType::Q4_K, 512) if rows >= 64 => Some((
                "mvr_q4_k",
                kernels::MVR_Q4_K,
                self.mvr_rpg[1],
                self.mvr_q4b as u32,
            )),
            _ => None,
        }
    }

    /// The rows-walking kernel for a dense shape with 1..=4 real columns (TODO K2): the GDN projection
    /// `attn_qkv_gate`, the only Q5_K matrix with K = 2048 that is multiplied, and the Q8_0 matrices with
    /// K = 4096, `ssm_out` and `attn_output`.
    pub fn dense_rows_kernel(&self, ty: GgmlType, k: u64, rows: u32) -> Option<DenseRows> {
        match (ty, k) {
            (GgmlType::Q5_K, 2048) if rows >= 64 && self.mvd_q5_k => Some(DenseRows {
                name: "mvd_q5_k",
                spv: kernels::MVD_Q5_K,
                rpg: self.mvd_rpg,
                wg: 0,
                wave: self.mvd_wave.unwrap_or(self.wave),
            }),
            _ => None,
        }
    }
}

/// A rows-walking kernel with real columns (`kernels/mvd_*.comp`) and its shape.
#[derive(Clone, Copy)]
pub struct DenseRows {
    pub name: &'static str,
    pub spv: &'static [u8],
    /// Rows per workgroup.
    pub rpg: u32,
    /// Threads per workgroup where the kernel takes them as its constant 1, else 0.
    pub wg: u32,
    /// Wave size of its pipeline.
    pub wave: u32,
}

/// [`Shapes::dense_rows_kernel`] of the process's shapes ([`Shapes::from_env`]).
pub fn dense_rows_kernel(ty: GgmlType, k: u64, rows: u32) -> Option<DenseRows> {
    Shapes::from_env().dense_rows_kernel(ty, k, rows)
}
