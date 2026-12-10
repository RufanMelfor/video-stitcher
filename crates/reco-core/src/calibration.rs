//! The calibration document: the canonical, serializable source of truth.
//!
//! A [`Calibration`] is the persisted description of how N source feeds become
//! one stitched virtual-camera view. It is plain data: every runtime object
//! (the scene geometry, the virtual-camera basis, GPU pipeline/uniforms, the
//! CPU inverse map) is *derived* from it - the calibration is never built from
//! the runtime, and the derived objects are never serialized.
//!
//! It decomposes into three concerns, one per stitch stage:
//! - [`Lens`] (per source) - undistortion: intrinsics + distortion model.
//! - [`Topology`] - 3D placement of the source planes plus the overlap seam.
//! - [`Framing`] - the virtual camera's calibrated coordinate frame; panning
//!   (yaw/pitch) and output framing (fov/size) are runtime, NOT stored here.
//!
//! The distortion model is `fisheye_kb4` (Kannala-Brandt 4-coefficient):
//! `θ_d = θ × (1 + k₁θ² + k₂θ⁴ + k₃θ⁶ + k₄θ⁸)`.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum allowed dimension (width or height) in pixels.
///
/// Values above this threshold indicate a malformed calibration and would
/// cause the GPU allocator to request an unreasonably large texture.
pub const MAX_DIM: u32 = 8192;

/// Minimum positive value accepted for focal lengths and the axis offset.
///
/// Values at or below this would cause division-by-zero or zero-vector
/// normalization in the stitching geometry.
const EPSILON: f64 = 1e-6;

/// Current calibration document schema version.
const SCHEMA_VERSION: u32 = 1;

fn default_schema_version() -> u32 {
    SCHEMA_VERSION
}

/// Product name written into the `generator` field of every calibration
/// this program saves. Files naming a different generator are refused.
const GENERATOR_NAME: &str = "RECO Panopitch";

/// The `generator` string for this build, e.g. `RECO Panopitch 1.0.0-beta.3`.
fn current_generator() -> String {
    format!("{GENERATOR_NAME} {}", env!("CARGO_PKG_VERSION"))
}

/// Errors produced by [`Calibration::validate`].
#[derive(Debug, Clone, Error)]
pub enum CalibrationError {
    /// A value is outside its documented range.
    #[error("{field} must be in [{min}, {max}], got {value}")]
    OutOfRange {
        /// Field path, e.g. `lens[0].correction`.
        field: String,
        /// The offending value.
        value: f64,
        /// Inclusive lower bound.
        min: f64,
        /// Inclusive upper bound.
        max: f64,
    },
    /// A required dimension (width or height) is zero.
    #[error("lens[{index}] {field} must be > 0, got {value}")]
    ZeroDimension {
        /// Index of the offending lens.
        index: usize,
        /// Field name (`"width"` or `"height"`).
        field: &'static str,
        /// The offending value.
        value: u32,
    },

    /// A dimension exceeds [`MAX_DIM`] and would cause an excessive GPU allocation.
    #[error("lens[{index}] {field} exceeds the maximum of {max}, got {value}")]
    DimensionTooLarge {
        /// Index of the offending lens.
        index: usize,
        /// Field name.
        field: &'static str,
        /// The offending value.
        value: u32,
        /// The limit that was exceeded.
        max: u32,
    },

    /// A float field contains a non-finite value (NaN or infinity).
    #[error("field '{field}' must be finite, got {value}")]
    NonFiniteFloat {
        /// Dotted field path, e.g. `"lens[0].fx"` or `"framing.tilt"`.
        field: String,
        /// The string representation of the offending value.
        value: String,
    },

    /// A focal length is too small, which would cause division-by-zero.
    #[error("field '{field}' must be > {epsilon}, got {value}")]
    FocalLengthTooSmall {
        /// Field path.
        field: String,
        /// The offending value.
        value: f64,
        /// The minimum threshold.
        epsilon: f64,
    },

    /// `framing.axis_offset` is too small, which would cause zero-vector normalization.
    #[error("framing.axis_offset must be > {epsilon}, got {value}")]
    AxisOffsetTooSmall {
        /// The offending value.
        value: f64,
        /// The minimum threshold.
        epsilon: f64,
    },

    /// `topology.intersect` is outside the valid `[0.0, 1.0]` range.
    #[error("topology.intersect must be in [0.0, 1.0], got {value}")]
    IntersectOutOfRange {
        /// The offending value.
        value: f64,
    },

    /// The calibration has no lenses.
    #[error("calibration must have at least one lens")]
    NoLenses,

    /// The lens count does not match what the topology can render.
    ///
    /// The L-shape topology (the only one today) indexes exactly two
    /// lenses; any other count would panic at render time. This becomes
    /// topology-aware once projections carry their own arity.
    #[error("L-shape calibration needs exactly 2 lenses, got {found}")]
    ExpectedTwoLenses {
        /// Number of lenses actually present.
        found: usize,
    },

    /// `sync_offset` is outside a realistic range.
    ///
    /// Guards against pathological values (e.g. `i64::MIN`) that would hang the
    /// decode pairing loop by trying to skip an astronomical number of frames.
    #[error("sync_offset must be in [{min}, {max}] frames, got {value}")]
    SyncOffsetOutOfRange {
        /// The offending value.
        value: i64,
        /// The minimum allowed (negative).
        min: i64,
        /// The maximum allowed (positive).
        max: i64,
    },
}

/// Maximum realistic sync_offset in frames (~28 minutes at 60fps).
const MAX_SYNC_OFFSET_FRAMES: i64 = 100_000;

/// One source's optical model: intrinsics + KB4 distortion.
///
/// It is the CPU/GPU-independent record both executors derive their runtime
/// form from. Two cameras of the same model share the same `Lens` content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Lens {
    /// Calibration frame width in pixels.
    pub width: u32,
    /// Calibration frame height in pixels.
    pub height: u32,
    /// Focal length along the x-axis, in pixels.
    pub fx: f64,
    /// Focal length along the y-axis, in pixels.
    pub fy: f64,
    /// Principal point x-coordinate, in pixels.
    pub cx: f64,
    /// Principal point y-coordinate, in pixels.
    pub cy: f64,
    /// Fisheye KB4 distortion coefficients `[k1, k2, k3, k4]`.
    pub distortion: [f64; 4],
    /// How much of the distortion model to apply: `1.0` = full KB4,
    /// `0.0` = pinhole. A rendering choice, persisted per lens.
    #[serde(default = "default_correction")]
    pub correction: f32,
}

fn default_correction() -> f32 {
    1.0
}

impl Lens {
    /// A fisheye (KB4) lens at full correction.
    pub fn fisheye(
        width: u32,
        height: u32,
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        distortion: [f64; 4],
    ) -> Self {
        Self {
            width,
            height,
            fx,
            fy,
            cx,
            cy,
            distortion,
            correction: 1.0,
        }
    }

    /// Focal-scale constant `k` for [`Topology::ground_tilt_x`] /
    /// [`Topology::ground_tilt_z`]'s `warp_ground_y(t, c, k)` (see
    /// `reco_calibrate::geometry`): `k = fy / (2 * width)`.
    ///
    /// `t` (plane-space y) is measured in "plane width = 1.0" units, not
    /// pixels or radians, so the tangent-addition identity
    /// `warp(t, c, k) = (k*c + t) / (1 - c*t/k)` needs this same-units
    /// focal-length scale to convert between them - treating `t` as if it
    /// already equaled `tan(phi)` applies the identity at the wrong scale
    /// (the bug this formula replaced, see `geometry::warp_ground_y`'s own
    /// doc comment for the derivation).
    pub fn ground_tilt_k(&self) -> f64 {
        self.fy / (2.0 * self.width as f64)
    }
}

/// 3D placement of the source planes plus the overlap seam.
///
/// The geometry kind (L-shape today, cylinder/N-camera later) is dispatched by
/// the [`Projection`](crate::projection::Projection) trait; this carries its
/// parameters. The virtual-camera position lives in [`Framing`], not here.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Topology {
    /// Overlap ratio between the two planes (`0.0` none .. `1.0` full).
    /// Each plane is translated by `(plane_width / 2) × (1 - intersect)`.
    pub intersect: f64,
    /// Y-axis translation of the right plane (vertical misalignment).
    #[serde(default)]
    pub x_ty: f64,
    /// Z-axis rotation of the right plane, radians (roll).
    #[serde(default)]
    pub x_rz: f64,
    /// X-axis rotation of the left plane, radians (roll around its normal -
    /// the left plane faces along +X, so this turns the image in its own
    /// plane rather than skewing it).
    #[serde(default)]
    pub z_rx: f64,
    /// X-axis rotation of the right plane, radians (pitch around its own
    /// horizontal axis - the right plane faces along +Z, so this tips it
    /// forward/backward and reads on screen as a skew, not a roll).
    #[serde(default)]
    pub x_rx: f64,
    /// Z-axis rotation of the left plane, radians (pitch around its own
    /// horizontal axis - the left plane's width runs along Z, so this tips
    /// it forward/backward and reads on screen as a skew, not a roll).
    #[serde(default)]
    pub z_rz: f64,
    /// Seam blend width as a fraction of the plane overlap. `0.0` = hard seam.
    #[serde(default = "default_blend_width")]
    pub blend_width: f32,

    /// Flip which camera's content fades over the other at the blend seam.
    ///
    /// `false` (default) = right camera fades in over a fixed left.
    /// `true` = left camera fades in over a fixed right. Purely a
    /// rendering choice - doesn't move the seam or touch the plane geometry.
    /// Persisted so a hand-picked direction survives save/reload. Defaults
    /// to `false` for older calibrations that predate this field, matching
    /// the previous (only) behavior.
    #[serde(default)]
    pub blend_flip_direction: bool,

    /// Manual nudge of the visible seam position, in the fading plane's own
    /// local UV units (same space as `blend_width`). `0.0` (default,
    /// no-op) = seam sits exactly where the calibrated geometry puts it.
    ///
    /// Deliberately *not* [`Self::intersect`]: `intersect` repositions the
    /// plane geometry itself, which changes how much the two cameras'
    /// coverage overlaps - push it too far and you open a black gap where
    /// neither camera has coverage (confirmed - see FRICTION.md). This
    /// field only shifts where the alpha crossfade threshold sits *within*
    /// the coverage the calibration already guarantees, so it's safe to
    /// drag freely within `SEAM_OFFSET_RANGE` without breaking coverage.
    /// Persisted so a hand-dragged seam survives save/reload. Defaults to
    /// `0.0` for older calibrations that predate this field.
    #[serde(default)]
    pub seam_offset: f32,

    /// Use a 2-band spatial blend at the seam instead of a single alpha
    /// crossfade. See
    /// [`crate::render::viewport::ViewportConfig::multiband_blend_enabled`].
    /// Persisted so the choice survives save/reload. Defaults to `false`
    /// for older calibrations that predate this field.
    #[serde(default)]
    pub multiband_blend_enabled: bool,

    /// Auto exposure/white-balance matching at the seam and its tuning
    /// knobs - see [`crate::render::color_match::ColorMatchParams`] and the
    /// matching `ViewportConfig::color_match_*` fields for what each one
    /// does. Persisted so a rig-specific tuning (or simply having disabled
    /// the harmful chroma component - see `FRICTION.md`) survives
    /// save/reload instead of resetting to defaults every launch. Defaults
    /// below match `ViewportConfig::default()`'s, for older calibrations
    /// that predate these fields.
    #[serde(default = "default_color_match_enabled")]
    pub color_match_enabled: bool,
    /// Width of the color-match measurement/blend band, see
    /// `ViewportConfig::color_match_band_width`.
    #[serde(default = "default_color_match_band_width")]
    pub color_match_band_width: f32,
    /// Columns in the color-match sampling grid, see
    /// `ViewportConfig::color_match_grid_cols`.
    #[serde(default = "default_color_match_grid_cols")]
    pub color_match_grid_cols: u32,
    /// Rows in the color-match sampling grid, see
    /// `ViewportConfig::color_match_grid_rows`.
    #[serde(default = "default_color_match_grid_rows")]
    pub color_match_grid_rows: u32,
    /// Frame interval between color-match re-measurements, see
    /// `ViewportConfig::color_match_interval_frames`.
    #[serde(default = "default_color_match_interval_frames")]
    pub color_match_interval_frames: u32,
    /// EMA smoothing factor for color-match updates, see
    /// `ViewportConfig::color_match_ema_alpha`.
    #[serde(default = "default_color_match_ema_alpha")]
    pub color_match_ema_alpha: f32,
    /// Maximum luma offset the color match may apply, see
    /// `ViewportConfig::color_match_max_y_offset`.
    #[serde(default = "default_color_match_max_y_offset")]
    pub color_match_max_y_offset: f32,
    /// Maximum chroma offset the color match may apply, see
    /// `ViewportConfig::color_match_max_chroma_offset`.
    #[serde(default = "default_color_match_max_chroma_offset")]
    pub color_match_max_chroma_offset: f32,

    /// Manual per-camera gamma, applied to that camera's pixels *before*
    /// the automatic color match measures or corrects anything. `1.0` is
    /// identity; above 1.0 lifts the mid-tones, below 1.0 lowers them.
    ///
    /// Exists because the automatic match is a purely additive offset on
    /// the band *mean* (see `render::color_match`): it can align average
    /// brightness between the two cameras but cannot change the shape of
    /// a tone curve, which is exactly how two independently-metering
    /// cameras usually differ. Gamma supplies that missing degree of
    /// freedom, and unlike the automatic correction it is a plain shader
    /// uniform, so it also applies on the zero-copy paths where the
    /// measurement cannot run at all.
    ///
    /// SYNC_WITH `shaders/fisheye.wgsl`'s `apply_color_transfer` and
    /// `render::color_match::decode_transfer_yuv`: the correction and the
    /// measurement must apply the identical curve, or the automatic stage
    /// derives its offsets from pixels that are never rendered.
    #[serde(default = "default_color_gamma")]
    pub color_gamma_left: f32,
    /// Right camera's manual gamma - see [`Self::color_gamma_left`].
    #[serde(default = "default_color_gamma")]
    pub color_gamma_right: f32,

    /// When `true`, `color_gamma_left`/`_right` above are continuously
    /// re-fitted from the same seam-band measurement the additive offset
    /// already uses, on the same `color_match_interval_frames` schedule,
    /// instead of being read verbatim. Off by default: this overrides
    /// what's rendered without changing the stored `color_gamma_left`/
    /// `_right` values, so turning it back off resumes exactly the manual
    /// value that was there before.
    ///
    /// Motivation, from real footage: a fixed manual gamma tuned to fix a
    /// large mismatch at one moment (a passing storm cloud giving the two
    /// cameras very different sky content, and via each camera's own
    /// single-gain auto-exposure, very different ground exposure too)
    /// measurably *overshot* - visibly reversed the mismatch - at a calmer
    /// point later in the same match, because the underlying gap had
    /// shrunk but the static correction had not. See
    /// `render::color_match::ColorMatchState::apply_measurement`'s
    /// auto-gamma fit for the actual algorithm.
    #[serde(default)]
    pub color_match_auto_gamma: bool,

    /// Experimental replacement for the band-mean offset model (off by
    /// default). Samples BOTH cameras at the same view directions in a
    /// strip around the visible seam, over the full height (sky included),
    /// and fits a per-camera, per-RGB-channel `gain * x^exp` that maps each
    /// camera onto the pair's midpoint - see
    /// `render::color_match::overlap_sample_pairs` / `fit_overlap_pairs`.
    ///
    /// Why: on real footage (05 match 05, 2026-10-03) the two cameras showed
    /// the *same* sky ~30% apart in brightness while the grass was only ~5%
    /// apart, so no single offset or gamma could match both; and the old
    /// band compared different scene regions per camera (it ignored the
    /// shader's extended-uv seam). When on, `color_match_band_width`,
    /// `_grid_*`, `_max_*_offset` and `color_match_auto_gamma` are not used;
    /// interval and EMA alpha still apply.
    #[serde(default)]
    pub color_match_overlap_fit: bool,

    /// Ground-plane tilt correction for the x-plane (`lenses[1]`'s content -
    /// see `reco_calibrate::geometry`'s module doc for the x-plane/z-plane
    /// left/right swap convention). `tan(theta)` of an additional tilt
    /// applied only near the bottom of frame (close to the camera, where
    /// flat two-plane parallax error is largest); mathematically identity
    /// below a near-field threshold and ramped in via a smoothstep beyond
    /// it, matching `reco_calibrate::geometry::band_limited_ground_warp`
    /// exactly (`fisheye.wgsl`'s fragment shader is a direct port of that
    /// same function). `0.0` (the default) is a no-op - existing
    /// calibrations render unchanged. See `crates/reco-calibrate/FRICTION.md`
    /// points 8-11, 18-20 for how this value is fitted.
    #[serde(default)]
    pub ground_tilt_x: f64,

    /// Ground-plane tilt correction for the z-plane (`lenses[0]`'s content).
    /// See [`Self::ground_tilt_x`] - same math, applied to the other plane.
    #[serde(default)]
    pub ground_tilt_z: f64,

    /// Top-of-frame tilt correction for the x-plane (`lenses[1]`'s content).
    /// Mirror image of [`Self::ground_tilt_x`]: same band-limited tangent
    /// warp, but one-sided the other way - identity at and below the
    /// horizon, ramped in only near the top of frame (far background
    /// content: distant structures, goal frames, skyline). Manual-only for
    /// now - unlike `ground_tilt_x/z`, there is no automatic fitting path
    /// (`reco_calibrate`'s optimizer/manual-line-click tooling doesn't fit
    /// this yet); set by hand via the calibration UI or the calibration
    /// file. `0.0` (the default) is a no-op.
    #[serde(default)]
    pub top_tilt_x: f64,

    /// Top-of-frame tilt correction for the z-plane (`lenses[0]`'s content).
    /// See [`Self::top_tilt_x`] - same math, applied to the other plane.
    #[serde(default)]
    pub top_tilt_z: f64,

    /// `|t|` at and beyond which [`Self::ground_tilt_x`]/`ground_tilt_z`'s
    /// correction reaches full strength (the ramp always *starts* at the
    /// fixed `0.08` threshold - only where it finishes is adjustable).
    /// Default `0.16` matches the value this band was fixed at before this
    /// field existed, so existing calibrations render unchanged. Must stay
    /// greater than `0.08` - the renderer defensively clamps it if not, but
    /// values at or below that collapse the ramp to nothing meaningful.
    #[serde(default = "default_tilt_band_width")]
    pub ground_tilt_band_width: f64,

    /// Same as [`Self::ground_tilt_band_width`], for
    /// [`Self::top_tilt_x`]/`top_tilt_z`'s band (ramping toward the top of
    /// frame instead of the bottom).
    #[serde(default = "default_tilt_band_width")]
    pub top_tilt_band_width: f64,

    /// Universal color grade brightness multiplier, applied to the whole
    /// composited frame (unlike `color_gamma_left`/`_right`, which are
    /// per-camera and apply before the seam color match). `1.0` (default)
    /// is identity - the GPU compute pass is skipped entirely, no cost.
    /// Part of the "Vivid" preset in the GUI's Color Mapping panel; see
    /// [`crate::render::pipeline::StitchPipeline::set_color_grade`].
    #[serde(default = "default_color_grade_neutral")]
    pub color_grade_brightness: f32,
    /// Universal color grade saturation multiplier. `1.0` is identity;
    /// above makes colors more vivid, below desaturates. See
    /// [`Self::color_grade_brightness`].
    #[serde(default = "default_color_grade_neutral")]
    pub color_grade_saturation: f32,
    /// Universal color grade gamma. `1.0` is identity; above lifts
    /// mid-tones, below lowers them. See [`Self::color_grade_brightness`].
    #[serde(default = "default_color_grade_neutral")]
    pub color_grade_gamma: f32,

    /// Unsharp-mask sharpening strength applied to the final composited
    /// output, compensating for detail loss when the AI panner zooms into
    /// a crop of the panorama. `0.0` (default) disables sharpening - the
    /// GPU compute pass is skipped entirely, no cost. Typical range
    /// 0.0-1.5; values above ~1.5 start showing visible haloing around
    /// high-contrast edges. GPU-only (no effect on the CPU executor). See
    /// [`crate::render::pipeline::StitchPipeline::set_sharpen_params`].
    #[serde(default)]
    pub sharpen_amount: f32,
    /// Unsharp-mask blur sample radius in pixels, only meaningful when
    /// `sharpen_amount` is non-zero. See [`Self::sharpen_amount`].
    #[serde(default = "default_sharpen_radius")]
    pub sharpen_radius: f32,

    /// Fog/haze removal strength, `0.0` (default, off - the GPU passes are
    /// skipped entirely) to [`DEHAZE_STRENGTH_RANGE`]'s upper bound. The
    /// fraction of haze removed at the horizon; nearer ground gets less,
    /// by its distance from the camera (from the view geometry), so the
    /// near field stays as it was. GPU-only (no effect on the CPU
    /// executor). See
    /// [`crate::render::pipeline::StitchPipeline::set_dehaze_strength`].
    #[serde(default)]
    pub dehaze_strength: f32,
    /// How much of the local brightness the haze removal takes away is
    /// given back, `0.0` (none: deepest contrast, dark objects get darker)
    /// to `1.0` (all: brightness kept, only colour and contrast restored).
    /// Thick fog wants it high (removing a thick veil darkens a lot), thin
    /// fog low (giving brightness back there looks milky). Only meaningful
    /// when [`Self::dehaze_strength`] is non-zero.
    #[serde(default = "default_dehaze_keep_light")]
    pub dehaze_keep_light: f32,
}

/// Valid range for [`Topology::dehaze_strength`]. Above ~0.8 the far field
/// is mostly compression noise brought back up.
pub const DEHAZE_STRENGTH_RANGE: std::ops::RangeInclusive<f32> = 0.0..=0.8;
/// Valid range for [`Topology::dehaze_keep_light`].
pub const DEHAZE_KEEP_LIGHT_RANGE: std::ops::RangeInclusive<f32> = 0.0..=1.0;
/// Default for [`Topology::dehaze_keep_light`]: halfway, between what
/// thick and thin fog want.
pub const DEFAULT_DEHAZE_KEEP_LIGHT: f32 = 0.5;

fn default_dehaze_keep_light() -> f32 {
    DEFAULT_DEHAZE_KEEP_LIGHT
}

/// Safe drag range for [`Topology::seam_offset`], in the same plane-local
/// UV units as `blend_width`. Wide enough to give a visually meaningful
/// nudge, narrow enough to stay inside the geometric overlap margin for
/// typical calibrations (unlike [`Topology::intersect`], this doesn't adapt
/// to how much overlap a given calibration actually has, so an extreme drag
/// can still walk the seam into an uncovered region on a tightly-calibrated
/// rig - the same failure mode as `intersect`, just harder to reach).
pub const SEAM_OFFSET_RANGE: std::ops::RangeInclusive<f32> = -0.3..=0.3;

/// Default seam blend width for calibrations that do not specify one.
/// The single source for every constructor and serde default.
pub const DEFAULT_BLEND_WIDTH: f32 = 0.05;

fn default_blend_width() -> f32 {
    DEFAULT_BLEND_WIDTH
}

/// Backward-compatible defaults for the `color_match_*` fields when loading
/// a calibration written before they existed. Also the engineering defaults
/// a consumer GUI should offer a "reset" control for.
pub const DEFAULT_COLOR_MATCH_ENABLED: bool = true;
/// See [`DEFAULT_COLOR_MATCH_ENABLED`].
pub const DEFAULT_COLOR_MATCH_BAND_WIDTH: f32 = 0.15;
/// See [`DEFAULT_COLOR_MATCH_ENABLED`].
pub const DEFAULT_COLOR_MATCH_GRID_COLS: u32 = 8;
/// See [`DEFAULT_COLOR_MATCH_ENABLED`].
pub const DEFAULT_COLOR_MATCH_GRID_ROWS: u32 = 16;
/// See [`DEFAULT_COLOR_MATCH_ENABLED`].
pub const DEFAULT_COLOR_MATCH_INTERVAL_FRAMES: u32 = 15;
/// See [`DEFAULT_COLOR_MATCH_ENABLED`].
pub const DEFAULT_COLOR_MATCH_EMA_ALPHA: f32 = 0.15;
/// See [`DEFAULT_COLOR_MATCH_ENABLED`].
pub const DEFAULT_COLOR_MATCH_MAX_Y_OFFSET: f32 = 0.06;
/// See [`DEFAULT_COLOR_MATCH_ENABLED`].
pub const DEFAULT_COLOR_MATCH_MAX_CHROMA_OFFSET: f32 = 0.04;
/// Identity gamma - see [`Topology::color_gamma_left`].
pub const DEFAULT_COLOR_GAMMA: f32 = 1.0;
/// Off - see [`Topology::color_match_auto_gamma`].
pub const DEFAULT_COLOR_MATCH_AUTO_GAMMA: bool = false;
/// On for newly created calibrations - see
/// [`Topology::color_match_overlap_fit`]. (A saved calibration without the
/// field still loads as off: it predates the feature.)
pub const DEFAULT_COLOR_MATCH_OVERLAP_FIT: bool = true;
/// On for newly created calibrations - see
/// [`Topology::multiband_blend_enabled`]. (A saved calibration without the
/// field still loads as off: it predates the feature.)
pub const DEFAULT_MULTIBAND_BLEND_ENABLED: bool = true;

fn default_color_match_enabled() -> bool {
    DEFAULT_COLOR_MATCH_ENABLED
}
fn default_color_match_band_width() -> f32 {
    DEFAULT_COLOR_MATCH_BAND_WIDTH
}
fn default_color_match_grid_cols() -> u32 {
    DEFAULT_COLOR_MATCH_GRID_COLS
}
fn default_color_match_grid_rows() -> u32 {
    DEFAULT_COLOR_MATCH_GRID_ROWS
}
fn default_color_match_interval_frames() -> u32 {
    DEFAULT_COLOR_MATCH_INTERVAL_FRAMES
}
fn default_color_match_ema_alpha() -> f32 {
    DEFAULT_COLOR_MATCH_EMA_ALPHA
}
fn default_color_match_max_y_offset() -> f32 {
    DEFAULT_COLOR_MATCH_MAX_Y_OFFSET
}
fn default_color_gamma() -> f32 {
    DEFAULT_COLOR_GAMMA
}
fn default_color_match_max_chroma_offset() -> f32 {
    DEFAULT_COLOR_MATCH_MAX_CHROMA_OFFSET
}

/// Inclusive bound for [`Topology::ground_tilt_x`]/`ground_tilt_z`/
/// [`Topology::top_tilt_x`]/`top_tilt_z`.
pub const TILT_RANGE: f64 = 0.3;
/// Inclusive bounds for [`Topology::ground_tilt_band_width`]/
/// [`Topology::top_tilt_band_width`].
pub const TILT_BAND_WIDTH_RANGE: (f64, f64) = (0.09, 0.4);

/// Default tilt-correction band width - matches the value this band was
/// fixed at before the field existed, so existing calibrations render
/// unchanged.
pub const DEFAULT_TILT_BAND_WIDTH: f64 = 0.16;

fn default_tilt_band_width() -> f64 {
    DEFAULT_TILT_BAND_WIDTH
}

/// Identity value for [`Topology::color_grade_brightness`]/
/// `_saturation`/`_gamma`.
fn default_color_grade_neutral() -> f32 {
    1.0
}

/// Default unsharp-mask blur radius - matches [`Topology::sharpen_amount`]
/// defaulting to `0.0` (off) while still giving a sane radius once
/// sharpening is turned on.
fn default_sharpen_radius() -> f32 {
    1.0
}

/// The virtual camera's calibrated coordinate frame: the axis/orientation that
/// panning evolves *within*. Pan (yaw/pitch) and output framing (fov/size) are
/// runtime state and are deliberately NOT stored here.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Framing {
    /// Virtual-camera distance from the origin along X and Z; the camera sits
    /// at `[axis_offset, 0, axis_offset]`.
    pub axis_offset: f64,
    /// Rig tilt in radians (forward lean), straightens vertical lines at edges.
    #[serde(default)]
    pub tilt: f64,
    /// Rig roll in radians (lateral lean).
    #[serde(default)]
    pub roll: f64,
}

/// Playing-field region of interest for per-camera detection filtering.
///
/// A detection concern (consumed by `reco-autocam`), kept here transitionally;
/// it will move out of the calibration when detection config is extracted.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FieldRoi {
    /// Polygon vertices for the left camera, normalized `[0,1]`.
    #[serde(default)]
    pub left: Vec<[f64; 2]>,
    /// Polygon vertices for the right camera, normalized `[0,1]`.
    #[serde(default)]
    pub right: Vec<[f64; 2]>,
}

impl FieldRoi {
    /// Return a copy with both polygons densified through rectified
    /// space so their edges trace the true (curved, in raw-distorted
    /// space) field boundary instead of straight-lining between the few
    /// stored vertices. See [`crate::lens::densify_polygon`]'s doc
    /// comment for why the stored vertices alone aren't enough. Cheap
    /// to call once per calibration load (not meant to run per frame).
    pub fn densified(&self, left_lens: &Lens, right_lens: &Lens) -> FieldRoi {
        FieldRoi {
            left: crate::lens::densify_polygon(
                &self.left,
                left_lens,
                crate::lens::ROI_DENSIFY_SAMPLES_PER_EDGE,
            ),
            right: crate::lens::densify_polygon(
                &self.right,
                right_lens,
                crate::lens::ROI_DENSIFY_SAMPLES_PER_EDGE,
            ),
        }
    }
}

/// Goal-mouth geometry for goal-scored detection: one polygon per camera,
/// same raw-distorted-frame-normalized `[0,1]` space and per-camera
/// left/right convention as `FieldRoi` - a goal is edited in the same
/// lens-preview window as the field ROI, so it needs the same coordinate
/// space that window's other overlay already uses.
///
/// A polygon rather than a 2-point line: a line only bounds width, so a
/// ball lobbed over the crossbar at the same horizontal position as a
/// valid goal would be indistinguishable from one that went in. 4+ points
/// let the polygon also bound height, covering the actual goal-mouth
/// opening as it appears in that camera's frame.
///
/// A detection concern (consumed by `reco-autocam`, filtering raw
/// per-camera detections the same way `RoiFilteredDetector` already does
/// for `FieldRoi`), kept here transitionally like `FieldRoi`; it will move
/// out of the calibration when detection config is extracted.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GoalGeometry {
    /// Goal-mouth polygon vertices visible in the left camera, normalized
    /// `[0,1]`.
    #[serde(default)]
    pub left: Vec<[f64; 2]>,
    /// Goal-mouth polygon vertices visible in the right camera, normalized
    /// `[0,1]`.
    #[serde(default)]
    pub right: Vec<[f64; 2]>,
}

/// Default AI-tracking / panner settings saved alongside a calibration,
/// so opening it in a consumer (e.g. `reco-gui`'s Export dialog)
/// re-populates the AI Tracking controls instead of resetting to
/// hardcoded literals every session. Mirrors the tunable subset of
/// `reco_autocam::AutocamConfig` + `panners::FieldPannerConfig`, plus
/// (optionally, since 2026-10) the model path and the AI tracking / async
/// detect toggles, so a match re-opens exactly as it was exported. The
/// model path is machine-local: consumers apply it only when the file
/// exists on the current machine. Transitional (a detection/autocam
/// concern).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutocamDefaults {
    /// `"field"`, `"ball"`, or `"sweep"`.
    #[serde(default)]
    pub tracking_mode: String,
    /// Run the detector every N frames.
    #[serde(default)]
    pub detection_interval: u32,
    /// Ball tracker's player-anchor gate (radians) - see
    /// `reco_autocam::AutocamConfig::player_anchor_max_rad`.
    #[serde(default)]
    pub player_anchor_rad: f32,
    /// Lookahead buffer depth in seconds (0 = off).
    #[serde(default)]
    pub lookahead_secs: f64,
    /// Downconvert the lookahead pool to 8-bit for lower VRAM cost.
    #[serde(default)]
    pub lookahead_reduced_bit_depth: bool,
    /// Style preset name used as the panner config base.
    #[serde(default)]
    pub preset: String,
    /// `"action"` or `"frame_all"`.
    #[serde(default)]
    pub framing: String,
    /// Horizontal-only pan (hold pitch level).
    #[serde(default)]
    pub lock_pitch: bool,
    /// `"density"` or `"trimmed_mean"`.
    #[serde(default)]
    pub cluster_mode: String,
    /// Density-peak neighborhood / trim window, radians.
    #[serde(default)]
    pub cluster_bandwidth_rad: f32,
    /// Soft dead-zone radius, radians.
    #[serde(default)]
    pub dead_zone_rad: f32,
    /// Ball-vs-cluster blend weight (0..1).
    #[serde(default)]
    pub ball_weight: f32,
    /// Max panorama distance (radians) the ball may be from the player
    /// cluster and still blend into the aim ("Ball reach").
    #[serde(default)]
    pub ball_max_dist_from_cluster: f32,
    /// Extra margin (degrees, each side) held around the ball when the
    /// panner widens the FOV to keep it in frame ("Ball margin") - see
    /// `reco_autocam::panners::FieldPannerConfig::ball_frame_margin_deg`.
    /// A floor on the zoom, not an aim input: the FOV is widened to at
    /// least `2 * (ball offset + this)`, so the ball never sits flush
    /// against the viewport edge. Still bounded by `fov_wide`, which
    /// wins when the ball is far enough out. Defaults to the panner's
    /// own margin when absent from older saved data, not `0.0` (which
    /// would let the ball touch the frame edge).
    #[serde(default = "default_ball_frame_margin_deg")]
    pub ball_frame_margin_deg: f32,
    /// Tight / wide / default field-of-view, degrees.
    #[serde(default)]
    pub fov_tight: f32,
    #[serde(default)]
    pub fov_wide: f32,
    #[serde(default)]
    pub fov_default: f32,
    /// Zoom-target smoothing rate (EMA alpha per frame, `(0,1]`) - see
    /// `reco_autocam::panners::FieldPannerConfig::fov_alpha`. Governs how
    /// fast the dynamic FOV catches up to its computed target; the
    /// default (`0.01`, a ~3s time constant at 30fps) is often too slow
    /// to keep a fast, brief ball event in frame - see "Camera doesn't
    /// react fast enough" in `docs/ai-panner-tuning.md`. Defaults to
    /// `FieldPannerConfig`'s own default when absent from older saved
    /// data (not `0.0`, which would mean "never move").
    #[serde(default = "default_fov_alpha")]
    pub fov_alpha: f32,
    /// Cluster-position smoothing rate (EMA alpha per frame, `(0,1]`) -
    /// see `reco_autocam::panners::FieldPannerConfig::cluster_alpha`.
    /// Governs how fast the aim point catches up to the player cluster
    /// centroid. Same slow-default caveat as `fov_alpha`.
    #[serde(default = "default_cluster_alpha")]
    pub cluster_alpha: f32,
    /// Ball tracker's coast budget (seconds) - see
    /// `reco_autocam::AutocamConfig::ball_coast_secs`. Governs how long
    /// the tracker holds the last known ball position (e.g. through a
    /// brief field-ROI exit, like a throw-in) before declaring the track
    /// lost. Defaults to the ball tracker's own built-in budget (20
    /// frames at 30fps) when absent from older saved data, not `0.0`
    /// (which would mean "never coast").
    #[serde(default = "default_ball_coast_secs")]
    pub ball_coast_secs: f32,
    /// Max panorama distance (radians) at which the ball tracker may
    /// *start* a new track from the main player group - see
    /// `reco_autocam::AutocamConfig::ball_acquire_max_dist_from_cluster`.
    /// Rejects a stray ball from an adjacent pitch, which the
    /// player-anchor gate lets through because the people playing with
    /// it are tracked players too. `0.0` (the default, and what older
    /// saved data reads as) disables the gate; it never constrains an
    /// already established track.
    #[serde(default)]
    pub ball_acquire_max_dist_from_cluster: f32,
    /// Consecutively tracked frames before
    /// `ball_acquire_max_dist_from_cluster` arms itself, so the first
    /// acquisition of a match (a kickoff, always from the centre) is
    /// never blocked. Defaults to the tracker's own value when absent.
    #[serde(default = "default_ball_acquire_established_frames")]
    pub ball_acquire_established_frames: u32,
    /// Confidence needed to follow a ball detection across a long
    /// jump - see `reco_autocam::AutocamConfig::ball_jump_confidence`.
    #[serde(default = "default_ball_jump_confidence")]
    pub ball_jump_confidence: f32,
    /// Apparent ball speed limit in radians per processed frame - see
    /// `reco_autocam::AutocamConfig::ball_max_speed_rad_per_tick`.
    /// This is what stops the tracker flipping between two different
    /// balls; `0.0` disables it.
    #[serde(default = "default_ball_max_speed")]
    pub ball_max_speed: f32,
    /// Ignore ball detections above this world pitch (radians) - a
    /// neighbouring pitch's ball sits higher in frame than this
    /// match's own play can. `0.0` (the default, and what older saved
    /// data reads as) disables the filter. See
    /// `reco_autocam::AutocamConfig::ball_max_pitch`.
    #[serde(default)]
    pub ball_max_pitch: f32,
    /// Ignore players above this world pitch when forming the camera's
    /// action cluster - cuts out a neighbouring pitch's warm-up crowd,
    /// which can otherwise outnumber the match and pull the camera off
    /// it entirely. `0.0` (the default, and what older saved data
    /// reads as) counts every player. See
    /// `reco_autocam::panners::FieldPannerConfig::max_player_pitch`.
    #[serde(default)]
    pub max_player_pitch: f32,
    /// Seconds the camera keeps aiming at the ball's last known
    /// position after the tracker loses it, instead of swinging back to
    /// the players - see
    /// `reco_autocam::panners::FieldPannerConfig::ball_hold_secs`.
    /// `0.0` (the default) releases immediately.
    #[serde(default)]
    pub ball_hold_secs: f32,
    /// Detector confidence floor - see
    /// `reco_autocam::AutocamConfig::confidence_threshold`. A raw
    /// detection (any class) below this score never reaches the
    /// tracker. Was previously a hidden, hardcoded value (0.10 for
    /// Field/Sweep tracking, silently forced to 0.25 for Ball tracking
    /// regardless of this slider) - now always this one visible,
    /// user-controlled number for every mode; the old Ball-mode forcing
    /// is gone. Defaults to the old Field-mode floor (0.10) when absent
    /// from older saved data, not `0.0` (which would mean "accept
    /// every detection, however weak").
    #[serde(default = "default_confidence_threshold")]
    pub confidence_threshold: f32,
    /// AI contrast boost - see `reco_autocam::AutocamConfig::ai_contrast_boost`. CLAHE
    /// clip limit on the detector input; `0.0` (the default, and the
    /// value for data saved before this existed) is off. Files saved
    /// while it was briefly called "Fog mode" use the `fog_boost` key.
    #[serde(default, alias = "fog_boost")]
    pub ai_contrast_boost: f32,
    /// Coast carry time constant in seconds - see
    /// `reco_autocam::AutocamConfig::ball_coast_carry_secs`. A briefly
    /// undetected ball keeps moving along its recent velocity instead
    /// of freezing. `0.0` (the default, and the value for data saved
    /// before this existed) is off.
    #[serde(default)]
    pub ball_coast_carry_secs: f32,
    /// Comfort motion limit, view heights per second squared - see
    /// `reco_autocam::panners::FieldPannerConfig::comfort_accel`.
    /// `0.0` (the default, and the value for older saved data) is off.
    #[serde(default)]
    pub comfort_accel: f32,
    /// Comfort speed cap, view heights per second - see
    /// `reco_autocam::panners::FieldPannerConfig::comfort_speed`. `0.0`
    /// = no cap. Only used while `comfort_accel` is non-zero.
    #[serde(default)]
    pub comfort_speed: f32,
    /// Lookahead reactivity multiplier - see
    /// `reco_autocam::panners::FieldPannerConfig::lookahead_reactivity`.
    /// When lookahead is active, the base chase runs this many times
    /// more reactive (looser velocity clamp + faster velocity EMA)
    /// before the loop's centered smoother removes the resulting
    /// jitter lag-free. The `action` preset's `3.0` was found to
    /// visibly overshoot on a large, sudden target move ("AI sprints
    /// instead of easing") - `1.5` cut peak per-frame jump/swing ~45%
    /// with no measured cost to typical smoothness or ball-tracking
    /// presence. Defaults to `FieldPannerConfig`'s own base default
    /// (`2.5`, not the `action` preset's `3.0`) when absent from older
    /// saved data, matching the `fov_alpha`/`cluster_alpha` convention.
    #[serde(default = "default_lookahead_reactivity")]
    pub lookahead_reactivity: f32,
    /// Model the AI tracking used when this was saved. Machine-local: a
    /// consumer applies it only if the file exists on this machine (the
    /// user works from more than one PC with different paths) and keeps
    /// its own model otherwise, with a warning. `None` in files saved
    /// before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    /// The "AI Tracking" on/off toggle at save time. `None` = not saved
    /// (older file) - keep whatever the consumer has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// The "Async detect" toggle at save time. `None` = not saved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_detect: Option<bool>,
}

/// Export output settings saved alongside a calibration, so re-opening a
/// match restores the Export dialog's resolution, codec and quality.
/// The bitrate follows from these three (see
/// `reco_io::ffmpeg::encoder::nvenc_bitrate_mbps`), so it is not stored
/// separately. Strings use the same spelling as the CLI / GUI
/// (`"h264"`/`"hevc"`/`"av1"`, `"fast"`/`"balanced"`/`"high"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportDefaults {
    pub width: u32,
    pub height: u32,
    pub codec: String,
    pub quality: String,
}

/// Which recording the per-match parts of a setup were last set or
/// confirmed for, so a consumer can warn when a setup is reused on new
/// footage (e.g. copied from an earlier match) with a field ROI or sync
/// offset that belonged to the old one.
///
/// Each value is an opaque recording identifier chosen by the consumer
/// (`reco-gui` uses the first left-camera file name, which is unique per
/// recording for action cameras). `None` means "never stamped", e.g. a
/// setup written before this existed - a consumer should treat that as
/// unconfirmed, not as a match.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FootageStamps {
    /// Recording the `field_roi` was last edited or confirmed on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_roi: Option<String>,
    /// Recording the `sync_offset` was last detected, entered or
    /// confirmed on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync_offset: Option<String>,
}

impl FootageStamps {
    /// `true` when nothing is stamped (lets an untouched setup serialize
    /// without the key).
    pub fn is_empty(&self) -> bool {
        self.field_roi.is_none() && self.sync_offset.is_none()
    }
}

/// Manual pitch safety margin for AI tracking (world-space radians) -
/// two horizontal lines set by dragging directly on the stitched
/// panorama preview (`reco-gui`), where the black-wedge corner leak
/// this exists to work around is actually visible - unlike a single
/// raw camera frame, which never shows the stitch seam at all. Stored
/// pre-resolved (not e.g. a raw-frame pixel position) since the preview
/// drag already derives a world pitch via
/// `reco_core::geometry::unproject_screen_to_world`; no further
/// projection is needed at the point of use.
///
/// Applies ONLY to the AI director's output (see
/// `StitchCore::set_autocam_pitch_limits` in `reco-core`), never to
/// manual GUI panning - a deliberate, simpler alternative to the
/// automatic per-pitch coverage-clamp fix that was reverted after
/// breaking normal panning (see the `project_coverage_clamp_corner_leak`
/// investigation): rather than perfectly computing where the coverage
/// tapers, the user pulls the AI camera's own operating range in by
/// hand, away from the seam-adjacent region where the black wedge shows
/// up. A detection/autocam concern, kept here transitionally like
/// `FieldRoi`/`GoalGeometry`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct AutocamPitchLimits {
    /// World-space pitch (radians) the AI camera's aim may never go
    /// above. `None` = no ceiling.
    #[serde(default)]
    pub top_rad: Option<f32>,
    /// Mirror of [`Self::top_rad`] for the lower bound. `None` = no
    /// floor.
    #[serde(default)]
    pub bottom_rad: Option<f32>,
}

/// `FieldPannerConfig::default().fov_alpha` - kept in sync manually
/// since `AutocamDefaults` can't depend on `reco-autocam` (would be a
/// dependency cycle: reco-autocam already depends on reco-core).
fn default_fov_alpha() -> f32 {
    0.01
}

/// `FieldPannerConfig::default().cluster_alpha` - see [`default_fov_alpha`].
fn default_cluster_alpha() -> f32 {
    0.012
}

/// `FieldPannerConfig::default().lookahead_reactivity` - see
/// [`default_fov_alpha`].
fn default_lookahead_reactivity() -> f32 {
    2.5
}

/// `FieldPannerConfig::default().ball_frame_margin_deg` - a literal
/// mirror for the same crate-graph reason as [`default_ball_coast_secs`].
fn default_ball_frame_margin_deg() -> f32 {
    3.0
}

fn default_ball_coast_secs() -> f32 {
    // 20 frames at 30fps - reco_autocam::trackers::ball::DEFAULT_COAST_FRAMES's
    // own equivalent. reco-core can't depend on reco-autocam (wrong
    // direction in the crate graph), so this is a literal mirror - keep
    // in sync if that constant ever changes.
    20.0 / 30.0
}

/// The old Field/Sweep-mode hardcoded floor (see the doc comment on
/// `AutocamDefaults::confidence_threshold` for why this - not `0.0` -
/// is the right value for data saved before this field existed).
fn default_confidence_threshold() -> f32 {
    0.10
}

fn default_ball_jump_confidence() -> f32 {
    // Mirrors reco_autocam::trackers::ball::DEFAULT_JUMP_CONFIDENCE.
    0.5
}

fn default_ball_max_speed() -> f32 {
    // Mirrors reco_autocam::trackers::ball::DEFAULT_MAX_BALL_SPEED_RAD_PER_TICK.
    0.13
}

fn default_ball_acquire_established_frames() -> u32 {
    // Mirrors reco_autocam::trackers::ball::DEFAULT_ACQUIRE_ESTABLISHED_FRAMES
    // for the same crate-graph reason as `default_ball_coast_secs`.
    45
}

/// Scoreboard overlay settings saved alongside a calibration, so opening
/// it re-populates the SCOREBOARD card (reco-gui) instead of resetting to
/// defaults every session. Transitional (a reco-scoreboard concern, kept
/// here for the same "no upward dependency" reason as [`AutocamDefaults`]
/// - reco-core can't depend on reco-scoreboard).
///
/// References the Match Logger export and team logos by *file path*, not
/// embedded content - keeps this struct small regardless of image size or
/// event-log length (calibration files are capped at
/// `MAX_CALIBRATION_FILE_SIZE`) and always reflects whatever is currently
/// on disk at that path rather than a stale embedded copy. A moved or
/// deleted file is a soft failure for the consumer to surface, not a
/// reason to fail loading the rest of the calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreboardSettings {
    #[serde(default)]
    pub enabled: bool,
    /// Selected package id (e.g. `"football"`) - not an index, which
    /// could shift if packages are added/removed between sessions.
    #[serde(default)]
    pub package_id: String,
    /// Folder the package was opened from (the GUI's scoreboard "Open..."),
    /// so a setup comes back with its own design even when it is not an
    /// installed package. `None` = an installed package, found by
    /// `package_id`.
    #[serde(default)]
    pub package_dir: Option<PathBuf>,
    /// Absolute path to the last-loaded Match Logger export, if any.
    #[serde(default)]
    pub match_logger_path: Option<PathBuf>,
    /// Video-seconds <-> match-wall-clock sync anchor for that export -
    /// `None` until a `video_start` event or a manual "Set sync point"
    /// has actually established one.
    #[serde(default)]
    pub sync_event_ts_ms: Option<i64>,
    #[serde(default)]
    pub sync_video_seconds: f64,
    /// Where/how large the overlay appears in the output frame - see
    /// `crate::render::overlay::OverlayPlacement`.
    #[serde(default)]
    pub placement: crate::render::overlay::OverlayPlacement,
    #[serde(default)]
    pub home_logo_path: Option<PathBuf>,
    #[serde(default)]
    pub away_logo_path: Option<PathBuf>,
    /// CSS `font-family` value, e.g. `"Georgia, serif"`. Empty = package
    /// default.
    #[serde(default)]
    pub font_family: String,
    #[serde(default = "default_scoreboard_logo_size_px")]
    pub logo_size_px: f32,
    /// Display name of the chosen banner-color preset (e.g. `"Navy"`) -
    /// empty = package default. Kept as the preset name rather than a raw
    /// color so a future preset-list change doesn't strand old values.
    #[serde(default)]
    pub banner_color_name: String,
    /// Whether the "Auto-cut kickoff lead-in + pauses" toggle was on.
    #[serde(default)]
    pub derive_cut_ranges: bool,
    /// Seconds of play kept *before* each derived pause cut, so the trim
    /// doesn't clip right up against the moment play stopped.
    #[serde(default = "default_autocut_margin_secs")]
    pub cut_lead_secs: f32,
    /// Seconds of play kept *after* each derived pause cut, same idea on
    /// the resume side.
    #[serde(default = "default_autocut_margin_secs")]
    pub cut_trail_secs: f32,
    /// Seconds kept before kickoff by the pre-roll trim (a `--start-time`
    /// seek, not a cut range - see reco-gui's `derived_start_secs`).
    #[serde(default = "default_autocut_margin_secs")]
    pub kickoff_lead_secs: f32,
    /// Seconds kept after the final whistle by the post-match trim (a
    /// `--end-time` seek - see reco-gui's `derived_end_secs`).
    #[serde(default = "default_autocut_margin_secs")]
    pub match_end_trail_secs: f32,
    /// Seconds of build-up kept *before* each logged goal by the
    /// highlights export (reco-gui's `derived_goal_windows`).
    ///
    /// Deliberately larger than its trail counterpart: the operator taps
    /// the goal button after seeing the ball go in, so the logged
    /// timestamp already trails the moment, and the move worth watching
    /// started before that.
    ///
    /// Note that the highlights *toggle* itself is not stored here, only
    /// its margins. Restoring it as "on" would turn the next session's
    /// ordinary export into a two-minute reel without anyone asking for
    /// it - a far worse surprise than re-ticking a checkbox.
    #[serde(default = "default_highlight_lead_secs")]
    pub highlight_lead_secs: f32,
    /// Seconds kept *after* each logged goal - long enough for the
    /// celebration, which is all that follows.
    #[serde(default = "default_highlight_trail_secs")]
    pub highlight_trail_secs: f32,
    /// Seconds of the dip to black between two highlight clips: the
    /// picture fades out over this long at the end of one clip and back
    /// in over this long at the start of the next (no caption, no extra
    /// screen time). `0.0` = a hard cut.
    #[serde(default = "default_highlight_fade_secs")]
    pub highlight_fade_secs: f32,
    /// Seconds kept *before* each operator-flagged `highlight` moment
    /// (big chance, save - exciting play that is not a goal).
    #[serde(default = "default_chance_lead_secs")]
    pub highlight_chance_lead_secs: f32,
    /// Seconds kept *after* each flagged highlight. Shorter than the goal
    /// trail: there is no celebration to cover.
    #[serde(default = "default_chance_trail_secs")]
    pub highlight_chance_trail_secs: f32,
}

fn default_chance_lead_secs() -> f32 {
    12.0
}

fn default_chance_trail_secs() -> f32 {
    6.0
}

/// Default dip to black between highlight clips - short enough not to
/// eat into a clip's build-up.
pub const DEFAULT_HIGHLIGHT_FADE_SECS: f32 = 0.5;

fn default_highlight_fade_secs() -> f32 {
    DEFAULT_HIGHLIGHT_FADE_SECS
}

fn default_scoreboard_logo_size_px() -> f32 {
    34.0
}

/// Default context kept at every auto-derived trim boundary. One value
/// for all four margins: they start out symmetric and are only split so
/// each can be tuned independently.
fn default_autocut_margin_secs() -> f32 {
    2.0
}

/// Default build-up kept before a logged goal. See
/// [`ScoreboardSettings::highlight_lead_secs`] for why it is not
/// symmetric with the trail.
fn default_highlight_lead_secs() -> f32 {
    15.0
}

/// Default celebration kept after a logged goal.
fn default_highlight_trail_secs() -> f32 {
    10.0
}

/// The calibration document: canonical, serializable source of truth.
///
/// Everything the stitch needs to turn source frames into a panorama. Plain
/// data - the runtime objects are derived from it (see the module docs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Calibration {
    /// Document schema version. Counts revisions of this format family
    /// (the retired "match" format predates versioning); `from_file`
    /// rejects versions this build does not understand.
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    /// Program that wrote the file (`RECO Panopitch <version>`). Absent in
    /// files saved before this field existed; set on load, so a re-saved
    /// file always carries it. Files naming a different program are
    /// rejected by [`Calibration::from_file`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator: Option<String>,
    /// Per-source optical models, one per camera (index 0 = left, 1 = right for
    /// the L-shape). `Vec` so N-camera rigs need no shape change.
    pub lenses: Vec<Lens>,
    /// 3D placement of the source planes + the seam.
    pub topology: Topology,
    /// The virtual camera's calibrated coordinate frame.
    pub framing: Framing,
    /// Temporal sync offset in frames (positive = right video ahead). Consumed
    /// by `reco-io` decode pairing; transitional, moves to the synchronizer.
    #[serde(default)]
    pub sync_offset: i64,
    /// Optional per-camera detection ROI. Transitional (a detection concern).
    #[serde(default)]
    pub field_roi: Option<FieldRoi>,
    /// Optional goal-mouth polygons for goal detection, in panorama
    /// yaw/pitch space. Transitional (a detection concern).
    #[serde(default)]
    pub goal_geometry: Option<GoalGeometry>,
    /// Optional saved AI-tracking / panner defaults. Transitional (a
    /// detection/autocam concern).
    #[serde(default)]
    pub autocam_defaults: Option<AutocamDefaults>,
    /// Optional manual pitch safety margin restricting where the AI
    /// director may aim. Transitional (a detection/autocam concern).
    #[serde(default)]
    pub autocam_pitch_limits: Option<AutocamPitchLimits>,
    /// Optional saved scoreboard overlay settings. Transitional (a
    /// reco-scoreboard concern).
    #[serde(default)]
    pub scoreboard: Option<ScoreboardSettings>,
    /// Optional saved export output settings (resolution, codec,
    /// quality). Transitional (an export concern).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_defaults: Option<ExportDefaults>,
    /// Which recording the field ROI and sync offset belong to. See
    /// [`FootageStamps`]. Transitional (a consumer/workflow concern).
    #[serde(default, skip_serializing_if = "FootageStamps::is_empty")]
    pub footage_stamps: FootageStamps,
}

/// Maximum calibration file size (1 MB).
const MAX_CALIBRATION_FILE_SIZE: u64 = 1_048_576;

impl Calibration {
    /// Assemble a calibration from its parts (current schema version, no sync
    /// offset, no ROI, no goal geometry).
    pub fn new(lenses: Vec<Lens>, topology: Topology, framing: Framing) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            generator: Some(current_generator()),
            lenses,
            topology,
            framing,
            sync_offset: 0,
            field_roi: None,
            goal_geometry: None,
            autocam_defaults: None,
            autocam_pitch_limits: None,
            scoreboard: None,
            export_defaults: None,
            footage_stamps: FootageStamps::default(),
        }
    }

    /// Load and validate a calibration from a JSON file.
    pub fn from_file(path: &std::path::Path) -> Result<Self, CalibrationLoadError> {
        use std::io::Read;

        let file = std::fs::File::open(path).map_err(|e| CalibrationLoadError::Io {
            path: path.display().to_string(),
            source: e,
        })?;

        // Read up to MAX+1 bytes atomically to detect oversize without a TOCTOU race.
        let mut json = String::new();
        file.take(MAX_CALIBRATION_FILE_SIZE + 1)
            .read_to_string(&mut json)
            .map_err(|e| CalibrationLoadError::Io {
                path: path.display().to_string(),
                source: e,
            })?;

        if json.len() as u64 > MAX_CALIBRATION_FILE_SIZE {
            return Err(CalibrationLoadError::TooLarge {
                size: json.len() as u64,
                max: MAX_CALIBRATION_FILE_SIZE,
            });
        }

        let value: serde_json::Value = serde_json::from_str(&json)?;
        if let Some(obj) = value.as_object() {
            // Legacy 'match' document, detected by its top-level keys (a
            // substring scan would false-positive on nested strings and
            // mask real parse errors).
            if obj.contains_key("left_uniforms") || obj.contains_key("params") {
                return Err(CalibrationLoadError::LegacyMatchFormat);
            }
            // Written by another program (for example upstream Reco):
            // setup files are not interchangeable, so say so up front
            // instead of failing on some arbitrary field later.
            if let Some(generator) = obj.get("generator").and_then(|g| g.as_str())
                && !generator.starts_with(GENERATOR_NAME)
            {
                return Err(CalibrationLoadError::ForeignGenerator {
                    generator: generator.to_owned(),
                });
            }
            // A current-format document carrying stray legacy keys would
            // otherwise parse cleanly with the real fields silently
            // defaulted to zero (serde ignores unknown keys) - the seam
            // alignment would vanish with no diagnostics. Fail loud.
            const LEGACY_TOPOLOGY_KEYS: [&str; 5] = ["xTy", "xRz", "zRx", "xRx", "zRz"];
            let topology_keys = obj.get("topology").and_then(|t| t.as_object());
            let stray = LEGACY_TOPOLOGY_KEYS
                .iter()
                .find(|k| topology_keys.is_some_and(|t| t.contains_key(**k)))
                .or_else(|| {
                    ["rig_tilt", "rig_roll", "cameraAxisOffset"]
                        .iter()
                        .find(|k| obj.contains_key(**k))
                        .map(|k| k as _)
                });
            if let Some(key) = stray {
                return Err(CalibrationLoadError::LegacyKey {
                    key: (*key).to_owned(),
                });
            }
        }
        let mut cal: Self = serde_json::from_value(value)?;
        cal.generator = Some(current_generator());
        // Fail loud on files from a newer reco rather than silently
        // misreading fields a future schema revision may have reshaped.
        if cal.schema_version != SCHEMA_VERSION {
            return Err(CalibrationLoadError::UnsupportedSchemaVersion {
                found: cal.schema_version,
            });
        }
        cal.validate()?;
        Ok(cal)
    }

    /// Save the calibration to a JSON file (pretty-printed).
    pub fn to_file(&self, path: &std::path::Path) -> Result<(), std::io::Error> {
        std::fs::write(path, self.to_json_pretty())
    }

    /// Serialize to a pretty-printed JSON string.
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("Calibration is always serializable")
    }

    /// Validate all parameters before they are used to build runtime geometry.
    ///
    /// Catches malformed values that would otherwise cause GPU hangs, shader
    /// division-by-zero, or excessive allocations. Returns the first error found.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        if self.lenses.is_empty() {
            return Err(CalibrationError::NoLenses);
        }
        // The L-shape topology hard-indexes lenses[0] and lenses[1] at
        // render time; reject any other count here with a typed error
        // rather than panicking out-of-bounds downstream.
        if self.lenses.len() != 2 {
            return Err(CalibrationError::ExpectedTwoLenses {
                found: self.lenses.len(),
            });
        }
        for (i, lens) in self.lenses.iter().enumerate() {
            validate_lens(lens, i)?;
        }
        validate_topology(&self.topology)?;
        validate_framing(&self.framing)?;
        if self.sync_offset < -MAX_SYNC_OFFSET_FRAMES || self.sync_offset > MAX_SYNC_OFFSET_FRAMES {
            return Err(CalibrationError::SyncOffsetOutOfRange {
                value: self.sync_offset,
                min: -MAX_SYNC_OFFSET_FRAMES,
                max: MAX_SYNC_OFFSET_FRAMES,
            });
        }
        Ok(())
    }
}

/// Errors from loading a calibration file.
#[derive(Debug, Error)]
pub enum CalibrationLoadError {
    /// File I/O error.
    #[error("cannot read calibration file '{path}': {source}")]
    Io {
        /// Path that failed to read.
        path: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// File exceeds the maximum allowed size.
    #[error("calibration file too large ({size} bytes, max {max})")]
    TooLarge {
        /// Actual file size in bytes.
        size: u64,
        /// Maximum allowed size.
        max: u64,
    },
    /// JSON parse error.
    #[error(
        "invalid calibration JSON: {0}. If this file was made by another          program (for example upstream Reco) it cannot be used here;          re-run Auto Calibrate"
    )]
    Parse(#[from] serde_json::Error),
    /// A legacy "match" format calibration was detected. That pre-versioning
    /// wire shape (`left_uniforms`/`cameraAxisOffset`) is no longer
    /// supported; `schema_version` counts revisions of the current format
    /// family and starts at 1.
    ///
    /// Transitional: we sniff the old wire shape only to give a clear
    /// message instead of a raw `missing field lenses`. Remove a few
    /// releases after the cutover.
    #[error(
        "legacy 'match' format calibration is no longer supported; \
         re-run `reco calibrate` to produce a current calibration file"
    )]
    LegacyMatchFormat,
    /// A current-format document carries a legacy key that serde would
    /// silently ignore, defaulting the real field to zero.
    #[error(
        "calibration contains the legacy key '{key}', which the current \
         schema would silently ignore; rename it to its snake_case \
         equivalent or re-run `reco calibrate`"
    )]
    LegacyKey {
        /// The offending key as found in the file.
        key: String,
    },
    /// The file declares a schema version this build does not understand.
    #[error(
        "calibration schema version {found} is newer than this reco \
         supports ({SCHEMA_VERSION}); upgrade reco or re-run `reco calibrate`"
    )]
    UnsupportedSchemaVersion {
        /// The `schema_version` the file declared.
        found: u32,
    },
    /// The file was written by a different program.
    #[error(
        "this file was not made by {GENERATOR_NAME} (made by: {generator});          setup files are not interchangeable with other programs,          re-run Auto Calibrate"
    )]
    ForeignGenerator {
        /// The `generator` string the file declared.
        generator: String,
    },
    /// Calibration values are invalid.
    #[error(transparent)]
    Invalid(#[from] CalibrationError),
}

/// Validate one lens's intrinsics.
fn validate_lens(lens: &Lens, index: usize) -> Result<(), CalibrationError> {
    for (field, value) in [("width", lens.width), ("height", lens.height)] {
        if value == 0 {
            return Err(CalibrationError::ZeroDimension {
                index,
                field,
                value,
            });
        }
        if value > MAX_DIM {
            return Err(CalibrationError::DimensionTooLarge {
                index,
                field,
                value,
                max: MAX_DIM,
            });
        }
    }

    for (name, val) in [("fx", lens.fx), ("fy", lens.fy)] {
        if !val.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: format!("lens[{index}].{name}"),
                value: format!("{val}"),
            });
        }
        if val <= EPSILON {
            return Err(CalibrationError::FocalLengthTooSmall {
                field: format!("lens[{index}].{name}"),
                value: val,
                epsilon: EPSILON,
            });
        }
    }

    for (name, val) in [("cx", lens.cx), ("cy", lens.cy)] {
        if !val.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: format!("lens[{index}].{name}"),
                value: format!("{val}"),
            });
        }
    }

    for (i, coeff) in lens.distortion.iter().enumerate() {
        if !coeff.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: format!("lens[{index}].distortion[{i}]"),
                value: format!("{coeff}"),
            });
        }
    }

    if !lens.correction.is_finite() {
        return Err(CalibrationError::NonFiniteFloat {
            field: format!("lens[{index}].correction"),
            value: format!("{}", lens.correction),
        });
    }
    // The shader interprets negative correction as its raw-bypass debug
    // mode and the CPU path would extrapolate the KB4 lerp - reject
    // anything outside the documented [0, 1] blend range.
    if !(0.0..=1.0).contains(&lens.correction) {
        return Err(CalibrationError::OutOfRange {
            field: format!("lens[{index}].correction"),
            value: lens.correction as f64,
            min: 0.0,
            max: 1.0,
        });
    }

    Ok(())
}

/// Validate the topology parameters.
fn validate_topology(t: &Topology) -> Result<(), CalibrationError> {
    if !t.intersect.is_finite() {
        return Err(CalibrationError::NonFiniteFloat {
            field: "topology.intersect".to_owned(),
            value: format!("{}", t.intersect),
        });
    }
    if !(0.0..=1.0).contains(&t.intersect) {
        return Err(CalibrationError::IntersectOutOfRange { value: t.intersect });
    }

    for (name, val) in [
        ("topology.x_ty", t.x_ty),
        ("topology.x_rz", t.x_rz),
        ("topology.x_rx", t.x_rx),
        ("topology.z_rx", t.z_rx),
        ("topology.z_rz", t.z_rz),
    ] {
        if !val.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: name.to_owned(),
                value: format!("{val}"),
            });
        }
    }

    if !t.blend_width.is_finite() {
        return Err(CalibrationError::NonFiniteFloat {
            field: "topology.blend_width".to_owned(),
            value: format!("{}", t.blend_width),
        });
    }
    // The seam smoothstep needs ordered edges; outside [0, 1] the blend
    // is meaningless (the old ViewportConfig::validate enforced this).
    if !(0.0..=1.0).contains(&t.blend_width) {
        return Err(CalibrationError::OutOfRange {
            field: "topology.blend_width".to_owned(),
            value: t.blend_width as f64,
            min: 0.0,
            max: 1.0,
        });
    }

    if !t.seam_offset.is_finite() {
        return Err(CalibrationError::NonFiniteFloat {
            field: "topology.seam_offset".to_owned(),
            value: format!("{}", t.seam_offset),
        });
    }
    // Bounded to a safe range within the coverage the geometry already
    // guarantees - well past this and the shift itself (not the smoothstep
    // math) starts pushing the visible seam into unrelated content.
    if !SEAM_OFFSET_RANGE.contains(&t.seam_offset) {
        return Err(CalibrationError::OutOfRange {
            field: "topology.seam_offset".to_owned(),
            value: t.seam_offset as f64,
            min: *SEAM_OFFSET_RANGE.start() as f64,
            max: *SEAM_OFFSET_RANGE.end() as f64,
        });
    }

    for (name, val) in [
        ("topology.color_match_band_width", t.color_match_band_width),
        ("topology.color_match_ema_alpha", t.color_match_ema_alpha),
        (
            "topology.color_match_max_y_offset",
            t.color_match_max_y_offset,
        ),
        (
            "topology.color_match_max_chroma_offset",
            t.color_match_max_chroma_offset,
        ),
    ] {
        if !val.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: name.to_owned(),
                value: format!("{val}"),
            });
        }
    }

    for (name, val) in [
        ("topology.ground_tilt_x", t.ground_tilt_x),
        ("topology.ground_tilt_z", t.ground_tilt_z),
        ("topology.top_tilt_x", t.top_tilt_x),
        ("topology.top_tilt_z", t.top_tilt_z),
    ] {
        if !val.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: name.to_owned(),
                value: format!("{val}"),
            });
        }
        if !(-TILT_RANGE..=TILT_RANGE).contains(&val) {
            return Err(CalibrationError::OutOfRange {
                field: name.to_owned(),
                value: val,
                min: -TILT_RANGE,
                max: TILT_RANGE,
            });
        }
    }

    for (name, val) in [
        ("topology.ground_tilt_band_width", t.ground_tilt_band_width),
        ("topology.top_tilt_band_width", t.top_tilt_band_width),
    ] {
        if !val.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: name.to_owned(),
                value: format!("{val}"),
            });
        }
        if !(TILT_BAND_WIDTH_RANGE.0..=TILT_BAND_WIDTH_RANGE.1).contains(&val) {
            return Err(CalibrationError::OutOfRange {
                field: name.to_owned(),
                value: val,
                min: TILT_BAND_WIDTH_RANGE.0,
                max: TILT_BAND_WIDTH_RANGE.1,
            });
        }
    }

    if !t.dehaze_strength.is_finite() {
        return Err(CalibrationError::NonFiniteFloat {
            field: "topology.dehaze_strength".to_owned(),
            value: format!("{}", t.dehaze_strength),
        });
    }
    if !DEHAZE_STRENGTH_RANGE.contains(&t.dehaze_strength) {
        return Err(CalibrationError::OutOfRange {
            field: "topology.dehaze_strength".to_owned(),
            value: t.dehaze_strength as f64,
            min: *DEHAZE_STRENGTH_RANGE.start() as f64,
            max: *DEHAZE_STRENGTH_RANGE.end() as f64,
        });
    }
    if !t.dehaze_keep_light.is_finite() {
        return Err(CalibrationError::NonFiniteFloat {
            field: "topology.dehaze_keep_light".to_owned(),
            value: format!("{}", t.dehaze_keep_light),
        });
    }
    if !DEHAZE_KEEP_LIGHT_RANGE.contains(&t.dehaze_keep_light) {
        return Err(CalibrationError::OutOfRange {
            field: "topology.dehaze_keep_light".to_owned(),
            value: t.dehaze_keep_light as f64,
            min: *DEHAZE_KEEP_LIGHT_RANGE.start() as f64,
            max: *DEHAZE_KEEP_LIGHT_RANGE.end() as f64,
        });
    }

    Ok(())
}

/// Validate the framing parameters.
fn validate_framing(f: &Framing) -> Result<(), CalibrationError> {
    if !f.axis_offset.is_finite() {
        return Err(CalibrationError::NonFiniteFloat {
            field: "framing.axis_offset".to_owned(),
            value: format!("{}", f.axis_offset),
        });
    }
    if f.axis_offset <= EPSILON {
        return Err(CalibrationError::AxisOffsetTooSmall {
            value: f.axis_offset,
            epsilon: EPSILON,
        });
    }

    for (name, val) in [("framing.tilt", f.tilt), ("framing.roll", f.roll)] {
        if !val.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: name.to_owned(),
                value: format!("{val}"),
            });
        }
    }

    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn sample_json() -> &'static str {
        r#"{
            "schema_version": 1,
            "lenses": [
                { "id": "test-cam", "width": 3840, "height": 2160,
                  "fx": 1796.32, "fy": 1797.22, "cx": 1919.37, "cy": 1063.17,
                  "distortion": [0.0342, 0.0677, -0.0741, 0.0299], "correction": 1.0 },
                { "id": "test-cam", "width": 3840, "height": 2160,
                  "fx": 1796.32, "fy": 1797.22, "cx": 1919.37, "cy": 1063.17,
                  "distortion": [0.0342, 0.0677, -0.0741, 0.0299], "correction": 1.0 }
            ],
            "topology": { "intersect": 0.5446, "x_ty": 0.00476, "x_rz": 0.00753,
                          "z_rx": -0.00431, "blend_width": 0.05 },
            "framing": { "axis_offset": 0.2398, "tilt": 0.0, "roll": 0.0 }
        }"#
    }

    #[test]
    fn parse_calibration_json() {
        let cal: Calibration = serde_json::from_str(sample_json()).unwrap();
        assert_eq!(cal.lenses.len(), 2);
        assert_eq!(cal.lenses[0].width, 3840);
        assert_eq!(cal.lenses[0].distortion.len(), 4);
        assert!((cal.framing.axis_offset - 0.2398).abs() < 1e-4);
        assert!((cal.topology.intersect - 0.5446).abs() < 1e-4);
        assert!(cal.field_roi.is_none());
        cal.validate().unwrap();
    }

    #[test]
    fn json_round_trips() {
        // Set every serde-defaulted field to a NON-default value so the
        // round-trip actually catches a dropped or renamed field (a
        // default-valued field survives even if serialization drops it).
        let mut cal = valid_cal();
        cal.lenses[0].correction = 0.0;
        cal.topology.blend_width = 0.123;
        cal.topology.blend_flip_direction = true;
        cal.topology.seam_offset = -0.077;
        cal.topology.multiband_blend_enabled = true;
        cal.topology.ground_tilt_x = -0.09;
        cal.topology.ground_tilt_z = -0.085;
        cal.topology.top_tilt_x = 0.05;
        cal.topology.top_tilt_z = -0.04;
        cal.topology.ground_tilt_band_width = 0.2;
        cal.topology.top_tilt_band_width = 0.18;
        cal.framing.tilt = 0.3;
        cal.framing.roll = -0.12;
        cal.sync_offset = 67;

        let json = cal.to_json_pretty();
        let back: Calibration = serde_json::from_str(&json).unwrap();
        assert_eq!(back.lenses.len(), cal.lenses.len());
        assert!((back.lenses[0].correction - 0.0).abs() < 1e-6);
        assert!((back.topology.blend_width - 0.123).abs() < 1e-6);
        assert!(back.topology.blend_flip_direction);
        assert!((back.topology.seam_offset + 0.077).abs() < 1e-6);
        assert!(back.topology.multiband_blend_enabled);
        assert!((back.topology.ground_tilt_x + 0.09).abs() < 1e-9);
        assert!((back.topology.ground_tilt_z + 0.085).abs() < 1e-9);
        assert!((back.topology.top_tilt_x - 0.05).abs() < 1e-9);
        assert!((back.topology.top_tilt_z + 0.04).abs() < 1e-9);
        assert!((back.topology.ground_tilt_band_width - 0.2).abs() < 1e-9);
        assert!((back.topology.top_tilt_band_width - 0.18).abs() < 1e-9);
        assert!((back.topology.intersect - cal.topology.intersect).abs() < 1e-9);
        assert!((back.framing.axis_offset - cal.framing.axis_offset).abs() < 1e-9);
        assert!((back.framing.tilt - 0.3).abs() < 1e-9);
        assert!((back.framing.roll + 0.12).abs() < 1e-9);
        assert_eq!(back.sync_offset, 67);
    }

    #[test]
    fn export_defaults_and_autocam_extras_round_trip() {
        let mut cal = valid_cal();
        cal.export_defaults = Some(ExportDefaults {
            width: 2560,
            height: 1440,
            codec: "hevc".into(),
            quality: "high".into(),
        });
        let json = serde_json::to_string(&cal).unwrap();
        let back: Calibration = serde_json::from_str(&json).unwrap();
        assert_eq!(back.export_defaults, cal.export_defaults);
        // Older files have neither field and must still load.
        let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
        v.as_object_mut().unwrap().remove("export_defaults");
        let old: Calibration = serde_json::from_value(v).unwrap();
        assert!(old.export_defaults.is_none());
    }

    #[test]
    fn parse_calibration_with_field_roi() {
        let mut cal: Calibration = serde_json::from_str(sample_json()).unwrap();
        cal.field_roi = Some(FieldRoi {
            left: vec![[0.49, 0.90], [0.33, 0.73], [0.42, 0.58]],
            right: vec![[0.63, 0.85], [0.78, 0.68], [0.55, 0.60]],
        });
        let json = cal.to_json_pretty();
        let back: Calibration = serde_json::from_str(&json).unwrap();
        let roi = back.field_roi.as_ref().unwrap();
        assert_eq!(roi.left.len(), 3);
        assert!((roi.right[1][1] - 0.68).abs() < 1e-6);
    }

    #[test]
    fn field_roi_densified_expands_both_sides_independently() {
        let lens = Lens::fisheye(
            3840,
            2880,
            1457.07373046875,
            1457.07373046875,
            1920.0,
            1440.0,
            [
                0.15513110160827637,
                0.1371408998966217,
                -0.0938614010810852,
                0.0041704000905156136,
            ],
        );
        let roi = FieldRoi {
            left: vec![[0.49, 0.90], [0.33, 0.73], [0.42, 0.58]],
            right: vec![[0.63, 0.85], [0.78, 0.68], [0.55, 0.60]],
        };
        let dense = roi.densified(&lens, &lens);
        assert!(dense.left.len() > roi.left.len());
        assert!(dense.right.len() > roi.right.len());
        // Original vertices are preserved on both sides, not just one.
        for v in &roi.left {
            assert!(dense.left.contains(v));
        }
        for v in &roi.right {
            assert!(dense.right.contains(v));
        }
    }

    #[test]
    fn field_roi_densified_leaves_a_too_short_polygon_unchanged() {
        let lens = Lens::fisheye(
            3840,
            2880,
            1457.0,
            1457.0,
            1920.0,
            1440.0,
            [0.1, 0.0, 0.0, 0.0],
        );
        // < 3 points matches RoiFilteredDetector's own "no filter" case -
        // densifying an already-meaningless polygon should stay a no-op.
        let roi = FieldRoi {
            left: vec![[0.1, 0.1], [0.9, 0.9]],
            right: vec![],
        };
        let dense = roi.densified(&lens, &lens);
        assert_eq!(dense.left, roi.left);
        assert_eq!(dense.right, roi.right);
    }

    #[test]
    fn parse_calibration_with_goal_geometry() {
        let mut cal: Calibration = serde_json::from_str(sample_json()).unwrap();
        assert!(cal.goal_geometry.is_none());
        cal.goal_geometry = Some(GoalGeometry {
            left: vec![[0.05, 0.30], [0.05, 0.75], [0.22, 0.75], [0.22, 0.30]],
            right: vec![[0.78, 0.32], [0.78, 0.70], [0.95, 0.70], [0.95, 0.32]],
        });
        let json = cal.to_json_pretty();
        let back: Calibration = serde_json::from_str(&json).unwrap();
        let goal = back.goal_geometry.as_ref().unwrap();
        assert_eq!(goal.left.len(), 4);
        assert!((goal.right[2][1] - 0.70).abs() < 1e-9);
    }

    #[test]
    fn old_calibration_without_autocam_defaults_still_parses() {
        // sample_json() predates this field entirely - #[serde(default)]
        // must let it parse as None rather than erroring.
        let cal: Calibration = serde_json::from_str(sample_json()).unwrap();
        assert!(cal.autocam_defaults.is_none());
    }

    #[test]
    fn parse_calibration_with_autocam_defaults() {
        let mut cal: Calibration = serde_json::from_str(sample_json()).unwrap();
        cal.autocam_defaults = Some(AutocamDefaults {
            tracking_mode: "field".into(),
            detection_interval: 3,
            player_anchor_rad: 0.35,
            ball_coast_secs: 1.5,
            ball_acquire_max_dist_from_cluster: 0.0,
            ball_acquire_established_frames: 45,
            ball_jump_confidence: 0.5,
            ball_max_speed: 0.13,
            ball_max_pitch: 0.0,
            max_player_pitch: 0.0,
            ball_hold_secs: 0.0,
            lookahead_secs: 0.5,
            lookahead_reduced_bit_depth: true,
            preset: "action".into(),
            framing: "action".into(),
            lock_pitch: false,
            cluster_mode: "trimmed_mean".into(),
            cluster_bandwidth_rad: 0.30,
            dead_zone_rad: 0.05,
            ball_weight: 0.35,
            ball_max_dist_from_cluster: 1.0,
            ball_frame_margin_deg: 5.0,
            fov_tight: 20.0,
            fov_wide: 70.0,
            fov_default: 34.0,
            fov_alpha: 0.05,
            cluster_alpha: 0.05,
            confidence_threshold: 0.3,
            ai_contrast_boost: 3.0,
            ball_coast_carry_secs: 2.0,
            comfort_accel: 0.2,
            comfort_speed: 0.65,
            lookahead_reactivity: 1.5,
            model_path: None,
            enabled: None,
            async_detect: None,
        });
        let json = cal.to_json_pretty();
        let back: Calibration = serde_json::from_str(&json).unwrap();
        let ac = back.autocam_defaults.as_ref().unwrap();
        assert_eq!(ac.tracking_mode, "field");
        assert_eq!(ac.cluster_mode, "trimmed_mean");
        assert!((ac.player_anchor_rad - 0.35).abs() < 1e-6);
        assert!((ac.ball_max_dist_from_cluster - 1.0).abs() < 1e-6);
        assert!((ac.ball_frame_margin_deg - 5.0).abs() < 1e-6);
        assert!((ac.fov_wide - 70.0).abs() < 1e-6);
        assert!(ac.lookahead_reduced_bit_depth);
        assert!((ac.fov_alpha - 0.05).abs() < 1e-6);
        assert!((ac.cluster_alpha - 0.05).abs() < 1e-6);
        assert!((ac.confidence_threshold - 0.3).abs() < 1e-6);
        assert!((ac.lookahead_reactivity - 1.5).abs() < 1e-6);
    }

    /// A calibration saved before `ball_frame_margin_deg` existed must
    /// read as the panner's own margin, not `0.0`. Zero is a legal value
    /// (ball allowed flush against the frame edge), so a plain
    /// `#[serde(default)]` would silently change the framing of every
    /// pre-existing calibration instead of leaving it alone.
    /// Setups saved while the AI contrast boost was called "Fog mode"
    /// still load their value.
    #[test]
    fn autocam_defaults_reads_old_fog_boost_key() {
        let old = r#"{ "tracking_mode": "field", "fog_boost": 3.0 }"#;
        let ac: AutocamDefaults = serde_json::from_str(old).unwrap();
        assert!((ac.ai_contrast_boost - 3.0).abs() < 1e-6);
        let missing: AutocamDefaults =
            serde_json::from_str(r#"{ "tracking_mode": "field" }"#).unwrap();
        assert_eq!(missing.ai_contrast_boost, 0.0);
        assert_eq!(missing.ball_coast_carry_secs, 0.0);
        assert_eq!(missing.comfort_accel, 0.0);
        assert_eq!(missing.comfort_speed, 0.0);
    }

    #[test]
    fn autocam_defaults_ball_frame_margin_falls_back_for_old_files() {
        let old = r#"{
            "tracking_mode": "field",
            "ball_max_dist_from_cluster": 1.0,
            "fov_wide": 70.0
        }"#;
        let ac: AutocamDefaults = serde_json::from_str(old).unwrap();
        assert!(
            (ac.ball_frame_margin_deg - 3.0).abs() < 1e-6,
            "old calibrations must inherit the panner's 3 deg margin, got {}",
            ac.ball_frame_margin_deg
        );
    }

    #[test]
    fn old_calibration_without_autocam_pitch_limits_still_parses() {
        // sample_json() predates this field entirely - #[serde(default)]
        // must let it parse as None rather than erroring.
        let cal: Calibration = serde_json::from_str(sample_json()).unwrap();
        assert!(cal.autocam_pitch_limits.is_none());
    }

    #[test]
    fn parse_calibration_with_autocam_pitch_limits() {
        let mut cal: Calibration = serde_json::from_str(sample_json()).unwrap();
        cal.autocam_pitch_limits = Some(AutocamPitchLimits {
            top_rad: Some(0.4),
            bottom_rad: Some(-0.3),
        });
        let json = cal.to_json_pretty();
        let back: Calibration = serde_json::from_str(&json).unwrap();
        let limits = back.autocam_pitch_limits.as_ref().unwrap();
        assert!((limits.top_rad.unwrap() - 0.4).abs() < 1e-6);
        assert!((limits.bottom_rad.unwrap() - (-0.3)).abs() < 1e-6);
    }

    #[test]
    fn old_autocam_pitch_limits_without_one_bound_gets_none_for_it() {
        // A limit set on only one side (e.g. only a bottom line dragged)
        // must not silently invent a top bound.
        let json = r#"{ "bottom_rad": -0.2 }"#;
        let limits: AutocamPitchLimits = serde_json::from_str(json).unwrap();
        assert!(limits.top_rad.is_none());
        assert!((limits.bottom_rad.unwrap() - (-0.2)).abs() < 1e-6);
    }

    #[test]
    fn old_autocam_defaults_without_alpha_fields_gets_sane_defaults() {
        // Older saved calibrations (or events written before this
        // change) won't have fov_alpha/cluster_alpha at all -
        // #[serde(default)] must fall back to FieldPannerConfig's own
        // defaults (0.01/0.012), not 0.0 ("never move").
        let json = r#"{"tracking_mode":"field","detection_interval":3}"#;
        let ac: AutocamDefaults = serde_json::from_str(json).unwrap();
        assert!((ac.fov_alpha - 0.01).abs() < 1e-9);
        assert!((ac.cluster_alpha - 0.012).abs() < 1e-9);
        // Same backward-compat requirement for the confidence floor -
        // must fall back to the old Field-mode literal (0.10), not 0.0
        // ("accept every detection, however weak").
        assert!((ac.confidence_threshold - 0.10).abs() < 1e-9);
        // Same for lookahead_reactivity - must fall back to
        // FieldPannerConfig's own base default (2.5), not 0.0 ("never
        // reacts") or the `action` preset's 3.0 (this JSON has no
        // preset context to derive that from).
        assert!((ac.lookahead_reactivity - 2.5).abs() < 1e-9);
    }

    #[test]
    fn old_calibration_without_scoreboard_still_parses() {
        // sample_json() predates this field entirely - #[serde(default)]
        // must let it parse as None rather than erroring.
        let cal: Calibration = serde_json::from_str(sample_json()).unwrap();
        assert!(cal.scoreboard.is_none());
    }

    #[test]
    fn parse_calibration_with_scoreboard_settings() {
        let mut cal: Calibration = serde_json::from_str(sample_json()).unwrap();
        cal.scoreboard = Some(ScoreboardSettings {
            enabled: true,
            package_id: "football".into(),
            package_dir: None,
            match_logger_path: Some(PathBuf::from("D:/matches/HomeClub_vs_AwayClub_DEMO.json")),
            sync_event_ts_ms: Some(1_784_620_775_000),
            sync_video_seconds: 3.2,
            placement: crate::render::overlay::OverlayPlacement {
                offset: (0.0, 0.32),
                scale: 0.45,
            },
            home_logo_path: Some(PathBuf::from("D:/logos/home.png")),
            away_logo_path: None,
            font_family: "Georgia, serif".into(),
            logo_size_px: 48.0,
            banner_color_name: "Navy".into(),
            derive_cut_ranges: true,
            cut_lead_secs: 3.0,
            cut_trail_secs: 1.5,
            kickoff_lead_secs: 5.0,
            match_end_trail_secs: 8.0,
            highlight_lead_secs: 15.0,
            highlight_trail_secs: 10.0,
            highlight_fade_secs: 0.5,
            highlight_chance_lead_secs: 12.0,
            highlight_chance_trail_secs: 6.0,
        });
        let json = cal.to_json_pretty();
        let back: Calibration = serde_json::from_str(&json).unwrap();
        let sb = back.scoreboard.as_ref().unwrap();
        assert!(sb.enabled);
        assert_eq!(sb.package_id, "football");
        assert_eq!(
            sb.match_logger_path,
            Some(PathBuf::from("D:/matches/HomeClub_vs_AwayClub_DEMO.json"))
        );
        assert_eq!(sb.sync_event_ts_ms, Some(1_784_620_775_000));
        assert!((sb.sync_video_seconds - 3.2).abs() < 1e-9);
        assert!((sb.placement.offset.1 - 0.32).abs() < 1e-6);
        assert!((sb.placement.scale - 0.45).abs() < 1e-6);
        assert_eq!(sb.home_logo_path, Some(PathBuf::from("D:/logos/home.png")));
        assert!(sb.away_logo_path.is_none());
        assert_eq!(sb.font_family, "Georgia, serif");
        assert!((sb.logo_size_px - 48.0).abs() < 1e-6);
        assert_eq!(sb.banner_color_name, "Navy");
        assert!(sb.derive_cut_ranges);
        assert!((sb.cut_lead_secs - 3.0).abs() < 1e-6);
        assert!((sb.cut_trail_secs - 1.5).abs() < 1e-6);
        assert!((sb.kickoff_lead_secs - 5.0).abs() < 1e-6);
        assert!((sb.match_end_trail_secs - 8.0).abs() < 1e-6);
    }

    #[test]
    fn old_scoreboard_without_autocut_margins_gets_the_previous_fixed_2s() {
        // These four were a hardcoded 2.0 in reco-gui before they became
        // settings - a settings file written back then must keep behaving
        // exactly as it did, not collapse to 0s of context.
        let json = r#"{"enabled":true,"package_id":"football"}"#;
        let sb: ScoreboardSettings = serde_json::from_str(json).unwrap();
        assert!((sb.cut_lead_secs - 2.0).abs() < 1e-6);
        assert!((sb.cut_trail_secs - 2.0).abs() < 1e-6);
        assert!((sb.kickoff_lead_secs - 2.0).abs() < 1e-6);
        assert!((sb.match_end_trail_secs - 2.0).abs() < 1e-6);
    }

    #[test]
    fn old_scoreboard_without_logo_size_gets_sane_default() {
        // Same #[serde(default = "...")] pattern as fov_alpha above -
        // an absent logo_size_px must fall back to the package's own
        // default (34px), not 0.0 (an invisible logo).
        let json = r#"{"enabled":true,"package_id":"football"}"#;
        let sb: ScoreboardSettings = serde_json::from_str(json).unwrap();
        assert!((sb.logo_size_px - 34.0).abs() < 1e-9);
    }

    pub(crate) fn valid_cal() -> Calibration {
        let lens = || Lens {
            width: 1920,
            height: 1080,
            fx: 960.0,
            fy: 960.0,
            cx: 960.0,
            cy: 540.0,
            distortion: [-0.02, 0.004, 0.0, 0.0],
            correction: 1.0,
        };
        Calibration {
            schema_version: SCHEMA_VERSION,
            generator: None,
            lenses: vec![lens(), lens()],
            topology: Topology {
                intersect: 0.5,
                x_ty: 0.0,
                x_rz: 0.0,
                z_rx: 0.0,
                x_rx: 0.0,
                z_rz: 0.0,
                blend_width: 0.05,
                blend_flip_direction: false,
                seam_offset: 0.0,
                multiband_blend_enabled: false,
                color_match_enabled: true,
                color_match_band_width: 0.15,
                color_match_grid_cols: 8,
                color_match_grid_rows: 16,
                color_match_interval_frames: 15,
                color_match_ema_alpha: 0.15,
                color_match_max_y_offset: 0.06,
                color_match_max_chroma_offset: 0.04,
                color_gamma_left: 1.0,
                color_gamma_right: 1.0,
                color_match_auto_gamma: false,
                color_match_overlap_fit: false,
                ground_tilt_x: 0.0,
                ground_tilt_z: 0.0,
                top_tilt_x: 0.0,
                top_tilt_z: 0.0,
                ground_tilt_band_width: 0.16,
                top_tilt_band_width: 0.16,
                color_grade_brightness: 1.0,
                color_grade_saturation: 1.0,
                color_grade_gamma: 1.0,
                sharpen_amount: 0.0,
                sharpen_radius: 1.0,
                dehaze_strength: 0.0,
                dehaze_keep_light: 0.5,
            },
            framing: Framing {
                axis_offset: 0.25,
                tilt: 0.0,
                roll: 0.0,
            },
            sync_offset: 0,
            field_roi: None,
            goal_geometry: None,
            autocam_defaults: None,
            autocam_pitch_limits: None,
            scoreboard: None,
            export_defaults: None,
            footage_stamps: FootageStamps::default(),
        }
    }

    #[test]
    fn valid_calibration_passes() {
        valid_cal().validate().unwrap();
    }

    #[test]
    fn footage_stamps_roundtrip_and_are_omitted_when_empty() {
        let mut cal = valid_cal();
        let json = serde_json::to_string(&cal).unwrap();
        assert!(!json.contains("footage_stamps"));
        let back: Calibration = serde_json::from_str(&json).unwrap();
        assert!(back.footage_stamps.is_empty());

        cal.footage_stamps.field_roi = Some("DJI_0008_D_L01.MP4".into());
        let json = serde_json::to_string(&cal).unwrap();
        let back: Calibration = serde_json::from_str(&json).unwrap();
        assert_eq!(
            back.footage_stamps.field_roi.as_deref(),
            Some("DJI_0008_D_L01.MP4")
        );
        assert!(back.footage_stamps.sync_offset.is_none());
    }

    #[test]
    fn ground_tilt_k_matches_documented_formula() {
        // Matches the value fit_ground_tilt_manual.rs computed inline before
        // this helper existed: k_x = right.fy / (2 * right.width) for the
        // Werkplaats rig (fy=1457.07373046875, width=3840) -> k ~= 0.1897.
        let lens = Lens::fisheye(
            3840,
            2880,
            1457.07373046875,
            1457.07373046875,
            1920.0,
            1440.0,
            [0.0; 4],
        );
        assert!((lens.ground_tilt_k() - 0.1897).abs() < 1e-4);
    }

    #[test]
    fn rejects_zero_dimension() {
        let mut c = valid_cal();
        c.lenses[0].width = 0;
        assert!(matches!(
            c.validate(),
            Err(CalibrationError::ZeroDimension { .. })
        ));
    }

    #[test]
    fn rejects_oversized_dimension() {
        let mut c = valid_cal();
        c.lenses[1].height = MAX_DIM + 1;
        assert!(matches!(
            c.validate(),
            Err(CalibrationError::DimensionTooLarge { .. })
        ));
    }

    #[test]
    fn rejects_tiny_focal_length() {
        let mut c = valid_cal();
        c.lenses[0].fx = 0.0;
        assert!(matches!(
            c.validate(),
            Err(CalibrationError::FocalLengthTooSmall { .. })
        ));
    }

    #[test]
    fn rejects_nonfinite() {
        let mut c = valid_cal();
        c.lenses[0].cx = f64::NAN;
        assert!(matches!(
            c.validate(),
            Err(CalibrationError::NonFiniteFloat { .. })
        ));
    }

    #[test]
    fn rejects_axis_offset_too_small() {
        let mut c = valid_cal();
        c.framing.axis_offset = 0.0;
        assert!(matches!(
            c.validate(),
            Err(CalibrationError::AxisOffsetTooSmall { .. })
        ));
    }

    #[test]
    fn rejects_intersect_out_of_range() {
        let mut c = valid_cal();
        c.topology.intersect = 1.5;
        assert!(matches!(
            c.validate(),
            Err(CalibrationError::IntersectOutOfRange { .. })
        ));
    }

    #[test]
    fn rejects_no_lenses() {
        let mut c = valid_cal();
        c.lenses.clear();
        assert!(matches!(c.validate(), Err(CalibrationError::NoLenses)));
    }

    #[test]
    fn rejects_one_lens_with_typed_error_not_panic() {
        let mut c = valid_cal();
        c.lenses.pop();
        assert!(matches!(
            c.validate(),
            Err(CalibrationError::ExpectedTwoLenses { found: 1 })
        ));
    }

    #[test]
    fn rejects_three_lenses() {
        let mut c = valid_cal();
        let extra = c.lenses[0].clone();
        c.lenses.push(extra);
        assert!(matches!(
            c.validate(),
            Err(CalibrationError::ExpectedTwoLenses { found: 3 })
        ));
    }

    #[test]
    fn legacy_match_format_gives_clear_error() {
        let path = std::env::temp_dir().join(format!("reco_legacy_{}.json", std::process::id()));
        std::fs::write(&path, r#"{"left_uniforms":{"width":100},"params":{}}"#).unwrap();
        let err = Calibration::from_file(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(
            matches!(err, CalibrationLoadError::LegacyMatchFormat),
            "expected LegacyMatchFormat, got {err:?}"
        );
    }

    #[test]
    fn saved_calibration_names_its_generator() {
        let base = valid_cal();
        let cal = Calibration::new(base.lenses, base.topology, base.framing);
        assert!(
            cal.to_json_pretty()
                .contains("\"generator\": \"RECO Panopitch ")
        );
    }

    #[test]
    fn foreign_generator_is_rejected_with_clear_error() {
        let cal = valid_cal();
        let mut v: serde_json::Value = serde_json::from_str(&cal.to_json_pretty()).unwrap();
        v["generator"] = serde_json::json!("Reco 0.5.4");
        let path = std::env::temp_dir().join(format!("reco_foreign_{}.json", std::process::id()));
        std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let err = Calibration::from_file(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(
            matches!(err, CalibrationLoadError::ForeignGenerator { ref generator } if generator == "Reco 0.5.4"),
            "expected ForeignGenerator, got {err:?}"
        );
    }

    #[test]
    fn file_without_generator_loads_and_gets_ours() {
        let cal = valid_cal();
        let mut v: serde_json::Value = serde_json::from_str(&cal.to_json_pretty()).unwrap();
        v.as_object_mut().unwrap().remove("generator");
        let path = std::env::temp_dir().join(format!("reco_nogen_{}.json", std::process::id()));
        std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let loaded = Calibration::from_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.generator, Some(current_generator()));
    }

    #[test]
    fn stray_legacy_key_gives_clear_error() {
        // A hand-migrated file keeping old camelCase keys must not load
        // with the seam alignment silently zeroed.
        let mut cal = valid_cal();
        cal.topology.x_ty = 0.0048;
        let mut v: serde_json::Value = serde_json::from_str(&cal.to_json_pretty()).unwrap();
        let topo = v["topology"].as_object_mut().unwrap();
        topo.remove("x_ty");
        topo.insert("xTy".into(), serde_json::json!(0.0048));
        let path = std::env::temp_dir().join(format!("reco_stray_{}.json", std::process::id()));
        std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let err = Calibration::from_file(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(
            matches!(err, CalibrationLoadError::LegacyKey { ref key } if key == "xTy"),
            "expected LegacyKey(xTy), got {err:?}"
        );
    }

    #[test]
    fn newer_schema_version_gives_clear_error() {
        // A file from a future reco must fail loud, not load through the
        // current-schema path with silently misread fields.
        let mut cal = valid_cal();
        cal.schema_version = 99;
        let path = std::env::temp_dir().join(format!("reco_v99_{}.json", std::process::id()));
        std::fs::write(&path, cal.to_json_pretty()).unwrap();
        let err = Calibration::from_file(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(
            matches!(
                err,
                CalibrationLoadError::UnsupportedSchemaVersion { found: 99 }
            ),
            "expected UnsupportedSchemaVersion, got {err:?}"
        );
    }

    #[test]
    fn rejects_pathological_sync_offset() {
        let mut c = valid_cal();
        c.sync_offset = i64::MIN;
        assert!(matches!(
            c.validate(),
            Err(CalibrationError::SyncOffsetOutOfRange { .. })
        ));
    }

    #[test]
    fn rejects_sync_offset_just_past_cap() {
        let mut c = valid_cal();
        c.sync_offset = MAX_SYNC_OFFSET_FRAMES + 1;
        assert!(matches!(
            c.validate(),
            Err(CalibrationError::SyncOffsetOutOfRange { .. })
        ));
    }

    #[test]
    fn rejects_sync_offset_i64_max() {
        let mut c = valid_cal();
        c.sync_offset = i64::MAX;
        assert!(matches!(
            c.validate(),
            Err(CalibrationError::SyncOffsetOutOfRange { .. })
        ));
    }

    #[test]
    fn accepts_sync_offset_at_range_bounds() {
        let mut c = valid_cal();
        c.sync_offset = MAX_SYNC_OFFSET_FRAMES;
        c.validate().unwrap();
        c.sync_offset = -MAX_SYNC_OFFSET_FRAMES;
        c.validate().unwrap();
    }
}
