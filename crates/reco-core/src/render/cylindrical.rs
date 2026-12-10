//! Cylindrical full-panorama output: one fixed frame that shows the whole
//! field instead of a perspective crop that follows the play.
//!
//! A perspective (rectilinear) view cannot show much more than ~120
//! degrees without stretching the edges, and the stitched panorama of a
//! two-camera rig is wider than that. The cylindrical output maps the
//! horizontal angle around the vertical axis linearly onto the output
//! width and keeps a perspective mapping vertically (height on a
//! unit-radius cylinder), so vertical lines such as goal posts stay
//! vertical while the whole width fits in one frame.
//!
//! The cylinder axis is the rig-corrected "up" of the virtual camera
//! (`up` from [`crate::geometry::rig_frame`], i.e. world up with the
//! calibration's rig tilt/roll applied), so a well-calibrated rig tilt
//! keeps posts upright at the frame edges too. The frame looks
//! horizontally (perpendicular to that axis); the perspective view's rest
//! direction looks down at the plane corner instead, which would tilt the
//! cylinder, so this module builds its own view matrix ([`cylinder_view`]).
//!
//! [`CylindricalOutput::fit_to_field_roi`] frames the output tightly
//! around the calibration's field ROI (plus a margin), which keeps sky and
//! the near-field foreground under the mast out of the frame.
//!
//! The renderer applies a [`CylindricalOutput`] per vertex (see
//! `vs_main` in `fisheye.wgsl`); fragment work (lens undistortion, seam
//! blend, colour) is unchanged.

use crate::calibration::Calibration;
use crate::geometry::{CameraId, VirtualCamera, rig_frame};
use crate::render::scene::SceneGeometry;
use nalgebra::{Isometry3, Matrix4, Point3, Rotation3, Unit, UnitQuaternion, Vector3};

/// How elevation (angle above/below the horizon) maps to output rows.
/// Horizontally both are linear in angle, and in both a vertical line
/// in the world stays vertical in the output.
///
/// Serialised (in [`PanoramaMetadata`]) by projection name: `cylindrical`,
/// `equirectangular`, `transverse_cylindrical`, `pannini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum VerticalMapping {
    /// Height on a unit-radius cylinder (`tan(elevation)`): perspective
    /// vertically, so heights keep their proportions, but steep views
    /// down (the near touchline under a mast) get magnified.
    #[default]
    #[serde(rename = "cylindrical")]
    Perspective,
    /// Elevation angle itself (equirectangular): every degree gets the
    /// same number of rows, so the near field is not magnified and the
    /// frame is wider for the same field.
    #[serde(rename = "equirectangular")]
    Angle,
    /// Cylinder axis horizontal and along the touchline instead of
    /// vertical: output x is the angle along the axis, output y the angle
    /// around it. Every world line parallel to the touchline is a straight
    /// horizontal line (no U-shaped near line, nothing cut off), at the
    /// cost of posts and other verticals leaning away from the centre.
    #[serde(rename = "transverse_cylindrical")]
    Transverse,
    /// Pannini (d = 1) with its axis tilted down at the field
    /// ([`FitOptions::tilt_deg`]): output x is `2 tan(phi / 2)` and output y
    /// `2 tan(e) / (1 + cos phi)`, with `phi` the angle around the tilted
    /// frame's up axis and `e` the elevation in that frame. Lines through
    /// the frame centre stay straight and the near touchline bends far
    /// less than in the level mappings, because the frame looks down at
    /// the field instead of at the horizon. Strictly a full projection,
    /// not just a vertical scale. Idea credit: Glen Young's
    /// dual-dji-pannini-stitch (tilted Pannini masters); this is an
    /// independent implementation of the published Pannini formula.
    #[serde(rename = "pannini")]
    Pannini,
}

impl VerticalMapping {
    /// Elevation (radians) to the vertical unit the frame is stored in.
    /// For [`Self::Pannini`] this is the value at the frame's centre
    /// column, in the tilted frame.
    fn elevation_to_unit(self, e: f32) -> f32 {
        match self {
            VerticalMapping::Perspective | VerticalMapping::Pannini => e.tan(),
            VerticalMapping::Angle | VerticalMapping::Transverse => e,
        }
    }

    /// Horizontal angle (radians off the frame centre) to the horizontal
    /// unit the frame is stored in.
    fn horizontal_to_unit(self, phi: f32) -> f32 {
        match self {
            VerticalMapping::Pannini => 2.0 * (0.5 * phi).tan(),
            _ => phi,
        }
    }

    /// Inverse of [`Self::horizontal_to_unit`].
    fn unit_to_horizontal(self, u: f32) -> f32 {
        match self {
            VerticalMapping::Pannini => 2.0 * (0.5 * u).atan(),
            _ => u,
        }
    }

    fn is_transverse(self) -> bool {
        self == VerticalMapping::Transverse
    }
}

/// What a [`CylindricalOutput`] is framed on. Serialised as `field_roi` /
/// `full_coverage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitSource {
    /// The setup's field ROI: the pitch plus [`FitOptions::margin_deg`].
    /// Keeps sky and foreground out; needs a field ROI.
    #[default]
    FieldRoi,
    /// Everything either camera sees (see
    /// [`crate::coverage::visible_boundary_points`]), up to
    /// [`FULL_COVERAGE_MAX_ELEVATION_DEG`] above or below the level
    /// horizon. Nothing is cropped, so the frame has curved black borders
    /// where no camera sees. For analysis masters; no field ROI needed.
    FullCoverage,
}

/// Elevation bound of [`FitSource::FullCoverage`], degrees: a rig on a
/// mast can see past straight down, which no cylinder can show.
pub const FULL_COVERAGE_MAX_ELEVATION_DEG: f64 = 80.0;

/// How a [`CylindricalOutput`] is framed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitOptions {
    /// Vertical mapping; see [`VerticalMapping`].
    pub vertical: VerticalMapping,
    /// What to frame on; see [`FitSource`].
    pub source: FitSource,
    /// Extra view added on every side of the framed area, degrees (0 to
    /// 30).
    pub margin_deg: f32,
    /// Degrees cut off the bottom edge, after the margin (0 to 60). Removes
    /// the near foreground (and with it most of the U-shaped curve of the
    /// near touchline) at the cost of the strip of field closest to the
    /// camera. For [`VerticalMapping::Pannini`] the crop is measured at
    /// the frame's centre column.
    pub crop_bottom_deg: f32,
    /// Downward tilt of the frame's axis, degrees below the rig-level
    /// horizon (-10 to 80). Only for [`VerticalMapping::Pannini`]; the
    /// other mappings look level and refuse a tilt. `None` = the middle of
    /// the field ROI's elevation range, so the frame looks at the centre
    /// of the field.
    pub tilt_deg: Option<f32>,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            vertical: VerticalMapping::default(),
            source: FitSource::default(),
            margin_deg: 3.0,
            crop_bottom_deg: 0.0,
            tilt_deg: None,
        }
    }
}

/// Fixed cylindrical output frame.
///
/// Angles are in radians. The vertical range is stored in the units of
/// [`Self::vertical`]: `tan(elevation)` for
/// [`VerticalMapping::Perspective`], elevation radians for
/// [`VerticalMapping::Angle`], `2 tan(e) / (1 + cos phi)` for
/// [`VerticalMapping::Pannini`]; that is what the vertex shader
/// interpolates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylindricalOutput {
    /// Vertical mapping; see [`VerticalMapping`].
    pub vertical: VerticalMapping,
    /// Yaw of the frame centre around the cylinder axis, radians (see
    /// [`cylinder_view`]).
    pub yaw: f32,
    /// Downward tilt of the frame axis, radians (positive = looking down).
    /// Non-zero only for [`VerticalMapping::Pannini`].
    pub pitch: f32,
    /// Half of the horizontal span, as an angle (radians) for every
    /// mapping. Must be > 0.
    pub half_span: f32,
    /// Centre of the vertical range, in [`Self::vertical`] units
    /// (negative = below the horizon).
    pub h_center: f32,
    /// Half of the vertical range, in [`Self::vertical`] units. Must be > 0.
    pub h_half: f32,
    /// Width/height ratio the ROI (with margin and crop) needs by itself.
    /// An output with this ratio shows exactly that; a different ratio
    /// adds view on the short side (see [`Self::fit_to_field_roi`]).
    pub natural_aspect: f32,
}

/// Why a [`CylindricalOutput`] could not be fitted.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CylindricalFitError {
    /// The calibration has no field ROI, or it has fewer than 3 points on
    /// both cameras.
    #[error("the setup has no field ROI; set the field area first")]
    NoFieldRoi,
    /// No ROI point could be mapped to the panorama (lens inverse failed
    /// for every point).
    #[error("no field ROI point could be mapped into the panorama")]
    NoMappablePoints,
    /// The ROI spans so much of the view that a cylinder cannot show it
    /// (horizontal span >= 270 degrees or points straight up/down).
    #[error(
        "the field ROI is too wide for a cylindrical frame (horizontal {span_deg:.0} deg, elevation {elev_min_deg:.0} to {elev_max_deg:.0} deg)"
    )]
    TooWide {
        /// Horizontal span including margin (degrees).
        span_deg: f32,
        /// Lowest elevation including margin (degrees).
        elev_min_deg: f32,
        /// Highest elevation including margin (degrees).
        elev_max_deg: f32,
    },
    /// The requested output is wider than the field can fill without
    /// showing more than 270 degrees; use a taller output size.
    #[error(
        "the output is too wide for this field: use a width/height ratio of at most {max_aspect:.2}:1 (or the other vertical mapping)"
    )]
    OutputTooWide {
        /// Widest width/height ratio this field and margin allow.
        max_aspect: f32,
    },
    /// Output size or margin out of range.
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),
}

/// Largest horizontal half-span the fit accepts (135 degrees). The
/// vertex shader clips vertices beyond this angle (see `fisheye.wgsl`).
const MAX_HALF_SPAN: f32 = 2.356;

impl CylindricalOutput {
    /// Uniform payload for `Uniforms::out_proj` in `fisheye.wgsl`.
    pub(crate) fn uniform(&self) -> [f32; 4] {
        let mode = match self.vertical {
            VerticalMapping::Perspective => 0.0,
            VerticalMapping::Angle => 1.0,
            VerticalMapping::Transverse => 2.0,
            VerticalMapping::Pannini => 3.0,
        };
        [
            self.vertical.horizontal_to_unit(self.half_span),
            self.h_center,
            self.h_half,
            mode,
        ]
    }

    /// Lowest and highest elevation the frame shows, in degrees above the
    /// rig-level horizon. For [`VerticalMapping::Pannini`] this is along
    /// the centre column (the edges reach further down).
    pub fn elevation_range_deg(&self) -> (f32, f32) {
        let to_elev = |h: f32| match self.vertical {
            VerticalMapping::Perspective | VerticalMapping::Pannini => h.atan() - self.pitch,
            VerticalMapping::Angle | VerticalMapping::Transverse => h,
        };
        (
            to_elev(self.h_center - self.h_half).to_degrees(),
            to_elev(self.h_center + self.h_half).to_degrees(),
        )
    }

    /// Natural width/height ratio of this frame (no stretching).
    pub fn aspect(&self) -> f32 {
        self.vertical.horizontal_to_unit(self.half_span) / self.h_half
    }

    /// Fit a frame around what `opts.source` selects (the field ROI or the
    /// whole camera coverage).
    ///
    /// `opts.margin_deg` is added on every side and `opts.crop_bottom_deg`
    /// is then cut off the bottom. The frame is then widened in one
    /// direction so its aspect matches `output_width / output_height`
    /// exactly, so nothing is stretched; the framed area stays centred. To
    /// show exactly that area, pick an output ratio equal to
    /// [`Self::natural_aspect`] (the export log prints it), or use
    /// [`Self::fit_native`].
    pub fn fit(
        calibration: &Calibration,
        scene: &SceneGeometry,
        opts: FitOptions,
        output_width: u32,
        output_height: u32,
    ) -> Result<Self, CylindricalFitError> {
        let points = source_points(calibration, scene, opts.source)?;
        Natural::fit(
            &points,
            &scene.camera_position,
            calibration.framing.tilt as f32,
            calibration.framing.roll as f32,
            opts,
        )?
        .with_aspect(output_width, output_height)
    }

    /// Fit at the framed area's own aspect and pick the output size that
    /// keeps `px_per_rad` pixels per radian at the frame centre (see
    /// [`native_px_per_rad`]), so the output has roughly the source's
    /// detail where the lenses are sharpest. The width is a multiple of 4
    /// and the height even (the NV12 output converter needs that). With
    /// `max_width`, a wider native size is scaled down proportionally and
    /// the width rounded down to a multiple of 4 that does not exceed it.
    /// Returns the frame and `(width, height)`.
    pub fn fit_native(
        calibration: &Calibration,
        scene: &SceneGeometry,
        opts: FitOptions,
        px_per_rad: f32,
        max_width: Option<u32>,
    ) -> Result<(Self, u32, u32), CylindricalFitError> {
        if !(px_per_rad.is_finite() && px_per_rad > 0.0) {
            return Err(CylindricalFitError::InvalidInput(
                "pixels per radian must be positive",
            ));
        }
        if max_width == Some(0) {
            return Err(CylindricalFitError::InvalidInput("max width is zero"));
        }
        let points = source_points(calibration, scene, opts.source)?;
        let natural = Natural::fit(
            &points,
            &scene.camera_position,
            calibration.framing.tilt as f32,
            calibration.framing.roll as f32,
            opts,
        )?;
        let u_half = natural.vertical.horizontal_to_unit(natural.half_span);
        let v_half = 0.5 * (natural.hi - natural.lo);
        let mut w = 2.0 * u_half * px_per_rad;
        let mut h = 2.0 * v_half * px_per_rad;
        if let Some(m) = max_width
            && w > m as f32
        {
            h *= m as f32 / w;
            w = m as f32;
        }
        let multiple = |x: f32, n: u32| ((x / n as f32).round() as u32).max(1) * n;
        let mut w = multiple(w, 4);
        if let Some(m) = max_width
            && w > m
        {
            w = (m / 4).max(1) * 4;
        }
        let h = multiple(h, 2);
        Ok((natural.with_aspect(w, h)?, w, h))
    }

    /// [`Self::fit`] or [`Self::fit_native`] straight from a calibration:
    /// builds the scene geometry the render pipeline uses
    /// ([`scene_for`]) and, for `native = Some(max_width)`, the native
    /// pixels per radian for a decoded `input_width`
    /// ([`native_px_per_rad`]). `native = None` fits `size` instead.
    /// Returns the frame and the output `(width, height)`.
    pub fn fit_for_calibration(
        calibration: &Calibration,
        opts: FitOptions,
        input_width: u32,
        native: Option<Option<u32>>,
        size: (u32, u32),
    ) -> Result<(Self, u32, u32), CylindricalFitError> {
        let scene = scene_for(calibration).ok_or(CylindricalFitError::InvalidInput(
            "the setup needs two lenses",
        ))?;
        match native {
            Some(max_width) => {
                let ppr = native_px_per_rad(calibration, input_width).ok_or(
                    CylindricalFitError::InvalidInput("the setup needs two lenses"),
                )?;
                Self::fit_native(calibration, &scene, opts, ppr, max_width)
            }
            None => Ok((
                Self::fit(calibration, &scene, opts, size.0, size.1)?,
                size.0,
                size.1,
            )),
        }
    }

    /// Fit a frame around the calibration's field ROI: [`Self::fit`] with
    /// `opts.source` forced to [`FitSource::FieldRoi`].
    pub fn fit_to_field_roi(
        calibration: &Calibration,
        scene: &SceneGeometry,
        opts: FitOptions,
        output_width: u32,
        output_height: u32,
    ) -> Result<Self, CylindricalFitError> {
        Self::fit(
            calibration,
            scene,
            FitOptions {
                source: FitSource::FieldRoi,
                ..opts
            },
            output_width,
            output_height,
        )
    }

    /// Fit a frame around arbitrary world points (see [`Self::fit`]).
    /// `camera_position`, `rig_tilt` and `rig_roll` are the scene camera
    /// position and the calibration's rig tilt/roll, as for
    /// [`cylinder_view`]. `opts.source` only changes how strictly the
    /// points must fit (see [`FitSource::FullCoverage`]).
    pub fn fit_to_world_points(
        points: &[Point3<f32>],
        camera_position: &[f32; 3],
        rig_tilt: f32,
        rig_roll: f32,
        opts: FitOptions,
        output_width: u32,
        output_height: u32,
    ) -> Result<Self, CylindricalFitError> {
        Natural::fit(points, camera_position, rig_tilt, rig_roll, opts)?
            .with_aspect(output_width, output_height)
    }

    /// The view matrix the renderer uses for this frame.
    pub fn view(&self, camera_position: &[f32; 3], rig_tilt: f32, rig_roll: f32) -> Matrix4<f32> {
        pitch_matrix(self.pitch) * cylinder_view(camera_position, self.yaw, rig_tilt, rig_roll)
    }
}

/// Source pixels per radian at the lens centre of the sharper camera,
/// scaled from the calibration's frame size to the decoded input width:
/// near the optical axis a KB4 lens maps `fx` pixels per radian. The
/// stitch model's virtual eye is not exactly at the lens centres, so this
/// is approximate ("native" detail at the frame centre, not a promise for
/// every pixel). `None` without two lenses.
pub fn native_px_per_rad(calibration: &Calibration, input_width: u32) -> Option<f32> {
    let lenses = calibration.lenses.get(0..2)?;
    lenses
        .iter()
        .filter(|l| l.width > 0 && l.fx > 0.0)
        .map(|l| (l.fx * input_width as f64 / l.width as f64) as f32)
        .reduce(f32::max)
}

/// The scene geometry the render pipeline builds for `calibration`
/// (`StitchPipeline::new`: plane aspect from the left lens). `None`
/// without two lenses.
pub fn scene_for(calibration: &Calibration) -> Option<SceneGeometry> {
    let lens = calibration.lenses.get(0..2)?.first()?;
    let aspect = lens.width as f32 / lens.height.max(1) as f32;
    Some(SceneGeometry::new(
        &calibration.topology,
        &calibration.framing,
        aspect,
    ))
}

/// World points to frame for `source`.
fn source_points(
    calibration: &Calibration,
    scene: &SceneGeometry,
    source: FitSource,
) -> Result<Vec<Point3<f32>>, CylindricalFitError> {
    if source == FitSource::FullCoverage {
        let points =
            crate::coverage::visible_boundary_points(calibration, FULL_COVERAGE_MAX_ELEVATION_DEG);
        if points.is_empty() {
            return Err(CylindricalFitError::NoMappablePoints);
        }
        return Ok(points);
    }
    {
        let roi = calibration
            .field_roi
            .as_ref()
            .ok_or(CylindricalFitError::NoFieldRoi)?;
        if roi.left.len() < 3 && roi.right.len() < 3 {
            return Err(CylindricalFitError::NoFieldRoi);
        }
        let dense = roi.densified(&calibration.lenses[0], &calibration.lenses[1]);
        let mut points = Vec::with_capacity(dense.left.len() + dense.right.len());
        for (camera, poly) in [
            (CameraId::Left, &dense.left),
            (CameraId::Right, &dense.right),
        ] {
            if poly.len() < 3 {
                continue;
            }
            for p in poly {
                if let Some(w) = crate::projection::camera_to_world(
                    camera,
                    p[0] as f32,
                    p[1] as f32,
                    calibration,
                    scene,
                ) {
                    points.push(w);
                }
            }
        }
        if points.is_empty() {
            return Err(CylindricalFitError::NoMappablePoints);
        }
        Ok(points)
    }
}

/// A fitted frame at the framed area's own aspect, before
/// [`Natural::with_aspect`] grows one side to the output's ratio.
struct Natural {
    vertical: VerticalMapping,
    yaw: f32,
    pitch: f32,
    /// Half of the horizontal span, radians.
    half_span: f32,
    /// Vertical range, in the mapping's units.
    lo: f32,
    hi: f32,
    /// Error for a vertical range that cannot grow enough.
    too_wide: CylindricalFitError,
}

impl Natural {
    fn fit(
        points: &[Point3<f32>],
        camera_position: &[f32; 3],
        rig_tilt: f32,
        rig_roll: f32,
        opts: FitOptions,
    ) -> Result<Self, CylindricalFitError> {
        let FitOptions {
            vertical,
            source,
            margin_deg,
            crop_bottom_deg,
            tilt_deg,
        } = opts;
        // Coverage points can reach the elevation bound and the widest
        // span on purpose: clamp to what a frame can show instead of
        // refusing.
        let clamp = source == FitSource::FullCoverage;
        if let Some(t) = tilt_deg {
            if vertical != VerticalMapping::Pannini {
                return Err(CylindricalFitError::InvalidInput(
                    "a tilt only applies to the pannini projection",
                ));
            }
            if !(-10.0..=80.0).contains(&t) {
                return Err(CylindricalFitError::InvalidInput(
                    "tilt must be -10 to 80 degrees",
                ));
            }
        }
        if !(0.0..=30.0).contains(&margin_deg) {
            return Err(CylindricalFitError::InvalidInput(
                "margin must be 0 to 30 degrees",
            ));
        }
        if !(0.0..=60.0).contains(&crop_bottom_deg) {
            return Err(CylindricalFitError::InvalidInput(
                "bottom crop must be 0 to 60 degrees",
            ));
        }
        if points.is_empty() {
            return Err(CylindricalFitError::NoMappablePoints);
        }

        // Centre the yaw: the view's yaw rotates about the view-space up
        // axis (pitch is 0), which shifts every point's theta by the same
        // amount. Two refinement steps; the sign is picked by testing.
        let tv = vertical.is_transverse();
        let mut yaw = 0.0f32;
        for _ in 0..if tv { 6 } else { 2 } {
            let (t_min, t_max, _, _) =
                ranges(points, camera_position, yaw, rig_tilt, rig_roll, tv)?;
            let mid = 0.5 * (t_min + t_max);
            if mid.abs() < 1e-5 {
                break;
            }
            // A trial yaw that turns points out of view (behind a
            // transverse axis) counts as the worse side, not as a failure.
            let off = |y: f32| {
                ranges(points, camera_position, y, rig_tilt, rig_roll, tv)
                    .ok()
                    .map(|r| (0.5 * (r.0 + r.1)).abs())
            };
            yaw += match (off(yaw + mid), off(yaw - mid)) {
                (Some(p), Some(m)) if p <= m => mid,
                (Some(_), Some(_)) | (None, Some(_)) => -mid,
                (Some(_), None) => mid,
                (None, None) => break,
            };
        }
        let (t_min, t_max, e_lo, e_hi) =
            ranges(points, camera_position, yaw, rig_tilt, rig_roll, tv)?;

        let margin = margin_deg.to_radians();
        let crop = crop_bottom_deg.to_radians();
        let limit = 85f32.to_radians();
        // (half span as an angle, vertical low/high in the mapping's units,
        // pitch, error to return when the field does not fit).
        let (half_span, lo, hi, pitch, too_wide) = if vertical == VerticalMapping::Pannini {
            // Tilt the frame down (default: at the middle of the field's
            // elevation range), then measure every point in that frame.
            // The vertical value depends on both angles, so the range is
            // taken per point, with the margin applied per point.
            let pitch = match tilt_deg {
                Some(t) => t.to_radians(),
                None => -0.5 * (e_lo + e_hi),
            };
            let view =
                pitch_matrix(pitch) * cylinder_view(camera_position, yaw, rig_tilt, rig_roll);
            let mut phi_max = 0.0f32;
            let (mut e_min, mut e_max) = (f32::INFINITY, f32::NEG_INFINITY);
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for p in points {
                let v = view.transform_point(p);
                let r = (v.x * v.x + v.z * v.z).sqrt();
                if r < 1e-6 {
                    if clamp {
                        continue;
                    }
                    return Err(CylindricalFitError::TooWide {
                        span_deg: f32::NAN,
                        elev_min_deg: -90.0,
                        elev_max_deg: 90.0,
                    });
                }
                let phi = v.x.atan2(-v.z);
                let e = v.y.atan2(r);
                let k = 2.0 / (1.0 + phi.cos()).max(1e-6);
                phi_max = phi_max.max(phi.abs());
                e_min = e_min.min(e - margin);
                e_max = e_max.max(e + margin);
                lo = lo.min(k * (e - margin).clamp(-limit, limit).tan());
                hi = hi.max(k * (e + margin).clamp(-limit, limit).tan());
            }
            let mut half_span = phi_max + margin;
            let too_wide = CylindricalFitError::TooWide {
                span_deg: (2.0 * half_span).to_degrees(),
                elev_min_deg: (e_min - pitch).to_degrees(),
                elev_max_deg: (e_max - pitch).to_degrees(),
            };
            if clamp {
                // lo/hi are already clamped per point.
                half_span = half_span.min(MAX_HALF_SPAN);
            } else if e_min <= -limit || e_max >= limit || half_span > MAX_HALF_SPAN {
                return Err(too_wide);
            }
            // The crop is an angle at the centre column, where the
            // vertical value is tan(elevation).
            if crop > 0.0 {
                lo = (lo.atan() + crop).min(limit).tan();
                if hi - lo < 0.02 {
                    return Err(CylindricalFitError::InvalidInput(
                        "the bottom crop leaves no vertical range",
                    ));
                }
            }
            (half_span, lo, hi, pitch, too_wide)
        } else {
            let mut half_span = 0.5 * (t_max - t_min) + margin;
            // Vertical margin as an angle, converted to the mapping's units.
            let mut e_min = e_lo - margin + crop;
            let mut e_max = e_hi + margin;
            if clamp {
                let edge = limit - 0.01;
                half_span = half_span.min(MAX_HALF_SPAN);
                (e_min, e_max) = (e_min.max(-edge), e_max.min(edge));
            }
            if e_max - e_min < 0.02 {
                return Err(CylindricalFitError::InvalidInput(
                    "the bottom crop leaves no vertical range",
                ));
            }
            let too_wide = CylindricalFitError::TooWide {
                span_deg: (2.0 * half_span).to_degrees(),
                elev_min_deg: e_min.to_degrees(),
                elev_max_deg: e_max.to_degrees(),
            };
            if e_min <= -limit || e_max >= limit || half_span > MAX_HALF_SPAN {
                return Err(too_wide);
            }
            (
                half_span,
                vertical.elevation_to_unit(e_min),
                vertical.elevation_to_unit(e_max),
                0.0,
                too_wide,
            )
        };
        Ok(Self {
            vertical,
            yaw,
            pitch,
            half_span,
            lo,
            hi,
            too_wide,
        })
    }

    /// Grow the short side so the frame's aspect is exactly
    /// `output_width / output_height` (nothing is stretched).
    fn with_aspect(
        self,
        output_width: u32,
        output_height: u32,
    ) -> Result<CylindricalOutput, CylindricalFitError> {
        if output_width == 0 || output_height == 0 {
            return Err(CylindricalFitError::InvalidInput("output size is zero"));
        }
        let Natural {
            vertical,
            yaw,
            pitch,
            mut half_span,
            lo,
            hi,
            too_wide,
        } = self;
        let limit = 85f32.to_radians();
        let mut h_center = 0.5 * (lo + hi);
        let mut h_half = 0.5 * (hi - lo);
        let u_half = vertical.horizontal_to_unit(half_span);
        let natural_aspect = u_half / h_half;

        // Match the output aspect without stretching: grow the short side.
        // Both sides are compared in the mapping's units (radians for the
        // level mappings, the Pannini plane for Pannini).
        let target = output_width as f32 / output_height as f32;
        if natural_aspect < target {
            half_span = vertical.unit_to_horizontal(target * h_half);
            if half_span > MAX_HALF_SPAN {
                return Err(CylindricalFitError::OutputTooWide {
                    max_aspect: vertical.horizontal_to_unit(MAX_HALF_SPAN) / h_half,
                });
            }
        } else {
            h_half = u_half / target;
        }
        // Keep the vertical range below the cylinder's poles after growth.
        let max_h = vertical.elevation_to_unit(limit);
        if h_center + h_half > max_h || h_center - h_half < -max_h {
            // Check before clamping: with h_half >= max_h the clamp bounds
            // cross and `clamp` panics.
            if h_half >= max_h {
                return Err(too_wide);
            }
            h_center = h_center.clamp(-max_h + h_half, max_h - h_half);
        }

        Ok(CylindricalOutput {
            vertical,
            yaw,
            pitch,
            half_span,
            h_center,
            h_half,
            natural_aspect,
        })
    }
}

/// Schema id written into [`PanoramaMetadata::schema`].
pub const PANORAMA_METADATA_SCHEMA: &str = "reco.panorama/1";

/// How to turn a pixel into a view direction, as written into
/// [`PanoramaMetadata::pixel_to_direction`]. Mirrors
/// [`CylindricalOutput::pixel_to_direction`].
const PIXEL_TO_DIRECTION: &str = "Pixel centre (px, py), 0-based, py down: \
nx = 2 (px + 0.5) / width - 1, ny = 1 - 2 (py + 0.5) / height; \
X = x_range[0] + (nx + 1) / 2 (x_range[1] - x_range[0]), \
Y = y_range[0] + (ny + 1) / 2 (y_range[1] - y_range[0]). \
Frame direction d (+x right, +y up, -z forward): \
cylindrical: d = (sin X, Y, -cos X); \
equirectangular: d = (sin X cos Y, sin Y, -cos X cos Y); \
transverse_cylindrical: d = (sin X, cos X sin Y, -cos X cos Y); \
pannini: p = 2 atan(X / 2), d = (sin p, Y (1 + cos p) / 2, -cos p). \
Level direction = Ry(yaw) Rx(-tilt) normalize(d), with Rx(a) the rotation by a about +x \
and Ry(a) the rotation by a about +y (right-handed; positive yaw turns left).";

/// What the level frame is, as written into [`PanoramaMetadata::frame`].
const LEVEL_FRAME: &str = "Level frame: origin at the stitch model's virtual eye; \
+y = true up (the setup's rig tilt/roll applied); -z = the rig's rest forward \
direction projected onto the horizontal plane; +x = right. Azimuth = atan2(x, -z) \
(positive = right), elevation = atan2(y, hypot(x, z)).";

/// Sidecar description of a full-panorama video, so players and analysis
/// tools can map every pixel to a direction from the camera (see
/// [`CylindricalOutput::metadata`]). Serialises to JSON with
/// `serde_json`. The geometry is fixed for the whole video.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PanoramaMetadata {
    /// [`PANORAMA_METADATA_SCHEMA`].
    pub schema: String,
    /// Projection; see [`VerticalMapping`] for its serialised names.
    pub projection: VerticalMapping,
    /// What the frame was fitted on.
    pub framing: FitSource,
    /// Video width in pixels.
    pub width: u32,
    /// Video height in pixels.
    pub height: u32,
    /// Horizontal value at the left and right pixel edges (radians for
    /// the level projections, `2 tan(phi / 2)` for pannini).
    pub x_range: [f32; 2],
    /// Vertical value at the bottom and top pixel edges, in the
    /// projection's units (see [`Self::pixel_to_direction`]).
    pub y_range: [f32; 2],
    /// Azimuth of the frame centre in the level frame, degrees, positive
    /// = left (the `yaw` of the formula).
    pub yaw_deg: f32,
    /// Downward tilt of the frame axis, degrees (pannini only, else 0).
    pub tilt_deg: f32,
    /// Horizontal field of view, degrees.
    pub horizontal_fov_deg: f32,
    /// Elevation of the bottom and top edges along the centre column,
    /// degrees above the level horizon.
    pub elevation_range_deg: [f32; 2],
    /// The setup's rig tilt, degrees (already applied in the level frame;
    /// for reference).
    pub rig_tilt_deg: f32,
    /// The setup's rig roll, degrees (as `rig_tilt_deg`).
    pub rig_roll_deg: f32,
    /// Margin added around the framed area, degrees.
    pub margin_deg: f32,
    /// Definition of the level frame.
    pub frame: String,
    /// The pixel -> direction formula, in words.
    pub pixel_to_direction: String,
}

impl CylindricalOutput {
    /// Sidecar metadata for a `width` x `height` video of this frame.
    /// `opts` is what the frame was fitted with; `rig_tilt` / `rig_roll`
    /// are the calibration's framing (radians).
    pub fn metadata(
        &self,
        width: u32,
        height: u32,
        opts: &FitOptions,
        rig_tilt: f32,
        rig_roll: f32,
    ) -> PanoramaMetadata {
        let u_half = self.vertical.horizontal_to_unit(self.half_span);
        let (e_lo, e_hi) = self.elevation_range_deg();
        PanoramaMetadata {
            schema: PANORAMA_METADATA_SCHEMA.to_string(),
            projection: self.vertical,
            framing: opts.source,
            width,
            height,
            x_range: [-u_half, u_half],
            y_range: [self.h_center - self.h_half, self.h_center + self.h_half],
            yaw_deg: self.yaw.to_degrees(),
            tilt_deg: self.pitch.to_degrees(),
            horizontal_fov_deg: (2.0 * self.half_span).to_degrees(),
            elevation_range_deg: [e_lo, e_hi],
            rig_tilt_deg: rig_tilt.to_degrees(),
            rig_roll_deg: rig_roll.to_degrees(),
            margin_deg: opts.margin_deg,
            frame: LEVEL_FRAME.to_string(),
            pixel_to_direction: PIXEL_TO_DIRECTION.to_string(),
        }
    }
}

impl PanoramaMetadata {
    /// Unit direction (level frame, see [`Self::frame`]) of the centre of
    /// pixel `(px, py)` (0-based, `py` down). The reference
    /// implementation of [`Self::pixel_to_direction`]; also accepts
    /// fractional pixels.
    pub fn pixel_to_direction(&self, px: f32, py: f32) -> Vector3<f32> {
        let nx = 2.0 * (px + 0.5) / self.width as f32 - 1.0;
        let ny = 1.0 - 2.0 * (py + 0.5) / self.height as f32;
        let x = self.x_range[0] + 0.5 * (nx + 1.0) * (self.x_range[1] - self.x_range[0]);
        let y = self.y_range[0] + 0.5 * (ny + 1.0) * (self.y_range[1] - self.y_range[0]);
        let d = match self.projection {
            VerticalMapping::Perspective => Vector3::new(x.sin(), y, -x.cos()),
            VerticalMapping::Angle => Vector3::new(x.sin() * y.cos(), y.sin(), -x.cos() * y.cos()),
            VerticalMapping::Transverse => {
                Vector3::new(x.sin(), x.cos() * y.sin(), -x.cos() * y.cos())
            }
            VerticalMapping::Pannini => {
                let p = 2.0 * (0.5 * x).atan();
                Vector3::new(p.sin(), y * (1.0 + p.cos()) * 0.5, -p.cos())
            }
        };
        let yaw = Rotation3::from_axis_angle(&Vector3::y_axis(), self.yaw_deg.to_radians());
        let tilt = Rotation3::from_axis_angle(&Vector3::x_axis(), -self.tilt_deg.to_radians());
        yaw * tilt * d.normalize()
    }
}

/// View-space rotation that tilts the frame's axis down by `pitch`
/// radians: the level direction `pitch` below the horizon becomes the new
/// forward (-Z), and the new +Y leans forward with it.
fn pitch_matrix(pitch: f32) -> Matrix4<f32> {
    Rotation3::from_axis_angle(&Vector3::x_axis(), pitch).to_homogeneous()
}

/// View matrix whose +Y is exactly the rig-corrected up axis and whose
/// forward (-Z) is horizontal: the perspective rest direction projected
/// onto the plane perpendicular to that axis, then rotated by `yaw`
/// around it. View-space angle around Y is then the cylinder angle.
pub fn cylinder_view(
    camera_position: &[f32; 3],
    yaw: f32,
    rig_tilt: f32,
    rig_roll: f32,
) -> Matrix4<f32> {
    let cam = VirtualCamera::new(camera_position);
    let (up, rest_forward) = rig_frame(&cam, rig_tilt, rig_roll);
    let up = up.normalize();
    let mut flat = rest_forward - up * rest_forward.dot(&up);
    if flat.norm() < 1e-6 {
        // Looking straight along the axis; any horizontal direction will do.
        flat = cam.base_right.cross(&up);
    }
    let flat = flat.normalize();
    let forward = UnitQuaternion::from_axis_angle(&Unit::new_normalize(up), yaw) * flat;
    let eye = Point3::from(cam.eye);
    Isometry3::look_at_rh(&eye, &Point3::from(cam.eye + forward), &up).to_homogeneous()
}

/// (horizontal min, horizontal max, elevation min, elevation max) of
/// `points` in the view at `yaw`, all radians. Vertical cylinder: angle
/// around the up axis and elevation. `transverse`: angle along the
/// view-x axis and angle around it (0 = forward, negative = down).
fn ranges(
    points: &[Point3<f32>],
    camera_position: &[f32; 3],
    yaw: f32,
    rig_tilt: f32,
    rig_roll: f32,
    transverse: bool,
) -> Result<(f32, f32, f32, f32), CylindricalFitError> {
    let view = cylinder_view(camera_position, yaw, rig_tilt, rig_roll);
    let mut t = (f32::INFINITY, f32::NEG_INFINITY);
    let mut h = (f32::INFINITY, f32::NEG_INFINITY);
    for p in points {
        let v = view.transform_point(p);
        let r = if transverse {
            (v.y * v.y + v.z * v.z).sqrt()
        } else {
            (v.x * v.x + v.z * v.z).sqrt()
        };
        if r < 1e-6 || (transverse && v.z >= 0.0) {
            return Err(CylindricalFitError::TooWide {
                span_deg: f32::NAN,
                elev_min_deg: -90.0,
                elev_max_deg: 90.0,
            });
        }
        let (theta, hh) = if transverse {
            (v.x.atan2(r), v.y.atan2(-v.z))
        } else {
            (v.x.atan2(-v.z), (v.y / r).atan())
        };
        t = (t.0.min(theta), t.1.max(theta));
        h = (h.0.min(hh), h.1.max(hh));
    }
    Ok((t.0, t.1, h.0, h.1))
}

#[cfg(test)]
mod tests {
    use super::*;
    const P: VerticalMapping = VerticalMapping::Perspective;

    fn o(vertical: VerticalMapping, margin_deg: f32, crop_bottom_deg: f32) -> FitOptions {
        FitOptions {
            vertical,
            source: FitSource::FieldRoi,
            margin_deg,
            crop_bottom_deg,
            tilt_deg: None,
        }
    }

    /// Clip-space (x, y) of world point `p` in frame `c`, the same maths
    /// as `vs_main` in fisheye.wgsl (non-transverse modes).
    fn project(c: &CylindricalOutput, p: &Point3<f32>) -> (f32, f32) {
        let v = c.view(&POS, 0.0, 0.0).transform_point(p);
        let r = (v.x * v.x + v.z * v.z).sqrt();
        let theta = v.x.atan2(-v.z);
        let (hx, h) = match c.vertical {
            VerticalMapping::Pannini => {
                let k = 2.0 / (1.0 - v.z / r);
                (k * v.x / r, k * v.y / r)
            }
            VerticalMapping::Angle => (theta, v.y.atan2(r)),
            VerticalMapping::Transverse => {
                let rho = (v.y * v.y + v.z * v.z).sqrt();
                (v.x.atan2(rho), v.y.atan2(-v.z))
            }
            VerticalMapping::Perspective => (theta, v.y / r),
        };
        let u = c.uniform();
        (hx / u[0], (h - u[1]) / u[2])
    }

    /// World points along a line in the level frame (view at yaw 0, no
    /// rig tilt): x from -`half` to `half`, fixed height `y` and depth `z`.
    fn level_line(half: f32, y: f32, z: f32) -> Vec<Point3<f32>> {
        let inv = cylinder_view(&POS, 0.0, 0.0, 0.0).try_inverse().unwrap();
        (-40..=40)
            .map(|i| inv.transform_point(&Point3::new(i as f32 / 40.0 * half, y, z)))
            .collect()
    }

    const POS: [f32; 3] = [1.0, 0.4, 1.0];

    /// World point seen at (theta, elevation) in the view at `yaw`.
    fn point_at(yaw: f32, theta: f32, elev: f32) -> Point3<f32> {
        let view = cylinder_view(&POS, yaw, 0.0, 0.0);
        let inv = view.try_inverse().unwrap();
        let dir = Point3::new(
            theta.sin() * elev.cos(),
            elev.sin(),
            -theta.cos() * elev.cos(),
        );
        inv.transform_point(&dir)
    }

    #[test]
    fn symmetric_points_fit_without_yaw_shift() {
        let pts = [
            point_at(0.0, -1.0, -0.3),
            point_at(0.0, 1.0, -0.3),
            point_at(0.0, 0.0, 0.05),
        ];
        let c = CylindricalOutput::fit_to_world_points(
            &pts,
            &POS,
            0.0,
            0.0,
            o(P, 0.0, 0.0),
            4000,
            1000,
        )
        .unwrap();
        assert!(c.yaw.abs() < 1e-3, "yaw {}", c.yaw);
        // Horizontal span 2 rad is the binding side at 4:1? h range is
        // tan(-0.3)..tan(0.05) = 0.359 wide -> natural 2/0.359 = 5.6 > 4,
        // so the vertical range grows instead.
        assert!(
            (c.half_span - 1.0).abs() < 1e-3,
            "half_span {}",
            c.half_span
        );
        assert!((c.aspect() - 4.0).abs() < 1e-3, "aspect {}", c.aspect());
    }

    #[test]
    fn off_centre_points_get_centred_yaw() {
        let pts = [
            point_at(0.0, 0.2, -0.2),
            point_at(0.0, 1.2, -0.2),
            point_at(0.0, 0.7, 0.0),
        ];
        let c = CylindricalOutput::fit_to_world_points(
            &pts,
            &POS,
            0.0,
            0.0,
            o(P, 0.0, 0.0),
            1000,
            1000,
        )
        .unwrap();
        let (t_min, t_max, _, _) = ranges(&pts, &POS, c.yaw, 0.0, 0.0, false).unwrap();
        assert!((t_min + t_max).abs() < 1e-3, "not centred: {t_min} {t_max}");
        assert!((t_max - t_min - 1.0).abs() < 1e-3);
    }

    #[test]
    fn margin_and_aspect_contain_every_point() {
        let pts = [
            point_at(0.0, -0.9, -0.5),
            point_at(0.0, 1.1, -0.1),
            point_at(0.0, 0.3, 0.1),
        ];
        let c = CylindricalOutput::fit_to_world_points(
            &pts,
            &POS,
            0.0,
            0.0,
            o(P, 3.0, 0.0),
            2560,
            1440,
        )
        .unwrap();
        assert!((c.aspect() - 2560.0 / 1440.0).abs() < 1e-3);
        let view = c.view(&POS, 0.0, 0.0);
        for p in &pts {
            let v = view.transform_point(p);
            let r = (v.x * v.x + v.z * v.z).sqrt();
            let x = v.x.atan2(-v.z) / c.half_span;
            let y = (v.y / r - c.h_center) / c.h_half;
            assert!(x.abs() < 1.0 && y.abs() < 1.0, "outside: {x} {y}");
        }
    }

    #[test]
    fn cylinder_axis_is_rig_up_and_forward_is_horizontal() {
        for (tilt, roll) in [(0.0, 0.0), (0.3, 0.0), (-0.2, 0.1)] {
            let cam = VirtualCamera::new(&POS);
            let (up, _) = rig_frame(&cam, tilt, roll);
            let view = cylinder_view(&POS, 0.4, tilt, roll);
            let up_view = view.transform_vector(&up.normalize());
            assert!(
                (up_view - nalgebra::Vector3::y()).norm() < 1e-5,
                "{up_view:?}"
            );
        }
    }

    #[test]
    fn angle_mapping_contains_points_and_fits_a_steep_field_wider() {
        // Like the Tivoli rig: 170 deg wide, elevation -56 to -2 deg. The
        // near edge is steep, so the perspective mapping is ~2:1 and
        // cannot fill 5120x1440; the angle mapping is ~3:1 and can fill
        // 5120x1600.
        let pts = [
            point_at(0.0, -1.48, -0.035),
            point_at(0.0, 1.48, -0.035),
            point_at(0.0, 0.0, -0.977),
        ];
        match CylindricalOutput::fit_to_world_points(
            &pts,
            &POS,
            0.0,
            0.0,
            o(P, 0.0, 0.0),
            5120,
            1440,
        ) {
            Err(CylindricalFitError::OutputTooWide { max_aspect }) => {
                assert!(max_aspect > 2.0 && max_aspect < 3.56, "{max_aspect}")
            }
            other => panic!("expected OutputTooWide, got {other:?}"),
        }
        let a = VerticalMapping::Angle;
        let c = CylindricalOutput::fit_to_world_points(
            &pts,
            &POS,
            0.0,
            0.0,
            o(a, 0.0, 0.0),
            5120,
            1600,
        )
        .unwrap();
        assert_eq!(c.uniform()[3], 1.0);
        let view = c.view(&POS, 0.0, 0.0);
        for p in &pts {
            let v = view.transform_point(p);
            let r = (v.x * v.x + v.z * v.z).sqrt();
            let x = v.x.atan2(-v.z) / c.half_span;
            let y = (v.y.atan2(r) - c.h_center) / c.h_half;
            assert!(
                x.abs() <= 1.0 + 1e-4 && y.abs() <= 1.0 + 1e-4,
                "outside: {x} {y}"
            );
        }
    }

    #[test]
    fn bottom_crop_raises_the_bottom_edge_and_widens_the_natural_aspect() {
        let pts = [
            point_at(0.0, -1.0, -0.8),
            point_at(0.0, 1.0, -0.8),
            point_at(0.0, 0.0, -0.05),
        ];
        let a = VerticalMapping::Angle;
        let full =
            CylindricalOutput::fit_to_world_points(&pts, &POS, 0.0, 0.0, o(a, 0.0, 0.0), 3, 1)
                .unwrap();
        let cut =
            CylindricalOutput::fit_to_world_points(&pts, &POS, 0.0, 0.0, o(a, 0.0, 20.0), 3, 1)
                .unwrap();
        // The 3:1 target grows the vertical range about its centre, so
        // compare the natural aspects (before growth) with the numbers
        // worked out by hand: 2 rad wide, 0.75 rad tall, minus the crop.
        assert!(cut.natural_aspect > full.natural_aspect);
        assert!(
            (full.natural_aspect - 2.0 / 0.75).abs() < 0.02,
            "{}",
            full.natural_aspect
        );
        assert!(
            (cut.natural_aspect - 2.0 / (0.75 - 20f32.to_radians())).abs() < 0.03,
            "{}",
            cut.natural_aspect
        );
        // A crop that swallows the whole field is refused.
        assert!(matches!(
            CylindricalOutput::fit_to_world_points(&pts, &POS, 0.0, 0.0, o(a, 0.0, 45.0), 3, 1),
            Err(CylindricalFitError::InvalidInput(_))
        ));
    }

    #[test]
    fn transverse_keeps_lines_parallel_to_the_axis_straight() {
        // A line parallel to the view x axis at fixed height/depth has the
        // same angle around the axis everywhere, over a 160 degree span.
        let inv = cylinder_view(&POS, 0.0, 0.0, 0.0).try_inverse().unwrap();
        let near: Vec<_> = (-30..=30)
            .map(|i| inv.transform_point(&Point3::new(i as f32 * 0.5, -1.0, -3.0)))
            .collect();
        let far: Vec<_> = (-30..=30)
            .map(|i| inv.transform_point(&Point3::new(i as f32 * 0.5, -0.2, -20.0)))
            .collect();
        let (_, _, e0, e1) = ranges(&near, &POS, 0.0, 0.0, 0.0, true).unwrap();
        assert!((e1 - e0).abs() < 1e-4, "near line not straight: {e0} {e1}");
        let mut all = near.clone();
        all.extend(far);
        let t = VerticalMapping::Transverse;
        let c = CylindricalOutput::fit_to_world_points(&all, &POS, 0.0, 0.0, o(t, 0.0, 0.0), 3, 1)
            .unwrap();
        assert_eq!(c.uniform()[3], 2.0);
        assert!(c.yaw.abs() < 1e-3, "yaw {}", c.yaw);
        let (lo, hi) = c.elevation_range_deg();
        assert!(hi > lo);
    }

    #[test]
    fn rejects_bad_input() {
        let pts = [point_at(0.0, 0.0, 0.0)];
        assert!(matches!(
            CylindricalOutput::fit_to_world_points(&pts, &POS, 0.0, 0.0, o(P, 3.0, 0.0), 0, 10),
            Err(CylindricalFitError::InvalidInput(_))
        ));
        assert!(matches!(
            CylindricalOutput::fit_to_world_points(&pts, &POS, 0.0, 0.0, o(P, 40.0, 0.0), 10, 10),
            Err(CylindricalFitError::InvalidInput(_))
        ));
        assert!(matches!(
            CylindricalOutput::fit_to_world_points(&[], &POS, 0.0, 0.0, o(P, 3.0, 0.0), 10, 10),
            Err(CylindricalFitError::NoMappablePoints)
        ));
        let wide = [point_at(0.0, -2.5, 0.0), point_at(0.0, 2.5, 0.0)];
        assert!(matches!(
            CylindricalOutput::fit_to_world_points(&wide, &POS, 0.0, 0.0, o(P, 3.0, 0.0), 10, 10),
            Err(CylindricalFitError::TooWide { .. })
        ));
        // A tilt is Pannini-only, and bounded.
        let tilted = |vertical, t| FitOptions {
            tilt_deg: Some(t),
            ..o(vertical, 3.0, 0.0)
        };
        assert!(matches!(
            CylindricalOutput::fit_to_world_points(&pts, &POS, 0.0, 0.0, tilted(P, 30.0), 10, 10),
            Err(CylindricalFitError::InvalidInput(_))
        ));
        assert!(matches!(
            CylindricalOutput::fit_to_world_points(
                &pts,
                &POS,
                0.0,
                0.0,
                tilted(VerticalMapping::Pannini, 85.0),
                10,
                10
            ),
            Err(CylindricalFitError::InvalidInput(_))
        ));
    }

    const PN: VerticalMapping = VerticalMapping::Pannini;

    /// A steep rig like Tivoli in level-frame units (camera 1 above the
    /// ground): near touchline at elevation -56 deg and ~172 deg wide,
    /// far touchline at -2 deg.
    fn steep_field() -> (Vec<Point3<f32>>, Vec<Point3<f32>>) {
        (level_line(10.0, -1.0, -0.67), level_line(10.0, -1.0, -28.6))
    }

    #[test]
    fn pitch_turns_the_view_down() {
        let pts = [point_at(0.0, -0.4, -0.5), point_at(0.0, 0.4, -0.5)];
        let tilted = FitOptions {
            tilt_deg: Some(0.5f32.to_degrees()),
            ..o(PN, 0.0, 0.0)
        };
        let c = CylindricalOutput::fit_to_world_points(&pts, &POS, 0.0, 0.0, tilted, 4, 1).unwrap();
        assert!((c.pitch - 0.5).abs() < 1e-5);
        // A point 0.5 rad below the level horizon, straight ahead, is the
        // tilted frame's forward direction.
        let v = c
            .view(&POS, 0.0, 0.0)
            .transform_point(&point_at(0.0, 0.0, -0.5));
        assert!(v.x.abs() < 1e-5 && v.y.abs() < 1e-5 && v.z < 0.0, "{v:?}");
    }

    #[test]
    fn pannini_auto_tilt_looks_at_the_middle_of_the_field() {
        let (near, far) = steep_field();
        let all: Vec<_> = near.iter().chain(&far).copied().collect();
        let c = CylindricalOutput::fit_to_world_points(&all, &POS, 0.0, 0.0, o(PN, 3.0, 0.0), 3, 1)
            .unwrap();
        let (_, _, e_lo, e_hi) = ranges(&all, &POS, c.yaw, 0.0, 0.0, false).unwrap();
        assert!(
            (c.pitch + 0.5 * (e_lo + e_hi)).abs() < 1e-4,
            "pitch {}",
            c.pitch
        );
        assert!(c.pitch > 0.0);
        assert_eq!(c.uniform()[3], 3.0);
    }

    #[test]
    fn pannini_contains_every_point_with_margin_and_any_aspect() {
        let (near, far) = steep_field();
        let all: Vec<_> = near.iter().chain(&far).copied().collect();
        for (w, h) in [(5120, 1600), (5760, 2196), (1920, 1080), (8000, 1000)] {
            let c = match CylindricalOutput::fit_to_world_points(
                &all,
                &POS,
                0.0,
                0.0,
                o(PN, 3.0, 0.0),
                w,
                h,
            ) {
                Ok(c) => c,
                Err(CylindricalFitError::OutputTooWide { max_aspect }) => {
                    assert!(w as f32 / h as f32 > max_aspect, "{w}x{h} {max_aspect}");
                    continue;
                }
                Err(e) => panic!("{w}x{h}: {e}"),
            };
            assert!((c.aspect() - w as f32 / h as f32).abs() < 1e-3, "{w}x{h}");
            for p in &all {
                let (x, y) = project(&c, p);
                assert!(x.abs() < 1.0 && y.abs() < 1.0, "{w}x{h}: outside {x} {y}");
            }
        }
    }

    #[test]
    fn pannini_round_trips_the_horizontal_unit() {
        for phi in [-2.3f32, -1.0, 0.0, 0.4, 2.3] {
            let u = PN.horizontal_to_unit(phi);
            assert!((PN.unit_to_horizontal(u) - phi).abs() < 1e-5, "{phi}");
        }
    }

    #[test]
    fn pannini_bends_the_near_touchline_less_than_the_angle_mapping() {
        // The level mappings look at the horizon, so a near touchline under
        // a mast is a deep U across most of the frame height. The tilted
        // Pannini frame looks at the field and bends it much less.
        let (near, far) = steep_field();
        let all: Vec<_> = near.iter().chain(&far).copied().collect();
        let bend = |vertical| {
            let fit = |w, h| {
                CylindricalOutput::fit_to_world_points(
                    &all,
                    &POS,
                    0.0,
                    0.0,
                    o(vertical, 0.0, 0.0),
                    w,
                    h,
                )
                .unwrap()
            };
            // Refit at the field's own ratio, so the frame is the field.
            let natural = fit(2, 1).natural_aspect;
            let c = fit((natural * 1000.0).round() as u32, 1000);
            // Fraction of the whole field's height the near line spans.
            let spread = |pts: &[Point3<f32>]| {
                let ys: Vec<f32> = pts.iter().map(|p| project(&c, p).1).collect();
                ys.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
                    - ys.iter().cloned().fold(f32::INFINITY, f32::min)
            };
            spread(&near) / spread(&all)
        };
        let (angle, pannini) = (bend(VerticalMapping::Angle), bend(PN));
        assert!(pannini < 0.6 * angle, "angle {angle}, pannini {pannini}");
    }

    #[test]
    fn metadata_maps_pixels_back_to_the_level_direction_of_every_point() {
        // The documented pixel -> direction formula must invert what the
        // renderer (the shader maths in `project`) draws, for every
        // projection, including yaw and the Pannini tilt.
        // Transverse cannot show the steep near line (it would run past
        // its axis), so it gets a field seen from further away.
        let field = |vertical| {
            let (near, far) = if vertical == VerticalMapping::Transverse {
                (level_line(10.0, -1.0, -4.0), level_line(10.0, -1.0, -28.6))
            } else {
                steep_field()
            };
            // Turn the field 0.3 rad to the right, so the fit has yaw.
            let rot = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -0.3);
            let eye = Point3::from(VirtualCamera::new(&POS).eye);
            near.into_iter()
                .chain(far)
                .map(|p| eye + rot * (p - eye))
                .collect::<Vec<_>>()
        };
        let level = cylinder_view(&POS, 0.0, 0.0, 0.0);
        for vertical in [
            VerticalMapping::Perspective,
            VerticalMapping::Angle,
            VerticalMapping::Transverse,
            PN,
        ] {
            let off_centre = field(vertical);
            let opts = o(vertical, 2.0, 0.0);
            let (w, h) = (3000u32, 1000u32);
            let c = match CylindricalOutput::fit_to_world_points(
                &off_centre,
                &POS,
                0.0,
                0.0,
                opts,
                w,
                h,
            ) {
                Ok(c) => c,
                Err(CylindricalFitError::OutputTooWide { max_aspect }) => {
                    let h = (w as f32 / (0.9 * max_aspect)) as u32;
                    CylindricalOutput::fit_to_world_points(&off_centre, &POS, 0.0, 0.0, opts, w, h)
                        .unwrap()
                }
                Err(e) => panic!("{vertical:?}: {e}"),
            };
            let h = (w as f32 / c.aspect()).round() as u32;
            let meta = c.metadata(w, h, &opts, 0.0, 0.0);
            // JSON round trip keeps everything.
            let json = serde_json::to_string(&meta).unwrap();
            let back: PanoramaMetadata = serde_json::from_str(&json).unwrap();
            assert_eq!(back.projection, vertical);
            for p in &off_centre {
                let (x, y) = project(&c, p);
                let px = 0.5 * (x + 1.0) * w as f32 - 0.5;
                let py = 0.5 * (1.0 - y) * h as f32 - 0.5;
                let got = back.pixel_to_direction(px, py);
                let want = level.transform_point(p).coords.normalize();
                let err = got.angle(&want).to_degrees();
                assert!(
                    err < 0.2,
                    "{vertical:?}: {err} deg off ({got:?} vs {want:?})"
                );
            }
        }
    }

    #[test]
    fn metadata_json_uses_projection_names() {
        let c = CylindricalOutput::fit_to_world_points(
            &[point_at(0.0, -0.5, -0.4), point_at(0.0, 0.5, 0.0)],
            &POS,
            0.0,
            0.0,
            o(VerticalMapping::Angle, 0.0, 0.0),
            2,
            1,
        )
        .unwrap();
        let json = serde_json::to_value(c.metadata(
            4000,
            2000,
            &o(VerticalMapping::Angle, 0.0, 0.0),
            0.1,
            0.0,
        ))
        .unwrap();
        assert_eq!(json["schema"], PANORAMA_METADATA_SCHEMA);
        assert_eq!(json["projection"], "equirectangular");
        assert_eq!(json["framing"], "field_roi");
        assert!((json["rig_tilt_deg"].as_f64().unwrap() - 0.1f64.to_degrees()).abs() < 1e-3);
    }
}
