//! Stitch subcommand: encode two video files into a panoramic output.
//!
//! Uses `StitchJob` (Layer 3 API) for all cases, including autocam.
//! The `on_session` callback wires up detection and direction when a
//! YOLO model is provided.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// Arguments for the stitch subcommand, collected from CLI parsing.
///
/// `detection_interval`, `lookahead`, and `tracking_mode` are only
/// consumed inside `#[cfg(feature = "autocam")]` blocks below, so
/// `--no-default-features` builds see them as dead. Silence the lint
/// here instead of per-field gating to keep the struct shape stable
/// across features.
#[allow(dead_code)]
pub struct StitchArgs<'a> {
    pub left: &'a str,
    pub right: &'a str,
    pub calibration: &'a str,
    pub output: &'a str,
    pub width: u32,
    pub height: u32,
    pub blend: Option<f32>,
    /// Flip which camera fades in over the other at the blend seam. See
    /// `reco_core::calibration::Topology::blend_flip_direction`.
    pub blend_flip_direction: bool,
    /// Use a 2-band spatial blend at the seam. See
    /// `reco_core::calibration::Topology::multiband_blend_enabled`.
    pub multiband: bool,
    /// Draw a debug line at the exact geometric seam position. See
    /// `reco_core::render::pipeline::StitchPipeline::set_show_seam_line`.
    pub show_seam_line: bool,
    /// `--overlap-view` (validated by clap) - see
    /// `reco_core::render::renderer::OverlapView`.
    pub overlap_view: Option<&'a str>,
    /// `--overlap-opacity`.
    pub overlap_opacity: f32,
    /// `--full-panorama` margin in degrees. See
    /// `reco_io::stitch_job::StitchJob::full_panorama`.
    pub full_panorama: Option<f32>,
    /// `--full-panorama-vertical` (validated by clap): "perspective", "angle", "transverse" or "pannini".
    pub full_panorama_vertical: &'a str,
    /// `--full-panorama-crop-bottom` in degrees.
    pub full_panorama_crop_bottom: f32,
    /// `--full-panorama-tilt` in degrees (pannini only).
    pub full_panorama_tilt: Option<f32>,
    /// `--full-panorama-framing` (validated by clap): "field" or "coverage".
    pub full_panorama_framing: &'a str,
    /// `--full-panorama-native`: `Some(0)` = native size without a cap,
    /// `Some(w)` = capped at `w` wide.
    pub full_panorama_native: Option<u32>,
    /// Manual seam nudge. See `reco_core::calibration::Topology::seam_offset`.
    pub seam_offset: f32,
    /// Disable auto exposure/color matching at the seam. See
    /// `reco_core::calibration::Topology::color_match_enabled`.
    pub no_color_match: bool,
    /// Manual per-camera gamma applied before the automatic match.
    /// `None` leaves the calibration's own value alone. See
    /// `reco_core::calibration::Topology::color_gamma_left`.
    pub color_gamma_left: Option<f32>,
    pub color_gamma_right: Option<f32>,
    pub start_time: Option<f64>,
    pub end_time: Option<f64>,
    pub max_frames: Option<u64>,
    /// Time ranges to exclude from the export (e.g. a halftime pause).
    /// See `reco_io::cut_range` and `--cut-range`'s help text.
    pub cut_ranges: Vec<reco_io::cut_range::CutRange>,
    /// Time ranges to keep, everything else excluded - the inverse of
    /// `cut_ranges`, for a highlight reel. Turned into a start time, an
    /// end time and the cut ranges between the clips; the engine has no
    /// separate notion of a keep range. Mutually exclusive with
    /// `cut_ranges`/`start_time`/`end_time` (enforced by clap).
    pub keep_ranges: Vec<reco_io::cut_range::CutRange>,
    /// `Some((fade_secs, hold_secs))` shows a "PAUZE" dip-to-black
    /// transition at every cut-range boundary. See
    /// `--pause-overlay`/`--pause-overlay-fade`/`--pause-overlay-hold`'s
    /// help text.
    pub pause_overlay: Option<(f32, f32)>,
    /// Caption on the pause overlay card (`--pause-overlay-caption`);
    /// empty = plain dip to black.
    pub pause_overlay_caption: &'a str,
    pub encoder_name: Option<String>,
    pub codec: &'a str,
    pub quality: &'a str,
    pub sync_offset: i64,
    pub model_path: Option<&'a str>,
    pub detection_interval: u64,
    pub lookahead: f64,
    pub lookahead_reduced_bit_depth: bool,
    /// See `reco-cli`'s `--async-detect` flag help text.
    pub async_detect: bool,
    pub tracking_mode: &'a str,
    pub quality_value: Option<u8>,
    pub preset: Option<String>,
    /// Bitrate ceiling override, in Mbps. See `--max-bitrate`'s help text.
    pub max_bitrate: Option<u32>,
    /// Output container selector (`mp4` / `fmp4` / `mkv`). None
    /// means default (plain MP4, finalized at close). `mkv` or
    /// `fmp4` for streamable tee use.
    pub container: Option<&'a str>,
    /// `--faststart`: move the MP4 index to the front at close.
    pub faststart: bool,
    /// Optional replay-recording output path. When `Some`, the
    /// stitch job writes a stacked-video copy of the source frames
    /// alongside the stitched output (M6.5 feature, `replay`
    /// feature flag on reco-cli).
    pub replay_path: Option<&'a str>,
    /// Optional replay-tile downscale `(width, height)`. When
    /// `Some`, the GPU pack shader produces smaller replay tiles
    /// (FRICTION reco-obs A19). Has no effect without
    /// [`Self::replay_path`]. GPU path only — CPU-resident
    /// sources log a warn and record at source dims.
    pub replay_scale: Option<(u32, u32)>,
    /// When true, silently continue without tracking if detection
    /// cannot run (e.g. zero-copy mode without TensorRT). Default
    /// false: error out so the user knows tracking was requested but
    /// not delivered.
    pub allow_no_tracking: bool,
    /// Force CPU decode to enable ORT CPU detection without TensorRT.
    pub no_zero_copy: bool,
    /// Path for pipeline event JSONL output.
    pub events_path: Option<&'a str>,
    /// Minimap setup JSON; draws the pitch minimap overlay when set.
    pub minimap_path: Option<&'a str>,
    /// Minimap screen corner (`bottom_right` ...).
    pub minimap_corner: &'a str,
    /// Minimap width as a fraction of the output width.
    pub minimap_width: f32,
    /// Minimap gap to the frame edges as a fraction of the output height.
    pub minimap_margin: f32,
    /// Precomputed trajectory CSV (overrides AI panner).
    pub trajectory_path: Option<&'a str>,
    /// FieldPanner tuning JSON (field mode); only present keys override.
    pub panner_config_path: Option<&'a str>,
    /// Named panner preset (base config); JSON overlays on top.
    pub panner_preset: Option<&'a str>,
    /// Ball tracker's player-anchor gate override (radians). See
    /// `reco_autocam::AutocamConfig::player_anchor_max_rad`.
    pub player_anchor_rad: Option<f32>,
    /// Ball tracker's coast-budget override (seconds). See
    /// `reco_autocam::AutocamConfig::ball_coast_secs`.
    pub ball_coast_secs: Option<f32>,
    /// Max distance (radians) a *new* ball track may start from the
    /// main player group. See
    /// `reco_autocam::AutocamConfig::ball_acquire_max_dist_from_cluster`.
    pub ball_acquire_max_dist: Option<f32>,
    /// Tracked frames before the acquisition gate arms itself. See
    /// `reco_autocam::AutocamConfig::ball_acquire_established_frames`.
    pub ball_acquire_established_frames: Option<u64>,
    /// Confidence needed to follow a long jump. See
    /// `reco_autocam::AutocamConfig::ball_jump_confidence`.
    pub ball_jump_confidence: Option<f32>,
    /// Apparent ball speed limit (rad per tick). See
    /// `reco_autocam::AutocamConfig::ball_max_speed_rad_per_tick`.
    pub ball_max_speed: Option<f32>,
    /// Ball detection pitch ceiling (radians). See
    /// `reco_autocam::AutocamConfig::ball_max_pitch`.
    pub ball_max_pitch: Option<f32>,
    /// Coast carry time constant (seconds). See
    /// `reco_autocam::AutocamConfig::ball_coast_carry_secs`.
    pub ball_coast_carry: Option<f32>,
    /// Player pitch ceiling for the action cluster. See
    /// `reco_autocam::panners::FieldPannerConfig::max_player_pitch`.
    pub max_player_pitch: Option<f32>,
    /// Seconds to hold the aim on a lost ball. See
    /// `reco_autocam::panners::FieldPannerConfig::ball_hold_secs`.
    pub ball_hold_secs: Option<f32>,
    /// Zoom-target smoothing rate override. See
    /// `reco_autocam::panners::FieldPannerConfig::fov_alpha`.
    pub fov_alpha: Option<f32>,
    /// Cluster-position smoothing rate override. See
    /// `reco_autocam::panners::FieldPannerConfig::cluster_alpha`.
    pub cluster_alpha: Option<f32>,
    /// Detector confidence floor override `[0,1]`. See
    /// `reco_autocam::AutocamConfig::confidence_threshold`.
    pub confidence_threshold: Option<f32>,
    /// AI contrast boost (CLAHE clip limit on the detector input, `0.0` = off).
    /// See `reco_autocam::AutocamConfig::ai_contrast_boost`.
    pub ai_contrast_boost: f32,
}

/// Run the stitch subcommand.
pub fn run_stitch(args: StitchArgs<'_>, interrupted: &Arc<AtomicBool>) -> anyhow::Result<()> {
    const MAX_DIM: u32 = 8192;
    anyhow::ensure!(
        args.width > 0 && args.width <= MAX_DIM && args.height > 0 && args.height <= MAX_DIM,
        "Output dimensions {}x{} out of range: width and height must be 1..={MAX_DIM}",
        args.width,
        args.height,
    );

    let progress = crate::helpers::ProgressReporter::new(30);

    // Load calibration up front so we can extract field_roi for autocam
    // and pass the pre-loaded calibration to StitchJob. `field_roi` is
    // only consumed under the autocam feature; a leading underscore
    // silences the unused-var lint on `--no-default-features` builds.
    let cal = reco_core::calibration::Calibration::from_file(Path::new(args.calibration))?;
    // Densified so RoiFilteredDetector's point-in-polygon test follows
    // the true (curved, in raw-distorted space) field boundary instead
    // of straight-lining between the calibration's few stored vertices -
    // see `FieldRoi::densified`'s doc comment.
    #[cfg_attr(not(feature = "autocam"), allow(unused_variables))]
    let field_roi = cal
        .field_roi
        .as_ref()
        .map(|roi| roi.densified(&cal.lenses[0], &cal.lenses[1]));
    // Manual AI-tracking pitch safety margin - see
    // `reco_core::calibration::AutocamPitchLimits`'s doc comment. Set
    // unconditionally in the `on_session` hook below (harmless without
    // a panner attached), mirroring the GUI export path.
    #[cfg_attr(not(feature = "autocam"), allow(unused_variables))]
    let autocam_pitch_limits = cal.autocam_pitch_limits;

    // Accept `a.mp4;b.mp4;c.mp4` to chain segments via the concat demuxer
    // (mirrors the GUI's multi-segment selection). A single path stays Single.
    let to_input = |s: &str| -> reco_io::stitch_job::InputPath {
        let parts: Vec<std::path::PathBuf> = s
            .split(';')
            .filter(|p| !p.is_empty())
            .map(std::path::PathBuf::from)
            .collect();
        if parts.len() > 1 {
            log::info!(
                "CLI input: {} segments, chaining via concat demuxer",
                parts.len()
            );
            reco_io::stitch_job::InputPath::Chained(parts)
        } else {
            reco_io::stitch_job::InputPath::Single(std::path::PathBuf::from(s))
        }
    };
    // Snapshot the settings actually used for this export into the
    // output container's "comment" tag, so a batch of test exports
    // with varying AI/blend settings stays self-describing without a
    // separate sidecar file (`ffprobe -show_entries format_tags`).
    let metadata_comment = serde_json::json!({
        "reco_export": {
            "codec": args.codec,
            "quality": args.quality,
            "quality_value": args.quality_value,
            "max_bitrate_mbps": args.max_bitrate,
            "resolution": format!("{}x{}", args.width, args.height),
            "blend_width": args.blend,
            "blend_flip_direction": args.blend_flip_direction,
            "multiband_blend": args.multiband,
            "show_seam_line": args.show_seam_line,
            "seam_offset": args.seam_offset,
            "color_match": !args.no_color_match,
            // Only recorded when overridden - otherwise the value in
            // force is the calibration's, which this side doesn't read.
            "color_gamma_left": args.color_gamma_left,
            "color_gamma_right": args.color_gamma_right,
            "autocam": {
                "model_path": args.model_path,
                "tracking_mode": args.tracking_mode,
                "detection_interval": args.detection_interval,
                "lookahead_secs": args.lookahead,
                "lookahead_reduced_bit_depth": args.lookahead_reduced_bit_depth,
                "panner_preset": args.panner_preset,
                "panner_config_path": args.panner_config_path,
                "player_anchor_rad": args.player_anchor_rad,
                "ball_coast_secs": args.ball_coast_secs,
                "ball_acquire_max_dist": args.ball_acquire_max_dist,
                "ball_acquire_established_frames": args.ball_acquire_established_frames,
                "ball_jump_confidence": args.ball_jump_confidence,
                "ball_max_speed": args.ball_max_speed,
                "ball_max_pitch": args.ball_max_pitch,
                "ball_coast_carry": args.ball_coast_carry,
                "max_player_pitch": args.max_player_pitch,
                "ball_hold_secs": args.ball_hold_secs,
                "confidence_threshold": args.confidence_threshold,
                "ai_contrast_boost": args.ai_contrast_boost,
            }
        }
    })
    .to_string();

    // Built before `cal` moves into the job; attached to it below.
    #[cfg(feature = "minimap")]
    let minimap = build_minimap(&args, &cal)?;
    #[cfg(not(feature = "minimap"))]
    anyhow::ensure!(
        args.minimap_path.is_none(),
        "--minimap is not part of this build (cargo feature `minimap`)"
    );

    let mut job = reco_io::StitchJob::with_calibration(
        to_input(args.left),
        to_input(args.right),
        cal,
        args.output,
    )
    .codec(parse_codec(args.codec))
    .quality(parse_quality(args.quality))
    .resolution(args.width, args.height)
    .blend_flip_direction(args.blend_flip_direction)
    .multiband_blend_enabled(args.multiband)
    .show_seam_line(args.show_seam_line)
    .seam_offset(args.seam_offset)
    .color_match_enabled(!args.no_color_match)
    .metadata_comment(metadata_comment)
    .on_progress(move |p: &reco_core::session::types::FrameProgress| {
        // Use the session's own elapsed clock so the reported
        // rate excludes one-time GPU / encoder / ORT init and
        // reflects only the decode → stitch → encode loop.
        progress.report_with_elapsed(p.frames_completed, p.elapsed);
    });

    if let Some(b) = args.blend {
        job = job.blend_width(b);
    }
    // Per side, so giving one flag without the other leaves the other
    // camera's calibrated value alone instead of resetting it to identity.
    job = job.color_gamma(args.color_gamma_left, args.color_gamma_right);
    if let Some(name) = args.overlap_view {
        use reco_core::render::renderer::{OverlapView, OverlapViewMode};
        let mode = match name {
            "right-over-left" => OverlapViewMode::RightOverLeft,
            "left-over-right" => OverlapViewMode::LeftOverRight,
            "difference" => OverlapViewMode::Difference,
            "both" => OverlapViewMode::Both,
            _ => OverlapViewMode::Off,
        };
        job = job.overlap_view(OverlapView {
            mode,
            opacity: args.overlap_opacity,
        });
    }
    if let Some(margin) = args.full_panorama {
        if args.model_path.is_some() {
            anyhow::bail!(
                "--full-panorama shows one fixed frame, so AI tracking (--model) has nothing to steer; drop one of the two"
            );
        }
        if !(0.0..=30.0).contains(&margin) {
            anyhow::bail!("--full-panorama margin must be 0 to 30 degrees, got {margin}");
        }
        use reco_core::render::cylindrical::VerticalMapping;
        let vertical = match args.full_panorama_vertical {
            "angle" => VerticalMapping::Angle,
            "transverse" => VerticalMapping::Transverse,
            "pannini" => VerticalMapping::Pannini,
            _ => VerticalMapping::Perspective,
        };
        let source = match args.full_panorama_framing {
            "coverage" => reco_core::render::cylindrical::FitSource::FullCoverage,
            _ => reco_core::render::cylindrical::FitSource::FieldRoi,
        };
        job = job.full_panorama(reco_core::render::cylindrical::FitOptions {
            vertical,
            source,
            margin_deg: margin,
            crop_bottom_deg: args.full_panorama_crop_bottom,
            tilt_deg: args.full_panorama_tilt,
        });
        if let Some(max_width) = args.full_panorama_native {
            job = job.full_panorama_native((max_width > 0).then_some(max_width));
        }
    }
    if let Some(t) = args.start_time {
        job = job.start_time(t);
    }
    if let Some(t) = args.end_time {
        job = job.end_time(t);
    }
    if let Some(n) = args.max_frames {
        job = job.max_frames(n);
    }
    if !args.cut_ranges.is_empty() {
        job = job.cut_ranges(args.cut_ranges.clone());
    }
    // A highlight reel is an ordinary cut-range export whose cuts are
    // everything between the clips, so this converts rather than adding
    // a second mechanism the engine would have to understand.
    if !args.keep_ranges.is_empty() {
        let windows = reco_io::cut_range::merge_windows(
            args.keep_ranges
                .iter()
                .map(|r| (r.start_secs, r.end_secs))
                .collect(),
        );
        let (Some(first), Some(last)) = (windows.first(), windows.last()) else {
            anyhow::bail!("--keep-range: no usable ranges after merging");
        };
        let gaps: Result<Vec<_>, String> = reco_io::cut_range::gaps_between(&windows)
            .into_iter()
            .map(|(start, end)| reco_io::cut_range::CutRange::new(start, end))
            .collect();
        let gaps = gaps.map_err(|e| anyhow::anyhow!("--keep-range: {e}"))?;
        log::info!(
            "Keep ranges: {} clip(s) totalling {:.1}s, spanning {:.2}-{:.2}s",
            windows.len(),
            windows.iter().map(|(s, e)| e - s).sum::<f64>(),
            first.0,
            last.1,
        );
        job = job.start_time(first.0).end_time(last.1).cut_ranges(gaps);
    }
    if let Some((fade_secs, hold_secs)) = args.pause_overlay {
        job = job
            .pause_overlay(fade_secs, hold_secs)
            .pause_overlay_caption(args.pause_overlay_caption);
    }
    if args.sync_offset != 0 {
        job = job.sync_offset(args.sync_offset);
    }
    if args.no_zero_copy {
        job = job.force_cpu_decode();
    }
    // Lookahead only helps when an AI panner drives the camera: it buffers
    // future frames so the panner can lead and the loop can centered-smooth.
    // For a plain stitch (no model) or sweep mode it would only add latency
    // and VRAM, so skip it and say why.
    let tracking_active = args.model_path.is_some() && args.tracking_mode != "sweep";
    if args.lookahead > 0.0 {
        if tracking_active {
            job = job.lookahead(args.lookahead);
            log::info!(
                "Lookahead: {:.1}s buffer enabled (AI tracking active)",
                args.lookahead
            );
            if args.lookahead_reduced_bit_depth {
                job = job.lookahead_reduced_bit_depth(true);
                log::info!(
                    "Lookahead bit depth: reduced to 8-bit (halved VRAM, 10-bit sources only)"
                );
            }
        } else {
            log::debug!(
                "Lookahead {:.1}s ignored: no AI tracking (needs --model, non-sweep); \
                 a plain stitch needs none",
                args.lookahead
            );
        }
    }
    if args.events_path.is_some() {
        job = job.events(args.events_path.expect("checked above"));
    }
    if let Some(ref enc) = args.encoder_name {
        job = job.encoder_name(enc);
    }
    if let Some(qv) = args.quality_value {
        job = job.quality_value(qv);
    }
    if let Some(ref preset) = args.preset {
        job = job.preset(preset);
    }
    if let Some(mbps) = args.max_bitrate {
        job = job.max_bitrate_mbps(mbps);
    }
    if let Some(container) = args.container {
        let fmt: reco_io::output::Format = container
            .parse()
            .map_err(|e: String| anyhow::anyhow!("{e} (expected mp4, fmp4, mkv, mov, or flv)"))?;
        job = job.format(fmt);
    }
    job = job.faststart(args.faststart);

    // Opt-in replay recording. The builder call is all the
    // consumer needs - StitchJob owns the encoder lifecycle, the
    // per-frame tap, and the finalize.
    #[cfg(feature = "replay")]
    if let Some(replay_path) = args.replay_path {
        job = job.with_replay_recording(replay_path);
        if let Some((w, h)) = args.replay_scale {
            job = job.with_replay_scale(w, h);
            println!("Replay recording: {replay_path} (scaled to {w}x{h} per tile)");
        } else {
            println!("Replay recording: {replay_path}");
        }
    }
    #[cfg(feature = "replay")]
    if args.replay_scale.is_some() && args.replay_path.is_none() {
        log::warn!("--replay-scale specified without --replay; ignoring.");
    }
    #[cfg(not(feature = "replay"))]
    if args.replay_path.is_some() {
        log::warn!(
            "--replay specified but `replay` feature is disabled. \
             Build with --features replay to enable."
        );
    }

    // Precomputed trajectory file overrides all AI tracking.
    #[cfg(feature = "autocam")]
    if let Some(traj_path) = args.trajectory_path {
        let traj_path = traj_path.to_owned();
        job =
            job.on_session(
                move |session, _source| match reco_autocam::panners::FilePanner::from_csv(
                    std::path::Path::new(&traj_path),
                ) {
                    Ok(panner) => {
                        session.set_panner(Box::new(panner));
                        log::info!("Tracking mode: precomputed trajectory from {traj_path}");
                    }
                    Err(e) => {
                        log::error!("Failed to load trajectory {traj_path}: {e}");
                    }
                },
            );
    }

    // Sweep panner needs no model - attach it directly.
    #[cfg(feature = "autocam")]
    if args.trajectory_path.is_none() && args.tracking_mode == "sweep" {
        job = job.on_session(|session, _source| {
            // Use 80% of coverage max FOV so the viewport fits comfortably.
            let max_fov = session.coverage().map_or(50.0, |c| c.max_fov_degrees());
            let sweep_fov = (max_fov * 0.8).clamp(5.0, 50.0);
            let panner =
                Box::new(reco_autocam::panners::SweepPanner::new(0.8, 10.0).with_fov(sweep_fov));
            session.set_panner(panner);
            log::info!("Tracking mode: sweep (debug, FOV={sweep_fov:.1} deg)");
        });
    }

    // Flag set inside the on_session callback when tracking was requested
    // but couldn't be initialized. Checked after job.run() to produce a
    // clean error exit without segfaulting (process::exit inside a GPU
    // callback crashes NVDEC/Vulkan teardown).
    #[cfg(feature = "autocam")]
    let tracking_failed = Arc::new(std::sync::atomic::AtomicBool::new(false));

    // Wire up autocam via the on_session callback if a model is provided.
    #[cfg(feature = "autocam")]
    if args.trajectory_path.is_none()
        && args.tracking_mode != "sweep"
        && let Some(model_path) = args.model_path
    {
        let model_path = model_path.to_owned();
        let interval = args.detection_interval;
        let mode_str = args.tracking_mode.to_owned();
        let allow_fallback = args.allow_no_tracking;
        let player_anchor_rad = args.player_anchor_rad;
        let ball_coast_secs = args.ball_coast_secs;
        let ball_acquire_max_dist = args.ball_acquire_max_dist;
        let ball_acquire_established_frames = args.ball_acquire_established_frames;
        let ball_jump_confidence = args.ball_jump_confidence;
        let ball_max_speed = args.ball_max_speed;
        let ball_max_pitch = pitch_ceiling(args.ball_max_pitch);
        let ball_coast_carry = args.ball_coast_carry;
        let confidence_threshold = args.confidence_threshold;
        let ai_contrast_boost = args.ai_contrast_boost;
        reco_autocam::local_contrast::validate_clip_limit(ai_contrast_boost)
            .map_err(anyhow::Error::msg)?;
        let async_detect = args.async_detect;
        let lookahead_secs = args.lookahead;
        #[cfg(feature = "minimap")]
        let minimap_handle = match minimap {
            Some((sink, overlay, handle, placement)) => {
                job = job
                    .event_sink(Box::new(sink))
                    .overlay_layer(Box::new(overlay), placement);
                Some(handle)
            }
            None => None,
        };
        let tracking_failed = Arc::clone(&tracking_failed);
        // Resolve FieldPanner tuning up front so a bad preset/file fails
        // before rendering. Preset is the base; --panner-config overlays.
        let panner_cfg: Option<reco_autocam::panners::FieldPannerConfig> = {
            use reco_autocam::panners::{FieldPannerConfig, PRESET_NAMES};
            let base = match args.panner_preset {
                Some(name) => {
                    let c = FieldPannerConfig::from_preset_name(name).ok_or_else(|| {
                        anyhow::anyhow!(
                            "unknown --panner-preset '{name}' (expected: {})",
                            PRESET_NAMES.join(", ")
                        )
                    })?;
                    log::info!("FieldPanner preset: {name}");
                    Some(c)
                }
                None => None,
            };
            match args.panner_config_path {
                Some(p) => {
                    let contents = std::fs::read_to_string(p)
                        .map_err(|e| anyhow::anyhow!("reading panner config {p}: {e}"))?;
                    let cfg = if let Some(b) = base {
                        let mut v = serde_json::to_value(&b).expect("config serializes");
                        let over: serde_json::Value = serde_json::from_str(&contents)
                            .map_err(|e| anyhow::anyhow!("parsing panner config {p}: {e}"))?;
                        if let (Some(bm), serde_json::Value::Object(om)) = (v.as_object_mut(), over)
                        {
                            bm.extend(om);
                        }
                        serde_json::from_value(v)
                            .map_err(|e| anyhow::anyhow!("applying panner config {p}: {e}"))?
                    } else {
                        serde_json::from_str(&contents)
                            .map_err(|e| anyhow::anyhow!("parsing panner config {p}: {e}"))?
                    };
                    log::info!("FieldPanner config loaded from {p}");
                    Some(cfg)
                }
                None => base,
            }
        };

        // --fov-alpha/--cluster-alpha win over --panner-preset/--panner-config,
        // applied last. Neither is part of any named preset's own values,
        // so if no preset/config file was given but one of these flags
        // was, start from FieldPannerConfig::default() so it has a base
        // to land on (matches setup_autocam's own fallback base).
        let panner_cfg = if args.fov_alpha.is_some()
            || args.cluster_alpha.is_some()
            || pitch_ceiling(args.max_player_pitch).is_some()
            || args.ball_hold_secs.is_some()
        {
            let mut c = panner_cfg.unwrap_or_default();
            if let Some(a) = args.fov_alpha {
                c.fov_alpha = a;
            }
            if let Some(a) = args.cluster_alpha {
                c.cluster_alpha = a;
            }
            if let Some(a) = pitch_ceiling(args.max_player_pitch) {
                c.max_player_pitch = a;
            }
            if let Some(a) = args.ball_hold_secs {
                c.ball_hold_secs = a;
            }
            Some(c)
        } else {
            panner_cfg
        };

        // Snapshot the resolved AI/panner settings for the events JSONL
        // header (see StitchJob::ai_run_config) - built here, before
        // panner_cfg moves into the on_session closure below.
        if args.events_path.is_some() {
            use reco_autocam::panners::{ClusterMode, FramingMode};
            let fp = panner_cfg.clone().unwrap_or_default();
            job = job.ai_run_config(
                model_path.clone(),
                reco_core::calibration::AutocamDefaults {
                    tracking_mode: mode_str.clone(),
                    detection_interval: interval as u32,
                    player_anchor_rad: player_anchor_rad
                        .unwrap_or(reco_autocam::trackers::ball::DEFAULT_PLAYER_ANCHOR_RAD),
                    ball_coast_secs: ball_coast_secs.unwrap_or(
                        reco_autocam::trackers::ball::DEFAULT_COAST_FRAMES as f32 / 30.0,
                    ),
                    ball_acquire_max_dist_from_cluster: ball_acquire_max_dist.unwrap_or(0.0),
                    ball_acquire_established_frames: ball_acquire_established_frames
                        .unwrap_or(reco_autocam::trackers::ball::DEFAULT_ACQUIRE_ESTABLISHED_FRAMES)
                        as u32,
                    ball_jump_confidence: ball_jump_confidence
                        .unwrap_or(reco_autocam::trackers::ball::DEFAULT_JUMP_CONFIDENCE),
                    ball_max_speed: ball_max_speed.unwrap_or(
                        reco_autocam::trackers::ball::DEFAULT_MAX_BALL_SPEED_RAD_PER_TICK,
                    ),
                    ball_max_pitch: ball_max_pitch.unwrap_or(0.0),
                    max_player_pitch: args.max_player_pitch.unwrap_or(0.0),
                    ball_hold_secs: args.ball_hold_secs.unwrap_or(0.0),
                    lookahead_secs: args.lookahead,
                    lookahead_reduced_bit_depth: args.lookahead_reduced_bit_depth,
                    preset: args.panner_preset.unwrap_or("").to_string(),
                    framing: if fp.framing == FramingMode::FrameAll {
                        "frame_all"
                    } else {
                        "action"
                    }
                    .to_string(),
                    lock_pitch: fp.lock_pitch,
                    cluster_mode: if fp.cluster_mode == ClusterMode::TrimmedMean {
                        "trimmed_mean"
                    } else {
                        "density"
                    }
                    .to_string(),
                    cluster_bandwidth_rad: fp.cluster_bandwidth_rad,
                    dead_zone_rad: fp.dead_zone_rad,
                    ball_weight: fp.ball_weight,
                    ball_max_dist_from_cluster: fp.ball_max_dist_from_cluster,
                    ball_frame_margin_deg: fp.ball_frame_margin_deg,
                    fov_tight: fp.fov_tight,
                    fov_wide: fp.fov_wide,
                    fov_default: fp.fov_default,
                    fov_alpha: fp.fov_alpha,
                    cluster_alpha: fp.cluster_alpha,
                    confidence_threshold: confidence_threshold.unwrap_or(0.10),
                    ai_contrast_boost,
                    ball_coast_carry_secs: ball_coast_carry.unwrap_or(0.0),
                    comfort_accel: fp.comfort_accel,
                    comfort_speed: fp.comfort_speed,
                    lookahead_reactivity: fp.lookahead_reactivity,
                    model_path: None,
                    enabled: None,
                    async_detect: None,
                },
            );
        }

        job = job.on_session(move |session, source| {
            session.set_autocam_pitch_limits(autocam_pitch_limits);
            let info = source.info();
            #[cfg(feature = "minimap")]
            if let Some(ref handle) = minimap_handle
                && let Err(e) = handle.set_fps(info.fps)
            {
                log::warn!("Minimap: {e} - it will stay empty");
            }
            let mode = match mode_str.as_str() {
                "sweep" => reco_autocam::TrackingMode::Sweep,
                "ball" => reco_autocam::TrackingMode::Ball,
                _ => reco_autocam::TrackingMode::Field,
            };
            let is_10bit =
                source.gpu_pixel_format() == reco_core::render::renderer::GpuPixelFormat::P010;
            let mut autocam_config = reco_autocam::AutocamConfig::new(&model_path)
                .with_tracking_mode(mode)
                .with_detection_interval(interval)
                .with_10bit(is_10bit);
            // `None` leaves reco-autocam's own per-call-site default
            // (0.10) - Ball mode no longer silently forces 0.25, this
            // flag is now the only place that number comes from. See
            // `--confidence-threshold`'s help text.
            autocam_config.confidence_threshold = confidence_threshold;
            autocam_config.ai_contrast_boost = ai_contrast_boost;
            if let Some(ref cfg) = panner_cfg {
                autocam_config.field_panner_config = Some(cfg.clone());
            }
            autocam_config.player_anchor_max_rad = player_anchor_rad;
            autocam_config.ball_coast_secs = ball_coast_secs;
            // 0 means "off" on the CLI too, matching the saved-calibration
            // encoding, so `--ball-acquire-max-dist 0` disables the gate.
            autocam_config.ball_acquire_max_dist_from_cluster =
                ball_acquire_max_dist.filter(|d| *d > 0.0);
            autocam_config.ball_acquire_established_frames = ball_acquire_established_frames;
            autocam_config.ball_jump_confidence = ball_jump_confidence;
            autocam_config.ball_max_speed_rad_per_tick = ball_max_speed;
            autocam_config.ball_max_pitch = ball_max_pitch;
            autocam_config.ball_coast_carry_secs =
                ball_coast_carry.filter(|s| s.is_finite() && *s > 0.0);
            let autocam_config = if let Some(roi) = field_roi {
                autocam_config.with_field_roi(roi)
            } else {
                autocam_config
            };
            match reco_autocam::setup_autocam(
                session,
                &autocam_config,
                info.fps as f32,
                source.is_gpu_resident(),
                None,
            ) {
                Ok(true) => {
                    println!("Autocam: tracking enabled (model: {model_path})");
                    // --async-detect. Builds a SEPARATE detector
                    // instance (a modest extra VRAM cost, not a
                    // doubling of the whole session - see
                    // `docs/async-detect-benchmark-v054.md`) moved onto
                    // a dedicated worker thread - see reco-core's
                    // `async_detect` module. Only affects the buffered/
                    // export loop (lookahead > 0); harmless but
                    // pointless to enable otherwise, so skip it rather
                    // than pay the extra detector-construction cost for
                    // nothing.
                    #[cfg(feature = "ort")]
                    if async_detect && lookahead_secs > 0.0 {
                        match reco_autocam::CpuYoloDetector::with_config(
                            &model_path,
                            autocam_config.confidence_threshold.unwrap_or(0.10),
                            Vec::new(),
                        ) {
                            Ok(inference_detector) => {
                                let queue_depth =
                                    ((lookahead_secs * info.fps).ceil() as usize).max(2);
                                session
                                    .enable_async_detect(Box::new(inference_detector), queue_depth);
                                println!(
                                    "Autocam: async detect thread active \
                                     (queue depth {queue_depth})"
                                );
                            }
                            Err(e) => log::warn!(
                                "--async-detect: could not load a second detector instance \
                                 ({e}), continuing with synchronous detection"
                            ),
                        }
                    }
                    #[cfg(not(feature = "ort"))]
                    if async_detect {
                        log::warn!(
                            "--async-detect requires --features ort; ignoring (synchronous \
                             detection unaffected)"
                        );
                    }
                }
                Ok(false) => {
                    let msg = "Tracking requested but detection cannot run in zero-copy mode. \
                               Build with --features tensorrt for GPU detection, \
                               or use CPU decode (--no-zero-copy). \
                               Pass --allow-no-tracking to continue without tracking.";
                    if allow_fallback {
                        log::warn!("{msg}");
                    } else {
                        log::error!("{msg}");
                        tracking_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Err(e) => {
                    let msg = format!(
                        "Autocam setup failed: {e}. \
                                       Pass --allow-no-tracking to continue without tracking."
                    );
                    if allow_fallback {
                        log::warn!("{msg}");
                    } else {
                        log::error!("{msg}");
                        tracking_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        });
    }
    #[cfg(not(feature = "autocam"))]
    if args.model_path.is_some() {
        log::warn!(
            "--model specified but autocam feature is disabled. Build with --features autocam to enable AI tracking."
        );
    }

    let result = job.run(interrupted)?;

    #[cfg(feature = "autocam")]
    if tracking_failed.load(std::sync::atomic::Ordering::Relaxed) {
        anyhow::bail!(
            "Tracking was requested but could not run. \
             Pass --allow-no-tracking to continue without tracking."
        );
    }

    println!(
        "\nDone: {} frames in {:.1}s ({:.1} fps) -> {}",
        result.frames_processed,
        result.elapsed.as_secs_f64(),
        result.fps(),
        args.output
    );

    if let Some(snap) = &result.telemetry {
        let summary = reco_core::telemetry::SessionSummary {
            snapshot: snap.clone(),
        };
        println!("\n{summary}");
    }

    Ok(())
}

/// Normalize a `--ball-max-pitch` / `--max-player-pitch` value: `0` (or
/// below) means "off", matching the GUI slider and the saved calibration.
/// Passed through as-is, `0.0` would be a real ceiling at the horizon and
/// reject nearly every ball/player.
/// The minimap's session halves, built from `--minimap` (`None` when the
/// flag is absent). Fails when the setup is invalid or AI tracking - the
/// minimap's only input - is not requested.
#[cfg(feature = "minimap")]
fn build_minimap(
    args: &StitchArgs<'_>,
    cal: &reco_core::calibration::Calibration,
) -> anyhow::Result<
    Option<(
        reco_minimap::reco::MinimapSink,
        reco_minimap::reco::MinimapOverlay,
        reco_minimap::reco::MinimapHandle,
        reco_core::render::overlay::OverlayPlacement,
    )>,
> {
    let Some(path) = args.minimap_path else {
        return Ok(None);
    };
    let model_path = match args.model_path {
        Some(m) if args.trajectory_path.is_none() && args.tracking_mode != "sweep" => m,
        _ => anyhow::bail!(
            "--minimap needs AI detections: pass --model with --tracking field or ball \
             (not --trajectory or sweep)"
        ),
    };
    let setup = reco_minimap::reco::MinimapSetup::from_file(Path::new(path))?;
    let names = reco_autocam::read_model_class_names(Path::new(model_path));
    let classes = reco_minimap::reco::ClassMap::from_names(&names).ok_or_else(|| {
        anyhow::anyhow!(
            "--minimap: model {model_path} names no person/player class (labels: {names:?})"
        )
    })?;
    let corner = reco_minimap::reco::Corner::from_name(args.minimap_corner).ok_or_else(|| {
        anyhow::anyhow!(
            "--minimap-corner {}: expected top_left, top_right, bottom_left or bottom_right",
            args.minimap_corner
        )
    })?;
    let placement = reco_minimap::reco::MinimapPlacement {
        corner,
        width_fraction: args.minimap_width,
        margin_fraction: args.minimap_margin,
    };
    let engine = reco_minimap::reco::MinimapEngine::new(
        &setup,
        placement,
        cal,
        classes,
        (args.width, args.height),
    )?;
    let placement = engine.placement();
    let (sink, overlay, handle) = reco_minimap::reco::attach(engine);
    println!("Minimap: on ({path})");
    Ok(Some((sink, overlay, handle, placement)))
}

fn pitch_ceiling(v: Option<f32>) -> Option<f32> {
    v.filter(|p| *p > 0.0)
}

fn parse_codec(s: &str) -> reco_io::output::Codec {
    s.parse().unwrap_or_else(|_| {
        log::warn!("Unknown codec '{s}', defaulting to H.264");
        reco_io::output::Codec::H264
    })
}

fn parse_quality(s: &str) -> reco_io::output::Quality {
    s.parse().unwrap_or_else(|_| {
        log::warn!("Unknown quality '{s}', defaulting to balanced");
        reco_io::output::Quality::Balanced
    })
}

#[cfg(test)]
mod tests {
    use super::pitch_ceiling;

    #[test]
    fn pitch_ceiling_zero_means_off() {
        assert_eq!(pitch_ceiling(None), None);
        assert_eq!(pitch_ceiling(Some(0.0)), None);
        assert_eq!(pitch_ceiling(Some(-0.1)), None);
        assert_eq!(pitch_ceiling(Some(0.12)), Some(0.12));
    }
}
