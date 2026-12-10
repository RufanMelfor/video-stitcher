//! Reco CLI — panoramic video stitching from the command line.
//!
//! ```text
//! reco stitch left.mp4 right.mp4 --calibration match.json -o output.mp4
//! ```

#[cfg(feature = "ort")]
mod ai_debug_raw;
mod calibrate;
#[cfg(feature = "gstreamer")]
mod camera;
mod helpers;
#[cfg(feature = "libcamera")]
mod libcamera_cmd;
mod preview;
#[cfg(feature = "snapshot")]
mod snapshot;
mod stitch;

use clap::{Parser, Subcommand};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Mirrors every log/tracing event into the currently-active per-export
/// sidecar log file ([`reco_io::export_log`]), when one is open - a
/// no-op otherwise. Deliberately just a thin adapter: the actual
/// formatting/writing lives in `reco_io::export_log::record_event` so
/// `reco-io` doesn't need a `tracing-subscriber` dependency (see that
/// module's doc) - this `Layer` impl is the only part that has to live
/// here, next to the rest of this binary's own tracing setup.
struct ExportLogLayer;

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for ExportLogLayer {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        reco_io::export_log::record_event(event);
    }
}

/// Initialize the tracing profiler. Returns a guard that must be held
/// until the end of `main()` — the trace file is written on drop.
#[cfg(feature = "profiling")]
fn init_profiling() -> tracing_chrome::FlushGuard {
    use tracing_subscriber::prelude::*;
    let (chrome_layer, guard) = tracing_chrome::ChromeLayerBuilder::new()
        .file("reco-trace.json")
        .include_args(true)
        .build();
    tracing_subscriber::registry()
        .with(chrome_layer)
        .with(ExportLogLayer)
        .init();
    eprintln!("Profiling enabled — trace will be written to reco-trace.json");
    guard
}

/// Install the standard tracing subscriber for the non-profiling path.
///
/// Routes legacy `log::*` macro calls from reco-core / reco-io /
/// reco-calibrate into the tracing pipeline so a single structured
/// source of truth carries every event. Reads `RUST_LOG` for level
/// filtering; defaults to `info` if unset.
///
/// M2 migration: replaces the previous `env_logger::init()`.
#[cfg(not(feature = "profiling"))]
fn init_tracing() {
    use tracing_subscriber::{EnvFilter, fmt, prelude::*};

    // Bridge legacy `log::*` calls into tracing. Ignores "already set"
    // errors so tests that construct multiple CLIs don't panic.
    let _ = tracing_log::LogTracer::init();

    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,ort::logging=warn"));
    let fmt_layer = fmt::layer().with_target(true).with_level(true);

    let _ = tracing_subscriber::registry()
        .with(filter)
        .with(fmt_layer)
        .with(ExportLogLayer)
        .try_init();
}

#[cfg(target_os = "linux")]
fn quiet_libva_info_by_default() {
    if std::env::var_os("LIBVA_MESSAGING_LEVEL").is_none() {
        // SAFETY: This runs at CLI process startup, before we install the
        // Ctrl-C handler or start decode/encode worker threads. Callers can
        // still opt back into libva info logs by setting the env var.
        unsafe {
            std::env::set_var("LIBVA_MESSAGING_LEVEL", "1");
        }
    }
}

/// Install a panic hook that captures the panic context (location,
/// payload) as a structured `tracing::error!` event before the default
/// hook runs. When a user reports a bug post-deployment with a log
/// file, the panic context is immediately searchable alongside regular
/// log lines.
///
/// M2 addition: required for the post-deployment diagnostic story the
/// user flagged during the plan iteration on 2026-04-18.
fn install_panic_hook() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown>".into());
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic payload>".into()
        };
        tracing::error!(
            target: "panic",
            location = %location,
            payload = %payload,
            "panic caught by tracing panic hook"
        );
        default_hook(info);
    }));
}

#[derive(Parser)]
#[command(
    name = "reco",
    version,
    about = "GPU-accelerated panoramic video stitching",
    long_about = "Reco stitches two camera feeds into a seamless panoramic sports view.\n\
                  Designed for sports filming with open-source hardware flexibility."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
// CLI subcommand variants are inherently size-imbalanced (Stitch carries
// many optional args); boxing individual fields would only obscure the
// flag mapping. The enum is constructed once at startup, so the size gap
// is irrelevant.
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Check GitHub for a newer release and install it. The running
    /// install is replaced right after this command exits.
    Update {
        /// Only report whether an update exists; don't install it.
        #[arg(long)]
        check: bool,

        /// Also consider pre-releases (beta/rc) when running a stable build.
        #[arg(long)]
        prerelease: bool,
    },

    /// Stitch two video files into a panoramic output.
    Stitch {
        /// Path to the left camera video file.
        left: String,

        /// Path to the right camera video file.
        right: String,

        /// Path to the setup JSON file.
        #[arg(short, long)]
        calibration: String,

        /// Output file path.
        #[arg(short, long, default_value = "output.mp4")]
        output: String,

        /// Output width in pixels.
        #[arg(long, default_value_t = 1920)]
        width: u32,

        /// Output height in pixels.
        #[arg(long, default_value_t = 1080)]
        height: u32,

        /// Start processing at this time offset (seconds).
        #[arg(long)]
        start_time: Option<f64>,

        /// Stop processing at this time offset (seconds).
        #[arg(long)]
        end_time: Option<f64>,

        /// Hard cap on the number of output frames.
        #[arg(long)]
        max_frames: Option<u64>,

        /// Exclude a time range from the export (e.g. a halftime
        /// pause), as `START:END` in seconds relative to the source
        /// (same space as --start-time/--end-time). Repeat for
        /// multiple ranges; splices what remains back together with
        /// no gap. Ranges must not overlap. Windows/CPU decode paths
        /// only today - see `reco_io::cut_range`'s module doc.
        #[arg(long = "cut-range", value_name = "START:END", value_parser = parse_cut_range)]
        cut_range: Vec<reco_io::cut_range::CutRange>,

        /// Keep ONLY these time ranges, splicing them together - the
        /// inverse of --cut-range, for building a highlight reel.
        /// Repeat for multiple clips; overlapping ones merge into one.
        /// Sets the export's start and end times, so it cannot be
        /// combined with --start-time, --end-time or --cut-range.
        #[arg(
            long = "keep-range",
            value_name = "START:END",
            value_parser = parse_cut_range,
            conflicts_with_all = ["cut_range", "start_time", "end_time"],
        )]
        keep_range: Vec<reco_io::cut_range::CutRange>,

        /// Show a "PAUZE" dip-to-black transition at every --cut-range
        /// boundary instead of an instant content jump. No effect
        /// without --cut-range.
        #[arg(long)]
        pause_overlay: bool,

        /// Fade duration (seconds) on each side of the --pause-overlay
        /// transition - composited over content already being shown,
        /// so it adds no extra output duration.
        #[arg(long, default_value_t = 3.0)]
        pause_overlay_fade: f32,

        /// How long (seconds) the --pause-overlay stays fully opaque
        /// between the two fades. The only part of the transition that
        /// lengthens the export; silently clamped per-cut when a cut
        /// range is shorter than this.
        #[arg(long, default_value_t = 4.0)]
        pause_overlay_hold: f32,

        /// Caption on the --pause-overlay black card. An empty string
        /// makes it a plain dip to black, e.g. between the clips of a
        /// --keep-range highlights reel (use --pause-overlay-hold 0).
        #[arg(long, default_value = "PAUZE")]
        pause_overlay_caption: String,

        /// Force a specific encoder (e.g., h264_nvenc, hevc_nvenc, libx264). Auto-detects by default.
        #[arg(long)]
        encoder: Option<String>,

        /// Output codec: h264, hevc, av1. Default: h264.
        #[arg(long, default_value = "h264")]
        codec: String,

        /// Quality preset: fast, balanced, high.
        #[arg(long, default_value = "balanced")]
        quality: String,

        /// Seam blend width (0.0–1.0). 0 = hard edge. Overrides the
        /// setup's saved value; when omitted, the setup decides.
        #[arg(long, value_parser = parse_blend)]
        blend: Option<f32>,

        /// Flip which camera fades in over the other at the blend seam.
        /// Default: right fades in over a fixed left. When set: left fades
        /// in over a fixed right. Purely a rendering choice - doesn't move
        /// the seam or affect calibration geometry.
        #[arg(long, default_value_t = false)]
        blend_flip_direction: bool,

        /// Use a 2-band spatial blend at the seam (blur low frequencies
        /// over a wide band, keep high frequencies over a narrow band)
        /// instead of a single alpha crossfade. Lets `--blend` read as
        /// wider without doubling fine detail (ball, player edges, field
        /// lines) - costs 10 render passes instead of 1. Experimental.
        #[arg(long, default_value_t = false)]
        multiband: bool,

        /// Draw a thin debug line at the exact geometric seam position,
        /// independent of how wide `--blend` currently feathers it. Pure
        /// visualization aid for tuning calibration - has no effect on the
        /// blend math itself.
        #[arg(long, default_value_t = false)]
        show_seam_line: bool,

        /// Calibration aid: "right-over-left" / "left-over-right" ghost one
        /// camera semi-transparently over the other's side of the seam
        /// (doubled lines = misaligned); "difference" shows |left - right|
        /// wherever both cameras cover a pixel (near black = aligned).
        /// Debug only - never use for a real export.
        #[arg(long, value_parser = ["off", "right-over-left", "left-over-right", "difference", "both"])]
        overlap_view: Option<String>,

        /// Opacity for --overlap-view, 0..1.
        #[arg(long, default_value_t = 0.5)]
        overlap_opacity: f32,

        /// Render one fixed cylindrical frame that shows the whole field
        /// instead of a perspective view, framed on the setup's field ROI
        /// plus this many degrees on every side (0 to 30; flag alone = 3).
        /// Needs a field ROI in the setup; cannot be combined with --model.
        /// The frame matches the --width/--height aspect without
        /// stretching; if the size is wider than the field can fill, the
        /// error names the widest ratio. H.264 hardware encoders stop at
        /// 4096 wide; use --codec hevc or av1 for wider output.
        #[arg(long, value_name = "MARGIN_DEG", num_args = 0..=1, default_missing_value = "3")]
        full_panorama: Option<f32>,

        /// Vertical scale of --full-panorama. "perspective": heights keep
        /// their proportions, but a steep near touchline under a mast is
        /// magnified. "angle": the same rows per degree top to bottom, so
        /// the near field is not magnified and the frame is wider.
        /// "transverse": the cylinder axis runs along the touchline, so
        /// lines parallel to it stay straight (no U-shape, nothing cut
        /// off); goal posts lean away from the centre. "pannini": Pannini
        /// projection tilted down at the field (see --full-panorama-tilt);
        /// the near touchline bends much less than with "angle".
        #[arg(long, value_parser = ["perspective", "angle", "transverse", "pannini"], default_value = "perspective", requires = "full_panorama")]
        full_panorama_vertical: String,

        /// Degrees cut off the bottom of the --full-panorama frame (0 to
        /// 60). Removes the near foreground and most of the U-shaped
        /// curve of the near touchline. The log prints the output ratio
        /// the cropped frame needs; a different --width/--height ratio
        /// adds view on the short side.
        #[arg(long, default_value_t = 0.0, requires = "full_panorama")]
        full_panorama_crop_bottom: f32,

        /// Downward tilt of the "pannini" --full-panorama-vertical frame,
        /// degrees below the level horizon (-10 to 80). Omit to aim at the
        /// middle of the field ROI (the log prints the tilt used).
        #[arg(long, value_name = "DEG", requires = "full_panorama")]
        full_panorama_tilt: Option<f32>,

        /// What --full-panorama frames. "field": the setup's field ROI
        /// plus the margin (needs a field ROI). "coverage": everything
        /// either camera sees, up to 80 degrees above/below the horizon,
        /// with curved black borders where no camera sees; for analysis
        /// masters (pass --full-panorama 0 for no margin).
        #[arg(long, value_parser = ["field", "coverage"], default_value = "field", requires = "full_panorama")]
        full_panorama_framing: String,

        /// Size the --full-panorama output from the framed area at the
        /// source's pixels per degree (at the lens centre) instead of
        /// --width/--height, which are then ignored. An optional value
        /// caps the width; the height scales with it.
        #[arg(long, value_name = "MAX_WIDTH", num_args = 0..=1, default_missing_value = "0", requires = "full_panorama")]
        full_panorama_native: Option<u32>,

        /// Manual nudge of the seam position, in plane-local UV units
        /// (same space as `--blend`). `0.0` (default) = seam sits exactly
        /// where the setup's geometry puts it. Positive/negative
        /// shrinks/grows the fading camera's own visible extent - see
        /// `MatchCalibration::seam_offset`'s doc. Not read from the
        /// setup file automatically; pass the value you saved from
        /// the GUI explicitly, same as `--blend`.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        seam_offset: f32,

        /// Disable automatic per-camera exposure/color matching at the
        /// seam. On by default - see
        /// `reco_core::render::viewport::ViewportConfig::color_match_enabled`.
        #[arg(long, default_value_t = false)]
        no_color_match: bool,

        /// Manual gamma for the left camera, applied *before* the
        /// automatic color match measures anything. Above 1.0 lifts the
        /// mid-tones, below 1.0 lowers them; 1.0 is identity. Unset
        /// leaves whatever the setup holds. See
        /// `reco_core::calibration::Topology::color_gamma_left`.
        #[arg(long)]
        color_gamma_left: Option<f32>,

        /// Manual gamma for the right camera - see
        /// `--color-gamma-left`.
        #[arg(long)]
        color_gamma_right: Option<f32>,

        /// Frame offset for temporal sync between cameras.
        /// Positive: skip N right frames (right started first).
        /// Negative: skip N left frames (left started first).
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        sync_offset: i64,

        /// Path to a YOLO ONNX model for ball detection and auto-panning.
        /// When provided, enables automatic camera direction that follows the ball.
        #[arg(long)]
        model: Option<String>,

        /// Run detection every N frames (default: 1 = every frame).
        /// Higher values reduce detection overhead. The director uses
        /// the last known detections on skipped frames.
        #[arg(long, default_value_t = 1)]
        detection_interval: u64,

        /// Lookahead buffer in seconds. Decodes N frames ahead so the
        /// panner can lead the play and the loop can centered-smooth the
        /// pose lag-free. The validated dead-zone/reactivity defaults
        /// assume this is on, so it defaults to 1.5. Only engages with AI
        /// tracking (needs --model, non-sweep); ignored for a plain
        /// stitch. Held in a VRAM pool, not the decode slots. 0 = off.
        #[arg(long, default_value_t = 1.5)]
        lookahead: f64,

        /// Downconvert the lookahead pool to 8-bit before buffering,
        /// roughly halving its VRAM cost on 10-bit sources (e.g. DJI
        /// Action 4 HEVC) - use this if export fails with a "not enough
        /// VRAM for a Ns lookahead" error. No effect on 8-bit sources.
        /// The same buffered frames feed the final render too, so this
        /// trades a little gradient smoothness for memory.
        ///
        /// Currently also REQUIRED (not just a VRAM fallback) for a
        /// 10-bit source under the default zero-copy decode path: native
        /// bit depth hits a known wgpu/Dx12 copy-compatibility panic
        /// there - see `VramPool::copy_from_d3d11`'s doc comment in
        /// reco-core. `--no-zero-copy` also avoids it, at a real decode
        /// speed cost.
        #[arg(long)]
        lookahead_reduced_bit_depth: bool,

        /// Run the detector's expensive inference call on a dedicated
        /// background thread instead of blocking the decode/stitch/
        /// encode loop (see reco-core's `async_detect` module).
        /// Requires --model and --lookahead > 0 (only the buffered/
        /// export loop uses this - a plain stitch or the immediate/
        /// no-lookahead path is unaffected). Builds a second, separate
        /// detector instance for the worker thread - a real but modest
        /// extra VRAM cost (~400MB / ~8% measured on an 8GB card), not
        /// a doubling of the whole session. Measured ~1.2-1.4x faster
        /// export, no change to detection results (see
        /// `docs/async-detect-benchmark-v054.md` for the full
        /// methodology and numbers). Off by default: opt in on cards
        /// with VRAM headroom to spare.
        #[arg(long)]
        async_detect: bool,

        /// Tracking mode: "field" (ball + players, default), "ball"
        /// (ball only), "sweep" (no AI, debug pan). field is robust with
        /// COCO models; ball-only follows the weak COCO ball alone.
        #[arg(long, default_value = "field")]
        tracking: String,

        /// Encoder quality on a 0-100 scale (higher = better). Overrides the
        /// quality preset with a precise value. Converted per encoder:
        /// CRF-style encoders map to `crf = 40 - (quality/100)*28`,
        /// VideoToolbox passes through as `global_quality`. Examples:
        /// 80 = high quality, 65 = balanced, 50 = smaller files.
        #[arg(long = "quality-value")]
        quality_value: Option<u8>,

        /// Override encoder preset (e.g. ultrafast, veryfast, fast for x264; p1-p7 for NVENC).
        #[arg(long)]
        preset: Option<String>,

        /// Bitrate ceiling override in Mbps (target and peak both set to
        /// this value). Without it, --quality-value above the "high"
        /// preset's threshold still gets capped at that preset's own
        /// bitrate ceiling - the encoder wants to spend more bits for a
        /// lower CQ/CRF but isn't allowed to, so quality stops improving
        /// past a point (measured: --quality-value 95 --preset p7 produced
        /// output identical to plain --quality high without this flag).
        /// No effect on pure-CRF software encoders (libx264/libx265/
        /// libaom/libsvtav1), which have no bitrate cap by design.
        #[arg(long = "max-bitrate")]
        max_bitrate: Option<u32>,

        /// Output container format. One of: `mp4` (default,
        /// finalized at close), `fmp4` (fragmented MP4, readable
        /// mid-write), `mkv` (Matroska, crash-safe + streamable).
        /// Pick `mkv` or `fmp4` if you plan to tee the output to
        /// RTMP via a second ffmpeg with `-c copy` while the
        /// stitch is still running.
        #[arg(long)]
        container: Option<String>,

        /// Plain MP4 only: move the file index (`moov`) to the front
        /// when the export closes ("Fast Start"), so a web player can
        /// start before the whole file is downloaded. Rewrites the whole
        /// output once at the end (minutes for a full match); not needed
        /// for local playback or uploading. Off by default.
        #[arg(long)]
        faststart: bool,

        /// Record pre-stitch source frames to this path as a
        /// stacked-video file for later replay or cloud upload.
        /// Requires building with `--features replay`.
        #[arg(long)]
        replay: Option<String>,

        /// Downscale replay tiles to `WIDTHxHEIGHT` (e.g.
        /// `1280x720`, `854x480`). Reduces replay file size and
        /// CPU encode cost (libx264 at 1080p stacked crawls on
        /// ARM / Jetson). GPU pack path only: CPU-resident
        /// sources log a warn and record at source dims. Width
        /// must be divisible by 4; height must be even. Requires
        /// `--replay`.
        #[arg(long, value_parser = parse_wxh)]
        replay_scale: Option<(u32, u32)>,

        /// Continue without tracking if detection cannot run (e.g.
        /// zero-copy mode without TensorRT). By default the CLI
        /// errors out when --model is given but detection fails to
        /// initialize, since silent fallback hides a broken setup.
        #[arg(long, default_value_t = false)]
        allow_no_tracking: bool,

        /// Force CPU video decode instead of GPU zero-copy (NVDEC).
        /// Needed when AI tracking uses ORT CPU detection without
        /// TensorRT. Slower but lets the detector see the frames.
        #[arg(long, default_value_t = false)]
        no_zero_copy: bool,

        /// Record pipeline events (detections, filter decisions, pan
        /// decisions) to a JSONL file for offline analysis.
        #[arg(long)]
        events: Option<String>,

        /// Draw a top-down pitch minimap (players, referees, ball) in a
        /// corner of the output, from a minimap setup JSON (field size,
        /// known field points, placement - see crates/reco-minimap/README.md).
        /// Requires AI tracking (--model, tracking field or ball). Off
        /// unless given.
        #[arg(long, value_name = "MINIMAP_JSON")]
        minimap: Option<String>,

        /// Screen corner of the minimap: top_left, top_right, bottom_left
        /// or bottom_right.
        #[arg(long, default_value = "bottom_right", value_name = "CORNER")]
        minimap_corner: String,

        /// Minimap width as a fraction of the output width (0.05 - 0.6).
        #[arg(long, default_value_t = 0.25, value_name = "FRACTION")]
        minimap_width: f32,

        /// Gap between the minimap and the frame edges, as a fraction of
        /// the output height (0 - 0.2).
        #[arg(long, default_value_t = 0.02, value_name = "FRACTION")]
        minimap_margin: f32,

        /// Precomputed trajectory CSV (frame,yaw,pitch,fov). Overrides
        /// AI tracking with poses read from the file.
        #[arg(long)]
        trajectory: Option<String>,

        /// FieldPanner tuning as a JSON file (field mode). Only the keys
        /// present override the base, e.g. {"framing":"frame_all",
        /// "dead_zone_rad":0.087}. Overlays on --panner-preset if both set.
        #[arg(long = "panner-config")]
        panner_config: Option<String>,

        /// Named panner preset: broadcast (default), action, frame_all.
        #[arg(long = "panner-preset")]
        panner_preset: Option<String>,

        /// Max distance (radians) a raw ball detection may be from the
        /// nearest tracked player and still be accepted by the ball
        /// tracker. Farther detections are dropped before they ever
        /// reach the panner, so a genuine isolated ball (e.g. a
        /// breakaway) can be silently ignored even with the panner's own
        /// `ball_max_dist_from_cluster` raised. Default: ~0.20 rad (11
        /// degrees), the ball tracker's own built-in default.
        #[arg(long = "player-anchor-rad")]
        player_anchor_rad: Option<f32>,

        /// How long (seconds) the ball tracker keeps coasting (holding
        /// its last known position) with no accepted detection before
        /// declaring the track lost. A ball leaving the field ROI looks
        /// identical to the tracker as "no detection this frame" -
        /// `RoiFilteredDetector` drops it before the tracker ever sees
        /// it - so a ball already being tracked keeps coasting through a
        /// brief ROI exit (e.g. a throw-in) same as any other detection
        /// gap. A ball never tracked in the first place (e.g. a kid's
        /// ball just outside the pitch) never starts a coast countdown,
        /// so raising this doesn't reopen that false-positive case.
        /// Default: ~0.67s (20 frames at 30fps), the ball tracker's own
        /// built-in default - usually too short for a real out-of-bounds
        /// retrieval.
        #[arg(long = "ball-coast-secs")]
        ball_coast_secs: Option<f32>,

        /// Max panorama distance (radians) at which a *new* ball track
        /// may be started from the main group of players. Rejects a
        /// stray ball belonging to a neighbouring pitch: the
        /// player-anchor gate alone can't, because the people playing
        /// with that ball are tracked players too. Only ever applies to
        /// a fresh acquisition - an established track still follows the
        /// ball anywhere (breakaway, long clearance), and a coasting
        /// ball still holds the aim. Default 0 (off).
        #[arg(long = "ball-acquire-max-dist")]
        ball_acquire_max_dist: Option<f32>,

        /// Consecutively tracked frames before
        /// `--ball-acquire-max-dist` arms itself, so the first
        /// acquisition of a match (a kickoff, always from the centre)
        /// is never blocked. Default: 45 (~1.5s at detection-interval 3
        /// on 30fps). 0 arms it immediately.
        #[arg(long = "ball-acquire-established-frames")]
        ball_acquire_established_frames: Option<u64>,

        /// Confidence a ball detection needs before the tracker will
        /// follow it across a jump longer than its max-jump radius.
        /// Without this a weak detection on the far side of the
        /// panorama can yank an established track onto a different
        /// ball (e.g. a neighbouring pitch's). Default 0.5; 0 disables
        /// the check.
        #[arg(long = "ball-jump-confidence")]
        ball_jump_confidence: Option<f32>,

        /// How far the ball may appear to move per processed frame,
        /// in radians of panorama. A second ball elsewhere in frame
        /// shows up as an impossible jump where real play does not, so
        /// this is what stops the tracker flipping between two equally
        /// convincing balls. The allowance grows with the gap since the
        /// last sighting, so a genuinely lost ball can still be
        /// re-acquired far away. Default 0.13 (~4 rad/s at 30fps);
        /// 0 disables.
        #[arg(long = "ball-max-speed")]
        ball_max_speed: Option<f32>,

        /// Ignore ball detections above this world pitch (radians).
        /// A ball on a neighbouring pitch appears above this match's
        /// near touchline and smaller; measured on real footage every
        /// stray-ball track sat at pitch +0.17..+0.25 while the match
        /// ball sat at -0.16..-0.31. Unset or 0 accepts everything (same
        /// as the GUI slider's 0 = off).
        #[arg(long = "ball-max-pitch")]
        ball_max_pitch: Option<f32>,

        /// Keep a briefly undetected ball moving along its recent
        /// velocity instead of freezing it where it was last seen, so
        /// the camera keeps panning with a run the model loses for a
        /// moment. The value is the easing time constant in seconds:
        /// the carry slows to a stop after about twice this time and
        /// never moves the ball more than 0.4 rad. Unset or 0 = off.
        #[arg(long = "ball-coast-carry")]
        ball_coast_carry: Option<f32>,

        /// Ignore players above this world pitch when forming the
        /// action cluster. On a rig that also sees a neighbouring
        /// field, its warm-up crowd is detected as players too and can
        /// outnumber the match, pulling the camera off it entirely.
        /// Unset or 0 counts everyone (same as the GUI slider's 0 = off).
        #[arg(long = "max-player-pitch")]
        max_player_pitch: Option<f32>,

        /// Seconds to keep aiming at the ball's last known position
        /// after the tracker loses it, instead of swinging back to the
        /// players. A lost ball usually reappears close to where it
        /// vanished, so holding avoids the camera drifting off and
        /// returning. Default 0 (release immediately).
        #[arg(long = "ball-hold-secs")]
        ball_hold_secs: Option<f32>,

        /// Zoom-target smoothing rate (EMA alpha per frame, `(0,1]`) -
        /// how fast the dynamic FOV catches up to its computed target.
        /// Default 0.01 has a ~3s time constant at 30fps, often too slow
        /// to keep a brief, fast ball event in frame even with FOV Wide
        /// raised - the target simply hasn't been reached by the time
        /// the moment is over. Overlays on top of --panner-preset /
        /// --panner-config if both set.
        #[arg(long = "fov-alpha")]
        fov_alpha: Option<f32>,

        /// Cluster-position smoothing rate (EMA alpha per frame,
        /// `(0,1]`) - how fast the aim point catches up to the player
        /// cluster centroid. Same slow-default caveat as --fov-alpha
        /// (default 0.012). Overlays on top of --panner-preset /
        /// --panner-config if both set.
        #[arg(long = "cluster-alpha")]
        cluster_alpha: Option<f32>,

        /// Detector confidence floor `[0,1]` - a raw detection (any
        /// class: person/ball/referee) below this score never reaches
        /// the tracker. Default 0.10 for Field/Sweep tracking; Ball
        /// tracking used to silently force 0.25 regardless of this
        /// flag and no longer does, so pass this explicitly for Ball
        /// mode too if the old floor is still wanted. Raise it if a
        /// weak, noisy detection (e.g. a stray low-confidence "ball"
        /// on background clutter) is visibly yanking the aim; lower it
        /// if the model is missing a real, faint detection.
        #[arg(long = "confidence-threshold")]
        confidence_threshold: Option<f32>,

        /// AI contrast boost: local contrast enhancement (CLAHE) of the AI
        /// detector input, for fog, haze, dusk or backlight. The value is the clip limit:
        /// 0 = off (default), 1-8 = on, higher is stronger (3 is a good
        /// start). Only changes what the AI sees, not the exported video.
        #[arg(long = "ai-contrast-boost", default_value_t = 0.0)]
        ai_contrast_boost: f32,
    },

    /// DEBUG/DIAGNOSTIC ONLY - export the raw Left/Right camera feeds as
    /// TWO SEPARATE video files, with the AI detector's actual bounding
    /// boxes drawn directly on each camera's own unstitched frames (no
    /// panorama, no virtual camera, no pan/zoom) - exactly what the model
    /// saw at inference time, matching how Label Studio shows boxes on
    /// raw training frames. Use this instead of trying to read AI
    /// behavior off a normal stitched export, where a wrong-looking
    /// marker could be a real detection problem or just an artifact of
    /// the panorama re-projection - this output has no re-projection
    /// step to get wrong. Two files, not one side-by-side video, because
    /// a full-resolution side-by-side frame exceeds H.264's 4096px width
    /// limit and forces a slow software-encoder fallback. Never for a
    /// real match export.
    AiDebugRaw {
        /// Path to the left camera video file.
        left: String,

        /// Path to the right camera video file.
        right: String,

        /// Path to the setup JSON file. Only used to resolve the
        /// field ROI overlay (if the setup has one) - no geometry
        /// from it otherwise affects this output.
        #[arg(short, long)]
        calibration: String,

        /// Base output file path - actual files get `_L`/`_R` inserted
        /// before the extension. Left empty to auto-name from the left
        /// video's filename with an `_ai_debug_raw_L`/`_R` suffix.
        #[arg(short, long, default_value = "")]
        output: String,

        /// Path to a YOLO ONNX model to run detection with. Required -
        /// there is nothing to draw without one.
        #[arg(long)]
        model: String,

        /// Detector confidence floor `[0,1]`. `None` draws every
        /// detection the model returned.
        #[arg(long = "confidence-threshold")]
        confidence_threshold: Option<f32>,

        /// AI contrast boost: local contrast enhancement (CLAHE) of the AI
        /// detector input, for fog, haze, dusk or backlight. The value is the clip limit:
        /// 0 = off (default), 1-8 = on, higher is stronger (3 is a good
        /// start). Only changes what the AI sees, not the exported video.
        #[arg(long = "ai-contrast-boost", default_value_t = 0.0)]
        ai_contrast_boost: f32,

        /// Start processing at this time offset (seconds), applied to
        /// both cameras before --sync-offset.
        #[arg(long)]
        start_time: Option<f64>,

        /// Stop processing at this time offset (seconds). Omit to run
        /// to the source's end (or --max-frames, if set).
        #[arg(long)]
        end_time: Option<f64>,

        /// Frame offset for temporal sync between cameras.
        /// Positive: skip N right frames (right started first).
        /// Negative: skip N left frames (left started first).
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        sync_offset: i64,

        /// Hard cap on the number of output frames.
        #[arg(long)]
        max_frames: Option<u64>,

        /// Exclude a time range from the export (e.g. a halftime
        /// pause), as `START:END` in seconds relative to the source
        /// (same space as --start-time). Repeat for multiple ranges;
        /// splices what remains back together with no gap. Ranges must
        /// not overlap. Skipped via a real seek, not frame-accurate
        /// decode - see `reco_io::raw_camera_debug::RawCameraDebugConfig::cut_ranges`'s
        /// doc comment for why.
        #[arg(long = "cut-range", value_name = "START:END", value_parser = parse_cut_range)]
        cut_range: Vec<reco_io::cut_range::CutRange>,

        /// Run detection every Nth frame (1 = every frame). Frames in
        /// between reuse the previous detection's boxes, so a large
        /// value makes boxes visibly lag fast motion - don't diagnose
        /// ball-loss from a run with a large interval. Detection on two
        /// full-resolution raw feeds is this tool's dominant cost, so
        /// this is the biggest throughput lever it has.
        #[arg(long = "detection-interval", default_value_t = 1)]
        detection_interval: u32,

        /// Draw the setup's field ROI polygon outline (yellow),
        /// when present. A ball the model found but that a real export
        /// would silently drop (outside an ROI that's too tight) is
        /// exactly what shows up as a box outside this outline.
        #[arg(long, default_value_t = true)]
        show_field_roi: bool,

        /// Force a specific encoder (e.g., h264_nvenc, libx264).
        /// Auto-detects by default.
        #[arg(long)]
        encoder: Option<String>,

        /// Output codec: h264, hevc, av1. Default: h264.
        #[arg(long, default_value = "h264")]
        codec: String,

        /// Which camera(s) to export: `left`, `right`, or `both`. Runs
        /// a shorter, single-file diagnostic when only one side's
        /// tracking is in question, instead of always producing (and
        /// waiting on) both.
        #[arg(long, default_value = "both", value_parser = parse_camera_selection)]
        cameras: reco_io::raw_camera_debug::CameraSelection,
    },

    /// Open an interactive preview window to debug the stitch.
    Preview {
        /// Path to the left camera video file.
        left: String,

        /// Path to the right camera video file.
        right: String,

        /// Path to the setup JSON file.
        #[arg(short, long)]
        calibration: String,

        /// Window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,

        /// Window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,

        /// Frame offset to sync left/right videos.
        /// Positive: skip N right frames (right started first).
        /// Negative: skip N left frames (left started first).
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        sync_offset: i64,

        /// Seam blend width (0.0 = hard cut). Overrides the setup's
        /// saved value; when omitted, the setup decides.
        #[arg(long, value_parser = parse_blend)]
        blend: Option<f32>,

        /// Rig tilt in degrees. Rotates the entire scene to compensate for
        /// a tilted camera rig, straightening vertical lines at the edges.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        rig_tilt: f32,
    },

    /// Stitch live camera feeds in real time.
    #[cfg(feature = "gstreamer")]
    Camera {
        /// Left camera device (sensor ID on Jetson, e.g. "0"; device path on Linux, e.g. "/dev/video0").
        #[arg(long)]
        left_device: String,

        /// Right camera device.
        #[arg(long)]
        right_device: String,

        /// Path to the setup JSON file.
        #[arg(short, long)]
        calibration: String,

        /// Output file path.
        #[arg(short, long)]
        output: String,

        /// Capture width in pixels.
        #[arg(long, default_value_t = 3840)]
        capture_width: u32,

        /// Capture height in pixels.
        #[arg(long, default_value_t = 2160)]
        capture_height: u32,

        /// Capture frame rate.
        #[arg(long, default_value_t = 30)]
        capture_fps: u32,

        /// Output width in pixels.
        #[arg(long, default_value_t = 1920)]
        width: u32,

        /// Output height in pixels.
        #[arg(long, default_value_t = 1080)]
        height: u32,

        /// Force a specific encoder (e.g. "libx264", "h264_nvenc").
        #[arg(long)]
        encoder: Option<String>,

        /// Output codec: h264, hevc, av1.
        #[arg(long, default_value = "h264")]
        codec: String,

        /// Quality preset: fast, balanced, high.
        #[arg(long, default_value = "fast")]
        quality: String,

        /// Seam blend width (0.0-1.0). Overrides the setup's saved
        /// value; when omitted, the setup decides.
        #[arg(long, value_parser = parse_blend)]
        blend: Option<f32>,

        /// Maximum number of frames to capture.
        #[arg(long)]
        max_frames: Option<u64>,

        /// Stop after this many seconds.
        #[arg(long)]
        end_time: Option<f64>,

        /// Path to a YOLO ONNX model for ball detection and auto-tracking.
        #[arg(long)]
        model: Option<String>,

        /// Detection interval: run detection every N frames (default: 1).
        #[arg(long, default_value_t = 1)]
        detection_interval: u64,

        /// Directory for periodic JPEG snapshots of the stitched output
        /// (live preview for the gameday web panel). Requires the
        /// `snapshot` build feature.
        #[cfg(feature = "snapshot")]
        #[arg(long)]
        snapshot_dir: Option<String>,

        /// Write a snapshot every N frames (default: 30). Only effective
        /// when --snapshot-dir is set.
        #[cfg(feature = "snapshot")]
        #[arg(long, default_value_t = 30)]
        snapshot_interval: u64,

        /// Lookahead buffer in seconds for the live camera path. The panner
        /// leads the play by this window and the loop centered-smooths the
        /// pose lag-free, the same as `stitch --lookahead`. Adds ~this much
        /// latency and a VRAM pool sized to the window, so the live default
        /// is modest. Only engages with AI tracking (needs --model,
        /// non-sweep). 0 = off (immediate render).
        #[arg(long, default_value_t = 0.75)]
        lookahead: f64,

        /// Encoder quality on a 0-100 scale (higher = better). Overrides the
        /// quality preset. See `stitch --help` for the full mapping table.
        #[arg(long = "quality-value")]
        quality_value: Option<u8>,

        /// Override encoder preset (e.g. ultrafast, veryfast, fast for x264; p1-p7 for NVENC).
        #[arg(long)]
        preset: Option<String>,

        /// Output container format. One of: `mp4` (default, needs
        /// close-time finalize), `fmp4` (fragmented MP4, streamable
        /// mid-write), `mkv` (Matroska, crash-safe + streamable).
        /// Use `mkv` for live recording (survives mid-session kills).
        #[arg(long)]
        container: Option<String>,

        /// RTMP stream URL for simultaneous file + stream output.
        /// The encoder writes the same packets to both the local
        /// file and this URL in a single encode pass (zero extra
        /// CPU). A silent audio track is added automatically for
        /// YouTube RTMP compatibility.
        #[arg(long)]
        stream_url: Option<String>,

        /// Tracking mode: `field` (ball + players, default), `ball`
        /// (ball only), `sweep` (no AI, slow pan; no --model needed).
        #[arg(long, default_value = "field")]
        tracking: String,

        /// Disable the constrained-look coverage clamp
        /// (FRICTION A13). When off, the viewport can pan into
        /// black panorama edges — useful for sweeping the full
        /// coverage or debugging the coverage boundary itself.
        #[arg(long, default_value_t = false)]
        unconstrained: bool,

        /// Record pre-stitch source frames to this path as a
        /// stacked-video file. Same M7 replay feature as
        /// `stitch --replay`. Requires `--features replay`.
        #[arg(long)]
        replay: Option<String>,

        /// Downscale replay tiles to `WIDTHxHEIGHT` (e.g.
        /// `1280x720`, `856x480`). GPU pack path only; width
        /// divisible by 4, height even. Requires `--replay`.
        #[arg(long, value_parser = parse_wxh)]
        replay_scale: Option<(u32, u32)>,

        /// Capture raw Bayer via V4L2 direct (bypasses NVIDIA ISP).
        /// Requires a custom camera driver and devices specified as
        /// V4L2 paths (e.g. `/dev/video0`). Runs GPU demosaic +
        /// ISP pipeline on the raw sensor data.
        #[arg(long, default_value_t = false)]
        v4l2_direct: bool,

        /// Sensor exposure time in microseconds (V4L2 direct only).
        /// Lower = darker. Outdoor daylight: 2000-8000. Indoor: 15000-30000.
        #[arg(long, default_value_t = 780)]
        exposure: u32,

        /// Sensor analog gain (V4L2 direct only, 16-357 for IMX477).
        /// Higher = brighter but noisier.
        #[arg(long, default_value_t = 16)]
        sensor_gain: u32,

        /// Run live calibration instead of stitching. Captures frame
        /// pairs from the cameras, runs AKAZE feature matching, and
        /// writes the result to the --calibration path.
        #[arg(long, default_value_t = false)]
        live_calibrate: bool,

        /// Number of frame pairs to sample for live calibration.
        #[arg(long, default_value_t = 8)]
        calibrate_frames: usize,

        /// Left camera lens profile JSON (for calibration).
        /// Falls back to ~/imx477_profile.json if not specified.
        #[arg(long)]
        left_lens_profile: Option<String>,
    },

    /// Stitch live RPi CSI camera feeds via libcamera (rpicam-vid).
    #[cfg(feature = "libcamera")]
    Libcamera {
        /// Left camera index (e.g. 0).
        #[arg(long, default_value_t = 0)]
        left_camera: u32,

        /// Right camera index (e.g. 1).
        #[arg(long, default_value_t = 1)]
        right_camera: u32,

        /// Path to the setup JSON file.
        #[arg(short, long)]
        calibration: String,

        /// Output file path.
        #[arg(short, long)]
        output: String,

        /// Capture width in pixels.
        #[arg(long, default_value_t = 1920)]
        capture_width: u32,

        /// Capture height in pixels.
        #[arg(long, default_value_t = 1080)]
        capture_height: u32,

        /// Capture frame rate.
        #[arg(long, default_value_t = 30)]
        capture_fps: u32,

        /// Output width in pixels.
        #[arg(long, default_value_t = 1920)]
        width: u32,

        /// Output height in pixels.
        #[arg(long, default_value_t = 1080)]
        height: u32,

        /// Force a specific encoder (e.g. "libx264", "h264_v4l2m2m").
        #[arg(long)]
        encoder: Option<String>,

        /// Output codec: h264, hevc, av1.
        #[arg(long, default_value = "h264")]
        codec: String,

        /// Quality preset: fast, balanced, high.
        #[arg(long, default_value = "fast")]
        quality: String,

        /// Seam blend width (0.0-1.0). Overrides the setup's saved
        /// value; when omitted, the setup decides.
        #[arg(long, value_parser = parse_blend)]
        blend: Option<f32>,

        /// Maximum number of frames to capture.
        #[arg(long)]
        max_frames: Option<u64>,

        /// Stop after this many seconds.
        #[arg(long)]
        end_time: Option<f64>,

        /// Path to a YOLO model for ball detection and auto-tracking.
        #[arg(long)]
        model: Option<String>,

        /// Detection interval: run detection every N frames (default: 1).
        #[arg(long, default_value_t = 1)]
        detection_interval: u64,

        /// Encoder quality on a 0-100 scale (higher = better). Overrides the
        /// quality preset. See `stitch --help` for the full mapping table.
        #[arg(long = "quality-value")]
        quality_value: Option<u8>,

        /// Override encoder preset (e.g. ultrafast, veryfast, fast for x264).
        #[arg(long)]
        preset: Option<String>,
    },

    /// Calibrate two cameras: detect features and compute placement parameters.
    Calibrate {
        /// Path to the left camera video file.
        left: String,

        /// Path to the right camera video file.
        right: String,

        /// Path to the left camera lens profile JSON.
        /// If omitted, auto-detects from video metadata using the
        /// bundled Gyroflow lens profile database (4200+ profiles).
        #[arg(long)]
        left_profile: Option<String>,

        /// Path to the right camera lens profile JSON.
        /// If omitted, uses the same profile as --left-profile, or
        /// auto-detects from video metadata.
        #[arg(long)]
        right_profile: Option<String>,

        /// Number of frame pairs to sample from the video.
        #[arg(long, default_value_t = 2)]
        frames: usize,

        /// Disable IMU telemetry extraction (sync offset, rig tilt/roll,
        /// rotation seeds). Use when IMU data is unavailable or unreliable.
        #[arg(long, default_value_t = false)]
        no_auto_imu: bool,

        /// Auto-detect sync offset from audio cross-correlation.
        /// Used as fallback when IMU sync fails. Enabled by default;
        /// use --no-auto-sync to disable.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        auto_sync: bool,

        /// Frame offset for temporal sync between cameras.
        /// Positive: right video is ahead by N frames.
        /// Negative: left video is ahead by N frames.
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        sync_offset: i64,

        /// Seconds to skip from the start of the video (e.g. camera setup).
        #[arg(long, default_value_t = 0.0)]
        skip_start: f64,

        /// Seconds to skip from the end of the video (e.g. teardown).
        #[arg(long, default_value_t = 0.0)]
        skip_end: f64,

        /// AKAZE detector threshold. Lower = more features.
        /// Default 0.0001 (sensitive). Try 0.001 for fewer but stronger features.
        #[arg(long, default_value_t = 0.0001)]
        akaze_threshold: f64,

        /// Lowe's ratio test threshold. Higher = more matches pass.
        /// Default 0.75. Try 0.6 for stricter matching.
        #[arg(long, default_value_t = 0.75)]
        lowe_ratio: f64,

        /// Detection region x threshold (fraction). Left detects in [x, 1.0],
        /// right in [0.0, 1-x]. Lower = wider detection. Default 0.5.
        #[arg(long, default_value_t = 0.5)]
        detect_x: f64,

        /// Max frame width for AKAZE feature detection; images wider than
        /// this are downscaled before detection (keypoints mapped back to
        /// full resolution). Default 1920. `0` disables the cap (detect at
        /// full source resolution) - use this when widening `--detect-x`,
        /// otherwise the extra area gets downscaled harder to fit the same
        /// pixel budget, which can lose more matches than it gains.
        #[arg(long, default_value_t = 1920)]
        detect_max_width: u32,

        /// Detection region y minimum (fraction). Skip top N% of image.
        /// Default 0.25 (skip top 25% to avoid sky and undistortion edges).
        #[arg(long, default_value_t = 0.25)]
        detect_y_min: f64,

        /// Detection region y maximum (fraction). Skip bottom N% of image.
        /// Default 0.85 (skip bottom 15% to avoid ground and undistortion edges).
        #[arg(long, default_value_t = 0.85)]
        detect_y_max: f64,

        /// Lock cam_d = half_offset (0.5 * (1 - intersect)).
        /// Reduces optimization to 4 parameters.
        #[arg(long, default_value_t = false)]
        lock_cam_d: bool,

        /// Lock z_rx = 0 (z-plane stays static, only translates).
        /// Reduces optimization by 1 parameter.
        #[arg(long, default_value_t = false)]
        lock_z_rx: bool,

        /// Solve the right camera's independent pitch (x_rx), bypassing
        /// the IMU differential-pitch>2deg auto-enable gate. Try this if
        /// the two images still look rotated relative to each other after
        /// calibrating - most useful on rigs without a native gyro, where
        /// that gate never fires.
        #[arg(long, default_value_t = false)]
        enable_x_rx: bool,

        /// Solve the left camera's independent roll (z_rz). There is no
        /// IMU-based auto-enable gate for this one (no telemetry signal
        /// maps to it), so it is manual-only. Try this if the stitch still
        /// looks rotated after `--enable-x-rx`.
        #[arg(long, default_value_t = false)]
        enable_z_rz: bool,

        /// Drop the worst N% of points during optimization (0.0-1.0).
        /// E.g. 0.3 = ignore worst 30%. Makes optimizer robust to outliers.
        #[arg(long, default_value_t = 0.3)]
        trim: f64,

        /// Seam proximity weighting sigma (horizontal). Lower = focus more
        /// on seam center. Default 0.08. Try 0.12 for wider weighting.
        #[arg(long, default_value_t = 0.08)]
        seam_sigma: f64,

        /// Center-band weighting sigma (vertical). Controls how much
        /// weight points far from image-center (sky, or close to the
        /// camera at the bottom of frame) get. Default 0.08 nearly zeroes
        /// out near-field matches even when they exist (e.g. with a
        /// higher --frames count). Widen this (e.g. 0.2-0.3) if you want
        /// the optimizer to actually use near-field matches.
        #[arg(long, default_value_t = 0.08)]
        seam_sigma_y: f64,

        /// After the feature-point fit, fine-tune the alignment by
        /// comparing what both cameras render along the seam (lines,
        /// fences, boards, players) on up to 4 of the calibration frames.
        /// Fixes steps in lines and doubled players near the camera; adds
        /// about two minutes. Same as the GUI's "Refine alignment on pixels".
        #[arg(long)]
        refine_alignment: bool,

        /// Seam position to refine the alignment for (plane-local UV, same
        /// as `reco stitch --seam-offset`); also saved in the setup. Only
        /// used with --refine-alignment.
        #[arg(long, default_value_t = 0.0, requires = "refine_alignment")]
        seam_offset: f32,

        /// Set the rig tilt / roll in the setup from vertical structures
        /// in the calibration frames (light masts, goal posts, buildings,
        /// standing players) instead of the cameras' motion sensors. Same
        /// as the GUI's "Level the rig from vertical structures".
        #[arg(long)]
        level_from_image: bool,

        /// Directory to write debug data (keypoints, matches as JSON + images).
        #[arg(long)]
        debug_dir: Option<String>,

        /// Output setup JSON file path.
        #[arg(short, long, default_value = "match.json")]
        output: String,
    },

    /// Display information about the GPU and system capabilities.
    Info,

    /// Query a connected GoPro camera via USB or WiFi.
    #[cfg(feature = "gopro")]
    Gopro {
        /// GoPro serial number suffix (last 3 digits) for USB connection.
        /// Omit to use WiFi AP mode (10.5.5.9).
        #[arg(long)]
        serial: Option<String>,

        /// Connect via a custom URL instead of the default USB/WiFi address.
        #[arg(long)]
        url: Option<String>,

        /// Start recording on the camera.
        #[arg(long)]
        start: bool,

        /// Stop recording on the camera.
        #[arg(long)]
        stop: bool,

        /// Apply the sports stereo preset (disables HyperSmooth + horizon leveling).
        #[arg(long)]
        sports_preset: bool,
    },
}

/// Parse and validate blend width to [0.0, 1.0].
fn parse_blend(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("{e}"))?;
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(format!("{v} is not in 0.0..=1.0"))
    }
}

/// Parse a `START:END` string (seconds) into a [`reco_io::cut_range::CutRange`].
/// Used by `--cut-range`. Validation (finite, non-negative,
/// end > start) happens in `CutRange::new`.
fn parse_cut_range(s: &str) -> Result<reco_io::cut_range::CutRange, String> {
    let (start, end) = s
        .split_once(':')
        .ok_or_else(|| format!("expected START:END (seconds), got {s:?}"))?;
    let start: f64 = start
        .trim()
        .parse()
        .map_err(|e| format!("invalid start time {start:?}: {e}"))?;
    let end: f64 = end
        .trim()
        .parse()
        .map_err(|e| format!("invalid end time {end:?}: {e}"))?;
    reco_io::cut_range::CutRange::new(start, end)
}

/// Parse `--cameras` for `ai-debug-raw`: `left`, `right`, or `both`
/// (case-insensitive).
fn parse_camera_selection(s: &str) -> Result<reco_io::raw_camera_debug::CameraSelection, String> {
    match s.to_ascii_lowercase().as_str() {
        "left" | "l" => Ok(reco_io::raw_camera_debug::CameraSelection::Left),
        "right" | "r" => Ok(reco_io::raw_camera_debug::CameraSelection::Right),
        "both" => Ok(reco_io::raw_camera_debug::CameraSelection::Both),
        _ => Err(format!("expected 'left', 'right', or 'both', got {s:?}")),
    }
}

/// Parse a `WIDTHxHEIGHT` string (e.g. `1280x720`, `854x480`) into
/// `(u32, u32)`. Used by `--replay-scale`. Validates YUV420P
/// alignment: width divisible by 4, height even.
fn parse_wxh(s: &str) -> Result<(u32, u32), String> {
    let (w, h) = s
        .split_once(['x', 'X'])
        .ok_or_else(|| format!("expected WIDTHxHEIGHT, got {s:?}"))?;
    let w: u32 = w.parse().map_err(|e| format!("invalid width {w:?}: {e}"))?;
    let h: u32 = h
        .parse()
        .map_err(|e| format!("invalid height {h:?}: {e}"))?;
    if w == 0 || h == 0 {
        return Err(format!("dimensions must be > 0, got {w}x{h}"));
    }
    if !w.is_multiple_of(4) {
        return Err(format!(
            "width must be divisible by 4 (pack shader packs 4 pixels per u32 write), got {w}"
        ));
    }
    if !h.is_multiple_of(2) {
        return Err(format!(
            "height must be even (YUV420P chroma subsampling), got {h}"
        ));
    }
    Ok((w, h))
}

fn main() -> anyhow::Result<()> {
    #[cfg(target_os = "linux")]
    quiet_libva_info_by_default();

    // When profiling, tracing-subscriber is owned by the chrome layer
    // (one global subscriber per process). Otherwise, install our fmt
    // subscriber + log bridge for normal structured output.
    #[cfg(feature = "profiling")]
    let _profiling_guard = init_profiling();
    #[cfg(not(feature = "profiling"))]
    init_tracing();
    install_panic_hook();

    // Set up Ctrl-C handler so stitch can finalize the output file
    let interrupted = Arc::new(AtomicBool::new(false));
    {
        let interrupted = interrupted.clone();
        ctrlc::set_handler(move || {
            if interrupted.load(Ordering::Relaxed) {
                // Second Ctrl-C — force exit
                std::process::exit(1);
            }
            interrupted.store(true, Ordering::Relaxed);
            eprintln!("\nInterrupted — finishing output file...");
        })
        .expect("set Ctrl-C handler");
    }

    let cli = Cli::parse();

    match cli.command {
        Commands::Stitch {
            left,
            right,
            calibration,
            output,
            width,
            height,
            start_time,
            end_time,
            max_frames,
            cut_range,
            keep_range,
            pause_overlay,
            pause_overlay_fade,
            pause_overlay_hold,
            pause_overlay_caption,
            encoder,
            codec,
            quality,
            blend,
            blend_flip_direction,
            multiband,
            show_seam_line,
            overlap_view,
            overlap_opacity,
            full_panorama,
            full_panorama_vertical,
            full_panorama_crop_bottom,
            full_panorama_tilt,
            full_panorama_framing,
            full_panorama_native,
            seam_offset,
            no_color_match,
            color_gamma_left,
            color_gamma_right,
            sync_offset,
            model,
            detection_interval,
            lookahead,
            lookahead_reduced_bit_depth,
            async_detect,
            tracking,
            quality_value,
            preset,
            max_bitrate,
            container,
            faststart,
            replay,
            replay_scale,
            allow_no_tracking,
            no_zero_copy,
            events,
            minimap,
            minimap_corner,
            minimap_width,
            minimap_margin,
            trajectory,
            panner_config,
            panner_preset,
            player_anchor_rad,
            ball_coast_secs,
            ball_acquire_max_dist,
            ball_acquire_established_frames,
            ball_jump_confidence,
            ball_max_speed,
            ball_max_pitch,
            ball_coast_carry,
            max_player_pitch,
            ball_hold_secs,
            fov_alpha,
            cluster_alpha,
            confidence_threshold,
            ai_contrast_boost,
        } => stitch::run_stitch(
            stitch::StitchArgs {
                left: &left,
                right: &right,
                calibration: &calibration,
                output: &output,
                width,
                height,
                blend,
                blend_flip_direction,
                multiband,
                show_seam_line,
                overlap_view: overlap_view.as_deref(),
                overlap_opacity,
                full_panorama,
                full_panorama_vertical: &full_panorama_vertical,
                full_panorama_crop_bottom,
                full_panorama_tilt,
                full_panorama_framing: &full_panorama_framing,
                full_panorama_native,
                seam_offset,
                no_color_match,
                color_gamma_left,
                color_gamma_right,
                start_time,
                end_time,
                max_frames,
                cut_ranges: cut_range,
                keep_ranges: keep_range,
                pause_overlay: pause_overlay.then_some((pause_overlay_fade, pause_overlay_hold)),
                pause_overlay_caption: &pause_overlay_caption,
                encoder_name: encoder,
                codec: &codec,
                quality: &quality,
                sync_offset,
                model_path: model.as_deref(),
                detection_interval,
                lookahead,
                lookahead_reduced_bit_depth,
                async_detect,
                tracking_mode: &tracking,
                quality_value,
                preset,
                max_bitrate,
                container: container.as_deref(),
                faststart,
                replay_path: replay.as_deref(),
                replay_scale,
                allow_no_tracking,
                no_zero_copy,
                events_path: events.as_deref(),
                minimap_path: minimap.as_deref(),
                minimap_corner: &minimap_corner,
                minimap_width,
                minimap_margin,
                trajectory_path: trajectory.as_deref(),
                panner_config_path: panner_config.as_deref(),
                panner_preset: panner_preset.as_deref(),
                player_anchor_rad,
                ball_coast_secs,
                ball_acquire_max_dist,
                ball_acquire_established_frames,
                ball_jump_confidence,
                ball_max_speed,
                ball_max_pitch,
                ball_coast_carry,
                max_player_pitch,
                ball_hold_secs,
                fov_alpha,
                cluster_alpha,
                confidence_threshold,
                ai_contrast_boost,
            },
            &interrupted,
        ),

        #[cfg(feature = "ort")]
        Commands::AiDebugRaw {
            left,
            right,
            calibration,
            output,
            model,
            confidence_threshold,
            ai_contrast_boost,
            start_time,
            end_time,
            sync_offset,
            max_frames,
            cut_range,
            detection_interval,
            show_field_roi,
            encoder,
            codec,
            cameras,
        } => ai_debug_raw::run_ai_debug_raw(
            ai_debug_raw::AiDebugRawArgs {
                left: &left,
                right: &right,
                calibration: &calibration,
                output: &output,
                model_path: &model,
                confidence_threshold,
                ai_contrast_boost,
                start_time,
                end_time,
                sync_offset,
                max_frames,
                cut_ranges: cut_range,
                detection_interval,
                show_field_roi,
                encoder_name: encoder.as_deref(),
                codec: &codec,
                cameras,
            },
            &interrupted,
        ),
        #[cfg(not(feature = "ort"))]
        Commands::AiDebugRaw { .. } => {
            anyhow::bail!(
                "ai-debug-raw requires the `ort` feature (CPU YOLO inference). \
                 Rebuild with --features ort."
            )
        }

        Commands::Preview {
            left,
            right,
            calibration,
            width,
            height,
            sync_offset,
            blend,
            rig_tilt,
        } => {
            const MAX_DIM: u32 = 8192;
            anyhow::ensure!(
                width > 0 && width <= MAX_DIM && height > 0 && height <= MAX_DIM,
                "Preview dimensions {}x{} out of range: width and height must be 1..={MAX_DIM}",
                width,
                height,
            );
            preview::run_preview(
                &preview::PreviewConfig {
                    left_path: &left,
                    right_path: &right,
                    calibration_path: &calibration,
                    width,
                    height,
                    sync_offset,
                    blend_width: blend,
                    rig_tilt_degrees: rig_tilt,
                },
                &interrupted,
            )
        }

        #[cfg(feature = "gstreamer")]
        Commands::Camera {
            left_device,
            right_device,
            calibration,
            output,
            capture_width,
            capture_height,
            capture_fps,
            width,
            height,
            encoder,
            codec,
            quality,
            blend,
            max_frames,
            end_time,
            model,
            detection_interval,
            #[cfg(feature = "snapshot")]
            snapshot_dir,
            #[cfg(feature = "snapshot")]
            snapshot_interval,
            lookahead,
            quality_value,
            preset,
            container,
            stream_url,
            tracking,
            unconstrained,
            replay,
            replay_scale,
            v4l2_direct,
            exposure,
            sensor_gain,
            live_calibrate,
            calibrate_frames,
            left_lens_profile,
        } => {
            use reco_io::gstreamer::camera::CameraConfig;

            const MAX_DIM: u32 = 8192;
            anyhow::ensure!(
                width > 0 && width <= MAX_DIM && height > 0 && height <= MAX_DIM,
                "Output dimensions {}x{} out of range: width and height must be 1..={MAX_DIM}",
                width,
                height,
            );

            log::info!("Camera capture: {left_device} + {right_device} -> {output}");

            let cam_config = CameraConfig {
                width: capture_width,
                height: capture_height,
                fps: capture_fps,
                left_device,
                right_device,
            };

            if live_calibrate {
                return camera::run_live_calibrate(
                    cam_config,
                    &calibration,
                    capture_width,
                    capture_height,
                    calibrate_frames,
                    left_lens_profile.as_deref(),
                    None,
                    &interrupted,
                );
            }

            camera::run_camera(
                camera::CameraRunConfig {
                    cam_config,
                    calibration: &calibration,
                    output: &output,
                    width,
                    height,
                    blend,
                    encoder_name: encoder,
                    codec: &codec,
                    quality: &quality,
                    end_time,
                    max_frames,
                    capture_fps,
                    model_path: model.as_deref(),
                    detection_interval,
                    #[cfg(feature = "snapshot")]
                    snapshot_dir: snapshot_dir.as_deref(),
                    #[cfg(feature = "snapshot")]
                    snapshot_interval,
                    lookahead,
                    quality_value,
                    preset,
                    container: container.as_deref(),
                    tracking: &tracking,
                    unconstrained,
                    replay_path: replay.as_deref(),
                    replay_scale,
                    stream_url: stream_url.as_deref(),
                    use_nvmm: !v4l2_direct && helpers::is_tegra() && {
                        #[cfg(target_os = "linux")]
                        {
                            reco_core::nvbuf_transform::is_available()
                        }
                        #[cfg(not(target_os = "linux"))]
                        {
                            false
                        }
                    },
                    v4l2_direct,
                    exposure,
                    sensor_gain,
                },
                &interrupted,
            )
        }

        #[cfg(feature = "libcamera")]
        Commands::Libcamera {
            left_camera,
            right_camera,
            calibration,
            output,
            capture_width,
            capture_height,
            capture_fps,
            width,
            height,
            encoder,
            codec,
            quality,
            blend,
            max_frames,
            end_time,
            model,
            detection_interval,
            quality_value,
            preset,
        } => {
            use reco_io::libcamera::LibcameraConfig;

            const MAX_DIM: u32 = 8192;
            anyhow::ensure!(
                width > 0 && width <= MAX_DIM && height > 0 && height <= MAX_DIM,
                "Output dimensions {}x{} out of range: width and height must be 1..={MAX_DIM}",
                width,
                height,
            );

            log::info!("libcamera capture: cam{left_camera} + cam{right_camera} -> {output}");

            let cam_config = LibcameraConfig {
                width: capture_width,
                height: capture_height,
                fps: capture_fps,
                left_camera,
                right_camera,
            };

            libcamera_cmd::run_libcamera(
                libcamera_cmd::LibcameraRunConfig {
                    cam_config,
                    calibration: &calibration,
                    output: &output,
                    width,
                    height,
                    blend,
                    encoder_name: encoder,
                    codec: &codec,
                    quality: &quality,
                    end_time,
                    max_frames,
                    capture_fps,
                    model_path: model.as_deref(),
                    detection_interval,
                    quality_value,
                    preset,
                },
                &interrupted,
            )
        }

        Commands::Calibrate {
            left,
            right,
            left_profile,
            right_profile,
            frames,
            no_auto_imu,
            auto_sync,
            sync_offset,
            skip_start,
            skip_end,
            akaze_threshold,
            lowe_ratio,
            detect_x,
            detect_max_width,
            detect_y_min,
            detect_y_max,
            lock_cam_d,
            lock_z_rx,
            enable_x_rx,
            enable_z_rz,
            trim,
            seam_sigma,
            seam_sigma_y,
            refine_alignment,
            seam_offset,
            level_from_image,
            debug_dir,
            output,
        } => calibrate::run_calibrate(
            &left,
            &right,
            left_profile.as_deref(),
            right_profile.as_deref(),
            frames,
            no_auto_imu,
            auto_sync,
            sync_offset,
            skip_start,
            skip_end,
            akaze_threshold,
            lowe_ratio,
            detect_x,
            detect_max_width,
            detect_y_min,
            detect_y_max,
            lock_cam_d,
            lock_z_rx,
            enable_x_rx,
            enable_z_rz,
            trim,
            seam_sigma,
            seam_sigma_y,
            refine_alignment.then_some(seam_offset),
            level_from_image,
            debug_dir.as_deref(),
            &output,
        ),

        Commands::Update { check, prerelease } => {
            let current = env!("CARGO_PKG_VERSION");
            let Some(rel) = reco_update::check(current, prerelease)? else {
                println!(
                    "reco {current} is up to date ({}).",
                    reco_update::platform()
                );
                return Ok(());
            };
            println!(
                "Update available: {current} -> {} ({})",
                rel.tag, rel.page_url
            );
            if check {
                println!("Run `reco update` to install it.");
                return Ok(());
            }
            let mut target = reco_update::install_target()?;
            target.relaunch = false;
            let dir = std::env::temp_dir().join("reco-update-download");
            let mut last = 101;
            let zip = reco_update::download(&rel, &dir, &mut |done, total| {
                if total > 0 {
                    let pct = done * 100 / total;
                    if pct != last {
                        last = pct;
                        eprint!("\rDownloading {pct}%");
                    }
                }
            })?;
            eprintln!();
            let new_root = reco_update::stage(&zip, &target)?;
            let _ = std::fs::remove_file(&zip);
            reco_update::spawn_installer(&target, &new_root)?;
            println!(
                "Update to {} is ready and is being installed now. Start the app again afterwards.",
                rel.tag
            );
            Ok(())
        }

        Commands::Info => {
            let gpu = reco_core::gpu::GpuContext::new_blocking()?;
            println!("GPU: {}", gpu.gpu_name());
            println!("Backend: {}", gpu.backend_name());
            println!("Driver: {}", gpu.driver_info());

            println!("\nH.264 encoders:");
            let encoders = reco_io::ffmpeg::encoder::available_h264_encoders();
            if encoders.is_empty() {
                println!("  (none found)");
            } else {
                for enc in &encoders {
                    let tag = if enc.is_hardware { "HW" } else { "SW" };
                    println!("  {} [{}] — {}", enc.name, tag, enc.description);
                }
            }
            Ok(())
        }
        #[cfg(feature = "gopro")]
        Commands::Gopro {
            serial,
            url,
            start,
            stop,
            sports_preset,
        } => {
            use reco_control::gopro::GoProCamera;

            let cam = if let Some(url) = url {
                GoProCamera::connect_url(&url)?
            } else if let Some(serial) = serial {
                GoProCamera::connect_usb(&serial)?
            } else {
                println!("Trying WiFi AP mode (10.5.5.9)...");
                GoProCamera::connect_wifi()?
            };

            if let Some(info) = cam.info() {
                println!(
                    "Model:    {}",
                    info.model_name.as_deref().unwrap_or("unknown")
                );
                println!(
                    "Firmware: {}",
                    info.firmware_version.as_deref().unwrap_or("unknown")
                );
                println!(
                    "Serial:   {}",
                    info.serial_number.as_deref().unwrap_or("unknown")
                );
                println!("AP SSID:  {}", info.ap_ssid.as_deref().unwrap_or("unknown"));
            }

            let status = cam.status()?;
            println!("\nStatus:");
            if let Some(pct) = status.battery_percent {
                println!("  Battery:   {}%", pct);
            }
            if let Some(enc) = status.encoding {
                println!("  Recording: {}", if enc { "yes" } else { "no" });
            }
            if let Some(hot) = status.overheating {
                println!("  Overheat:  {}", if hot { "YES" } else { "no" });
            }

            if sports_preset {
                println!("\nApplying sports stereo preset...");
                cam.apply_sports_preset(
                    reco_control::gopro::VideoResolution::Res1080p,
                    reco_control::gopro::Fps::Fps30,
                    reco_control::gopro::VideoLens::Linear,
                )?;
                println!("Done.");
            }

            if start {
                cam.start_recording()?;
                println!("Recording started.");
            }

            if stop {
                cam.stop_recording()?;
                println!("Recording stopped.");
            }

            Ok(())
        }
    }
}
