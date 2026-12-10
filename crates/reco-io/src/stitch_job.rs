//! One-shot file-to-file stitching (Layer 3 API).
//!
//! [`StitchJob`] is the simplest way to stitch two video files into a
//! panoramic output. It handles all orchestration internally: GPU
//! initialization, zero-copy detection, encoder creation, decode thread
//! management, and audio passthrough.
//!
//! # Example
//!
//! ```rust,ignore
//! use reco_io::StitchJob;
//! use reco_io::output::{Codec, Quality};
//!
//! StitchJob::new("left.mp4", "right.mp4", "match.json", "output.mp4")
//!     .codec(Codec::HEVC)
//!     .quality(Quality::High)
//!     .on_progress(|p| println!("{:.0}%", p.percent()))
//!     .run(&interrupted)?;
//! ```

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use crate::export_log;
use crate::output::{AudioMode, Bitrate, Codec, Format, Quality};
use reco_core::session::StitchSession;
use reco_core::session::types::FrameProgress;
use reco_core::source::FrameSource;

/// One-shot stitching job: video files in, encoded video out.
///
/// Use the builder methods to configure output settings, then call
/// [`run`](Self::run) to execute. All GPU, encoder, and decode lifecycle
/// is managed internally.
pub struct StitchJob {
    left: InputPath,
    right: InputPath,
    calibration: CalibrationSource,
    output: PathBuf,

    // Output settings
    codec: Codec,
    bitrate: Bitrate,
    format: Format,
    audio: AudioMode,
    resolution: Option<(u32, u32)>,
    encoder_name: Option<String>,
    quality_value: Option<u8>,
    preset: Option<String>,
    max_bitrate_mbps: Option<u32>,

    // Processing window
    start_time: Option<f64>,
    end_time: Option<f64>,
    max_frames: Option<u64>,
    /// Time ranges to exclude from the export (e.g. a halftime pause).
    /// See [`Self::cut_ranges`].
    cut_ranges: Vec<crate::cut_range::CutRange>,
    /// `(fade_secs, hold_secs)` for the "PAUZE" dip-to-black transition
    /// at every cut-range boundary. See [`Self::pause_overlay`].
    pause_overlay: Option<(f32, f32)>,
    /// Caption shown on the pause overlay's black card. See
    /// [`Self::pause_overlay_caption`].
    pause_overlay_caption: String,
    /// Externally-registered overlay layers (e.g. reco-gui's
    /// scoreboard) to composite together with each other and with
    /// `pause_overlay`, if any. See [`Self::overlay_layer`].
    overlay_layers: Vec<(
        Box<dyn reco_core::render::overlay::OverlayFrameSource>,
        reco_core::render::overlay::OverlayPlacement,
    )>,
    sync_offset: Option<i64>,
    /// Seam blend override. `None` (default) respects the calibration
    /// document's saved value - the single home for render params.
    blend_width: Option<f32>,
    blend_flip_direction: bool,
    multiband_blend_enabled: bool,
    show_seam_line: bool,
    /// Debug overlap view (ghost / difference) - see `Self::overlap_view`.
    overlap_view: Option<reco_core::render::renderer::OverlapView>,
    /// Fixed full-panorama output with these framing options - see
    /// `Self::full_panorama`.
    full_panorama: Option<reco_core::render::cylindrical::FitOptions>,
    /// Native full-panorama size, with an optional width cap - see
    /// `Self::full_panorama_native`. `None` = use `resolution`.
    full_panorama_native: Option<Option<u32>>,
    seam_offset: f32,
    color_match_enabled: bool,
    /// Manual per-camera gamma overrides, independently optional.
    /// `None` leaves whatever the calibration holds - unlike
    /// `color_match_enabled`, which has a meaningful CLI default, an
    /// unspecified gamma must not overwrite a value the user tuned in the
    /// GUI and saved. Per side, because overriding one camera is a normal
    /// thing to want and must not reset the other to identity.
    color_gamma: (Option<f32>, Option<f32>),

    // Callbacks
    on_progress: Option<ProgressCallback>,
    on_finalizing: Option<Box<dyn FnOnce() + Send>>,
    on_finalize_progress: Option<crate::ffmpeg::encoder::FinalizeProgress>,
    // Vec so multiple consumers can hook the session (telemetry, autocam,
    // future dual-output). A trait-based hook system would be cleaner for
    // complex composition but Vec<FnOnce> is sufficient for now.
    session_hooks: Vec<SessionCallback>,

    // Replay recording (M6.5 stacked-video). Opt-in, gated by the
    // `stacked-output` feature so consumers not building it pay
    // nothing.
    #[cfg(feature = "stacked-output")]
    replay_recording: Option<ReplayRecordingConfig>,

    /// Force CPU decode instead of GPU zero-copy. Needed when ORT
    /// CPU detection is wanted but TensorRT is not available.
    force_cpu_decode: bool,

    /// Lookahead buffer depth in seconds. When > 0, the session
    /// decodes N frames ahead to give the panner future context.
    lookahead_secs: f64,

    /// Downconvert the lookahead pool to 8-bit before buffering. See
    /// [`Self::lookahead_reduced_bit_depth`].
    lookahead_reduced_bit_depth: bool,

    /// Path for pipeline event JSONL output. When set, attaches a
    /// `JsonlSink` to the session that records every detection,
    /// filter decision, and pan decision for offline analysis.
    events_path: Option<std::path::PathBuf>,

    /// Extra in-process pipeline-event consumer (e.g. the minimap),
    /// teed with the `events_path` JSONL writer when both are set.
    event_sink: Option<Box<dyn reco_core::detect::pipeline_event::PipelineEventSink>>,

    /// AI/panner settings snapshot, written as the first line of the
    /// events JSONL (only meaningful together with `events_path`; only
    /// set this when AI tracking is actually enabled - see
    /// [`Self::ai_run_config`]).
    ai_run_config: Option<reco_core::calibration::AutocamDefaults>,
    /// Model path paired with `ai_run_config` above.
    ai_run_model_path: Option<String>,

    /// Free-form text embedded in the output container's "comment"
    /// metadata tag. See [`Self::metadata_comment`].
    metadata_comment: Option<String>,
    /// Plain-MP4 "Fast Start" (`moov` before `mdat`). See [`Self::faststart`].
    faststart: bool,
}

/// Configuration for optional replay recording (see
/// [`StitchJob::with_replay_recording`]). Stored rather than eagerly
/// opened so `StitchJob::run` is the single allocation / error
/// boundary for the replay file.
#[cfg(feature = "stacked-output")]
struct ReplayRecordingConfig {
    path: PathBuf,
    encoder_config: Box<crate::stacked_video::encoder::StackedEncoderConfig>,
    /// Optional replay tile downscale `(width, height)`. When
    /// `None`, replay tiles match the source tile dims. When
    /// `Some`, the GPU pack shader downscales each tile via the
    /// sampler's linear filter (free on the GPU path) and the CPU
    /// decorator rejects the config with a warn (CPU path has no
    /// free downscale today; use the GPU path for A19). FRICTION
    /// reco-obs A19.
    scale: Option<(u32, u32)>,
}

/// Boxed progress callback type alias to satisfy clippy::type_complexity.
type ProgressCallback = Box<dyn FnMut(&FrameProgress) + Send>;

/// Boxed session callback type alias to satisfy clippy::type_complexity.
type SessionCallback = Box<dyn FnOnce(&mut StitchSession, &dyn FrameSource) + Send>;

/// Where to load calibration from.
enum CalibrationSource {
    /// Load from a JSON file path.
    File(PathBuf),
    /// Use an in-memory calibration (no file I/O).
    Memory(Box<reco_core::calibration::Calibration>),
}

/// Input video file path(s), supporting chained/segmented recordings.
#[derive(Debug, Clone)]
pub enum InputPath {
    /// A single video file.
    Single(PathBuf),
    /// Multiple segments that form one continuous recording (e.g. DJI 4GB splits).
    Chained(Vec<PathBuf>),
}

impl InputPath {
    /// Get the first file path (for audio extraction, probing, etc.).
    pub fn first_path(&self) -> &Path {
        match self {
            Self::Single(p) => p,
            Self::Chained(v) => &v[0],
        }
    }

    /// All segment paths in order (one element for `Single`). Used for audio
    /// passthrough, which must span every chained segment, not just the first.
    pub fn all_paths(&self) -> Vec<PathBuf> {
        match self {
            Self::Single(p) => vec![p.clone()],
            Self::Chained(v) => v.clone(),
        }
    }
}

/// Frames to skip from the start of the audio source so it stays aligned
/// with `sync_offset`-corrected video.
///
/// `sync_offset` skips frames from whichever camera started first so both
/// video streams line up (positive: skip N right frames; negative: skip N
/// left frames - see [`FfmpegFileSource::open_with_offset`](crate::adapters::FfmpegFileSource::open_with_offset)).
/// The audio track is sourced from only one camera's file (`AudioMode`), so
/// it only needs the same skip applied when it comes from the camera that
/// started first - the other camera's audio already begins at the aligned
/// point.
fn audio_sync_skip_frames(audio: &AudioMode, sync_offset: i64) -> u64 {
    match audio {
        AudioMode::CopyFrom(0) if sync_offset < 0 => sync_offset.unsigned_abs(),
        AudioMode::CopyFrom(1) if sync_offset > 0 => sync_offset as u64,
        AudioMode::CopyFrom(_) | AudioMode::Disabled => 0,
    }
}

/// Formats an [`InputPath`] for the export log header - a chained
/// (multi-segment) input names every segment, not just the first.
fn describe_input(input: &InputPath) -> String {
    match input {
        InputPath::Single(path) => path.display().to_string(),
        InputPath::Chained(paths) => paths
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(" + "),
    }
}

/// `Some(v)` -> "v (override)", `None` -> "not set", for the export log
/// header's optional scalar overrides.
fn describe_opt<T: std::fmt::Display>(value: &Option<T>) -> String {
    match value {
        Some(v) => format!("{v} (override)"),
        None => "not set".to_string(),
    }
}

/// Same as [`describe_opt`] but for an optional path, where "override"
/// doesn't apply - just present/absent.
fn describe_path_opt(value: &Option<PathBuf>) -> String {
    match value {
        Some(p) => p.display().to_string(),
        None => "disabled".to_string(),
    }
}

impl From<&str> for InputPath {
    fn from(s: &str) -> Self {
        Self::Single(PathBuf::from(s))
    }
}

impl From<&Path> for InputPath {
    fn from(p: &Path) -> Self {
        Self::Single(p.to_path_buf())
    }
}

impl From<PathBuf> for InputPath {
    fn from(p: PathBuf) -> Self {
        Self::Single(p)
    }
}

impl<P: AsRef<Path>> From<Vec<P>> for InputPath {
    fn from(paths: Vec<P>) -> Self {
        Self::Chained(paths.iter().map(|p| p.as_ref().to_path_buf()).collect())
    }
}

/// Result of a completed stitch job.
#[derive(Debug)]
pub struct StitchResult {
    pub frames_processed: u64,
    pub elapsed: Duration,
    pub gpu_name: String,
    pub encoder_name: String,
    pub decode_mode: String,
    pub telemetry: Option<reco_core::telemetry::TelemetrySnapshot>,
}

impl StitchResult {
    /// Average frames per second.
    pub fn fps(&self) -> f64 {
        self.frames_processed as f64 / self.elapsed.as_secs_f64()
    }
}

/// Errors from [`StitchJob::run`].
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum StitchError {
    /// Calibration file could not be loaded or parsed.
    #[error("calibration: {0}")]
    Calibration(String),
    /// Source video could not be opened.
    #[error("source: {0}")]
    Source(#[from] reco_core::source::SourceError),
    /// GPU initialization failed.
    #[error("GPU: {0}")]
    Gpu(#[from] reco_core::gpu::GpuError),
    /// Session/pipeline error during stitching.
    #[error("session: {0}")]
    Session(#[from] reco_core::session::types::SessionError),
    /// Encoder error.
    #[error("encoder: {0}")]
    Encoder(#[from] reco_core::encoder::EncodeError),
    /// Encoder completed without error but the output file has no
    /// usable video stream. Typical cause: an encoder ffmpeg listed as
    /// available silently rejected every frame (e.g. AV1/NVENC on
    /// pre-Ada hardware). The file usually still has the audio stream.
    #[error(
        "encoder produced no video frames (output={}): the selected codec may not be supported on this hardware - try a different codec",
        path
    )]
    EmptyOutput {
        /// Path to the output file that was created but contains no
        /// video.
        path: String,
    },
    /// I/O or other error.
    #[error("{0}")]
    Other(String),
}

impl StitchJob {
    /// Create a job from file paths (loads calibration from JSON).
    pub fn new(
        left: impl Into<InputPath>,
        right: impl Into<InputPath>,
        calibration: impl AsRef<Path>,
        output: impl AsRef<Path>,
    ) -> Self {
        Self {
            left: left.into(),
            right: right.into(),
            calibration: CalibrationSource::File(calibration.as_ref().to_path_buf()),
            output: output.as_ref().to_path_buf(),
            codec: Codec::default(),
            bitrate: Bitrate::default(),
            format: Format::default(),
            audio: AudioMode::default(),
            resolution: None,
            encoder_name: None,
            quality_value: None,
            preset: None,
            max_bitrate_mbps: None,
            start_time: None,
            end_time: None,
            max_frames: None,
            cut_ranges: Vec::new(),
            pause_overlay: None,
            pause_overlay_caption: "PAUZE".to_string(),
            overlay_layers: Vec::new(),
            sync_offset: None,
            blend_width: None,
            blend_flip_direction: false,
            multiband_blend_enabled: false,
            show_seam_line: false,
            overlap_view: None,
            full_panorama: None,
            full_panorama_native: None,
            seam_offset: 0.0,
            color_match_enabled: true,
            color_gamma: (None, None),
            on_progress: None,
            on_finalizing: None,
            on_finalize_progress: None,
            session_hooks: Vec::new(),
            #[cfg(feature = "stacked-output")]
            replay_recording: None,
            force_cpu_decode: false,
            lookahead_secs: 0.0,
            lookahead_reduced_bit_depth: false,
            events_path: None,
            event_sink: None,
            ai_run_config: None,
            ai_run_model_path: None,
            metadata_comment: None,
            faststart: false,
        }
    }

    /// Create a job with in-memory calibration (no JSON file needed).
    pub fn with_calibration(
        left: impl Into<InputPath>,
        right: impl Into<InputPath>,
        calibration: reco_core::calibration::Calibration,
        output: impl AsRef<Path>,
    ) -> Self {
        let mut job = Self::new(left, right, Path::new(""), output);
        job.calibration = CalibrationSource::Memory(Box::new(calibration));
        job
    }

    // ── Output settings ──

    /// Set the output video codec.
    pub fn codec(mut self, codec: Codec) -> Self {
        self.codec = codec;
        self
    }

    /// Set the bitrate control strategy.
    pub fn bitrate(mut self, bitrate: Bitrate) -> Self {
        self.bitrate = bitrate;
        self
    }

    /// Set the output quality (convenience for `bitrate(Bitrate::Quality(...))`).
    pub fn quality(mut self, quality: Quality) -> Self {
        self.bitrate = Bitrate::Quality(quality);
        self
    }

    /// Set the output container format.
    pub fn format(mut self, format: Format) -> Self {
        self.format = format;
        self
    }

    /// Plain MP4 only: move the index (`moov`) to the front of the file
    /// when it is closed, so a web player can start playback before the
    /// whole file has downloaded. Rewrites the entire output once at the
    /// end - minutes for a full-match export - and is not needed for
    /// local playback or uploading. Default: `false`.
    pub fn faststart(mut self, enabled: bool) -> Self {
        self.faststart = enabled;
        self
    }

    /// Set the output resolution. Default: match input resolution.
    pub fn resolution(mut self, width: u32, height: u32) -> Self {
        self.resolution = Some((width, height));
        self
    }

    /// Embed free-form text (e.g. a JSON snapshot of the export/AI
    /// settings used) in the output container's "comment" metadata tag,
    /// readable via `ffprobe -show_entries format_tags` or most media
    /// tools, so a batch of test exports stays self-describing without
    /// a separate sidecar file. `None` (default) writes no tag.
    pub fn metadata_comment(mut self, comment: impl Into<String>) -> Self {
        self.metadata_comment = Some(comment.into());
        self
    }

    /// Set the audio mode. Default: copy audio from the first input.
    pub fn audio(mut self, mode: AudioMode) -> Self {
        self.audio = mode;
        self
    }

    /// Force a specific encoder by name (e.g. `"h264_nvenc"`, `"libx264"`).
    pub fn encoder_name(mut self, name: impl Into<String>) -> Self {
        self.encoder_name = Some(name.into());
        self
    }

    /// Override encoder quality on a normalized 0-100 scale (higher = better).
    /// Converted to encoder-specific parameters (CRF, CQ, global_quality)
    /// internally. See [`crate::ffmpeg::encoder::EncoderConfig::quality`].
    pub fn quality_value(mut self, quality: u8) -> Self {
        self.quality_value = Some(quality);
        self
    }

    /// Override the encoder preset string (passed through to the encoder).
    pub fn preset(mut self, preset: impl Into<String>) -> Self {
        self.preset = Some(preset.into());
        self
    }

    /// Override the bitrate ceiling (both target and peak), in Mbps.
    /// Takes priority over whatever [`Self::quality`]/[`Self::quality_value`]
    /// would otherwise pick - without this, a `quality_value` above the
    /// "High" tier's threshold still clamps to that tier's own bitrate
    /// ceiling, so the encoder can't actually spend the extra bits a
    /// lower CQ/CRF asks for. See
    /// [`crate::ffmpeg::encoder::EncoderConfig::max_bitrate_mbps`].
    pub fn max_bitrate_mbps(mut self, mbps: u32) -> Self {
        self.max_bitrate_mbps = Some(mbps);
        self
    }

    // ── Processing window ──

    /// Start processing at a time offset (seconds). Default: beginning.
    ///
    /// Converted to a frame index internally using the source's frame
    /// rate (rounded to the nearest frame).
    pub fn start_time(mut self, secs: f64) -> Self {
        self.start_time = Some(secs);
        self
    }

    /// Stop processing at a time offset (seconds). Default: end of source.
    ///
    /// Must be greater than `start_time` when both are set.
    pub fn end_time(mut self, secs: f64) -> Self {
        self.end_time = Some(secs);
        self
    }

    /// Hard cap on the number of output frames. Default: no limit.
    ///
    /// Applied after the time window: if `end_time` implies 900 frames
    /// but `max_frames` is 300, only 300 are produced.
    pub fn max_frames(mut self, n: u64) -> Self {
        self.max_frames = Some(n);
        self
    }

    /// Exclude time ranges from the export (e.g. a halftime pause),
    /// splicing what remains back together with no gap in the output
    /// timeline. Ranges are relative to the source, same space as
    /// [`Self::start_time`]/[`Self::end_time`] - not required to be
    /// pre-sorted, but must not overlap each other.
    ///
    /// Video: the decoder seeks past each excluded range instead of
    /// decoding and discarding it (Windows D3D11VA / CPU decode paths
    /// only today - see [`crate::cut_range`]'s module doc). The
    /// autocam panner/trackers are reset at each window boundary so
    /// they react to fresh data instead of smoothing/coasting across a
    /// gap. Audio: excluded ranges are skipped from the passthrough
    /// track too, rebased so it stays gapless. A chained/multi-file
    /// audio source works as well: the windows are mapped onto each
    /// segment's own clock from the per-file durations, so a window may
    /// span a segment boundary and a jump may land in another segment
    /// (see [`crate::ffmpeg::encoder::EncoderConfig::audio_cut_windows`]).
    ///
    /// [`Self::run`] returns an error if any range is invalid
    /// (non-finite, negative, zero/negative duration) or if two ranges
    /// overlap.
    pub fn cut_ranges(mut self, ranges: Vec<crate::cut_range::CutRange>) -> Self {
        self.cut_ranges = ranges;
        self
    }

    /// Show a short "PAUZE" dip-to-black transition at every cut-range
    /// boundary instead of an instant content jump. No effect without
    /// [`Self::cut_ranges`].
    ///
    /// `fade_secs` is how long the black card + caption take to fade in
    /// before the cut, and symmetrically to fade back out after it -
    /// composited over content the export was already going to show, so
    /// it adds no extra duration. `hold_secs` is how long the card
    /// stays fully opaque in between; this is the only part that
    /// lengthens the export, and is carved out of the (real, just
    /// visually hidden) footage immediately inside the cut itself -
    /// silently clamped per-boundary when a cut is shorter than that
    /// (see [`crate::cut_range::extend_for_pause_overlay`]).
    ///
    /// [`Self::run`] returns an error if `fade_secs`/`hold_secs` are
    /// negative, non-finite, or both zero - validated there, not here,
    /// so this builder method can stay infallible like its siblings.
    ///
    /// Composites cleanly with any [`Self::overlay_layer`]s registered
    /// on the same job (e.g. reco-gui's scoreboard) - this one always
    /// draws full-frame on the *bottom*, underneath every registered
    /// layer, regardless of the order these builder methods are
    /// called in.
    pub fn pause_overlay(mut self, fade_secs: f32, hold_secs: f32) -> Self {
        self.pause_overlay = Some((fade_secs, hold_secs));
        self
    }

    /// Caption drawn on [`Self::pause_overlay`]'s black card, `"PAUZE"`
    /// by default. An empty caption makes it a plain dip to black - e.g.
    /// between the clips of a highlights reel, where the cut is not a
    /// break in play.
    pub fn pause_overlay_caption(mut self, caption: impl Into<String>) -> Self {
        self.pause_overlay_caption = caption.into();
        self
    }

    /// Register an additional overlay layer (e.g. reco-gui's
    /// scoreboard) to composite over the stitched output, on top of
    /// [`Self::pause_overlay`]'s dip-to-black transition if that's
    /// also configured (a scoreboard's score/clock should stay
    /// legible through a paused transition, not dim along with the
    /// real video underneath it) and on top of any other layers
    /// registered this way, in call order. Repeatable.
    pub fn overlay_layer(
        mut self,
        source: Box<dyn reco_core::render::overlay::OverlayFrameSource>,
        placement: reco_core::render::overlay::OverlayPlacement,
    ) -> Self {
        self.overlay_layers.push((source, placement));
        self
    }

    /// Override the temporal sync offset between cameras (frames).
    /// Positive: right camera started first. Negative: left started first.
    /// Default: use the value from calibration.
    pub fn sync_offset(mut self, frames: i64) -> Self {
        self.sync_offset = Some(frames);
        self
    }

    /// Override the calibration's saved seam blend width (0.0 - 1.0).
    /// When not called, the calibration document's value is used.
    pub fn blend_width(mut self, blend: f32) -> Self {
        self.blend_width = Some(blend);
        self
    }

    /// Flip which camera fades in over the other at the blend seam. See
    /// `reco_core::render::viewport::ViewportConfig::blend_flip_direction`.
    /// Default: false (right fades over a fixed left).
    pub fn blend_flip_direction(mut self, flip: bool) -> Self {
        self.blend_flip_direction = flip;
        self
    }

    /// Use a 2-band spatial blend at the seam instead of a single alpha
    /// crossfade. See
    /// `reco_core::render::viewport::ViewportConfig::multiband_blend_enabled`.
    /// Default: false.
    pub fn multiband_blend_enabled(mut self, enabled: bool) -> Self {
        self.multiband_blend_enabled = enabled;
        self
    }

    /// Auto-measure and correct per-camera exposure/white-balance drift at
    /// the seam. See
    /// `reco_core::render::viewport::ViewportConfig::color_match_enabled`.
    /// Default: true.
    pub fn color_match_enabled(mut self, enabled: bool) -> Self {
        self.color_match_enabled = enabled;
        self
    }

    /// Override the calibration's manual per-camera gamma, applied before
    /// the automatic color match. See
    /// `reco_core::calibration::Topology::color_gamma_left`.
    pub fn color_gamma(mut self, left: Option<f32>, right: Option<f32>) -> Self {
        self.color_gamma = (left, right);
        self
    }

    /// Draw a debug line at the exact geometric seam position. See
    /// `reco_core::render::viewport::ViewportConfig::show_seam_line`.
    /// Default: false.
    pub fn show_seam_line(mut self, show: bool) -> Self {
        self.show_seam_line = show;
        self
    }

    /// Debug overlay for checking calibration: ghost one camera over the
    /// other's side of the seam, or render their difference. See
    /// `reco_core::render::renderer::OverlapView`. Default: none.
    pub fn overlap_view(mut self, view: reco_core::render::renderer::OverlapView) -> Self {
        self.overlap_view = Some(view);
        self
    }

    /// Render one fixed wide frame instead of the perspective viewport,
    /// framed on `opts.source` (the field ROI or the whole camera
    /// coverage) plus `opts.margin_deg` on every side. The frame is
    /// widened to the output's aspect ratio, nothing is stretched. A
    /// `<output>.panorama.json` sidecar next to a file output describes
    /// the projection (see
    /// `reco_core::render::cylindrical::PanoramaMetadata`). The run fails
    /// if framing on the field ROI and the setup has none. Default: off.
    pub fn full_panorama(mut self, opts: reco_core::render::cylindrical::FitOptions) -> Self {
        self.full_panorama = Some(opts);
        self
    }

    /// With [`Self::full_panorama`]: pick the output size from the
    /// framed area at the source's pixels per degree at the lens centre
    /// (see `reco_core::render::cylindrical::native_px_per_rad`) instead
    /// of [`Self::resolution`]. `max_width` scales a wider size down
    /// proportionally. Ignored without `full_panorama`. Default: off.
    pub fn full_panorama_native(mut self, max_width: Option<u32>) -> Self {
        self.full_panorama_native = Some(max_width);
        self
    }

    /// Path of the full-panorama sidecar for `output`: the extension is
    /// replaced by `panorama.json` (`match.mp4` -> `match.panorama.json`).
    pub fn panorama_sidecar_path(output: &Path) -> PathBuf {
        output.with_extension("panorama.json")
    }

    /// Manual seam nudge. See
    /// `reco_core::render::viewport::ViewportConfig::seam_offset`. Default: `0.0`.
    pub fn seam_offset(mut self, offset: f32) -> Self {
        self.seam_offset = offset;
        self
    }

    // ── Replay recording (M6.5 stacked-video) ──

    /// Record pre-stitch source frames to a stacked-video file at
    /// `path` while the job runs. The file is a grid-layout video
    /// (vertical stack for the default N=2 layout) that can be read
    /// back via [`crate::stacked_video::source::StackedSource`] for
    /// professional replay, web panorama generation, or cloud
    /// deployment.
    ///
    /// Defaults to Matroska container, libx264, 30-frame GOP - see
    /// [`crate::stacked_video::encoder::StackedEncoderConfig`] for
    /// the full default and use [`Self::replay_recording_config`]
    /// to override.
    ///
    /// Recording is best-effort and never fails the stitch run: if
    /// the encoder can't keep up, the replay file gracefully stops
    /// recording while the stitch output completes.
    ///
    /// # Pack path
    ///
    /// At [`Self::run`] time, `StitchJob` picks between two pack
    /// paths based on whether the source delivers frames on CPU or
    /// GPU. The choice is logged explicitly once per run so it's
    /// never a silent decision:
    ///
    /// - **GPU path** (`source.is_gpu_resident() == true`): the
    ///   stacked-video compute shader packs the same GPU textures
    ///   the stitch pipeline samples, then triple-buffers a
    ///   readback of the packed atlas. Used by NVDEC zero-copy
    ///   today; Metal / Jetson ISP will follow the same path once
    ///   wired. No extra upload, no CPU memcpy.
    /// - **CPU path** (default for software-decoded YUV): wraps
    ///   the source in
    ///   [`crate::stacked_video::replay::ReplayRecordingSource`]
    ///   which packs YUV planes on the CPU. Uploading them just
    ///   to pack would lose to this path.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// StitchJob::new("left.mp4", "right.mp4", "match.json", "out.mp4")
    ///     .with_replay_recording("replay.mkv")
    ///     .run(&interrupted)?;
    /// ```
    #[cfg(feature = "stacked-output")]
    pub fn with_replay_recording(mut self, path: impl AsRef<Path>) -> Self {
        self.replay_recording = Some(ReplayRecordingConfig {
            path: path.as_ref().to_path_buf(),
            encoder_config: Box::new(
                crate::stacked_video::encoder::StackedEncoderConfig::default(),
            ),
            scale: None,
        });
        self
    }

    /// Set the replay tile downscale (FRICTION reco-obs A19). Must
    /// be called AFTER [`Self::with_replay_recording`] — no-op with
    /// a warn if replay recording wasn't enabled first.
    ///
    /// `(width, height)` are the per-tile dims after scale; the
    /// atlas height becomes `height * N` for an N-vstack layout. A
    /// 1080p source with `.with_replay_scale(1280, 720)` produces
    /// a 1280x1440 atlas (two 720p tiles stacked).
    ///
    /// The GPU pack path folds this into the compute shader's
    /// sampler at no extra cost (linear filter handles the scale).
    /// The CPU path doesn't support downscale today — enabling it
    /// on a CPU-resident source logs a warn and the replay file
    /// keeps the source dims.
    ///
    /// Dimensions must be YUV420P-aligned: `width` divisible by 4
    /// (pack shader quirk), `height` even.
    /// Force CPU decode instead of GPU zero-copy (NVDEC). Required
    /// when AI tracking uses ORT CPU detection and TensorRT is not
    /// available. CPU decode is ~5-10x slower but gives the detector
    /// access to the frames.
    pub fn force_cpu_decode(mut self) -> Self {
        self.force_cpu_decode = true;
        self
    }

    /// Set the lookahead buffer depth in seconds.
    pub fn lookahead(mut self, seconds: f64) -> Self {
        self.lookahead_secs = seconds;
        self
    }

    /// Downconvert the lookahead pool to 8-bit NV12 even for 10-bit
    /// sources, roughly halving its VRAM cost at some cost to gradient
    /// smoothness (the same buffered frames feed both AI tracking and the
    /// final stitch render). Off by default; no effect on already-8-bit
    /// sources. See `reco_core::session::vram_pool::LookaheadBitDepth`.
    pub fn lookahead_reduced_bit_depth(mut self, reduced: bool) -> Self {
        self.lookahead_reduced_bit_depth = reduced;
        self
    }

    /// Record pipeline events (detections, filter decisions, pan
    /// decisions) to a JSONL file for offline analysis.
    pub fn events(mut self, path: impl AsRef<Path>) -> Self {
        self.events_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Attach an in-process pipeline-event consumer (e.g.
    /// `reco_minimap::reco::MinimapSink`). A session has a single sink
    /// slot, so with [`Self::events`] also set both receive every event
    /// (JSONL writer first). The sink runs on the session thread: keep
    /// its `emit` cheap. A second call replaces the first sink.
    pub fn event_sink(
        mut self,
        sink: Box<dyn reco_core::detect::pipeline_event::PipelineEventSink>,
    ) -> Self {
        self.event_sink = Some(sink);
        self
    }

    /// AI/panner settings (plus which model produced this run) to write
    /// as the events JSONL's first line (a
    /// [`PipelineEvent::RunConfig`](reco_core::detect::pipeline_event::PipelineEvent::RunConfig)),
    /// so the trace file is self-describing. Only takes effect together
    /// with [`Self::events`]; caller should only set this when AI
    /// tracking is actually enabled for the run.
    pub fn ai_run_config(
        mut self,
        model_path: impl Into<String>,
        config: reco_core::calibration::AutocamDefaults,
    ) -> Self {
        self.ai_run_model_path = Some(model_path.into());
        self.ai_run_config = Some(config);
        self
    }

    #[cfg(feature = "stacked-output")]
    pub fn with_replay_scale(mut self, width: u32, height: u32) -> Self {
        if let Some(ref mut cfg) = self.replay_recording {
            cfg.scale = Some((width, height));
        } else {
            log::warn!(
                "with_replay_scale({width}x{height}) called without with_replay_recording \
                 - ignored; call with_replay_recording(path) first"
            );
        }
        self
    }

    /// Override the encoder configuration used for replay recording.
    /// Only meaningful in combination with [`Self::with_replay_recording`].
    #[cfg(feature = "stacked-output")]
    pub fn replay_recording_config(
        mut self,
        config: crate::stacked_video::encoder::StackedEncoderConfig,
    ) -> Self {
        if let Some(ref mut cfg) = self.replay_recording {
            *cfg.encoder_config = config;
        } else {
            log::warn!("replay_recording_config called without with_replay_recording - ignored");
        }
        self
    }

    // ── Callbacks ──

    /// Set a progress callback. Called periodically during processing.
    pub fn on_progress(mut self, cb: impl FnMut(&FrameProgress) + Send + 'static) -> Self {
        self.on_progress = Some(Box::new(cb));
        self
    }

    /// Hook called after frame processing ends and before encoder finalization.
    pub fn on_finalizing(mut self, cb: impl FnOnce() + Send + 'static) -> Self {
        self.on_finalizing = Some(Box::new(cb));
        self
    }

    /// Progress during encoder finalization (audio copy, container index),
    /// which follows [`Self::on_finalizing`] and can take minutes on a full
    /// match. Called from the export thread.
    pub fn on_finalize_progress(
        mut self,
        cb: impl Fn(crate::ffmpeg::encoder::FinalizeStage) + Send + Sync + 'static,
    ) -> Self {
        self.on_finalize_progress = Some(crate::ffmpeg::encoder::FinalizeProgress(
            std::sync::Arc::new(cb),
        ));
        self
    }

    /// Hook called after the session is created but before the frame loop.
    ///
    /// Use this to attach a detector, director, or other session configuration
    /// that requires access to the session and source metadata (dimensions, fps).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use reco_autocam::{AutocamConfig, TrackingMode};
    ///
    /// StitchJob::new("left.mp4", "right.mp4", "match.json", "out.mp4")
    ///     .on_session(|session, source| {
    ///         let config = AutocamConfig::new("model.onnx")
    ///             .with_tracking_mode(TrackingMode::Field)
    ///             .with_detection_interval(3);
    ///         reco_autocam::setup_autocam(session, &config, source.info().fps as f32, source.is_gpu_resident()).ok();
    ///     })
    ///     .run(&interrupted)?;
    /// ```
    pub fn on_session(
        mut self,
        cb: impl FnOnce(&mut StitchSession, &dyn FrameSource) + Send + 'static,
    ) -> Self {
        self.session_hooks.push(Box::new(cb));
        self
    }

    // ── Execute ──

    /// Run the stitching job.
    ///
    /// This is a blocking call that processes all frames (or until the
    /// interrupt flag is set). Returns a [`StitchResult`] with statistics.
    ///
    /// Also opens a human-readable sidecar log next to the output file
    /// (same folder, same name, `.log` extension - see
    /// [`crate::export_log`]) recording the settings this call was
    /// configured with, followed by a mirrored timeline of everything
    /// the run logs on any thread and a result/error footer - closed
    /// before this returns, success or failure. Skipped for a streaming
    /// output ([`Format::is_streaming`]), which has no sensible local
    /// directory to put a log file next to; a log file that can't be
    /// created for any other reason is a warning, not a failure - see
    /// [`crate::export_log::begin`].
    pub fn run(mut self, interrupted: &AtomicBool) -> Result<StitchResult, StitchError> {
        crate::init();
        let header = self.describe_settings();
        let log_active = if self.format.is_streaming() {
            false
        } else {
            crate::export_log::begin(&self.output, &header).is_some()
        };
        let start = std::time::Instant::now();
        let result = self.run_inner(interrupted, start);
        if log_active {
            crate::export_log::finish(&Self::describe_result(&result, start.elapsed()));
        }
        result
    }

    /// The actual stitching pipeline - see [`Self::run`]'s doc comment.
    /// Split out so `run` can wrap it with the export-log open/close
    /// while this stays the single early-return-heavy body it always
    /// was (every `?` in here now returns through `run`, which still
    /// closes the log with the right footer either way).
    fn run_inner(
        &mut self,
        interrupted: &AtomicBool,
        start: std::time::Instant,
    ) -> Result<StitchResult, StitchError> {
        // Load calibration. Taken by `mem::replace` rather than matched
        // on `self.calibration` directly - the `Memory` arm below moves
        // the boxed calibration out, which an owned `self` (the old
        // signature) allowed as a partial move but `&mut self` (needed
        // so `run` above can still read `self` afterwards, for nothing
        // in particular today but see the header/footer split) does not.
        let calibration_source = std::mem::replace(
            &mut self.calibration,
            CalibrationSource::File(PathBuf::new()),
        );
        let mut cal = match calibration_source {
            CalibrationSource::File(ref path) => {
                reco_core::calibration::Calibration::from_file(path)
                    .map_err(|e| StitchError::Calibration(format!("{e}")))?
            }
            CalibrationSource::Memory(cal) => *cal,
        };
        let effective_sync = self.sync_offset.unwrap_or(cal.sync_offset);
        if self.sync_offset.is_none() && cal.sync_offset != 0 {
            log::info!("Sync offset: {} frames (from calibration)", effective_sync);
        }

        // Initialize GPU
        let gpu = reco_core::gpu::GpuContext::new_blocking()?;
        let gpu_name = gpu.gpu_name().to_string();

        log::debug!("StitchJob::run: force_cpu_decode={}", self.force_cpu_decode);
        let mut source = if self.force_cpu_decode {
            log::info!("Force CPU decode: zero-copy disabled by --no-zero-copy");
            crate::SmartFileSource::open_cpu_only(&self.left, &self.right, effective_sync)?
        } else {
            crate::SmartFileSource::open(&self.left, &self.right, &gpu, effective_sync)?
        };
        let info = source.info();
        let (mut out_w, mut out_h) = self.resolution.unwrap_or((1920, 1080));
        // Full panorama: fit before the session exists, because a native
        // size decides the output dimensions. Same scene geometry as the
        // render pipeline builds (`StitchPipeline::new`).
        let full_panorama = match self.full_panorama {
            Some(opts) => {
                use reco_core::render::cylindrical::{CylindricalOutput, native_px_per_rad};
                let err = |e: reco_core::render::cylindrical::CylindricalFitError| {
                    StitchError::Other(format!("full panorama: {e}"))
                };
                let aspect = cal.lenses[0].width as f32 / cal.lenses[0].height.max(1) as f32;
                let scene = reco_core::render::scene::SceneGeometry::new(
                    &cal.topology,
                    &cal.framing,
                    aspect,
                );
                let frame = match self.full_panorama_native {
                    Some(max_width) => {
                        let ppr = native_px_per_rad(&cal, info.width).ok_or_else(|| {
                            StitchError::Other(
                                "full panorama: the setup needs two lenses for a native size"
                                    .to_string(),
                            )
                        })?;
                        let (frame, w, h) =
                            CylindricalOutput::fit_native(&cal, &scene, opts, ppr, max_width)
                                .map_err(err)?;
                        log::info!(
                            "Full panorama native size: {w}x{h} ({:.1} px/deg at the lens centre{})",
                            ppr * std::f32::consts::PI / 180.0,
                            max_width.map_or(String::new(), |m| format!(", capped at {m} wide")),
                        );
                        (out_w, out_h) = (w, h);
                        frame
                    }
                    None => {
                        CylindricalOutput::fit(&cal, &scene, opts, out_w, out_h).map_err(err)?
                    }
                };
                Some((
                    opts,
                    frame,
                    cal.framing.tilt as f32,
                    cal.framing.roll as f32,
                ))
            }
            None => None,
        };
        if self.resolution.is_none() && full_panorama.is_none() {
            log::info!("Output resolution not specified, defaulting to {out_w}x{out_h}");
        }
        let max_dim = gpu.device().limits().max_texture_dimension_2d;
        if out_w > max_dim || out_h > max_dim {
            return Err(StitchError::Other(format!(
                "output {out_w}x{out_h} is larger than this GPU's texture limit of {max_dim} px per side; use a smaller size"
            )));
        }
        if matches!(self.codec, Codec::H264) && (out_w > 4096 || out_h > 4096) {
            log::warn!(
                "output {out_w}x{out_h}: hardware H.264 encoders stop at 4096 px, so this export may fall back to a slow software encoder; use HEVC or AV1 for wide outputs"
            );
        }
        let decode_mode = source.decode_mode().to_string();

        // Determine input format from source capabilities
        let input_format = if source.is_gpu_resident() {
            reco_core::render::renderer::InputFormat::Nv12
        } else {
            reco_core::render::renderer::InputFormat::Yuv420p
        };

        // Build session. Render params live on the calibration; an explicit
        // job override replaces the saved value, otherwise it renders as-is.
        if let Some(blend) = self.blend_width {
            log::info!(
                "seam blend: overriding calibration value {} with {blend}",
                cal.topology.blend_width
            );
            cal.topology.blend_width = blend;
        } else {
            log::info!(
                "seam blend: using calibration value {}",
                cal.topology.blend_width
            );
        }
        cal.topology.blend_flip_direction = self.blend_flip_direction;
        cal.topology.multiband_blend_enabled = self.multiband_blend_enabled;
        cal.topology.seam_offset = self.seam_offset;
        cal.topology.color_match_enabled = self.color_match_enabled;
        if let Some(left) = self.color_gamma.0 {
            log::info!(
                "color gamma left: overriding calibration value {} with {left}",
                cal.topology.color_gamma_left
            );
            cal.topology.color_gamma_left = left;
        }
        if let Some(right) = self.color_gamma.1 {
            log::info!(
                "color gamma right: overriding calibration value {} with {right}",
                cal.topology.color_gamma_right
            );
            cal.topology.color_gamma_right = right;
        }
        let viewport = reco_core::render::viewport::ViewportConfig {
            width: out_w,
            height: out_h,
            ..Default::default()
        };
        let session_config = reco_core::session::types::SessionConfig {
            calibration: cal,
            viewport,
            input_width: info.width,
            input_height: info.height,
            output_format: reco_core::gpu::OutputFormat::Rgba8Unorm,
            input_format,
            left_rotation: source.left_rotation(),
            right_rotation: source.right_rotation(),
        };
        let mut session = reco_core::session::StitchSession::with_gpu(gpu, session_config)?;

        // show_seam_line is StitchPipeline-only runtime state (not part
        // of SessionConfig - see Topology's doc comment on why
        // render-affecting rig state lives on the calibration but this
        // debug overlay deliberately doesn't), so it's set directly on
        // the session's core once constructed, same as the GUI's live
        // preview does via `PreviewBridge::pipeline_mut()`. Goes through
        // `core_mut()` rather than `pipeline_mut()` - the latter panics
        // outright if the session ever runs on the CPU executor, which
        // would turn a purely cosmetic debug flag into a hard export
        // failure; `StitchCore::set_show_seam_line` no-ops on CPU instead.
        if self.show_seam_line {
            session.core_mut().set_show_seam_line(true);
        }
        // Same reasoning as show_seam_line above: debug-only runtime state.
        if let Some(view) = self.overlap_view {
            session.core_mut().set_overlap_view(view);
        }
        if let Some((opts, frame, rig_tilt, rig_roll)) = full_panorama {
            let (e_lo, e_hi) = frame.elevation_range_deg();
            tracing::info!(
                "Full panorama: {:?} frame {:.1} deg wide, elevation {e_lo:.1} to {e_hi:.1} deg (centre column), yaw {:.1} deg, tilt {:.1} deg down; the framed area alone needs a {:.2}:1 output, this output is {:.2}:1 ({opts:?})",
                frame.vertical,
                (2.0 * frame.half_span).to_degrees(),
                frame.yaw.to_degrees(),
                frame.pitch.to_degrees(),
                frame.natural_aspect,
                frame.aspect(),
            );
            session
                .core_mut()
                .set_cylindrical_output(Some(frame))
                .map_err(|e| StitchError::Other(format!("full panorama: {e}")))?;
            // Sidecar for players and analysis tools; streams have no
            // file to sit next to.
            if !self.format.is_streaming() {
                let path = Self::panorama_sidecar_path(&self.output);
                let meta = frame.metadata(out_w, out_h, &opts, rig_tilt, rig_roll);
                let json = serde_json::to_string_pretty(&meta)
                    .map_err(|e| StitchError::Other(format!("full panorama metadata: {e}")))?;
                std::fs::write(&path, json).map_err(|e| {
                    StitchError::Other(format!(
                        "full panorama metadata: cannot write {}: {e}",
                        path.display()
                    ))
                })?;
                log::info!("Full panorama metadata: {}", path.display());
            }
        }

        session.telemetry_mut().set_gpu_name(gpu_name.clone());
        session.telemetry_mut().set_decode_mode(decode_mode.clone());

        // Configure GPU bind groups if source is GPU-resident
        #[cfg(target_os = "linux")]
        if let Some(shared) = source.shared_texture_set() {
            session.setup_gpu_source(shared);
        }

        // Configure lookahead buffer if requested.
        if self.lookahead_secs > 0.0 {
            let fps = crate::adapters::FfmpegFileSource::frame_rate(self.left.first_path())
                .map(|(n, d)| if d != 0 { n as f64 / d as f64 } else { 30.0 })
                .unwrap_or(30.0);
            let frames = (self.lookahead_secs * fps).round() as usize;
            session.set_lookahead(frames);
            if self.lookahead_reduced_bit_depth {
                session.set_lookahead_bit_depth(reco_core::session::LookaheadBitDepth::Reduced8Bit);
                log::info!("Lookahead bit depth: Reduced8Bit (halved VRAM, 10-bit sources only)");
            }
        }

        for hook in self.session_hooks.drain(..) {
            hook(&mut session, &source);
        }

        // Start decode threads now that hooks (ORT/DML init) have completed.
        source.start_decoding();

        // Attach JSONL event sink if requested. The AI run-config (if
        // any) is emitted directly here, before the sink is handed to
        // the session, so it's always the first line - the render loop
        // (and its frame_start events) hasn't started yet at this point.
        // An extra in-process sink (`Self::event_sink`) shares the
        // session's single slot through a `TeeSink`.
        use reco_core::detect::pipeline_event::PipelineEventSink;
        let mut jsonl: Option<Box<dyn PipelineEventSink>> = None;
        if let Some(ref events_path) = self.events_path {
            match crate::jsonl_sink::JsonlSink::create(events_path) {
                Ok(mut sink) => {
                    log::info!("Pipeline events -> {}", events_path.display());
                    if let Some(config) = self.ai_run_config.take() {
                        use reco_core::detect::pipeline_event::PipelineEvent;
                        let model_path = self.ai_run_model_path.take().unwrap_or_default();
                        sink.emit(PipelineEvent::RunConfig { model_path, config });
                    }
                    jsonl = Some(Box::new(sink));
                }
                Err(e) => {
                    log::warn!("Failed to open events file {}: {e}", events_path.display());
                }
            }
        }
        let sink = match (jsonl, self.event_sink.take()) {
            (Some(first), Some(second)) => Some(Box::new(
                reco_core::detect::pipeline_event::TeeSink::new(first, second),
            ) as Box<dyn PipelineEventSink>),
            (first, second) => first.or(second),
        };
        if let Some(sink) = sink {
            session.set_event_sink(sink);
        }

        // All inputs must share one frame rate: the session clock, trim
        // math, and encoder run on the first input's rate, so a mismatched
        // camera silently drifts out of sync over a match (upstream #315).
        // 0.5 fps tolerance absorbs probe rounding (30000/1001 vs 30/1)
        // without letting 25-vs-30 or 30-vs-60 setups through.
        if info.fps > 0.0
            && let Ok((n, d)) =
                crate::adapters::FfmpegFileSource::frame_rate(self.right.first_path())
            && d != 0
        {
            let right_fps = n as f64 / d as f64;
            if (right_fps - info.fps).abs() > 0.5 {
                return Err(StitchError::Other(format!(
                    "frame rate mismatch: right input is {right_fps:.2} fps but the left \
                     input is {:.2} fps; record all cameras at the same frame rate (mixed \
                     rates are not supported yet)",
                    info.fps,
                )));
            }
        }

        // Create encoder with optional audio passthrough.
        let fps_rational = info.fps_rational.unwrap_or_else(|| {
            log::warn!("FPS not available from source metadata, defaulting to 30fps");
            (30, 1)
        });
        let quality = match &self.bitrate {
            Bitrate::Quality(q) => crate::ffmpeg::encoder::Quality::from(*q),
            Bitrate::Crf(_) => crate::ffmpeg::encoder::Quality::Balanced,
        };
        let fps = if info.fps > 0.0 {
            info.fps as f64
        } else {
            30.0
        };
        let start_secs = self
            .start_time
            .filter(|secs| secs.is_finite() && *secs > 0.0)
            .unwrap_or(0.0);

        // Resolve audio source paths from AudioMode. All chained segments are
        // included so passthrough spans the whole recording, not just file 1.
        let audio_source = match &self.audio {
            AudioMode::CopyFrom(0) => Some(self.left.all_paths()),
            AudioMode::CopyFrom(1) => Some(self.right.all_paths()),
            AudioMode::CopyFrom(n) => {
                log::warn!("AudioMode::CopyFrom({n}) - only 0 (left) and 1 (right) are valid");
                None
            }
            AudioMode::Disabled => None,
        };

        // The audio track comes from a single camera's file, so if that
        // camera is the one sync_offset skipped frames from (see
        // audio_sync_skip_frames' doc comment), its audio needs the same
        // skip converted to seconds - otherwise sound and picture start
        // out of alignment by the sync correction itself.
        let audio_sync_skip = audio_sync_skip_frames(&self.audio, effective_sync);
        let audio_start_time = start_secs + audio_sync_skip as f64 / fps;
        if audio_sync_skip > 0 {
            log::info!(
                "Audio sync: skipping {audio_sync_skip} frames ({:.3}s) from the selected audio source",
                audio_sync_skip as f64 / fps,
            );
        }

        // Resolve cut ranges into the keep-windows they imply. Validated
        // and sorted first so overlapping/invalid input fails loudly
        // instead of producing a silently-wrong export. See
        // `cut_range`'s module doc for the current decode-path scope.
        // Computed before the encoder (below) so its audio passthrough
        // can be given the same windows, shifted onto the audio file's
        // own clock - see `audio_cut_windows` just below.
        let sorted_cuts = crate::cut_range::validate_cut_ranges(self.cut_ranges.clone())
            .map_err(|e| StitchError::Other(format!("cut_ranges: {e}")))?;
        if !sorted_cuts.is_empty()
            && !matches!(decode_mode.as_str(), "CPU upload" | "D3D11VA zero-copy")
        {
            return Err(StitchError::Other(format!(
                "cut_ranges are only supported on the CPU or D3D11VA (Windows) decode paths \
                 today; this source is using \"{decode_mode}\" - see reco_io::cut_range's \
                 module doc"
            )));
        }
        let keep_windows = crate::cut_range::keep_windows(start_secs, self.end_time, &sorted_cuts);
        if !sorted_cuts.is_empty() {
            let summary: Vec<String> = keep_windows
                .iter()
                .map(|(s, e)| match e {
                    Some(e) => format!("{s:.2}-{e:.2}s"),
                    None => format!("{s:.2}s-end"),
                })
                .collect();
            log::info!(
                "Cut ranges: {} excluded, {} keep window(s): {}",
                sorted_cuts.len(),
                keep_windows.len(),
                summary.join(", "),
            );
        }

        // Audio comes from a specific camera's file, which - same as
        // `audio_start_time` above - may be offset from the video
        // session's own timeline by the sync-offset correction. Shift
        // every window by that same fixed amount so a cut range lands
        // on the correct real position in the audio file, not the
        // video session's nominal timeline.
        let audio_offset_secs = audio_sync_skip as f64 / fps;
        let audio_cut_windows: Vec<(f64, Option<f64>)> = keep_windows
            .iter()
            .map(|(s, e)| (s + audio_offset_secs, e.map(|e| e + audio_offset_secs)))
            .collect();

        // Audio counterpart of the "PAUZE" video overlay's hold - see
        // `cut_range::pause_overlay_hold_seconds`'s doc comment for why
        // this is computed independently, here, rather than reusing the
        // later frame-based schedule.
        let pause_overlay_hold_secs = self
            .pause_overlay
            .map(|(_, hold_secs)| {
                crate::cut_range::pause_overlay_hold_seconds(&keep_windows, hold_secs)
            })
            .unwrap_or_default();

        let enc_config = crate::ffmpeg::encoder::EncoderConfig {
            encoder_name: self.encoder_name.clone(),
            codec: self.codec.into(),
            quality_preset: quality,
            quality: self.quality_value,
            preset: self.preset.clone(),
            max_bitrate_mbps: self.max_bitrate_mbps,
            audio_source,
            audio_start_time,
            audio_cut_windows,
            pause_overlay_hold_secs,
            container: self.format.into(),
            faststart: self.faststart,
            // 2 seconds' worth of frames: the de-facto standard keyframe
            // interval for VOD/streaming platforms (HLS/DASH segment
            // boundaries, adaptive-bitrate quality switches, and - the
            // motivating case - YouTube's own transcode pipeline, which
            // works from keyframe-aligned segments). Left unset, NVENC's
            // own default is 250 frames (~8.3s at 30fps - confirmed via
            // `ffprobe -skip_frame nokey` on a real export), a long GOP
            // that forces the encoder to predict from an increasingly
            // stale reference for many seconds under this app's
            // constantly-panning camera, and gives a downstream
            // transcoder coarser, less frequent points to re-segment or
            // switch quality at. A short reference-implementation
            // export from a competitor product measured exactly 2.0s
            // (60 frames @ 30fps) - this matches that.
            gop_size: Some((fps * 2.0).round() as u32),
            stream_url: None,
            metadata_comment: self.metadata_comment.clone(),
            finalize_progress: self.on_finalize_progress.clone(),
        };
        let encoder = crate::adapters::FfmpegFileEncoder::new(
            &self.output,
            out_w,
            out_h,
            (fps_rational.0, fps_rational.1),
            &enc_config,
        )?;
        let enc_name = encoder.encoder_name().to_string();
        session.telemetry_mut().set_encoder_name(enc_name.clone());
        session.set_encoder(Box::new(encoder), 2);

        #[cfg(feature = "stacked-output")]
        if let Some(ref mut cfg) = self.replay_recording
            && cfg.encoder_config.inner.encoder_name.is_none()
        {
            cfg.encoder_config.inner.encoder_name =
                crate::ffmpeg::encoder::VideoEncoder::replay_encoder_name(&enc_name)
                    .map(String::from);
        }

        // Resolve processing window (start_time / end_time / max_frames / cut_ranges).
        //
        // The initial seek target is the first KEPT window's own start,
        // not `start_secs` directly - they differ whenever a cut range
        // starts at or before `start_secs` (a "leading" cut, e.g.
        // trimming dead time before kickoff): `keep_windows` then
        // absorbs `[start_secs, cut.end_secs)` entirely and its first
        // window starts at the cut's end, not at `start_secs`. Using
        // `start_secs` here unconditionally (as this did before) skips
        // too few frames, so the export incorrectly starts by including
        // the supposedly-excluded leading range and then cuts off that
        // much too early at the other end (since window_limits[0] is
        // sized for the CORRECT window duration, decoded from the WRONG
        // start position). `run_windows` below relies on this being
        // right - it only seeks explicitly for i > 0, on the assumption
        // window 0's start was already reached here.
        let first_window_start = keep_windows.first().map_or(start_secs, |(s, _)| *s);
        let skip_frames = (first_window_start * fps).round() as u64;

        if let Some(end) = self.end_time {
            let end_frames = ((end - start_secs) * fps).round() as i64;
            if end_frames <= 0 {
                return Err(StitchError::Other(format!(
                    "end_time ({end:.2}s) must be greater than start_time ({start_secs:.2}s)"
                )));
            }
        }

        use reco_core::source::FrameSource as _;
        if let Some(total) = source.total_frames()
            && skip_frames >= total
        {
            return Err(StitchError::Other(format!(
                "processing window start ({first_window_start:.2}s = frame {skip_frames}) \
                 is past the end of the source ({total} frames)"
            )));
        }

        // Skip frames to reach the first window's start position.
        if skip_frames > 0 {
            log::info!(
                "skipping {skip_frames} frames (first kept window starts at \
                 {first_window_start:.2}s)"
            );
            let skipped = source.skip_frames(skip_frames)?;
            if skipped < skip_frames {
                log::warn!("source ended during skip at frame {skipped}/{skip_frames}");
            }
        }

        // Per-window cumulative frame counts, capped by the overall
        // max_frames budget (matches the pre-cut-ranges behavior when
        // there's exactly one window: `keep_windows` degenerates to
        // `[(start_secs, end_time)]` when `cut_ranges` is empty). See
        // `cut_range::window_limits`'s doc comment for why this is a
        // shared function rather than inline here.
        let overall_cap = self.max_frames.unwrap_or(u64::MAX);
        let mut window_limits =
            crate::cut_range::window_limits(&keep_windows, fps, self.max_frames);
        // Overlay compositing: the "PAUZE" cut-range transition when
        // `pause_overlay` is configured, plus any externally-
        // registered layers (e.g. reco-gui's scoreboard, via
        // `Self::overlay_layer`) - collected into `layers` and
        // attached together below via `LayeredOverlaySource` when
        // there's more than one, since the session only has a single
        // overlay slot (calling `set_overlay_source` twice would just
        // have the second call silently replace the first). The PAUZE
        // transition's two layers (see
        // `render::pause_overlay::build_layers`'s doc comment for why
        // it's two, not one) always go in FIRST (bottom, full-frame)
        // regardless of the order `Self::pause_overlay`/
        // `Self::overlay_layer` were called on the builder -
        // `overlay_layers` always ends up drawn on top of both, e.g.
        // so a scoreboard's score/clock stays legible through a paused
        // transition instead of dimming along with the real video
        // underneath it.
        //
        // Building the PAUZE layers also extends `window_limits` in
        // place (see `cut_range::extend_for_pause_overlay`'s doc for
        // why the hold portion needs real, just visually-hidden,
        // extra frames).
        let mut layers: Vec<(
            Box<dyn reco_core::render::overlay::OverlayFrameSource>,
            reco_core::render::overlay::OverlayPlacement,
        )> = Vec::new();
        if let Some((fade_secs, hold_secs)) = self.pause_overlay {
            let overlay_cfg = reco_core::render::pause_overlay::PauseOverlayConfig::new(
                fade_secs,
                hold_secs,
                self.pause_overlay_caption.clone(),
            )
            .map_err(|e| StitchError::Other(format!("pause_overlay: {e}")))?;
            let schedule = crate::cut_range::extend_for_pause_overlay(
                &keep_windows,
                &mut window_limits,
                fps,
                overall_cap,
                &overlay_cfg,
            );
            if !schedule.is_empty() {
                // Attached to the session's dedicated transition slot
                // rather than pushed onto `layers`: the card is uploaded
                // to the GPU once and each frame only rewrites an
                // opacity uniform, so the fade costs no per-frame CPU
                // work. As a layer it would instead force every frame of
                // every fade through a full-resolution CPU composite plus
                // a ~14.7MB upload at 2K - measured at ~9fps against a
                // 30fps baseline.
                //
                // It also keeps `layers` holding only genuine content
                // overlays, so a lone scoreboard stays on the direct
                // single-source path below and never goes near
                // `LayeredOverlaySource`.
                session
                    .set_overlay_transition(Box::new(
                        reco_core::render::pause_overlay::build_transition(
                            schedule,
                            &overlay_cfg,
                            (out_w, out_h),
                        ),
                    ))
                    .map_err(|e| StitchError::Other(format!("pause_overlay: {e}")))?;
            }
        }
        layers.extend(std::mem::take(&mut self.overlay_layers));
        match layers.len() {
            0 => {}
            1 => {
                let (source, placement) = layers.into_iter().next().expect("len checked above");
                session.set_overlay_placement(placement);
                session.set_overlay_source(source);
            }
            _ => {
                session
                    .set_overlay_placement(reco_core::render::overlay::OverlayPlacement::default());
                session.set_overlay_source(Box::new(
                    reco_core::render::overlay_layers::LayeredOverlaySource::new(
                        layers,
                        (out_w, out_h),
                    ),
                ));
            }
        }

        let frame_limit = *window_limits.last().unwrap_or(&0);
        log::info!(
            "frame limit: {frame_limit}{}",
            if self.max_frames.is_some() {
                " (max_frames applied)"
            } else if self.end_time.is_some() || !sorted_cuts.is_empty() {
                " (from end_time/cut_ranges)"
            } else {
                ""
            }
        );

        // Optional replay recording: wrap the source with a
        // decorator that writes pre-stitch frames to a stacked-video
        // file alongside the main encode. Replay starts from this
        // point so the recording aligns with the exported window
        // (frames skipped via `start_frame` are already past).
        //
        // Two arms so the replay branch can take ownership of
        // `source` via `Box::new`, while the non-replay arm keeps
        // the borrowed `&mut source` already set up.
        #[cfg(feature = "stacked-output")]
        let replay_cfg = self.replay_recording.take();
        #[cfg(not(feature = "stacked-output"))]
        let replay_cfg: Option<()> = None;

        let frame_count;
        // Taken once and reused across every `session.run()` call below
        // (one per keep-window when `cut_ranges` is non-empty) - see
        // `StitchSession::run`'s doc comment on why `on_progress` is now
        // a reference instead of an owned value consumed on first use.
        let mut on_progress = self.on_progress.take();
        // Tracks a CPU-path replay decorator when that arm is
        // chosen; the finalizer below calls `finish()` after the
        // run. GPU path finalizes via
        // `session.clear_stacked_gpu_recorder()` below.
        #[cfg(feature = "stacked-output")]
        let mut replay_src: Option<crate::stacked_video::replay::ReplayRecordingSource> = None;

        #[cfg(feature = "stacked-output")]
        if let Some(cfg) = replay_cfg {
            // Pack-path selection. GPU-resident sources (NVDEC
            // zero-copy, future Metal / Jetson ISP) send frames
            // through `submit_render_output`; the session's
            // zero-copy driver now taps the pack shader directly
            // against those shared textures (post-#270 wiring in
            // reco-core). CPU-resident sources continue through
            // the `ReplayRecordingSource` decorator: uploading
            // just-to-pack would lose to a straight CPU memcpy.
            //
            // Both arms log the decision explicitly so the pack
            // path is never a silent choice.
            if source.is_gpu_resident() {
                // Resolve the output tile size. `scale` is the
                // per-tile dims after downscale; the layout stays
                // sized by the source tile dims (layout.capacity
                // is N, atlas h = output.height * rows).
                let (out_w, out_h) = cfg.scale.unwrap_or((info.width, info.height));
                let layout = reco_core::gpu::yuv_stack_packer::StackGridLayout::vstack(
                    out_w, out_h, 2,
                )
                .ok_or_else(|| {
                    StitchError::Other(format!(
                        "GPU stacked replay: replay tile dims {out_w}x{out_h} are not YUV420P-aligned \
                         (width must be divisible by 4, height must be even). Source: {}x{}",
                        info.width, info.height,
                    ))
                })?;
                let output_size = if cfg.scale.is_some() {
                    reco_core::gpu::yuv_stack_packer::OutputTileSize::scaled(out_w, out_h)
                } else {
                    reco_core::gpu::yuv_stack_packer::OutputTileSize::unscaled(out_w, out_h)
                };
                session
                    .enable_gpu_stacked_replay(layout, output_size)
                    .map_err(|e| StitchError::Other(format!("enable GPU stacked replay: {e}")))?;
                let (atlas_w, atlas_h) = session.stacked_atlas_dims().ok_or_else(|| {
                    StitchError::Other(
                        "stacked_atlas_dims returned None right after enable; internal bug".into(),
                    )
                })?;
                let recorder = crate::stacked_video::replay::session_gpu_recorder(
                    &cfg.path,
                    *cfg.encoder_config,
                    atlas_w,
                    atlas_h,
                )
                .map_err(|e| StitchError::Other(format!("open GPU replay recorder: {e}")))?;
                session.set_stacked_gpu_recorder(recorder);
                let scale_note = if cfg.scale.is_some() {
                    format!(
                        " [A19 downscale: source {}x{} -> tile {}x{}]",
                        info.width, info.height, out_w, out_h
                    )
                } else {
                    String::new()
                };
                log::info!(
                    "reco-io: replay pack path = GPU (source GPU-resident; tile {}x{}, N=2, atlas {}x{}){} -> {}",
                    out_w,
                    out_h,
                    atlas_w,
                    atlas_h,
                    scale_note,
                    cfg.path.display(),
                );
                frame_count = Self::run_windows(
                    &mut session,
                    &mut source,
                    fps,
                    &keep_windows,
                    &window_limits,
                    interrupted,
                    &mut on_progress,
                )?;
            } else {
                if cfg.scale.is_some() {
                    log::warn!(
                        "reco-io: --replay-scale requested on a CPU-resident source, but the \
                         CPU ReplayRecordingSource decorator doesn't support downscale today. \
                         Recording at source dims {}x{} instead. Use a GPU-resident source \
                         (zero-copy NVDEC) or disable --replay-scale.",
                        info.width,
                        info.height,
                    );
                }
                log::info!(
                    "reco-io: replay pack path = CPU (source CPU-resident; ReplayRecordingSource decorator, tile {}x{}, N=2) -> {}",
                    info.width,
                    info.height,
                    cfg.path.display(),
                );
                let inner: Box<dyn FrameSource> = Box::new(source);
                let mut replay = crate::stacked_video::replay::ReplayRecordingSource::wrap(
                    inner,
                    &cfg.path,
                    *cfg.encoder_config,
                )
                .map_err(|e| StitchError::Other(format!("replay recording open: {e}")))?;
                frame_count = Self::run_windows(
                    &mut session,
                    &mut replay,
                    fps,
                    &keep_windows,
                    &window_limits,
                    interrupted,
                    &mut on_progress,
                )?;
                replay_src = Some(replay);
            }
        } else {
            frame_count = Self::run_windows(
                &mut session,
                &mut source,
                fps,
                &keep_windows,
                &window_limits,
                interrupted,
                &mut on_progress,
            )?;
        }
        #[cfg(not(feature = "stacked-output"))]
        {
            // Without the stacked-output feature, replay recording
            // is unavailable and `replay_cfg` is always None.
            let _ = replay_cfg;
            frame_count = Self::run_windows(
                &mut session,
                &mut source,
                fps,
                &keep_windows,
                &window_limits,
                interrupted,
                &mut on_progress,
            )?;
        }

        if let Some(cb) = self.on_finalizing.take() {
            cb();
        }

        // GPU-path finalize: drop the atlas recorder (its `finish`
        // closes the encoder file) before `session.finish()` so
        // the replay file lands before the main encoder's trailer.
        // No-op when the GPU path wasn't selected.
        #[cfg(feature = "stacked-output")]
        session.clear_stacked_gpu_recorder();
        let telemetry_snap = session.telemetry_snapshot();
        session.finish()?;

        #[cfg(feature = "stacked-output")]
        if let Some(mut replay) = replay_src.take()
            && let Err(e) = replay.finish()
        {
            log::warn!("replay recording finalize failed ({e}); stitch output still valid");
        }

        // Post-run sanity check: re-open the output file and verify it
        // actually contains a video stream. Catches silent encoder
        // failures where ffmpeg accepts every frame but produces a file
        // with only audio (e.g. AV1/NVENC on hardware that doesn't
        // support it). Without this check, the user thinks their export
        // succeeded because StitchResult came back Ok; they only find
        // out when they open the file in a player.
        //
        // Skipped when the caller asked for 0 frames (max_frames=0 or
        // duration=0 short-circuit) because an empty output is the
        // requested outcome.
        if frame_count > 0 {
            let output_path = self.output.clone();
            match crate::ffmpeg::decoder::VideoDecoder::open(&output_path) {
                Ok(d) => {
                    let dur = d.duration_secs().unwrap_or(0.0);
                    if d.width() == 0 || d.height() == 0 || dur <= 0.0 {
                        return Err(StitchError::EmptyOutput {
                            path: output_path.display().to_string(),
                        });
                    }
                }
                Err(e) => {
                    log::warn!(
                        "post-run probe of {} failed ({e}); cannot verify video stream, trusting encoder",
                        output_path.display()
                    );
                }
            }
        }

        Ok(StitchResult {
            frames_processed: frame_count,
            elapsed: start.elapsed(),
            gpu_name,
            encoder_name: enc_name,
            decode_mode,
            telemetry: Some(telemetry_snap),
        })
    }

    /// Human-readable "settings used" header for the export log (see
    /// [`Self::run`]). Built from the builder's own fields *before*
    /// `run_inner` resolves anything against the calibration - e.g. this
    /// says whether the seam blend width was overridden or left to the
    /// calibration, not the resulting number, because the resulting
    /// number (and every other resolved/effective value) already gets
    /// logged as an ordinary `log::info!` inside `run_inner` and shows
    /// up in the timeline section that follows this header, once the
    /// export log is open. Duplicating that math here would just be a
    /// second place for the two to drift apart.
    fn describe_settings(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();

        let _ = writeln!(out, "=== Reco export log ===");
        let _ = writeln!(out, "Started:      {}", export_log::format_utc_now());
        let _ = writeln!(out, "Output file:  {}", self.output.display());
        let _ = writeln!(out, "Left input:   {}", describe_input(&self.left));
        let _ = writeln!(out, "Right input:  {}", describe_input(&self.right));
        let _ = writeln!(
            out,
            "Calibration:  {}",
            match &self.calibration {
                CalibrationSource::File(path) => path.display().to_string(),
                CalibrationSource::Memory(_) => "in-memory (no file)".to_string(),
            }
        );
        let _ = writeln!(
            out,
            "Sync offset:  {}",
            match self.sync_offset {
                Some(f) => format!("{f} frames (explicit override)"),
                None => "not set (uses the calibration's saved value)".to_string(),
            }
        );
        let _ = writeln!(out, "\nRequested settings follow; resolved values plus any");
        let _ = writeln!(
            out,
            "warnings/errors from the run itself are in the timeline below."
        );

        let _ = writeln!(out, "\n--- Output ---");
        let _ = writeln!(
            out,
            "Resolution:       {}",
            match self.resolution {
                Some((w, h)) => format!("{w}x{h}"),
                None => "not set (defaults to 1920x1080)".to_string(),
            }
        );
        let _ = writeln!(out, "Codec:            {}", self.codec);
        let _ = writeln!(
            out,
            "Bitrate/quality:  {}",
            match &self.bitrate {
                Bitrate::Crf(v) => format!("CRF {v}"),
                Bitrate::Quality(q) => format!("quality preset: {q}"),
            }
        );
        let _ = writeln!(
            out,
            "Quality override: {}",
            describe_opt(&self.quality_value)
        );
        let _ = writeln!(out, "Encoder preset:   {}", describe_opt(&self.preset));
        let _ = writeln!(
            out,
            "Max bitrate:      {}",
            self.max_bitrate_mbps
                .map(|v| format!("{v} Mbps (override)"))
                .unwrap_or_else(|| "not set (uses the quality preset's ceiling)".to_string())
        );
        let _ = writeln!(
            out,
            "Encoder override: {}",
            describe_opt(&self.encoder_name)
        );
        let _ = writeln!(
            out,
            "Fast start:       {}",
            if self.faststart {
                "on (index moved to the front at close)"
            } else {
                "off"
            }
        );
        let _ = writeln!(out, "\n--- Processing window ---");
        let _ = writeln!(
            out,
            "Start time:    {}",
            self.start_time
                .map_or("from the beginning".to_string(), |s| format!("{s}s"))
        );
        let _ = writeln!(
            out,
            "End time:      {}",
            self.end_time
                .map_or("to the end".to_string(), |s| format!("{s}s"))
        );
        let _ = writeln!(
            out,
            "Cut ranges:    {}",
            if self.cut_ranges.is_empty() {
                "none".to_string()
            } else {
                self.cut_ranges
                    .iter()
                    .map(|r| format!("{:.1}-{:.1}s", r.start_secs, r.end_secs))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        );
        let _ = writeln!(
            out,
            "Pause overlay: {}",
            match self.pause_overlay {
                Some((fade, hold)) if self.pause_overlay_caption.is_empty() => {
                    format!("dip to black (no caption), fade {fade}s, hold {hold}s")
                }
                Some((fade, hold)) => format!(
                    "{} card, fade {fade}s, hold {hold}s",
                    self.pause_overlay_caption
                ),
                None => "disabled".to_string(),
            }
        );

        let _ = writeln!(
            out,
            "Max frames:    {}",
            self.max_frames
                .map_or("unlimited".to_string(), |n| n.to_string())
        );
        let _ = writeln!(out, "\n--- Recording extras ---");
        #[cfg(feature = "stacked-output")]
        let _ = writeln!(
            out,
            "Replay recording: {}",
            self.replay_recording
                .as_ref()
                .map_or("disabled".to_string(), |c| c.path.display().to_string())
        );
        #[cfg(not(feature = "stacked-output"))]
        let _ = writeln!(
            out,
            "Replay recording: disabled (not built with stacked-output)"
        );
        let _ = writeln!(
            out,
            "Pipeline events JSONL: {}",
            describe_path_opt(&self.events_path)
        );
        let _ = writeln!(out, "\n--- AI tracking / autocam ---");
        out.push_str(&self.describe_autocam_snapshot());
        let _ = writeln!(
            out,
            "Lookahead buffer: {}",
            if self.lookahead_secs > 0.0 {
                format!(
                    "{:.1}s{}",
                    self.lookahead_secs,
                    if self.lookahead_reduced_bit_depth {
                        " (reduced to 8-bit)"
                    } else {
                        ""
                    }
                )
            } else {
                "disabled".to_string()
            }
        );

        let _ = writeln!(out, "\n--- Not in the Export dialog ---");
        let _ = writeln!(out, "Container format: {:?}", self.format);
        let _ = writeln!(
            out,
            "Audio:            {}",
            match &self.audio {
                AudioMode::CopyFrom(0) => "copied from left input".to_string(),
                AudioMode::CopyFrom(1) => "copied from right input".to_string(),
                AudioMode::CopyFrom(n) => format!("copied from input {n} (invalid: only 0/1)"),
                AudioMode::Disabled => "disabled".to_string(),
            }
        );

        let _ = writeln!(out, "Force CPU decode: {}", self.force_cpu_decode);

        let _ = writeln!(
            out,
            "Seam blend width:     {}",
            match self.blend_width {
                Some(v) => format!("{v} (override)"),
                None => "not set (uses calibration value)".to_string(),
            }
        );
        let _ = writeln!(out, "Blend flip direction: {}", self.blend_flip_direction);
        let _ = writeln!(
            out,
            "Multiband blend:      {}",
            self.multiband_blend_enabled
        );
        let _ = writeln!(out, "Seam offset:          {}", self.seam_offset);
        let _ = writeln!(out, "Color match enabled:  {}", self.color_match_enabled);
        let _ = writeln!(
            out,
            "Color gamma left:     {}",
            match self.color_gamma.0 {
                Some(v) => format!("{v} (override)"),
                None => "not set (uses calibration value)".to_string(),
            }
        );
        let _ = writeln!(
            out,
            "Color gamma right:    {}",
            match self.color_gamma.1 {
                Some(v) => format!("{v} (override)"),
                None => "not set (uses calibration value)".to_string(),
            }
        );
        let _ = writeln!(out, "Show seam line (debug): {}", self.show_seam_line);
        let _ = writeln!(out, "Overlap view (debug): {:?}", self.overlap_view);
        let _ = writeln!(
            out,
            "Full panorama:        {}",
            match self.full_panorama {
                Some(o) => format!(
                    "on ({o:?}, size: {})",
                    match self.full_panorama_native {
                        Some(Some(m)) => format!("native, max width {m}"),
                        Some(None) => "native".to_string(),
                        None => "from resolution".to_string(),
                    }
                ),
                None => "off".to_string(),
            }
        );

        let _ = writeln!(
            out,
            "In-process event sink: {}",
            if self.event_sink.is_some() {
                "attached"
            } else {
                "none"
            }
        );
        let _ = writeln!(
            out,
            "Overlay layers registered: {}",
            self.overlay_layers.len()
        );
        if let Some(comment) = &self.metadata_comment {
            let _ = writeln!(
                out,
                "\nRun-settings snapshot (raw JSON, as embedded in the output file's metadata):"
            );
            let _ = writeln!(out, "{comment}");
        }

        let _ = writeln!(out, "\n=== Timeline ===");
        out
    }

    /// Pretty-prints the `autocam` object from [`Self::metadata_comment`]
    /// (the one JSON snapshot both reco-cli and reco-gui already build
    /// with the resolved AI/panner knobs - see their `run_stitch`/
    /// `run_export`). This is the only place that carries those knobs at
    /// all: [`Self::ai_run_config`] is only ever set when [`Self::events`]
    /// is also used, so it can't be relied on here.
    ///
    /// Known knobs are printed with the GUI's Export dialog label, in the
    /// dialog's order and with its rounding and unit (see
    /// [`AUTOCAM_LOG_FIELDS`]), followed by the JSON key in brackets so
    /// the line can still be found in the raw snapshot. Keys not in the
    /// table follow as plain `key: value` lines.
    fn describe_autocam_snapshot(&self) -> String {
        let Some(raw) = &self.metadata_comment else {
            return "  (no run-settings snapshot was attached to this export)\n".to_string();
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(raw) else {
            return "  (run-settings snapshot could not be parsed as JSON)\n".to_string();
        };
        let Some(autocam) = value
            .pointer("/reco_export/autocam")
            .and_then(|v| v.as_object())
        else {
            return "  (no autocam block in the run-settings snapshot)\n".to_string();
        };
        describe_autocam_object(autocam)
    }

    /// Result/error footer appended to the export log once [`Self::run`]
    /// returns.
    fn describe_result(result: &Result<StitchResult, StitchError>, elapsed: Duration) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let _ = writeln!(out, "\n=== Export finished ===");
        let _ = writeln!(out, "Finished: {}", export_log::format_utc_now());
        match result {
            Ok(r) => {
                let _ = writeln!(out, "Result: SUCCESS");
                let _ = writeln!(out, "Frames processed: {}", r.frames_processed);
                let _ = writeln!(out, "Elapsed: {}", export_log::format_duration(r.elapsed));
                let _ = writeln!(out, "Average speed: {:.2} fps", r.fps());
                let _ = writeln!(out, "GPU: {}", r.gpu_name);
                let _ = writeln!(out, "Encoder: {}", r.encoder_name);
                let _ = writeln!(out, "Decode mode: {}", r.decode_mode);
            }
            Err(e) => {
                let _ = writeln!(out, "Result: FAILED");
                let _ = writeln!(
                    out,
                    "Elapsed before failure: {}",
                    export_log::format_duration(elapsed)
                );
                let _ = writeln!(out, "Error: {e}");
            }
        }
        out
    }

    /// Run the session across each keep-window in turn, seeking past
    /// excluded cut ranges between windows and resetting autocam
    /// momentum state at each boundary (see `crate::cut_range`'s module
    /// doc for why the reset is needed). Degenerates to a single
    /// `session.run()` call - byte-for-byte the old behavior - when
    /// `cut_ranges` is empty, since [`crate::cut_range::keep_windows`]
    /// then returns exactly one window.
    ///
    /// `window_limits[i]` is the CUMULATIVE frame count the session
    /// should have processed by the time window `i` finishes -
    /// `StitchSession::frame_count` already accumulates across `run()`
    /// calls (never reset between them), so passing it straight
    /// through as each call's `frame_limit` is correct with no extra
    /// bookkeeping here. May be shorter than `keep_windows` when the
    /// overall `max_frames` cap is exhausted before the last window.
    fn run_windows(
        session: &mut StitchSession,
        source: &mut dyn FrameSource,
        fps: f64,
        keep_windows: &[(f64, Option<f64>)],
        window_limits: &[u64],
        interrupted: &AtomicBool,
        on_progress: &mut Option<ProgressCallback>,
    ) -> Result<u64, StitchError> {
        let mut frame_count = 0u64;
        for (i, (win_start, _win_end)) in keep_windows.iter().enumerate() {
            let Some(&limit) = window_limits.get(i) else {
                break; // truncated by the max_frames cap
            };
            if limit <= frame_count {
                break; // max_frames budget already exhausted
            }
            if i > 0 {
                // Window 0's start position was already reached by the
                // ordinary start_time skip above this function's call
                // site; only later windows need an in-run seek.
                let target_frame = (win_start * fps).round() as u64;
                log::info!(
                    "Cut range: seeking to {win_start:.2}s (frame {target_frame}) for the next keep window"
                );
                let seeked = source.skip_frames(target_frame)?;
                if seeked < target_frame {
                    log::warn!(
                        "source ended while seeking past a cut range (frame {seeked}/{target_frame})"
                    );
                    break;
                }
                session.core_mut().reset_autocam_state();
            }
            frame_count = session.run(source, limit, interrupted, on_progress)?;
            if frame_count < limit {
                // Source exhausted or interrupted mid-window; later
                // windows would only fail the same way.
                break;
            }
        }
        Ok(frame_count)
    }
}

/// How one autocam snapshot key is shown in the export log: the GUI's
/// Export dialog label, decimals and unit suffix (`None` decimals = print
/// the value as-is: text, booleans, integers).
struct AutocamLogField {
    key: &'static str,
    label: &'static str,
    decimals: Option<usize>,
    unit: &'static str,
}

const fn field(
    key: &'static str,
    label: &'static str,
    decimals: Option<usize>,
    unit: &'static str,
) -> AutocamLogField {
    AutocamLogField {
        key,
        label,
        decimals,
        unit,
    }
}

/// The autocam knobs in the order, and with the labels, rounding and units,
/// of reco-gui's Export dialog (AI Tracking section, then Advanced panner),
/// so a log line can be found on screen and the other way round. Keep in
/// step with `crates/reco-gui/ui/main.slint`.
const AUTOCAM_LOG_FIELDS: &[AutocamLogField] = &[
    field("enabled", "AI Tracking: Enable", None, ""),
    field("model_path", "Model", None, ""),
    field("tracking_mode", "Tracking mode", None, ""),
    field("detection_interval", "Detect every N frames", None, ""),
    field("player_anchor_rad", "Ball anchor range", Some(2), " rad"),
    field("ball_coast_secs", "Ball coast time", Some(2), " s"),
    field("ball_hold_secs", "Ball hold time", Some(1), " s"),
    field("ball_max_speed", "Ball max speed", Some(2), " rad/frame"),
    field("max_player_pitch", "Player height limit", Some(2), " rad"),
    field("ball_max_pitch", "Ball height limit", Some(2), " rad"),
    field("ball_jump_confidence", "Ball jump confidence", Some(2), ""),
    field(
        "ball_acquire_max_dist_from_cluster",
        "Ball acquire range",
        Some(2),
        " rad",
    ),
    field(
        "ball_acquire_established_frames",
        "Ball acquire arm delay",
        None,
        " frames",
    ),
    field("confidence_threshold", "Detection confidence", Some(2), ""),
    field(
        "ai_contrast_boost",
        "AI contrast boost strength (0 = off)",
        Some(1),
        "",
    ),
    field("preset", "Style preset", None, ""),
    field("framing", "Framing", None, ""),
    field("lock_pitch", "Pitch: Lock (horizontal-only)", None, ""),
    field("lookahead_secs", "Lookahead (smoothness)", Some(2), " s"),
    field(
        "lookahead_reduced_bit_depth",
        "Reduce lookahead memory (8-bit)",
        None,
        "",
    ),
    field(
        "async_detect",
        "Async AI detection (faster export)",
        None,
        "",
    ),
    field("cluster_mode", "Cluster mode", None, ""),
    field("ball_weight", "Ball weight", Some(2), ""),
    field(
        "cluster_bandwidth_rad",
        "Cluster bandwidth",
        Some(2),
        " rad",
    ),
    field("dead_zone_rad", "Dead-zone", Some(2), " rad"),
    field("ball_max_dist_from_cluster", "Ball reach", Some(2), " rad"),
    field("fov_tight", "Field of view: Tight", Some(0), " deg"),
    field("fov_default", "Field of view: Default", Some(0), " deg"),
    field("fov_wide", "Field of view: Wide", Some(0), " deg"),
    field("ball_frame_margin_deg", "Ball margin", Some(1), " deg"),
    field("fov_alpha", "Smoothing speed: Zoom (FOV)", Some(3), ""),
    field(
        "cluster_alpha",
        "Smoothing speed: Aim (cluster)",
        Some(3),
        "",
    ),
];

/// One snapshot value as text: strings bare, booleans as on/off, numbers
/// rounded to `decimals` when given.
fn format_autocam_value(val: &serde_json::Value, decimals: Option<usize>) -> String {
    match (val, decimals) {
        (serde_json::Value::String(s), _) => s.clone(),
        (serde_json::Value::Null, _) => "not set".to_string(),
        (serde_json::Value::Bool(b), _) => if *b { "on" } else { "off" }.to_string(),
        (serde_json::Value::Number(n), Some(d)) => match n.as_f64() {
            Some(f) => format!("{f:.d$}"),
            None => n.to_string(),
        },
        (other, _) => other.to_string(),
    }
}

/// The export-log lines for an autocam snapshot object - see
/// [`StitchJob::describe_autocam_snapshot`].
fn describe_autocam_object(autocam: &serde_json::Map<String, serde_json::Value>) -> String {
    let mut out = String::new();
    for f in AUTOCAM_LOG_FIELDS {
        if let Some(val) = autocam.get(f.key) {
            let shown = format_autocam_value(val, f.decimals);
            let unit = if matches!(val, serde_json::Value::Number(_)) {
                f.unit
            } else {
                ""
            };
            out.push_str(&format!("  {}: {shown}{unit}   [{}]\n", f.label, f.key));
        }
    }
    for (key, val) in autocam {
        if AUTOCAM_LOG_FIELDS.iter().all(|f| f.key != key) {
            out.push_str(&format!("  {key}: {}\n", format_autocam_value(val, None)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autocam_log_uses_gui_labels_order_and_rounding() {
        let json = serde_json::json!({
            "fov_alpha": 0.03999999910593033,
            "player_anchor_rad": 0.5,
            "ball_max_speed": 0.12999999523162842,
            "lock_pitch": false,
            "some_new_knob": 7,
        });
        let text = describe_autocam_object(json.as_object().unwrap());
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines,
            vec![
                "  Ball anchor range: 0.50 rad   [player_anchor_rad]",
                "  Ball max speed: 0.13 rad/frame   [ball_max_speed]",
                "  Pitch: Lock (horizontal-only): off   [lock_pitch]",
                "  Smoothing speed: Zoom (FOV): 0.040   [fov_alpha]",
                "  some_new_knob: 7",
            ]
        );
    }

    #[test]
    fn autocam_log_fields_are_unique() {
        for (i, f) in AUTOCAM_LOG_FIELDS.iter().enumerate() {
            assert!(
                AUTOCAM_LOG_FIELDS[i + 1..].iter().all(|g| g.key != f.key),
                "duplicate key {}",
                f.key
            );
        }
    }

    #[test]
    fn all_paths_returns_every_chained_segment() {
        let single = InputPath::Single(PathBuf::from("a.mp4"));
        assert_eq!(single.all_paths(), vec![PathBuf::from("a.mp4")]);

        let chained = InputPath::Chained(vec![
            PathBuf::from("a.mp4"),
            PathBuf::from("b.mp4"),
            PathBuf::from("c.mp4"),
        ]);
        assert_eq!(
            chained.all_paths(),
            vec![
                PathBuf::from("a.mp4"),
                PathBuf::from("b.mp4"),
                PathBuf::from("c.mp4"),
            ]
        );
        // first_path stays the first segment; all_paths must not drop the rest.
        assert_eq!(chained.first_path(), std::path::Path::new("a.mp4"));
    }

    #[test]
    fn audio_sync_skips_only_the_audio_source_whose_video_was_skipped() {
        assert_eq!(audio_sync_skip_frames(&AudioMode::CopyFrom(0), -15), 15);
        assert_eq!(audio_sync_skip_frames(&AudioMode::CopyFrom(1), -15), 0);
        assert_eq!(audio_sync_skip_frames(&AudioMode::CopyFrom(0), 15), 0);
        assert_eq!(audio_sync_skip_frames(&AudioMode::CopyFrom(1), 15), 15);
        assert_eq!(audio_sync_skip_frames(&AudioMode::CopyFrom(0), 0), 0);
        assert_eq!(audio_sync_skip_frames(&AudioMode::Disabled, -15), 0);
    }
}
