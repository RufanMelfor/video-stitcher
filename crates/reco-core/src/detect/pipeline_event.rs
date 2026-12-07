//! Pipeline event sink - structured observability for the stitch loop.
//!
//! `StitchSession` optionally emits a [`PipelineEvent`] at each
//! pipeline stage. Consumers attach a [`PipelineEventSink`] to record
//! the stream - typically wrapped in [`BackpressuredSink`] so emission
//! never stalls the render loop, and written out as JSONL (see the
//! companion sink in `reco-io`).
//!
//! # Design
//!
//! - **Optional**: when no sink is attached, emission is a single `Option`
//!   check. Zero cost for consumers that don't care.
//! - **Non-blocking**: [`BackpressuredSink`] hands
//!   events to a bounded channel and a background writer thread. On overflow
//!   the event is dropped (counter logged at power-of-two milestones); the
//!   render loop never waits on I/O.
//! - **Sample-rate gated**: `every_n_frames` lets callers thin the
//!   stream for long sessions without rebuilding the sink.
//!
//! # Event vocabulary
//!
//! One variant per natural pipeline stage, plus a one-time run header:
//!
//! 0. [`RunConfig`](crate::detect::pipeline_event::PipelineEvent::RunConfig) - AI/panner settings snapshot, written once before frame 0.
//! 1. [`FrameStart`](crate::detect::pipeline_event::PipelineEvent::FrameStart) - the frame loop picked up a new frame.
//! 2. [`DetectionsRaw`](crate::detect::pipeline_event::PipelineEvent::DetectionsRaw) - detector produced mapped detections.
//! 3. [`WorldState`](crate::detect::pipeline_event::PipelineEvent::WorldState) - trackers produced the per-frame world.
//! 4. [`PanDecision`](crate::detect::pipeline_event::PipelineEvent::PanDecision) - panner produced the raw viewport pose.
//! 5. [`PosePresented`](crate::detect::pipeline_event::PipelineEvent::PosePresented) - post-clamp pose the renderer saw.

use super::director::MappedDetection;
use super::tracker::TrackedEntity;
use crate::geometry::ViewportPosition;

/// A single observable event from the stitch pipeline.
///
/// Events are cheap to construct (plain data, no locking). Consumers
/// that want a rich trace should use [`BackpressuredSink`] to keep
/// serialization off the render thread.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PipelineEvent {
    /// One-time snapshot of the AI tracking / panner settings this run
    /// used, written as the very first line of the events JSONL (before
    /// any `frame_start`) so a trace file is self-describing without
    /// cross-referencing the export command or GUI state separately.
    /// Only emitted when AI tracking is actually enabled - see
    /// `docs/ai-panner-tuning.md` for what each field controls.
    ///
    /// `model_path` is deliberately not part of `AutocamDefaults` itself
    /// (that struct is also used for `Calibration::autocam_defaults`,
    /// where a machine-local absolute path doesn't belong) - it's a
    /// sibling field here, first in declaration order so it serializes
    /// first in the JSON object (which checkpoint produced this trace is
    /// usually the first thing worth knowing when reading one back).
    RunConfig {
        model_path: String,
        /// Where in the source recording this export started, in
        /// seconds (`--start-time`; 0 for a full-length export). Event
        /// `frame_index` counts from 0 at this point, so
        /// `source_start_secs * fps` is the offset to add when lining the
        /// events up with the original footage.
        source_start_secs: f64,
        /// `true` when cut ranges splice the output (halftime cut,
        /// highlight reel). `source_start_secs` then only holds for the
        /// first kept segment; later frames are shifted by what was cut.
        spliced: bool,
        config: crate::calibration::AutocamDefaults,
    },

    /// Frame loop picked up a new frame. Fires once per frame before
    /// any detection or pose work.
    FrameStart {
        /// Monotonic frame counter, starting at 0.
        frame_index: u64,
        /// Milliseconds since session start.
        timestamp_ms: f64,
    },

    /// Detector produced mapped detections for this frame, before
    /// the trackers consume them.
    DetectionsRaw {
        /// Monotonic frame counter.
        frame_index: u64,
        /// Detections the detector emitted (one per class per camera,
        /// projected into panorama space).
        detections: Vec<MappedDetection>,
    },

    /// Trackers produced the per-frame world state.
    WorldState {
        /// Monotonic frame counter.
        frame_index: u64,
        /// Milliseconds since session start.
        timestamp_ms: f64,
        /// Players the player tracker emitted this frame.
        players: Vec<TrackedEntity>,
        /// Ball the ball tracker emitted this frame, if any.
        ball: Option<TrackedEntity>,
    },

    /// Panner produced a raw viewport pose (pre-clamp).
    PanDecision {
        /// Monotonic frame counter.
        frame_index: u64,
        /// The pose the panner decided on, before any coverage clamp.
        pose: ViewportPosition,
    },

    /// Panner internal state for debugging camera movement decisions.
    PannerDebug {
        frame_index: u64,
        cluster_yaw: f32,
        cluster_pitch: f32,
        cluster_spread: f32,
        n_players: u32,
        ball_near_cluster: bool,
        ball_presence: f32,
        effective_ball_weight: f32,
        target_yaw: f32,
        target_pitch: f32,
        fov_target: f32,
    },

    /// Final pose the renderer received this frame (post-clamp).
    PosePresented {
        frame_index: u64,
        pose: ViewportPosition,
    },

    /// End-of-frame summary with per-stage timing.
    FrameComplete {
        frame_index: u64,
        timestamp_ms: f64,
        timing: FrameTimingMicros,
        detection_count: u32,
        active_tracks: u32,
        ball_present: bool,
    },
}

/// Compact per-stage timing in microseconds for JSONL serialization.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct FrameTimingMicros {
    pub decode_us: Option<u32>,
    pub upload_us: Option<u32>,
    pub stitch_us: Option<u32>,
    pub readback_us: Option<u32>,
    pub submit_us: Option<u32>,
    pub detection_us: Option<u32>,
    pub total_us: u32,
}

impl From<&crate::telemetry::FrameTiming> for FrameTimingMicros {
    fn from(t: &crate::telemetry::FrameTiming) -> Self {
        let to_us = |d: Option<std::time::Duration>| d.map(|d| d.as_micros() as u32);
        Self {
            decode_us: to_us(t.decode),
            upload_us: to_us(t.upload),
            stitch_us: to_us(t.stitch),
            readback_us: to_us(t.readback),
            submit_us: to_us(t.submit),
            detection_us: to_us(t.detection),
            total_us: t.total.map_or(0, |d| d.as_micros() as u32),
        }
    }
}

impl PipelineEvent {
    /// Frame index the event belongs to. Handy for sample-rate
    /// gating in `BackpressuredSink`.
    ///
    /// `RunConfig` isn't tied to a frame - returns `0` so it always
    /// survives `BackpressuredSink`'s sample-rate gate (any `n` divides
    /// 0), same as a real frame 0 event would.
    pub fn frame_index(&self) -> u64 {
        match self {
            PipelineEvent::RunConfig { .. } => 0,
            PipelineEvent::FrameStart { frame_index, .. }
            | PipelineEvent::DetectionsRaw { frame_index, .. }
            | PipelineEvent::WorldState { frame_index, .. }
            | PipelineEvent::PanDecision { frame_index, .. }
            | PipelineEvent::PannerDebug { frame_index, .. }
            | PipelineEvent::PosePresented { frame_index, .. }
            | PipelineEvent::FrameComplete { frame_index, .. } => *frame_index,
        }
    }
}

/// A sink that receives [`PipelineEvent`]s.
///
/// Implementations must be `Send` because attaching via
/// `StitchSession::set_event_sink` moves the sink across the session
/// boundary; the backpressured wrapper additionally hands it to a
/// writer thread.
///
/// `emit` is called synchronously from the render loop. Keep the
/// implementation fast, or wrap it in [`BackpressuredSink`] so the
/// heavy work runs on a background thread.
pub trait PipelineEventSink: Send {
    /// Record one event.
    fn emit(&mut self, event: PipelineEvent);
}

/// Non-blocking wrapper around an arbitrary [`PipelineEventSink`].
///
/// Events flow through a bounded mpsc channel to a background thread
/// that calls the inner sink. On overflow the event is dropped and
/// a counter is incremented; `log::warn` fires at power-of-two
/// milestones so a slow inner sink shows up without drowning the log.
///
/// The render thread never blocks on the sink: `emit` is always
/// `try_send` + a branch.
///
/// # Sample-rate gate
///
/// `every_n_frames = Some(n)` records events only when
/// `event.frame_index() % n == 0`. Useful for long sessions where a
/// full per-frame trace would be wasteful. `None` (or `Some(1)`)
/// records every event.
///
/// # Drop semantics
///
/// On drop the sender is closed first (causing the background thread's
/// `recv` to return `Err`), then the thread is joined. That drains the
/// channel so already-queued events reach the inner sink before the
/// process exits.
pub struct BackpressuredSink {
    tx: Option<std::sync::mpsc::SyncSender<PipelineEvent>>,
    thread: Option<std::thread::JoinHandle<()>>,
    dropped: u64,
    every_n_frames: Option<u32>,
}

impl BackpressuredSink {
    /// Wrap `inner` so calls to [`emit`](PipelineEventSink::emit) never
    /// block. `capacity` is the bounded channel size; `every_n_frames`
    /// is the optional sample-rate gate (see type doc).
    ///
    /// `capacity` of `256` is plenty for most sinks - a JSONL writer
    /// can keep up at hundreds of events per frame. Raise it if the
    /// inner sink does heavy I/O (network, compressed output).
    pub fn new(
        mut inner: Box<dyn PipelineEventSink>,
        capacity: usize,
        every_n_frames: Option<u32>,
    ) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<PipelineEvent>(capacity);
        let thread = std::thread::Builder::new()
            .name("pipeline-event-sink".into())
            .spawn(move || {
                while let Ok(event) = rx.recv() {
                    inner.emit(event);
                }
            })
            .expect("spawn background event-sink thread");
        Self {
            tx: Some(tx),
            thread: Some(thread),
            dropped: 0,
            every_n_frames,
        }
    }

    /// Total events dropped due to channel overflow since construction.
    /// Test-only; production code watches the `log::warn` stream.
    #[cfg(test)]
    pub(crate) fn dropped(&self) -> u64 {
        self.dropped
    }
}

impl PipelineEventSink for BackpressuredSink {
    fn emit(&mut self, event: PipelineEvent) {
        // Sample-rate gate. `Some(1)` behaves like `None` (every frame).
        if let Some(n) = self.every_n_frames
            && n > 1
            && !event.frame_index().is_multiple_of(n as u64)
        {
            return;
        }
        let Some(tx) = self.tx.as_ref() else {
            return;
        };
        match tx.try_send(event) {
            Ok(()) => {}
            Err(std::sync::mpsc::TrySendError::Full(_)) => {
                self.dropped += 1;
                if self.dropped.is_power_of_two() {
                    log::warn!(
                        "PipelineEventSink lagging: dropped {} events total",
                        self.dropped
                    );
                }
            }
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                // Background thread exited; silently ignore.
            }
        }
    }
}

impl Drop for BackpressuredSink {
    fn drop(&mut self) {
        // Close the channel first so the background thread's recv()
        // breaks; then join so queued events get written out.
        drop(self.tx.take());
        if let Some(t) = self.thread.take() {
            // If the thread panicked we ignore the error here - the
            // process is either already unwinding or intentionally
            // tearing down.
            let _ = t.join();
        }
    }
}

/// Forwards every event to two sinks in order.
///
/// A [`StitchSession`](crate::session::StitchSession) has exactly one
/// event-sink slot (see `set_event_sink`'s doc comment), so a consumer
/// that needs two independent observers of the same stream - e.g.
/// `reco-cli`'s `--ai-debug-overlay` alongside `--events` JSONL logging -
/// composes them here rather than the session growing a second slot.
/// Order matters only if a sink has side effects that could race (both
/// current uses - a JSONL writer and the AI-debug overlay's frame
/// buffer - are independent, so it doesn't).
pub struct TeeSink {
    first: Box<dyn PipelineEventSink>,
    second: Box<dyn PipelineEventSink>,
}

impl TeeSink {
    /// Forward every event to both `first` and `second`, in that order.
    pub fn new(first: Box<dyn PipelineEventSink>, second: Box<dyn PipelineEventSink>) -> Self {
        Self { first, second }
    }
}

impl PipelineEventSink for TeeSink {
    fn emit(&mut self, event: PipelineEvent) {
        // Cloning once and forwarding the clone to `first` keeps this
        // generic over any two sinks without requiring `PipelineEvent`
        // itself to implement `Copy` (it can't - `Vec` fields).
        self.first.emit(event.clone());
        self.second.emit(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// Captures events into a Vec for assertions in later tests.
    #[derive(Default)]
    struct VecSink(Vec<PipelineEvent>);

    impl PipelineEventSink for VecSink {
        fn emit(&mut self, event: PipelineEvent) {
            self.0.push(event);
        }
    }

    /// Thread-safe capture sink for BackpressuredSink tests.
    #[derive(Default, Clone)]
    struct SharedVecSink(Arc<Mutex<Vec<PipelineEvent>>>);

    impl PipelineEventSink for SharedVecSink {
        fn emit(&mut self, event: PipelineEvent) {
            self.0.lock().unwrap().push(event);
        }
    }

    fn mk_frame(i: u64) -> PipelineEvent {
        PipelineEvent::FrameStart {
            frame_index: i,
            timestamp_ms: i as f64,
        }
    }

    #[test]
    fn tee_sink_forwards_every_event_to_both_sinks_in_order() {
        let a = SharedVecSink::default();
        let b = SharedVecSink::default();
        let mut tee = TeeSink::new(Box::new(a.clone()), Box::new(b.clone()));
        for i in 0..5 {
            tee.emit(mk_frame(i));
        }
        let a_indices: Vec<u64> =
            a.0.lock()
                .unwrap()
                .iter()
                .map(|e| e.frame_index())
                .collect();
        let b_indices: Vec<u64> =
            b.0.lock()
                .unwrap()
                .iter()
                .map(|e| e.frame_index())
                .collect();
        assert_eq!(a_indices, vec![0, 1, 2, 3, 4]);
        assert_eq!(b_indices, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn frame_index_extractor_covers_every_variant() {
        let events = [
            PipelineEvent::FrameStart {
                frame_index: 1,
                timestamp_ms: 0.0,
            },
            PipelineEvent::DetectionsRaw {
                frame_index: 2,
                detections: Vec::new(),
            },
            PipelineEvent::WorldState {
                frame_index: 3,
                timestamp_ms: 1.0,
                players: Vec::new(),
                ball: None,
            },
            PipelineEvent::PanDecision {
                frame_index: 4,
                pose: ViewportPosition::default(),
            },
            PipelineEvent::PosePresented {
                frame_index: 5,
                pose: ViewportPosition::default(),
            },
            PipelineEvent::FrameComplete {
                frame_index: 6,
                timestamp_ms: 2.0,
                timing: FrameTimingMicros {
                    decode_us: Some(1000),
                    upload_us: None,
                    stitch_us: Some(500),
                    readback_us: None,
                    submit_us: Some(2000),
                    detection_us: None,
                    total_us: 5000,
                },
                detection_count: 0,
                active_tracks: 0,
                ball_present: false,
            },
        ];
        for (i, ev) in events.iter().enumerate() {
            assert_eq!(ev.frame_index(), (i + 1) as u64);
        }
    }

    #[test]
    fn sink_trait_is_dyn_compatible() {
        // StitchSession stores this as `Option<Box<dyn PipelineEventSink>>`;
        // verify the shape now so later wiring is trivial.
        let mut sink: Box<dyn PipelineEventSink> = Box::<VecSink>::default();
        sink.emit(PipelineEvent::FrameStart {
            frame_index: 0,
            timestamp_ms: 0.0,
        });
    }

    #[test]
    fn backpressured_sink_delivers_all_events_under_capacity() {
        let captured = SharedVecSink::default();
        {
            let mut sink = BackpressuredSink::new(Box::new(captured.clone()), 64, None);
            for i in 0..50 {
                sink.emit(mk_frame(i));
            }
            // Drop joins the thread and drains.
        }
        let events = captured.0.lock().unwrap();
        assert_eq!(events.len(), 50, "all 50 events should be delivered");
        for (i, ev) in events.iter().enumerate() {
            assert_eq!(ev.frame_index(), i as u64);
        }
    }

    #[test]
    fn backpressured_sink_sample_rate_gate_drops_off_beats() {
        let captured = SharedVecSink::default();
        {
            let mut sink = BackpressuredSink::new(Box::new(captured.clone()), 64, Some(5));
            for i in 0..20 {
                sink.emit(mk_frame(i));
            }
        }
        let events = captured.0.lock().unwrap();
        // every_n=5 keeps frame_index in {0, 5, 10, 15} = 4 events.
        let indices: Vec<u64> = events.iter().map(|e| e.frame_index()).collect();
        assert_eq!(indices, vec![0, 5, 10, 15]);
    }

    #[test]
    fn backpressured_sink_drops_on_overflow_instead_of_blocking() {
        // A slow sink + tiny capacity + a burst: overflow path must
        // increment the dropped counter without wedging the caller.
        struct SlowSink;
        impl PipelineEventSink for SlowSink {
            fn emit(&mut self, _event: PipelineEvent) {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }

        let mut sink = BackpressuredSink::new(Box::new(SlowSink), 2, None);
        let start = std::time::Instant::now();
        for i in 0..100 {
            sink.emit(mk_frame(i));
        }
        let elapsed = start.elapsed();
        // 100 events with a 20ms sink and capacity 2 would take >2s
        // if emit blocked. Non-blocking emit must finish promptly.
        assert!(
            elapsed.as_millis() < 500,
            "emit burst should not block on sink; took {elapsed:?}"
        );
        assert!(
            sink.dropped() > 0,
            "overflow path must have dropped at least one event"
        );
    }

    #[test]
    fn event_serializes_to_tagged_json() {
        // JsonlSink in reco-io relies on this serialization shape.
        // Lock it here so the schema can't silently drift.
        let ev = PipelineEvent::FrameStart {
            frame_index: 7,
            timestamp_ms: 1234.5,
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains(r#""kind":"frame_start""#));
        assert!(json.contains(r#""frame_index":7"#));
        assert!(json.contains(r#""timestamp_ms":1234.5"#));
    }

    #[test]
    fn run_config_serializes_to_tagged_json_and_sorts_first() {
        // StitchJob::run() relies on frame_index() == 0 to survive the
        // BackpressuredSink sample-rate gate and land before frame 0's
        // own events. Lock both the serialization shape and that
        // invariant here.
        let ev = PipelineEvent::RunConfig {
            model_path: "yolo26n_v2_3class_1280_b4_e300.onnx".into(),
            source_start_secs: 800.0,
            spliced: false,
            config: crate::calibration::AutocamDefaults {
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
                lookahead_reduced_bit_depth: false,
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
                ai_contrast_boost: 0.0,
                ball_coast_carry_secs: 0.0,
                comfort_accel: 0.0,
                comfort_speed: 0.0,
                lookahead_reactivity: 1.5,
                model_path: None,
                enabled: None,
                async_detect: None,
            },
        };
        assert_eq!(ev.frame_index(), 0);
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains(r#""kind":"run_config""#));
        assert!(json.contains(r#""model_path":"yolo26n_v2_3class_1280_b4_e300.onnx""#));
        assert!(json.contains(r#""source_start_secs":800.0"#));
        assert!(json.contains(r#""spliced":false"#));
        assert!(json.contains(r#""tracking_mode":"field""#));
        assert!(json.contains(r#""ball_max_dist_from_cluster":1.0"#));
        assert!(json.contains(r#""ball_frame_margin_deg":5.0"#));
        assert!(json.contains(r#""fov_alpha":0.05"#));
        assert!(json.contains(r#""cluster_alpha":0.05"#));
        // model_path must serialize before config's fields - "which
        // checkpoint" is the first thing worth knowing reading this back.
        assert!(json.find("model_path").unwrap() < json.find("tracking_mode").unwrap());
    }
}
