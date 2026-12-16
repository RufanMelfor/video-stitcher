//! Regression: the coverage table must not corrupt `safe_clamp` on a steeply
//! tilted 4:3 rig.
//!
//! The fixture is a real dual-camera setup (3840x2880 lenses, one camera
//! inverted, calibrated rig tilt 42.9 deg, roll -1.8 deg). With a 20x20
//! interior sampling grid, some 0.25 deg pitch slices around 21-28 deg
//! caught only a handful of samples, so their yaw range was wrong
//! (e.g. -131..-0.8 deg at 28 deg pitch where the neighbours span about
//! -103..+104 deg). `safe_clamp` snapped the viewport to those bad ranges:
//! a requested yaw of 14 deg was presented at 65-75 deg (the "camera
//! presentation jumps" bug).
//!
//! A pose well inside the panorama must not be moved in yaw by the clamp.

use std::path::Path;

use reco_core::calibration::Calibration;
use reco_core::projection::CoverageBoundary;
use reco_core::render::scene::SceneGeometry;

fn fixture() -> (Calibration, SceneGeometry) {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rig_4x3_tilt43_roll.json");
    let cal = Calibration::from_file(&path).expect("fixture calibration loads");
    let aspect = cal.lenses[0].width as f32 / cal.lenses[0].height as f32;
    let scene = SceneGeometry::new(&cal.topology, &cal.framing, aspect);
    (cal, scene)
}

/// Requests in the reported region (decision yaw 0-35 deg, pitch 20-30 deg,
/// FOV 22-45 deg) are all inside the coverage: the clamp may adjust pitch
/// but must leave yaw alone (within 3 deg).
#[test]
fn clamp_does_not_displace_yaw_in_reported_region() {
    let (cal, scene) = fixture();
    let cov = CoverageBoundary::from_calibration(&cal, &scene);
    let aspect = 2560.0_f32 / 1440.0;
    let mut worst = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for &fov in &[22.0_f32, 34.0, 45.0] {
        for yaw_i in 0..=35 {
            for pitch_i in 40..=60 {
                let (yaw_d, pitch_d) = (yaw_i as f32, pitch_i as f32 * 0.5);
                let c = cov.safe_clamp(yaw_d.to_radians(), pitch_d.to_radians(), fov, aspect);
                let shift = (c.yaw.to_degrees() - yaw_d).abs();
                if shift > worst.0 {
                    worst = (shift, yaw_d, pitch_d, fov);
                }
            }
        }
    }
    assert!(
        worst.0 < 3.0,
        "clamp moved yaw by {:.1} deg at yaw {} pitch {} fov {}",
        worst.0,
        worst.1,
        worst.2,
        worst.3
    );
}

/// The yaw range must not collapse at isolated pitches: around 20-30 deg
/// pitch the range has to keep covering at least +-40 deg of yaw (the
/// broken table dipped to -42..103 at 22 deg and -131..-0.8 at 28 deg).
#[test]
fn yaw_range_has_no_collapsed_slices() {
    let (cal, scene) = fixture();
    let cov = CoverageBoundary::from_calibration(&cal, &scene);
    for pitch_i in 80..=120 {
        let pitch_d = pitch_i as f32 * 0.25;
        let (lo, hi) = cov.yaw_range_at(pitch_d.to_radians());
        assert!(
            lo.to_degrees() < -90.0 && hi.to_degrees() > 90.0,
            "yaw range at pitch {pitch_d} deg is {:.1}..{:.1} deg",
            lo.to_degrees(),
            hi.to_degrees()
        );
    }
}

/// Building the table must stay cheap (it runs once per export start).
#[test]
fn table_build_time_is_reasonable() {
    let (cal, scene) = fixture();
    let t0 = std::time::Instant::now();
    let _ = CoverageBoundary::from_calibration(&cal, &scene);
    let ms = t0.elapsed().as_millis();
    eprintln!("CoverageBoundary::from_calibration: {ms} ms");
    assert!(ms < 5000, "table build took {ms} ms");
}
