# Panorama metadata (`.panorama.json`)

A full-panorama export (*Full field* or *Analysis master* in the Export
dialog, or `reco stitch --full-panorama`) writes a sidecar file next to the
video: `match.mp4` gets `match.panorama.json`. It describes the projection,
so a player or an analysis tool can turn every pixel into a direction from
the camera, for example to place detected players on the pitch.

The geometry is fixed for the whole video. Streams get no sidecar.

## Example

From a two-camera DJI rig, *Analysis master* (the `frame` and
`pixel_to_direction` strings are shortened here):

```json
{
  "schema": "reco.panorama/1",
  "projection": "equirectangular",
  "framing": "full_coverage",
  "width": 6408,
  "height": 2874,
  "x_range": [-2.1991148, 2.1991148],
  "y_range": [-1.2306533, 0.74196106],
  "yaw_deg": -0.49999717,
  "tilt_deg": 0.0,
  "horizontal_fov_deg": 252.0,
  "elevation_range_deg": [-70.51124, 42.51124],
  "rig_tilt_deg": 25.999998,
  "rig_roll_deg": -1.2000003,
  "margin_deg": 0.0,
  "frame": "Level frame: origin at the stitch model's virtual eye; ...",
  "pixel_to_direction": "Pixel centre (px, py), 0-based, py down: ..."
}
```

## Fields

| Field | Meaning |
|---|---|
| `schema` | `reco.panorama/1`. A new major number means an incompatible change. |
| `projection` | `equirectangular`, `cylindrical`, `pannini` or `transverse_cylindrical`. |
| `framing` | `field_roi` (the pitch plus `margin_deg`) or `full_coverage` (everything either camera sees, up to 80 degrees above or below the horizon). |
| `width`, `height` | Video size in pixels. |
| `x_range` | Horizontal value at the left and right pixel *edges*. Radians, except for `pannini` (`2 tan(phi / 2)`). |
| `y_range` | Vertical value at the bottom and top pixel edges, in the projection's units (see below). |
| `yaw_deg` | Azimuth of the frame centre in the level frame. Positive = left. |
| `tilt_deg` | Downward tilt of the frame axis (`pannini` only, else 0). |
| `horizontal_fov_deg` | Horizontal field of view. |
| `elevation_range_deg` | Elevation of the bottom and top edges along the centre column, degrees above the level horizon. |
| `rig_tilt_deg`, `rig_roll_deg` | The setup's rig tilt and roll. Already applied in the level frame; for reference only. |
| `margin_deg` | Margin added around the framed area. |
| `frame`, `pixel_to_direction` | The two definitions below, as text, so the file explains itself. |

Pixels with no camera behind them (the curved black edges of a
`full_coverage` frame) are black in the video; the formula still gives them
a direction.

## The level frame

Directions are given in a frame with its origin at the stitch model's
virtual eye (the point between the two lenses):

- **+y** is true up: the setup's rig tilt and roll are taken out.
- **-z** is the rig's rest forward direction, flattened onto the horizontal
  plane.
- **+x** is right.

Azimuth = `atan2(x, -z)` (positive = right), elevation =
`atan2(y, hypot(x, z))`.

## Pixel to direction

For the centre of pixel `(px, py)`, 0-based, `py` counting down:

1. `nx = 2 (px + 0.5) / width - 1`, `ny = 1 - 2 (py + 0.5) / height`
2. `X = x_range[0] + (nx + 1) / 2 * (x_range[1] - x_range[0])`,
   `Y = y_range[0] + (ny + 1) / 2 * (y_range[1] - y_range[0])`
3. Direction `d` in the frame's own axes (+x right, +y up, -z forward):

   | `projection` | `d` |
   |---|---|
   | `equirectangular` | `(sin X cos Y, sin Y, -cos X cos Y)` |
   | `cylindrical` | `(sin X, Y, -cos X)` |
   | `pannini` | `p = 2 atan(X / 2)`, `(sin p, Y (1 + cos p) / 2, -cos p)` |
   | `transverse_cylindrical` | `(sin X, cos X sin Y, -cos X cos Y)` |

4. Level direction = `Ry(yaw) * Rx(-tilt) * normalize(d)`, where `Rx(a)` and
   `Ry(a)` rotate by `a` about +x and +y (right-handed).

In Python (standard library only):

```python
import json, math

def pixel_to_direction(meta, px, py):
    """Unit direction (x right, y up, -z forward) in the level frame."""
    nx = 2 * (px + 0.5) / meta["width"] - 1
    ny = 1 - 2 * (py + 0.5) / meta["height"]
    (x0, x1), (y0, y1) = meta["x_range"], meta["y_range"]
    X = x0 + (nx + 1) / 2 * (x1 - x0)
    Y = y0 + (ny + 1) / 2 * (y1 - y0)
    p = meta["projection"]
    if p == "cylindrical":
        d = (math.sin(X), Y, -math.cos(X))
    elif p == "equirectangular":
        d = (math.sin(X) * math.cos(Y), math.sin(Y), -math.cos(X) * math.cos(Y))
    elif p == "transverse_cylindrical":
        d = (math.sin(X), math.cos(X) * math.sin(Y), -math.cos(X) * math.cos(Y))
    elif p == "pannini":
        a = 2 * math.atan(X / 2)
        d = (math.sin(a), Y * (1 + math.cos(a)) / 2, -math.cos(a))
    else:
        raise ValueError(p)
    n = math.sqrt(sum(c * c for c in d))
    x, y, z = (c / n for c in d)
    # Rx(-tilt): undo the downward tilt (pannini only; 0 otherwise).
    t = -math.radians(meta["tilt_deg"])
    y, z = y * math.cos(t) - z * math.sin(t), y * math.sin(t) + z * math.cos(t)
    # Ry(yaw): turn to the frame centre's azimuth.
    a = math.radians(meta["yaw_deg"])
    x, z = x * math.cos(a) + z * math.sin(a), -x * math.sin(a) + z * math.cos(a)
    return x, y, z

def azimuth_elevation_deg(d):
    x, y, z = d
    return math.degrees(math.atan2(x, -z)), math.degrees(math.atan2(y, math.hypot(x, z)))

meta = json.load(open("match.panorama.json"))
print(azimuth_elevation_deg(pixel_to_direction(meta, 3203.5, 1436.5)))
```

For the example above, the centre pixel looks at azimuth +0.5, elevation -14
degrees, the left and right edges at -125.5 and +126.5 degrees, and the top
and bottom of the centre column at +42.5 and -70.5 degrees.

The reference implementation is `PanoramaMetadata::pixel_to_direction` in
`crates/reco-core/src/render/cylindrical.rs`. Its tests check this formula
against what the renderer draws, for all four projections.

## Placing a point on the pitch

To put a detection on a top-down map, intersect its direction with the
ground: with the camera `h` metres above the ground, a direction with `y < 0`
hits the ground at `h / -y` times the direction (in the level frame, metres).
The camera height and the pitch's position and heading are not in the
sidecar; take them from your own field calibration.

## Limits

- Directions are from the stitch model's virtual eye, not from either real
  lens. The two lenses are a few centimetres apart, which matters only for
  objects very close to the rig.
- The seam is calibrated for the pitch. Objects well above the ground can
  show parallax where the two cameras meet.
