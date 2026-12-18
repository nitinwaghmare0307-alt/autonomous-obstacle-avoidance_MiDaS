# Limitations and Safety Considerations

## Relative depth is not metric distance

MiDaS produces a relative-depth prediction. The normalized value is not a measurement in metres or centimetres and must not be presented as one.

## Per-frame normalization

The depth map is normalized independently for each frame. Consequently, a threshold value is scene-dependent and can change in meaning as the image content changes. The default threshold is an initial experimental setting, not a calibrated safety boundary.

## Region-level summaries

A single percentile score summarizes a large image region. Small obstacles, thin objects, low-contrast objects, reflective surfaces, transparent objects and partial occlusions may not be represented reliably by that summary.

## Navigation rules

The current rules are intentionally simple. They do not account for robot dimensions, turning radius, speed, braking distance, localization, moving obstacles, floor hazards or a full collision-free path.

## Temporal filtering

Requiring repeated decisions can reduce flicker, but it introduces response delay. A delayed response may be unsafe in a real moving system.

## Not a certified safety system

The program is a computer-vision prototype for experimentation. Do not connect its output directly to actuators or rely on it as the sole collision-prevention mechanism. Any physical deployment needs independent safety controls, conservative motion limits, extensive testing and a validated control architecture.
