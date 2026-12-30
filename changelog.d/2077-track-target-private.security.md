- **`track_target` no longer tells a cloud model whether a person is in front of the robot** (#2077): its result is
  now private, like the other camera tools' (`focus_interests`, `novelty_track`, `scene_summary`). The `standard` and
  `strict` redaction policies withhold it, and the tool's own log line no longer records `is_person`. This lifts the
  1.3.7 limit "`track_target` still shows a cloud model whether its target is a person". The cost: under those
  policies a cloud model no longer sees whether the head moved or why it did not (no target, within the deadzone), so
  it may call `track_target` again. The tool's own rate limit, deadzone and movement threshold still bound the motion.
