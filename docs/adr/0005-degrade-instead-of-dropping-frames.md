# 5. Adaptive quality ladder that degrades instead of dropping frames

Status: Accepted

## Context

When interpolation costs more than the frame interval, Media3 drops late frames. Dropped frames look worse than a lower but steady rate: the motion stutters and the audio and video can lag. Device speed varies by a factor of ten between phones, and with heat, content and resolution on one phone.

## Decision

Degrade in steps, cheapest loss first:

1. Inside the engine, a cost governor sheds optional work (the NPU blend, or extra generated outputs) when a lateness debt builds up.
2. The frame rate ladder lowers the output rate to the next display rate when the renderer drops frames or the measured cost per source pair is over 0.85 of the source interval.
3. The reduced motion search runs the analysis one octave lower when no rung fits.
4. Plain playback at the source rate, with a status that says why.

The ladder tries higher rungs again after clean time, and learns per stream size what held. The user-chosen quality is never changed automatically.

## Consequences

- Slow devices play a steady lower rate instead of stuttering.
- One stall (a screen event, a GC pause) does not step down. A step needs a streak or a cost over budget.
- The rules are complex. They live in `smooth-timeline` and are tested against captured device sequences.
- Bad windows that alternate with clean windows never form a streak, so the rate can stay while it keeps dropping.
- Faster playback speeds are not governed.
