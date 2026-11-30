# PaperFold independent fixtures

The SVGs are hand-authored direct-coordinate layers. The adjacent task JSON files
are compact test specifications, not the expanded public runner schema. Neither
the generator nor the benchmark's SVG encoder produces these files.

Coordinates in each expected file are ordered origin, x-tip, y-tip. Manually,
top maps `(x,y)` to `(100-x,-y)` when folded and `(100-x,y)` otherwise.
Bottom maps to `(100-x,140-y)` in both states. All six PF02 tiles are inside
the closed top projection, with top above bottom; in open, top is out of
frame and the bottom tiles are clear. In PF01, A is on the highest closed layer.
The reported visibility fractions include facing and the observation frame.
