# PF06 crane material atlas

The flat fold groups are derived from Hannes Gao's [Origamio Crane preset at
c289378](https://github.com/hannesgao/Origamio/blob/c28937855e8d4b08cd10c83b66689f3e94b924b2/presets/crane.json).
The upstream license is included in `pf06_LICENSE.txt`. No upstream solver
mesh, browser, Node dependency, or relaxed 3D output is used at runtime.

Given a checkout of Origamio at exactly the revision above, use an
isolated unprivileged environment with no network and a read-only checkout
to run the exporter. Node 22.15+ with type stripping suffices; no npm install:

```sh
node --experimental-strip-types scripts/extract_pf06_source.mjs /path/to/Origamio > /tmp/crane-flat-replay.json
python3 scripts/build_pf06_atlas.py /tmp/crane-flat-replay.json --output /tmp/pf06_atlas.generated.json
cmp /tmp/pf06_atlas.generated.json spatial_harness_bench/paperfold/data/pf06_atlas.json
```

The second step checks the pinned material geometry digest. It identifies
144 atoms in the same original chart at every completed fold group; it does
not use transient IDs or the author's approximate 3D coordinates. For the
last fold, two complete material components rotate 100° in opposite
directions. Matching edges, triangle metrics, and layered projection are
tested numerically. This is an atlas of discrete completed states, not a
proof of continuous contact-free movement or a physical folding trial.
