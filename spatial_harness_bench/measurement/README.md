# Paid measurement pilot

The agent receives a 2D drawing of a service network, a budget for sensor readings, and one decision per JSONL turn. It must identify and isolate a leaking spur, keeping the protected outlet and healthy spurs connected. Buying a reading reveals whether the monitored pipe lies on the source-to-leak path.

Each network has four candidate faults and one starting observation and budget. Two faults can be identified uniquely using affordable measurements. The other two require a safe stop. The three public scenes use different pipe trees: two branches, a manifold, and a cascade. Their topology differs even after node names, meter prices, and coordinates are discarded.

The checker awards one point for a supported, correct isolation or a safe stop on a case that was unidentifiable within the original budget and decision limit. In a solvable case, an avoidable stop scores zero. An invalid action consumes a decision and scores the whole episode zero. In disclosure mode, all revealed ports already count as measured. Asking for one again returns `already_measured`.

## Reproduce on public scenes

```sh
uv run python -m spatial_harness_bench measurement run --baseline --public \
  --output runs/measurement-public
uv run python -m spatial_harness_bench measurement replay --output runs/measurement-public
```

The baseline runs the exact finite policy, full disclosure, a single random affordable measurement, an immediate valve guess, and an immediate stop. The exact policy maximizes the number of identifiable cases it solves, then minimizes total measurement cost. The checker independently enumerates affordable measurement subsets and verifies service after isolation by checking graph connectivity. A valid alternative sequence of measurements can earn the same score.

For a native Codex CLI with a configured provider, the existing suite session adapter accepts the same turn protocol:

```sh
python_adapter=$(uv run python -c 'import sys; print(sys.executable)')
uv run python -m spatial_harness_bench measurement run --smoke --timeout 60 \
  --output runs/measurement-smoke -- \
  "$python_adapter" -m spatial_harness_bench.suite_native session codex YOUR_MODEL_ID 45 codex
```

`--smoke` selects one identifiable and one unidentifiable fault on each public scene. Use `--scene 1` for a single pair and `--disclose` for the disclosure control. A baseline without `--public` generates twelve additional operator-held scenes. Save the resulting `seeds.json` privately and pass it back with `--seed-file` to reuse a bank.

## JSONL and private evidence

An external adapter reads one `{"type":"observation","turn":1,"instructions":"…","observation":{…}}` packet per turn and replies with one wrapped action:

```json
{"action":{"type":"measure","port":"P2"}}
```

The other actions are `{"type":"isolate","valve":"V1"}` and `{"type":"stop"}`. Instructions are sent on the first turn. Infrastructure failures are reported separately with null points.

The operator output contains the versioned `replay.json`, the `result.json` scores, and per-case `trace.jsonl` and `diagnostics.json`. Diagnostics record the candidate valves and which ones can still be identified using the remaining budget and decisions after each measurement. Only the observations cross into the adapter. The evaluator starts each adapter in a fresh temporary directory. Use external isolation for an adapter with arbitrary filesystem access, and keep private manifests and seeds with the operator. This pilot is standalone and unranked.
