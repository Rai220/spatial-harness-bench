// Export only flat material charts from a pinned Origamio checkout.
// Run Node 22.15+ in an isolated read-only environment with no network access.
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

if (process.argv.length !== 3) {
  throw new Error("usage: node --experimental-strip-types extract_pf06_source.mjs ORIGAMIO_CHECKOUT");
}

const root = pathToFileURL(resolve(process.argv[2]) + "/");
const spec = JSON.parse(readFileSync(new URL("presets/crane.json", root), "utf8"));
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL?.startsWith(root.href + "src/") && /^\.\/[a-zA-Z]+$/.test(specifier)) {
      return nextResolve(specifier + ".ts", context);
    }
    return nextResolve(specifier, context);
  },
});
const { createPaper } = await import(new URL("src/paper.ts", root));
const { applyStep, parseSequence } = await import(new URL("src/sequence.ts", root));

const sequence = parseSequence(spec);
let state = createPaper();
const traces = [];
for (const [index, step] of sequence.steps.entries()) {
  state = applyStep(state, step).state;
  traces.push({
    step: index + 1,
    label: step.label,
    parts: 1 + (step.also?.length ?? 0),
    facets: state.facets.length,
    panels: state.facets.map(facet => ({ U: facet.poly, flat_transform: facet.transform, layer: facet.z })),
  });
}
process.stdout.write(JSON.stringify({ name: sequence.name, traces }) + "\n");
