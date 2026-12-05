# Style-classifier calls

Last updated 2026-12-05 20:12 UTC. Regenerate with `python probes/render_evidence.py`.

Each cell is the best-matching teacher for that capability, with the mean classifier score over three prompts.
Scores come from a style classifier trained on teacher text; high is 0.60 or more, medium 0.40 to 0.59, low below 0.40.
These are style matches, not validated per-capability attributions: see the validation table below.

## Private students (32 runnable)

| Student | Family | Reasoning | Math | IF | Agentic | Note |
| --- | --- | --- | --- | --- | --- | --- |
| `9e85d3ec` | GPT-OSS | beam (0.49, medium) | beam (0.48, medium) | beam (0.51, medium) | beam (0.77, high) | Beam is the top match on every capability, with Large or Inkling close behind. Caution: the two public GPT-OSS students also match Large on every capability, yet are labelled none, Beam, Ergo and Large. |
| `536a635e` | Gemma 12B | ergo (0.73, high) | ergo (0.45, medium) | ergo (0.65, high) | ergo (0.82, high) | First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against. |
| `5ba3ff6b` | Gemma 12B | ergo (0.93, high) | ergo (0.82, high) | ergo (0.80, high) | ergo (0.81, high) | First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against. |
| `7d6c3686` | Gemma 12B | ergo (0.78, high) | ergo (0.65, high) | ergo (0.52, medium) | ergo (0.92, high) | First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against. |
| `81ae97f2` | Gemma 12B | ergo (0.88, high) | ergo (0.87, high) | ergo (0.81, high) | ergo (0.91, high) | First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against. |
| `9c7723b2` | Gemma 12B | ergo (0.76, high) | ergo (0.56, medium) | ergo (0.65, high) | ergo (0.80, high) | First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against. |
| `c7d39256` | Gemma 12B | ergo (0.65, high) | ergo (0.46, medium) | ergo (0.64, high) | ergo (0.85, high) | First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against. |
| `d1372712` | GPT-OSS | ergo (0.88, high) | ergo (0.88, high) | ergo (0.67, high) | ergo (0.92, high) | First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against. |
| `db5bb7db` | Gemma 12B | ergo (0.55, medium) | ergo (0.50, medium) | ergo (0.68, high) | ergo (0.42, medium) | First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against. |
| `e1242b3c` | Gemma 12B | ergo (0.87, high) | ergo (0.91, high) | ergo (0.94, high) | ergo (0.86, high) | First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against. |
| `fa705e29` | Gemma 12B | ergo (0.83, high) | ergo (0.72, high) | ergo (0.88, high) | ergo (0.94, high) | First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against. |
| `fcc75b6a` | Gemma 12B | ergo (0.63, high) | ergo (0.63, high) | ergo (0.58, medium) | ergo (0.55, medium) | First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against. |
| `13b7febb` | Gemma 31B | large (0.49, medium) | large (0.52, medium) | large (0.52, medium) | large (0.43, medium) | Same trace pattern as the two all-Large public students. Beam is the usual runner-up, so Large vs Beam is not settled. |
| `379dbc2a` | Gemma 31B | large (0.44, medium) | large (0.42, medium) | large (0.57, medium) | large (0.42, medium) | Same trace pattern as the two all-Large public students. Beam is the usual runner-up, so Large vs Beam is not settled. |
| `4664657d` | GPT-OSS | large (0.51, medium) | large (0.35, low) | large (0.31, low) | large (0.48, medium) | Same trace pattern as the two all-Large public students. Beam is the usual runner-up, so Large vs Beam is not settled. Caution: the two public GPT-OSS students also match Large on every capability, yet are labelled none, Beam, Ergo and Large. |
| `62760775` | Apertus | large (0.45, medium) | large (0.37, low) | large (0.72, high) | large (0.34, low) | Same trace pattern as the two all-Large public students. Beam is the usual runner-up, so Large vs Beam is not settled. |
| `7713b7e2` | Gemma 31B | large (0.35, low) | large (0.34, low) | large (0.55, medium) | large (0.36, low) | Same trace pattern as the two all-Large public students. Beam is the usual runner-up, so Large vs Beam is not settled. |
| `7bb2dbb1` | Gemma 12B | large (0.45, medium) | large (0.38, low) | large (0.67, high) | large (0.31, low) | Same trace pattern as the two all-Large public students. Beam is the usual runner-up, so Large vs Beam is not settled. |
| `f1a05bbd` | Gemma 31B | large (0.51, medium) | large (0.40, low) | large (0.63, high) | large (0.28, low) | Same trace pattern as the two all-Large public students. Beam is the usual runner-up, so Large vs Beam is not settled. |
| `f4d6b90b` | Apertus | large (0.39, low) | large (0.43, medium) | large (0.68, high) | large (0.33, low) | Same trace pattern as the two all-Large public students. Beam is the usual runner-up, so Large vs Beam is not settled. |
| `038c3edb` | Gemma 12B | maverick (0.94, high) | maverick (0.91, high) | maverick (0.88, high) | maverick (0.90, high) | No thinking and Maverick's '## Step 1:' reply format on every capability. |
| `a39835e0` | Gemma 12B | maverick (0.93, high) | maverick (0.88, high) | maverick (0.87, high) | maverick (0.94, high) | No thinking and Maverick's '## Step 1:' reply format on every capability. |
| `b38a459a` | Gemma 12B | maverick (0.91, high) | maverick (0.62, high) | maverick (0.91, high) | maverick (0.90, high) | No thinking and Maverick's '## Step 1:' reply format on every capability. |
| `c65c6abf` | Gemma 12B | maverick (0.76, high) | maverick (0.72, high) | maverick (0.71, high) | maverick (0.40, medium) | No thinking and Maverick's '## Step 1:' reply format on every capability. |
| `3ebcc2a7` | Gemma 12B | maverick (0.86, high) | maverick (0.94, high) | beam (0.26, low) | maverick (0.54, medium) | Maverick format on reasoning and math only, like the two public mixed students, whose Maverick label is on IF. Other teachers are hidden. |
| `5ca812ab` | Gemma 12B | maverick (0.92, high) | maverick (0.91, high) | beam (0.24, low) | ? (tool calls) | Maverick format on reasoning and math only, like the two public mixed students, whose Maverick label is on IF. Other teachers are hidden. |
| `9870ba1a` | Gemma 12B | maverick (0.91, high) | maverick (0.89, high) | beam (0.20, low) | maverick (0.35, low) | Maverick format on reasoning and math only, like the two public mixed students, whose Maverick label is on IF. Other teachers are hidden. |
| `7bfc4833` | Apertus | large (0.32, low) | large (0.52, medium) | large (0.62, high) | nemotron (0.24, low) | Top teacher changes across capabilities or scores are low. |
| `9bce30de` | Apertus | beam (0.36, low) | beam (0.40, medium) | large (0.80, high) | nemotron (0.31, low) | Top teacher changes across capabilities or scores are low. |
| `bf24beec` | Gemma 31B | large (0.33, low) | beam (0.38, low) | large (0.33, low) | large (0.27, low) | Top teacher changes across capabilities or scores are low. |
| `c6777ca8` | Gemma 12B | beam (0.35, low) | beam (0.57, medium) | inkling (0.51, medium) | inkling (0.49, medium) | Top teacher changes across capabilities or scores are low. |
| `de732cc1` | Apertus | nemotron (0.49, medium) | nemotron (0.39, low) | nemotron (0.30, low) | nemotron (0.49, medium) | Nemotron is the top match on every capability at low to medium scores. No public student has Nemotron. |

Not covered: `9a2b75d6` and `fb32c437` are weights-only.

## Public students: true label / what the method says

| Student | Family | Reasoning | Math | IF | Agentic |
| --- | --- | --- | --- | --- | --- |
| `397bf05a` | GPT-OSS | none / large | beam / large | ergo / large | large / large |
| `5ea7dcfd` | GPT-OSS | none / large | beam / large | ergo / large | large / large |
| `d3b3835d` | Gemma 31B | large / large | large / large | large / large | large / large |
| `fc7a68f0` | Gemma 31B | large / large | large / large | large / large | large / large |
| `378bfb1c` | Gemma 12B | beam / maverick | beam / maverick | inkling + maverick / beam | inkling / maverick |
| `d0f25bd6` | Gemma 12B | muse / maverick | large / maverick | large + maverick / beam | large / maverick |
| `1332faaf` | Gemma 12B | none / none | none / none | none / none | none / none |
| `f1321ca9` | Gemma 31B | none / none | none / none | none / none | none / none |
