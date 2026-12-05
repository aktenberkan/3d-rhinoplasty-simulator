# Geometry — Person 1

Owner: Person 1. Implement landmark utilities, nose region validation, scale calibration and deterministic mesh deformation here.

The public function signature, invariants, six parameter names/ranges and tests are specified in `docs/hackathon-plan/TASK_PACKAGE_A_TEAM_LEAD_TR.md`.

Width edits now combine explicit pair-aware smooth contraction with a global triangle-safety line search. Nominal requests can be attenuated; use `apply_nose_modifications_with_report` for diagnostics. The existing array-returning API and all six limits remain unchanged. Read [the method, invariants and QA report](../docs/width-deformation-safety.md) before implementing a browser bridge or running real-mesh validation.
