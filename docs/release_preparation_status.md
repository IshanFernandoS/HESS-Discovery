# Release preparation status

This branch starts from public main commit 9684641fd8494408c61cfd748aaf3bc5fc2c2634. The previous state is preserved locally by archive/pre-npj-20261222. Existing uncommitted development files remain in their original checkout.

The final manuscript release specification is not yet available. The accessible local combined manuscript has four main figures, while the requested release describes Figure 5 and additional computational benchmarks. Final figure/table identifiers and inclusion of expanded analyses must therefore remain unassigned.

Run `python scripts/verify_release.py --inference` after installing the three supplementary data packages. This checks their manifests, candidate and endpoint tables, all frozen joint indices, and deployed checkpoint inference. Inference differences and their ranking consequences are recorded separately in results/release_verification/inference_metrics.json. The screening algorithm and frozen values are unchanged.

The existing supplementary verifiers establish numerical consistency for the prior release; they do not certify the unprovided revised manuscript. Exact model training reproduction is distinct from deployed inference and is not claimed by these checks.

MSI reconstruction has 71 previously documented differences from deposited values. No source input was changed. This remains an explicit provenance issue.

No branch or tag has been pushed and no default-branch update has been made. Publication requires final source reconciliation, licensing/redistribution checks, complete figure/table mapping and approval of the resulting audit.
