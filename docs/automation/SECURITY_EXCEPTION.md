# Security advisory exception: PYSEC-2026-2447

- **Affected dependency:** `diskcache==5.6.3` from the pinned `requirements.txt`.
- **Identifiers:** PYSEC-2026-2447, CVE-2025-69872, GHSA-w8v5-vhqr-4h9v.
- **Risk:** DiskCache uses pickle-based deserialization. If an attacker can write a crafted cache file and the application later reads it, arbitrary code execution is possible. A version through 5.6.3 is affected. At the time of this review no verified fixed release is recorded in the referenced OSV advisory.
- **Why the exception exists:** This package is pinned in the pre-existing MLOps dependency snapshot. Removing or replacing it without integration tests could break reproducibility. Ignoring the *single named advisory* is a temporary development accommodation, **not a statement that it is safe**.
- **Required mitigation (must be verified by runtime owner):** Keep the cache directory private to a trusted user/pod; deny writes by untrusted users/containers; never load caches supplied from untrusted sources; run non-root with restricted volume permissions and no publicly writable shared cache. Do not use this exception to authorize production deployment.
- **Scope (matches `.github/workflows/ci.yml`):** Only the CI `pip-audit` step ignores the single advisory `PYSEC-2026-2447`. The CI workflow runs on `push` to `main` and `student2/automation`, `pull_request` targeting `main`, and manual `workflow_dispatch` runs. Therefore the ignore also applies to CI on `main` and those PR/manual executions; it is **not restricted to the Student 2 branch**. All other advisories remain enforced. This is a narrow development CI audit exception, **not** a runtime waiver, security sign-off, or authorization to deploy from `main`.
- **Owner/reviewer:** Student 1 or designated security reviewer **must approve or reject this exception** before production release. Approval is currently **NOT recorded**.
- **Review deadline:** 2026-12-10, or **before any production deployment**, whichever comes first. Re-review when a fixed DiskCache release becomes available; upgrade/remove the dependency and remove `--ignore-vuln` after integration tests. If the risk cannot be mitigated, block deployment.
- **Reference:** https://osv.dev/vulnerability/PYSEC-2026-2447

This is an exception request/documented risk, not evidence that the mitigation is already deployed or approved.
