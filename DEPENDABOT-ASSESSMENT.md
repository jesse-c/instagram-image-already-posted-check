# Dependabot and Railway assessment

Assessed 28 December 2026. Read-only review of all 12 open Dependabot PRs, committed service code, the local personal-site client, GitHub checks, and Railway production configuration. No PRs merged and no infrastructure changed.

Follow-up: [ML-UPGRADE-PLAN.md](ML-UPGRADE-PLAN.md) records successful loading of the existing ResNet checkpoint and all 1,399 local service tensor embeddings under Torch 2.11/torchvision 0.26. The concrete remaining failure concerns newly generated NumPy embeddings. It includes a tested tensor-format approach and a staged upgrade plan; production cache equivalence still needs verification.

Production S3 follow-up: downloaded the configured bucket's image and embedding prefixes using the existing personal AWS profile. All 1,399 S3 embeddings are identical to the local cache and passed baseline/candidate safe loading and the committed dataset loader. Twenty actual prediction-method calls per stack retained identical top-five rankings with valid returned images. See the plan for full results and remaining Linux/live-volume checks.

## Recommendation

Do not bulk-merge. PR #18 is low risk to application behavior. Hold #6. Replace or supplement the ten Python requirement-only updates with reviewed lockfile updates and runtime validation. Establish a working prediction baseline first: the public checker endpoint currently returns 502.

## Production and impact

Railway project: [Personal Site](https://railway.com/project/383b65b4-225a-47d2-9f3d-1a3621ce3be7), production environment `4ab35811-8e4b-48c1-bd1a-9e73f5293940`.

The project contains separate personal-site, Redis, and instagram-dupe-checker services. All three have deployment status SUCCESS. The checker runs main commit `13105c59c7adce4757cde2a29f86a074ddf5bd07`, deployment `3c8ce4e4-d599-45a3-823b-0bfccc1716ff` (15 May 2026). Its source root is `/service`; check suites are enabled. It has one replica, a 4 GB memory limit, 2 CPU limit, and a 50 GB volume mounted at `/app/data`. No checker healthcheck path is configured. The site has `/healthz` configured.

The site calls `http://instagram-dupe-checker:8080/predict` over private networking, only during image submission on `/apps/instagram-dupe-checker`. It sends a multipart file field named `image` and expects JSON containing `similar_images`, with rank and image_base64 used for rendering. Timeouts and non-200 responses become an error displayed on this page, with a two-minute timeout. A JSON response with an unexpected structure can instead cause an unmatched case and crash that user's LiveView. This integration is not a site startup dependency. A checker deployment should mainly affect the checker feature; sharing a Railway project does not make the three services one process or one deployment.

Observed health: site `/healthz` returned HTTP 200; checker public `/openapi.json` returned HTTP 502 twice, with Railway's “Application failed to respond” response. Public domain target port is 8080; checker variables are HOST=`::`, PORT=`8080`, SOURCE=`remote`. These values do not establish the reason for the 502. Private prediction requests have not been verified, so the public failure alone does not prove the site's feature is broken.

Bounded production build and runtime log queries returned no entries. SSH version inspection could not proceed because there is no registered SSH key. Live installed versions therefore remain unconfirmed. Docker is installed locally but its daemon is not running. No image was submitted to production: that path can upload candidates when enabled, and submitting through the site can send a Pushover notification.

## Main finding: requirement updates do not update the installed packages

Every Python PR changes one lower bound in `service/pyproject.toml`, leaving `service/uv.lock` untouched. The Dockerfile executes `uv sync --frozen` twice. Frozen mode trusts the lockfile without checking whether it satisfies the current manifest; see [uv locking and syncing](https://docs.astral.sh/uv/concepts/projects/sync/).

In an isolated copy of committed service files, `uv tree --frozen --offline --depth 1` succeeded and showed:

| Package | Locked | Current manifest minimum |
|---|---:|---:|
| boto3 | 1.35.43 | 1.37.4 |
| fastapi | 0.115.2 | 0.115.10 |
| fastapi-structlog | 0.5.0 | 0.6.1 |
| numpy | 2.1.2 | 2.2.3 |
| pillow | 11.0.0 | 11.1.0 |
| pydantic | 2.9.2 | 2.10.6 |
| python-multipart | 0.0.12 | 0.0.20 |
| structlog | 24.4.0 | 25.1.0 |
| torch | 2.4.1 | 2.6.0 |
| torchvision | 0.19.1 | 0.21.0 |
| uvicorn | 0.32.0 | 0.34.0 |

Thus the problem predates the open PRs. Manifest-only merges would not deliver the intended upgrades through this Docker build. A later lock regeneration could introduce many accumulated upgrades at once. `uv lock --check --offline` attempted resolution and failed because the isolated cache had no boto3; this was not a complete online resolution test.

CI only builds the Docker image. It downloads/saves model weights during the build, but does not start FastAPI, load the mounted dataset, test cached embeddings, or send a multipart prediction. #18 has a successful build check; the other eleven PRs report no checks. Their absence is not evidence of passing. GitHub reports main has no classic branch protection, and its ruleset list was empty.

## PR decisions

| PR | Proposed change | Assessment and action |
|---|---|---|
| [#18](https://github.com/jesse-c/instagram-image-already-posted-check/pull/18) | actions/checkout 6 → 7 | Low application risk; only changes CI checkout. Build passed and PR is mergeable. Reasonable first merge once deployment readiness is understood. Source changes may still trigger a checker deployment; no watch patterns are configured. |
| [#6](https://github.com/jesse-c/instagram-image-already-posted-check/pull/6) | Runtime Python 3.12 → 3.14 | Hold as written. Builder remains Python 3.12 and copies its virtualenv and native packages into a 3.14 runtime; manifest also requires 3.12. Rebuild both stages with the same supported Python only as a separate, tested migration. |
| [#10](https://github.com/jesse-c/instagram-image-already-posted-check/pull/10), [#16](https://github.com/jesse-c/instagram-image-already-posted-check/pull/16) | Torch ≥2.11, torchvision ≥0.26 | Highest risk when actually installed. Update together to a verified compatible pair, regenerate lock, and test existing embeddings and representative rankings. |
| [#13](https://github.com/jesse-c/instagram-image-already-posted-check/pull/13) | NumPy ≥2.4.4 | Test with the chosen ML stack, including tensor/NumPy conversions, cached embeddings, and rankings. |
| [#15](https://github.com/jesse-c/instagram-image-already-posted-check/pull/15), [#12](https://github.com/jesse-c/instagram-image-already-posted-check/pull/12), [#11](https://github.com/jesse-c/instagram-image-already-posted-check/pull/11), [#17](https://github.com/jesse-c/instagram-image-already-posted-check/pull/17) | FastAPI, Pydantic, multipart, Uvicorn | Medium risk when installed. Validate multipart parsing, response schema, lifespan readiness, IPv6 binding and site upload behavior together. |
| [#8](https://github.com/jesse-c/instagram-image-already-posted-check/pull/8), [#14](https://github.com/jesse-c/instagram-image-already-posted-check/pull/14) | fastapi-structlog, structlog | Lower functional risk, but settings and logging setup run at import/startup. Check existing BaseSettingsModel/LogSettings/setup_logger usage against the resolved versions. |
| [#9](https://github.com/jesse-c/instagram-image-already-posted-check/pull/9) | boto3 ≥1.42.88 | Lower API-change risk for the simple S3 operations, but SOURCE=remote means S3 and credentials are on the startup path. Test dataset download with the resolved SDK. |

Risk ratings for the Python PRs describe installing their intended versions. As written, all ten leave the old lockfile in place.

## Concrete ML compatibility concern

The service calls `torch.load(embedding_file)` without an explicit loading policy. Its image embedding generation converts tensors to NumPy arrays and saves those values using `torch.save`. PyTorch changed `torch.load` to default to `weights_only=True` starting in 2.6; NumPy objects can require explicit allowlisting or conversion. See [PyTorch serialization guidance](https://docs.pytorch.org/docs/stable/notes/serialization.html). This is a specific startup failure risk when moving from the locked Torch 2.4.1 to an actually installed newer release.

The types of the real volume/S3 cache entries were not inspected. Validate them before choosing a migration. Prefer a consistent tensor cache format and controlled migration on copied data; do not broadly disable safe loading of arbitrary files. The model state dictionary and dataset embeddings are different artifacts and need separate checks.

The local checkout also contains uncommitted bfloat16/inference-mode and garbage-collection changes. These are not present in the production commit and should be evaluated separately, especially when comparing ranking stability. Existing user changes were left untouched.

## Safe sequence

1. Verify one successful prediction through the existing site's private integration and investigate the public 502. Add a readiness endpoint that responds successfully only after model and dataset loading finishes, and configure Railway to use it.
2. Establish one authoritative service lockfile. Reconcile existing minimums deliberately, use `uv sync --locked` to reject stale locks, and keep Python 3.12 for this dependency work. Pin the uv builder version/digest to make rebuild behavior reproducible.
3. Prepare small resolved update sets: logging/S3, API/upload stack, then Torch/torchvision/NumPy. Review transitive lock changes, not just manifest lines. Configure Dependabot or an alternative update workflow to maintain uv.lock and group the ML pair.
4. For each set, build the production image, start it with representative copied images/embeddings, and check multipart response fields, base64 image decoding, ranking stability, startup time, memory and request duration. Exercise the actual site's upload flow against an isolated environment before promotion.
5. Use a separate test volume/S3 data copy; preserve the production volume and cache during testing. Existing PR environments are listed in Railway, but their latest checker deployments are REMOVED, so their existence is not a current passing integration test.
6. Before promotion, preserve the known working deployment/image and verify rollback availability plus volume backup/recovery. A single replica with a mounted volume and dataset loading can have deployment interruption; do not assume zero downtime. Roll back code/image if needed, and restore data separately if a cache migration changed it.

No live version audit, cache compatibility run, or end-to-end upload succeeded during this assessment; those remain prerequisites to calling the dependency upgrades safe.
