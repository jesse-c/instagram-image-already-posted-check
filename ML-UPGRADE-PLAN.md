# ML loading verification and upgrade plan

## Implementation update

The compatibility fix and dependency update have been implemented. Runtime
dependencies now pin the versions proposed by the ten Python PRs, plus Pillow
13.0.0; the lockfile has been resolved and checked against that manifest. Python
remains 3.12, the uv builder is pinned to 0.14.0, and Linux uses CPU-only Torch
wheels. Both Docker stages use the same Python base. CI runs Linux regression
tests before producing the runtime image. Dependabot now updates uv.lock and
groups Torch/torchvision/NumPy. Python minor/major Docker jumps are excluded.

New cache writes use `embeddings_resnet50_v2` and leave the original cache intact.
They are validated, atomic float32 tensors. Invalid or missing caches regenerate
from JPEGs with safe loading retained; an unrecoverable image fails startup.
Model V1 weights and preprocessing remain unchanged. The pre-existing bfloat16
optimization is preserved as an explicit `MODEL_PRECISION=bfloat16` option;
float32 is the rollout default. Inference mode is entered inside its worker
thread rather than outside `asyncio.to_thread`.

Full Linux HTTP validation against the production S3 copy passed: 20/20 exact
top-five rankings, matching returned image bytes, maximum score difference
0.0000152587890625, and maximum request duration about 0.612 seconds under a
2-CPU/4-GB container limit. The personal site's actual compiled PredictionClient
also returned five results over IPv6 against this isolated service. Both IPv4
and IPv6 readiness requests returned 200. The IPv4 check initially reproduced
the IPv6-only Uvicorn binding failure; the service now supplies a dual-stack
listener. That fix explains the local failure but the production public 502
must still be verified after rollout.

The production volume backup completed: `6c2c749f-ba87-402f-bd91-8fc0c09503fd`,
named “Before validated ML dependency upgrade”, taken 28 December 2026,
1,383 MB, kept until deleted. The existing deployment is
`3c8ce4e4-d599-45a3-823b-0bfccc1716ff`, commit
`13105c59c7adce4757cde2a29f86a074ddf5bd07`; Railway reported rollback available.
The baseline has no readiness path. On rollback, also clear the new Railway
healthcheck/config-file setting if the old image has no `/healthz` route.
Readiness and Dockerfile settings are managed directly through Railway service
settings. No legacy `railway.json` is introduced: Railway's published hard cutoff
for that format is 1 January 2027. See
[Railway config documentation](https://docs.railway.com/config-as-code).
Code rollback does not require changing or deleting either cache directory;
the old code continues to use `embeddings_resnet50`.

Evidence: `assessment/linux-production-http.json`, Linux Docker regression
tests, and `scripts/check_prediction_http.py`. Earlier sections below retain
the original investigation and plan for context.

Verified 28 December 2026 against committed service code at `13105c59c7adce4757cde2a29f86a074ddf5bd07`. No application changes, production writes, merges, or deployments were made.

## Result

### Production S3 verification completed

Follow-up on 28 December 2026: the existing AWS `personal` profile provided read access. Production configuration points to bucket `s3://instagram-image-already-posted-check` in `eu-west-1`, with `SOURCE=remote`. The service downloads `images/` and `embeddings_resnet50/` into the Railway volume mounted at `/app/data`. Model weights are baked into the Docker image separately.

Both prefixes were downloaded, read-only, to `/private/tmp/instagram-production-dataset`. They contain 1,399 JPEGs, 20 MP4s (ignored by the service), and 1,399 embeddings, totaling 308,653,770 bytes. Every JPEG has a matching embedding. All sizes matched the S3 inventory; all JPEG and embedding MD5 values matched their S3 ETags. Two MP4 objects have multipart ETags, which were not treated as whole-file MD5 values. Every production S3 embedding is byte-for-byte identical to the previously tested local service cache.

Using this fresh production S3 copy, both the baseline and candidate loaded all 1,399 embeddings, combined the dataset successfully, and passed the committed service's actual `load_dataset_local()` method. The committed `compare_new_image()` method passed for 20 images on both stacks: all 20 top-five filename rankings were identical and every returned base64 image decoded and passed image verification. The maximum corresponding top-five score difference was `0.00000762939453125`. The original NumPy generation failure and the successful tensor-format roundtrip were reproduced with this data too.

Results: `assessment/production-ml-baseline.json`, `assessment/production-ml-candidate.json`, and `assessment/production-ml-summary.json`. The local probe now accepts `--data-dir` and `--queries`, for example:

```sh
python scripts/check_ml_compatibility.py \
  --data-dir /private/tmp/instagram-production-dataset \
  --queries 20 \
  --weights /path/to/resnet50-0676ba61.pth \
  --output /tmp/production-compatibility.json
```

This closes the production S3 cache-format uncertainty. It does not inspect extra/stale files that might exist only on the live Railway volume, or prove Linux/HTTP/private-network behavior. The running container's weights were not exported; the verified checkpoint is the existing local legacy ResNet50 V1 artifact. No production objects or service configuration were changed. The initial credential-access limitation described below is historical and was resolved by using the existing local AWS profile.

The earlier model-loading concern is narrower than initially suspected. The existing local ResNet weights and all 1,399 local service embeddings load successfully with Torch 2.11.0, torchvision 0.26.0, and NumPy 2.4.4. Retraining is not indicated.

There is a confirmed bug in creating new embeddings: committed `get_image_embeddings` returns a NumPy array. The combiner expects tensors, and the newer default safe loader rejects that NumPy object after `torch.save`. Existing local caches are already tensors, so they do not encounter that failure.

## Verification

Two isolated Python 3.12.8 environments were tested, with Pillow held at 11.0.0 to isolate the ML changes:

| Check | Baseline: Torch 2.4.1 / vision 0.19.1 / NumPy 2.1.2 | Candidate: Torch 2.11.0 / vision 0.26.0 / NumPy 2.4.4 |
|---|---|---|
| Load existing ResNet50 state dictionary, strict key/shape validation | Pass | Pass |
| Load all 1,399 local service cache entries with `weights_only=True` | Pass | Pass |
| Validate finite tensors with 2,048 elements | Pass | Pass |
| Combine/normalize dataset into shape `[1399, 2048]` | Pass | Pass |
| Infer five matching JPEG queries | Pass | Pass |
| Top-five filenames/order vs baseline | Reference | Identical for all five |
| Reload newly generated NumPy embedding with default `torch.load` | Pass | Fails with `UnpicklingError` |
| Combine newly generated NumPy embedding | Fails: ndarray has no `.dim()` | Same failure |
| Convert generated embedding to float32 CPU tensor, save, safe-load, combine | Pass | Pass |

Maximum absolute difference among corresponding top-five raw scores was `0.0000057220458984375`. These are the service's existing dot-product scores, not calibrated percentages. Five queries demonstrate a useful regression baseline, not comprehensive ranking equivalence.

Weights tested: cached `resnet50-0676ba61.pth`, SHA-256 `0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a`. This is the legacy ResNet50 V1 checkpoint used by `pretrained=True`. Both the service and model local embedding directories contain 1,399 files; static inspection found tensor serialization in every file in both directories. The runtime load test covered the service directory.

The probe extracts the actual committed service class without importing FastAPI or starting the S3 loader. It runs its preprocessing, postprocessing, combiner and asynchronous embedding generation, and mirrors its score calculation. It tests the existing weight state dictionary directly with strict loading. It does not exercise full FastAPI startup, the live volume, S3 download, the site client, or the local uncommitted bfloat16 changes.

Tests ran on macOS CPU, not Railway Linux. A production S3 sampling attempt could not proceed because required credentials were not readable through Railway; no S3 objects were downloaded. The local cache is not proven identical to production. Production SSH inspection remains unavailable without a registered key.

Torch 2.11 and torchvision 0.26 are a supported pair according to the [official torchvision compatibility table](https://github.com/pytorch/vision#installation). The safe-loading default change is documented in [PyTorch serialization guidance](https://docs.pytorch.org/docs/stable/notes/serialization.html).

## Proposed changes, in order

### 1. Fix cache generation on the existing ML stack

Prepare a focused compatibility PR before upgrading dependencies:

- Keep model inference and generated features as float32 CPU tensors throughout dataset generation/loading. Remove the NumPy conversion from the stored embedding path. NumPy conversion can remain at the final sorting/response boundary where needed.
- Save a detached, contiguous, one-dimensional tensor with exactly 2,048 finite float32 values. Validate shape/type/finiteness before adding it to the dataset.
- Load model state dictionaries and cache entries explicitly with `weights_only=True, map_location="cpu"`. Do not introduce a fallback to unrestricted pickle loading.
- Preserve the existing valid tensor caches. If a legacy NumPy or invalid cache is encountered, recompute from its source image, write the replacement atomically, and log a clear count. Fail startup with a useful diagnostic if an image cannot be recovered; do not silently serve an incomplete dataset.
- Use an explicit `ResNet50_Weights.IMAGENET1K_V1` selection instead of deprecated `pretrained=True`. Keep the checkpoint, resize/crop and normalization unchanged. Do not change to `DEFAULT`, which can select different weights.
- Add meaningful regression coverage for existing tensor caches, missing-cache generation, NumPy-cache rejection/recovery, strict model loading, and the multipart response schema.

Keep the local bfloat16/inference-mode changes separate from this PR. They change numerical behavior and should have their own ranking/performance assessment.

### 2. Make dependency installation explicit and reproducible

- Keep Python 3.12 in both Docker stages; leave Python 3.14 PR #6 out of this work.
- Reconcile the existing manifest/lock discrepancy separately. A fresh solve currently has to satisfy many minimums above the installed lock versions; therefore simply regenerating the lock can upgrade the whole service. Review that change explicitly before attributing results to the ML upgrade.
- Once the baseline manifest and lock agree, prepare the ML upgrade together: Torch 2.11.0, torchvision 0.26.0 and NumPy 2.4.4. Resolve and review the Linux lock entries and transitive dependencies. Bound requirements so rebuilding does not silently select a later ML release. The existing requirement-only PRs #10, #16 and #13 can be superseded by this combined PR.
- Change Docker installation to `uv sync --locked` so a stale lock fails validation. Pin the uv builder image/version for reproducibility.
- Preserve unrelated resolved versions during the ML comparison. The experiments held Pillow at the locked 11.0.0 for isolation; this is a test control, not a recommendation to retain an old Pillow release indefinitely. Evaluate other package updates separately.

### 3. Prove the upgrade in Linux with production-shaped data

- Completed for production S3 images and embeddings: a read-only copy, inventory, local checksums, safe loading of every embedding, and exact comparison to the local cache. Inspect the live volume for any additional files and verify the running container's weight checksum before promotion.
- Test the compatibility fix first, then the updated stack, in a Linux container built by the production Dockerfile. Use separate storage and copied images/caches; do not attach the production volume or let the test overwrite the production S3 cache.
- Run full startup to completion and one actual multipart prediction from the site's client. Require the same response fields, valid base64 JPEGs, and the expected number of results. Confirm private IPv6 networking and HOST/PORT behavior.
- Test both a warm cache and a missing-cache scenario. The latter must create a tensor that survives restart and produces a prediction successfully.
- Expand the five-image comparison with representative images, near duplicates, crops, and different orientations. Record full top-five results and score changes. Investigate any ranking change before promotion; define the acceptable tolerance from the baseline rather than relying on exact floating-point equality.
- Measure startup duration, peak memory and request latency against the current 4 GB / 2 CPU service limits and the site's two-minute request timeout.
- Add a readiness route which becomes healthy only after weights and dataset are ready. Configure Railway to check it. Resolve or explain the current public HTTP 502 and verify the private prediction path before declaring the baseline healthy.

### 4. Promote with a reversible cache change

- Back up the volume and preserve the current deployable image and deployment reference. Check rollback availability before promotion.
- Prefer a versioned cache directory/S3 prefix for any regenerated entries so rollback can select the old cache. Update both the remote download prefix and local directory consistently; otherwise startup could overwrite new tensors with legacy S3 files. Avoid changing the original cache in place during the first rollout.
- Promote the compatibility fix and validated ML stack in controlled steps, checking readiness and a site prediction after each. Plan for startup interruption with the single replica and attached volume.
- Roll back the image and cache configuration together if readiness, prediction correctness, latency, or memory checks fail. Existing valid tensor caches should not need migration or recomputation.

## Reproduction artifacts

`scripts/check_ml_compatibility.py` is the read-only probe. Run it using a Python environment with the selected Torch/torchvision/NumPy/Pillow versions and provide the existing checkpoint:

```sh
python scripts/check_ml_compatibility.py \
  --weights /path/to/resnet50-0676ba61.pth \
  --output /tmp/ml-compatibility-results.json
```

Recorded outputs are in `assessment/ml-baseline.json` and `assessment/ml-candidate.json`. These record installed ML versions and the committed source SHA. They are compatibility evidence, not full service acceptance tests.
