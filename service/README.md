# Service

This is a simple service that can be called, with an image, to receive a list of similar images.

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `SOURCE` | Dataset source: `local` or `remote` | `local` |
| `REGION_NAME` | AWS region for S3 | - |
| `BUCKET_NAME` | S3 bucket name | - |
| `PROFILE_NAME` | AWS profile name | - |
| `AWS_ACCESS_KEY_ID` | AWS access key | - |
| `AWS_SECRET_ACCESS_KEY` | AWS secret key | - |
| `AWS_SESSION_TOKEN` | Session token when using temporary AWS credentials | - |
| `UPLOAD` | Upload candidate images to S3 | `false` |
| `HOST` | Service host | `::` |
| `PORT` | Service port | `8800` |
| `MODEL_PRECISION` | `float32` (validated baseline) or opt-in `bfloat16` | `float32` |

### AWS S3 Structure

```
your-bucket/
├── images/                  # Original image dataset
│   ├── image1.jpg
│   └── image2.jpg
├── embeddings_resnet50/     # Pre-computed embeddings
│   ├── image1.pt
│   └── image2.pt
└── candidates/              # Uploaded comparison images
    └── candidate.jpg
```

## Cache compatibility and readiness

The service safely loads tensor embeddings with `weights_only=True` on CPU.
It validates 2,048 finite, nonzero features and writes float32 tensors atomically
to `data/embeddings_resnet50_v2/`. Existing valid tensors are copied from
`data/embeddings_resnet50/`; invalid or missing entries are regenerated from
their source JPEG. The original cache and S3 objects are never modified by this
migration. Startup fails if an image cannot be loaded or recovered.

`GET /healthz` returns 200 only after the model and complete dataset are ready.
Configure Railway's service settings to use this endpoint with a ten-minute
startup allowance (`healthcheckPath=/healthz`, `healthcheckTimeout=600`). Use the
Dockerfile builder with root directory `/service`. These settings are managed
directly because Railway's legacy JSON/TOML config is being retired.
`HOST=::` accepts both private IPv6 and public IPv4 connections.

## Development and validation

Use Python 3.12 and `uv sync --locked --group dev`, then `uv run --locked pytest`.
`uv.lock` is the only service lockfile; update it with the manifest and review transitive
changes. Linux uses CPU-only PyTorch wheels. Torch, torchvision and NumPy are
maintained together by Dependabot's uv ecosystem.

Build and test the production platform:

```sh
docker build --platform linux/amd64 --target test -t instagram-checker-tests .
docker build --platform linux/amd64 -t instagram-checker .
```

Keep `data/`, credentials, local virtualenvs and uploaded candidate files out of
the image. To check a running isolated container against the production S3 copy,
use `scripts/check_prediction_http.py` from the repository root. See
`ML-UPGRADE-PLAN.md` for validation evidence and rollout/rollback details.
