"""Check a running local service against recorded production predictions."""

import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    predictions = baseline["predictions"]
    records = []
    for prediction in predictions:
        path = args.data_dir / "images" / prediction["query"]
        boundary = "instagram-upgrade-test-boundary"
        body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{path.name}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()
            + path.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        request = urllib.request.Request(
            args.base_url + "/predict",
            data=body,
            headers={"Content-Type": "multipart/form-data; boundary=" + boundary},
        )
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=120) as response:
            matches = json.load(response)["similar_images"]
        elapsed = time.monotonic() - start
        names = [Path(match["filename"]).stem for match in matches]
        if names != prediction["top5"]:
            raise AssertionError(f"Ranking mismatch for {path.name}: {names}")
        delta = max(
            abs(match["similarity_percentage"] - expected)
            for match, expected in zip(matches, prediction["scores"], strict=True)
        )
        if delta > 0.001:
            raise AssertionError(f"Score drift {delta} exceeds 0.001 for {path.name}")
        for index, match in enumerate(matches, start=1):
            assert match["rank"] == index
            contents = base64.b64decode(match["image_base64"], validate=True)
            assert (
                contents == (args.data_dir / "images" / match["filename"]).read_bytes()
            )
        records.append(
            {
                "query": path.name,
                "rankings_match": True,
                "max_score_delta": delta,
                "seconds": elapsed,
                "returned_images_match": True,
            }
        )
    result = {
        "base_url": args.base_url,
        "queries": len(records),
        "max_score_delta": max(r["max_score_delta"] for r in records),
        "max_request_seconds": max(r["seconds"] for r in records),
        "predictions": records,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
