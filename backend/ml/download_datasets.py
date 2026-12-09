"""Download and inventory the banking/forensics datasets named in the research proposal.

The Kaggle downloads are public dataset archives. License and terms should be reviewed
before distribution or commercial use. The script never overwrites an existing extract.
"""
from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

from backend.app.config import settings


DATASETS = {
    "synthetic_cards": {
        "source": "Local VeriDoc synthetic generator",
        "url": "",
        "destination": "synthetic_cards",
        "license": "Generated locally by this project",
    },
    "casia_v2": {
        "source": "Kaggle public mirror - sophatvathana/casia-dataset (CASIA v1/v2 mirror)",
        "url": "https://www.kaggle.com/api/v1/datasets/download/sophatvathana/casia-dataset",
        "destination": "casia_v2",
        "license": "Unknown; review Kaggle dataset terms",
    },
    "idrbt_cheques": {
        "source": "Kaggle - IDRBT Cheque Image Dataset",
        "url": "https://www.kaggle.com/api/v1/datasets/download/jdranpariya/cheque-data",
        "destination": "idrbt_cheques",
        "license": "Unknown; review Kaggle dataset terms",
    },
    "signature_verification": {
        "source": "Kaggle - Signature Verification Dataset",
        "url": "https://www.kaggle.com/api/v1/datasets/download/akashgundu/signature-verification-dataset",
        "destination": "signature_verification",
        "license": "Unknown; review Kaggle dataset terms",
    },
    "bank_checks_segmentation": {
        "source": "Kaggle - BCSD Bank Checks Segmentation Database",
        "url": "https://www.kaggle.com/api/v1/datasets/download/saifkhichi96/bank-checks-signatures-segmentation-dataset",
        "destination": "bank_checks_segmentation",
        "license": "CC0: Public Domain",
    },
    "synthetic_cheques": {
        "source": "Local VeriDoc synthetic cheque generator",
        "url": "",
        "destination": "synthetic_cheques",
        "license": "Generated locally by this project",
    },
}


def _download(url: str, archive: Path) -> bool:
    archive.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            if response.status not in (200, 206):
                print(f"Download failed: HTTP {response.status}")
                return False
            with archive.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
        return True
    except Exception as exc:
        print(f"Download failed for {url}: {exc}")
        if archive.exists():
            archive.unlink()
        return False


def download_external_datasets(names: list[str] | None = None) -> dict:
    external_root = settings.DATASET_DIR / "external"
    external_root.mkdir(parents=True, exist_ok=True)
    selected = names or list(DATASETS.keys())
    report_path = external_root / "dataset_sources.json"
    report = {"datasets": {}, "external_root": str(external_root)}
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report.setdefault("datasets", {})
        except Exception:
            pass

    for name in selected:
        meta = DATASETS[name]
        destination = external_root / meta["destination"]
        entry = {"source": meta["source"], "license": meta["license"], "downloaded": False}
        if not meta["url"]:
            entry["downloaded"] = destination.exists()
            entry["note"] = "Generated locally; run dataset_gen.py"
            report["datasets"][name] = entry
            continue

        if any(destination.rglob("*")):
            entry["downloaded"] = True
            entry["note"] = "Already extracted"
        else:
            archive = external_root / f"{name}.zip"
            print(f"Downloading {name}: {meta['source']}", flush=True)
            if _download(meta["url"], archive):
                destination.mkdir(parents=True, exist_ok=True)
                try:
                    with zipfile.ZipFile(archive) as zf:
                        zf.extractall(destination)
                    entry["downloaded"] = True
                    entry["note"] = "Downloaded and extracted"
                except zipfile.BadZipFile:
                    entry["note"] = "Download is not a ZIP archive (authentication or access may be required)"
                finally:
                    if archive.exists():
                        archive.unlink()
        report["datasets"][name] = entry

    report_path = external_root / "dataset_sources.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Dataset source report saved to {report_path}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "datasets",
        nargs="*",
        choices=list(DATASETS.keys()),
        help="Optional dataset keys; downloads all when omitted.",
    )
    args = parser.parse_args()
    download_external_datasets(args.datasets or None)
