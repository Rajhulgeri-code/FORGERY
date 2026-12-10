from pathlib import Path

from backend.ml.signature_experiment import SignatureSample, load_signature_samples, split_by_signer


def test_signature_split_keeps_signers_disjoint_and_balanced():
    samples = [
        SignatureSample(Path(f"{signer}-{label}.jpg"), str(signer), label)
        for signer in range(20)
        for label in (0, 1)
    ]

    splits = split_by_signer(samples, seed=7)
    signer_sets = {
        name: {sample.signer_id for sample in rows}
        for name, rows in splits.items()
    }

    assert signer_sets["train"].isdisjoint(signer_sets["val"])
    assert signer_sets["train"].isdisjoint(signer_sets["test"])
    assert signer_sets["val"].isdisjoint(signer_sets["test"])
    assert all({sample.label for sample in rows} == {0, 1} for rows in splits.values())


def test_signature_loader_uses_folder_labels_and_signer_ids(tmp_path):
    for folder_name in ("001", "001_forg"):
        folder = tmp_path / folder_name
        folder.mkdir()
        (folder / "sample.jpg").write_bytes(b"test")

    samples = load_signature_samples(tmp_path)

    assert {(sample.signer_id, sample.label) for sample in samples} == {("001", 0), ("001", 1)}
