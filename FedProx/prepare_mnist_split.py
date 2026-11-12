"""MNIST를 Project 1 PDF 예시대로 분할합니다 (Python 3.6 / NumPy 1.14 호환).

FedProx 프로젝트의 main.py 옆에 이 파일을 놓고 실행하세요.
    python prepare_mnist_split.py
    python prepare_mnist_split.py --samples-per-client 2400 --seed 42

원본 MNIST 학습/시험 구분을 유지하며, 학습 데이터에서만 클라이언트를
추출합니다. NPZ의 x는 0~255 uint8 이미지입니다. 실제 학습 시에만
float32로 바꾸고 동일한 전처리를 적용하세요.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np


MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
CLIENT_DIGITS = {
    "C1": [0, 1, 2],
    "C2": [3, 4, 5],
    "C3": [6, 7, 8, 9],
    "C4": [0, 1, 2],
    "C5": [3, 4, 5],
    "C6": [6, 7, 8, 9],
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_mnist(cache_path):
    """공식 Keras MNIST 파일을 캐시하고, 숫자 배열만 읽습니다."""
    if not cache_path.is_file():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        partial = cache_path.with_suffix(".npz.part")
        print("Downloading MNIST: " + MNIST_URL, flush=True)
        try:
            with urlopen(MNIST_URL, timeout=45) as response:
                with partial.open("wb") as destination:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        destination.write(chunk)
            # 설치 중 끊긴 파일을 정상 캐시로 취급하지 않습니다.
            with np.load(str(partial), allow_pickle=False) as data:
                if not {"x_train", "y_train", "x_test", "y_test"}.issubset(data.files):
                    raise ValueError("Downloaded file is not a MNIST NPZ archive.")
            partial.replace(cache_path)
        except Exception:
            if partial.is_file():
                partial.unlink()
            raise

    with np.load(str(cache_path), allow_pickle=False) as data:
        x_train = data["x_train"].copy()
        y_train = data["y_train"].copy()
        x_test = data["x_test"].copy()
        y_test = data["y_test"].copy()

    for name, images, labels, expected in [
        ("train", x_train, y_train, 60000),
        ("test", x_test, y_test, 10000),
    ]:
        if images.shape != (expected, 28, 28) or labels.shape != (expected,):
            raise ValueError("Unexpected MNIST {} shape: {}, {}".format(
                name, images.shape, labels.shape))
        if images.dtype != np.uint8 or labels.dtype.kind not in "iu":
            raise ValueError("Unexpected MNIST {} dtype.".format(name))
        if set(np.unique(labels).tolist()) != set(range(10)):
            raise ValueError("MNIST {} must contain digits 0 through 9.".format(name))
    return x_train, y_train, x_test, y_test


def partition_indices(y_train, samples_per_client, seed):
    """숫자별 인덱스 풀을 한 번 섞고, 사용한 부분은 다시 배정하지 않습니다."""
    if samples_per_client < 4:
        raise ValueError("samples-per-client must be at least 4.")
    if seed < 0 or seed > 2 ** 32 - 1:
        raise ValueError("seed must be between 0 and 2**32 - 1.")

    rng = np.random.RandomState(seed)
    pools = {}
    used = dict((digit, 0) for digit in range(10))
    for digit in range(10):
        pools[digit] = np.flatnonzero(y_train == digit).astype(np.int64)
        rng.shuffle(pools[digit])

    partitions = {}
    for client in sorted(CLIENT_DIGITS):
        digits = CLIENT_DIGITS[client]
        base, remainder = divmod(samples_per_client, len(digits))
        selected = []
        for position, digit in enumerate(digits):
            count = base + int(position < remainder)
            start = used[digit]
            end = start + count
            if end > len(pools[digit]):
                raise ValueError("Not enough digit {} samples; reduce samples-per-client.".format(digit))
            selected.append(pools[digit][start:end])
            used[digit] = end
        indices = np.concatenate(selected)
        rng.shuffle(indices)
        partitions[client] = indices

    # PDF의 핵심 조건: 표본 수 동일, 지정 숫자만 보유, 원본 이미지 재사용 없음.
    all_indices = np.concatenate([partitions[c] for c in sorted(CLIENT_DIGITS)])
    if len(np.unique(all_indices)) != len(all_indices):
        raise RuntimeError("An original training index was assigned more than once.")
    for client, indices in partitions.items():
        if len(indices) != samples_per_client:
            raise RuntimeError("Incorrect sample count for " + client)
        if set(np.unique(y_train[indices]).tolist()) != set(CLIENT_DIGITS[client]):
            raise RuntimeError("Incorrect digit set for " + client)
    return partitions


def save_partition(output_dir, cache_path, arrays, partitions, samples_per_client, seed):
    x_train, y_train, x_test, y_test = arrays
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": "MNIST",
        "source_url": MNIST_URL,
        "source_sha256": sha256(cache_path),
        "seed": seed,
        "rng": "numpy.random.RandomState (MT19937)",
        "samples_per_client": samples_per_client,
        "total_training_samples": samples_per_client * len(CLIENT_DIGITS),
        "unused_training_samples": int(len(y_train) - samples_per_client * len(CLIENT_DIGITS)),
        "stored_image_shape": [28, 28],
        "stored_image_dtype": "uint8",
        "stored_pixel_range": [0, 255],
        "training_preprocessing": "Not applied. Apply the same preprocessing when loading for training.",
        "clients": {},
        "common_test": {
            "file": "common_test.npz",
            "source_split": "official_test",
            "num_samples": int(len(y_test)),
            "digit_counts": dict((str(d), int(np.sum(y_test == d))) for d in range(10)),
        },
    }
    rows = []
    for client in sorted(CLIENT_DIGITS):
        indices = partitions[client]
        labels = y_train[indices]
        counts = dict((str(d), int(np.sum(labels == d))) for d in range(10))
        filename = client + ".npz"
        np.savez_compressed(str(output_dir / filename),
                            x=x_train[indices], y=labels, source_indices=indices)
        manifest["clients"][client] = {
            "file": filename,
            "source_split": "official_train",
            "digits": CLIENT_DIGITS[client],
            "num_samples": int(len(indices)),
            "digit_counts": counts,
            "source_indices": indices.tolist(),
        }
        rows.append([client, len(indices)] + [counts[str(d)] for d in range(10)])
        print("{}: {} samples; {}".format(client, len(indices),
              ", ".join("{}: {}".format(d, counts[str(d)]) for d in CLIENT_DIGITS[client])))

    # 공통 시험 데이터는 클라이언트마다 복제하지 않고 하나만 저장합니다.
    np.savez_compressed(str(output_dir / "common_test.npz"), x=x_test, y=y_test,
                        source_indices=np.arange(len(y_test), dtype=np.int64))
    with (output_dir / "split_manifest.json").open("w", encoding="utf-8") as destination:
        json.dump(manifest, destination, ensure_ascii=False, indent=2)
        destination.write("\n")
    with (output_dir / "distribution.csv").open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(["client_id", "num_samples"] + ["digit_{}".format(d) for d in range(10)])
        writer.writerows(rows)
    print("Common test: {} samples (digits 0-9)".format(len(y_test)))
    print("Training-index overlap: 0")
    print("Saved to: " + str(output_dir.resolve()))


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Split MNIST into six non-IID clients as specified in Project 1.")
    parser.add_argument("--samples-per-client", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mnist", type=Path,
                        default=project_dir / "data" / "mnist" / "raw" / "mnist.npz")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    # 잘못된 설정은 다운로드 전에 검사합니다.
    if args.samples_per_client < 4 or not 0 <= args.seed <= 2 ** 32 - 1:
        parser.error("samples-per-client must be >= 4; seed must be in [0, 2**32 - 1].")
    output_dir = args.output or (project_dir / "data" / "mnist" /
                                "project_split_seed{}_n{}".format(args.seed, args.samples_per_client))
    arrays = load_mnist(args.mnist)
    partitions = partition_indices(arrays[1], args.samples_per_client, args.seed)
    save_partition(output_dir, args.mnist, arrays, partitions, args.samples_per_client, args.seed)


if __name__ == "__main__":
    main()
