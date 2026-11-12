"""Project 1 NPZ 분할을 원본 FedProx의 dataset 형식으로 연결합니다."""

import json
from pathlib import Path

import numpy as np


def read_arrays(path):
    with np.load(str(path), allow_pickle=False) as data:
        x = data["x"].copy()
        y = data["y"].copy()
        indices = data["source_indices"].copy()
    if x.shape != (len(y), 28, 28) or y.ndim != 1:
        raise ValueError("Unexpected x/y shape in " + str(path))
    if x.dtype != np.uint8 or y.dtype.kind not in "iu":
        raise ValueError("Expected uint8 images and integer labels in " + str(path))
    if indices.shape != y.shape or indices.dtype.kind not in "iu":
        raise ValueError("Invalid source indices in " + str(path))
    if np.any(y < 0) or np.any(y > 9):
        raise ValueError("Labels must be digits 0 through 9.")
    # 원본 mnist.mclr 모델: 입력은 [표본 수, 784], 정답은 int64입니다.
    # 모든 클라이언트와 공통 시험 데이터에 같은 전처리를 적용합니다.
    features = x.reshape(len(y), 784).astype(np.float32) / np.float32(255.0)
    return {"x": features, "y": y.astype(np.int64)}, indices


def load_pdf_mnist(data_dir):
    """(원본 dataset 튜플, 공통 시험 데이터, 분할 manifest)를 반환합니다.

    dataset = (users, groups, train_data, test_data)
    train_data['C1'] = {'x': float32 배열, 'y': int64 배열}
    groups는 비워 둡니다. 엣지 배정은 이후 별도로 연결합니다.
    """
    data_dir = Path(data_dir)
    with (data_dir / "split_manifest.json").open(encoding="utf-8") as source:
        manifest = json.load(source)
    users = sorted(manifest["clients"])
    if users != ["C1", "C2", "C3", "C4", "C5", "C6"]:
        raise ValueError("This example expects clients C1 through C6.")

    train_data = {}
    used_indices = set()
    for client_id in users:
        entry = manifest["clients"][client_id]
        data, indices = read_arrays(data_dir / entry["file"])
        count = len(data["y"])
        if count != entry["num_samples"] or count != manifest["samples_per_client"]:
            raise ValueError("Sample count mismatch for " + client_id)
        if indices.tolist() != entry["source_indices"]:
            raise ValueError("Manifest/source index mismatch for " + client_id)
        client_indices = set(indices.tolist())
        if len(client_indices) != count or used_indices.intersection(client_indices):
            raise ValueError("A training source index was used more than once.")
        used_indices.update(client_indices)
        if set(np.unique(data["y"]).tolist()) != set(entry["digits"]):
            raise ValueError("Digit set mismatch for " + client_id)
        for digit in range(10):
            if int(np.sum(data["y"] == digit)) != entry["digit_counts"][str(digit)]:
                raise ValueError("Digit count mismatch for " + client_id)
        train_data[client_id] = data
        print("{}: x={}, y={}, digits={}".format(
            client_id, data["x"].shape, data["y"].shape, entry["digits"]))

    test_entry = manifest["common_test"]
    common_test, test_indices = read_arrays(data_dir / test_entry["file"])
    if len(common_test["y"]) != test_entry["num_samples"]:
        raise ValueError("Common test sample count mismatch.")
    if set(np.unique(common_test["y"]).tolist()) != set(range(10)):
        raise ValueError("Common test data must contain all ten digits.")
    if len(np.unique(test_indices)) != len(test_indices):
        raise ValueError("Duplicate common test indices.")
    # 원본 Client는 클라이언트마다 시험 데이터를 요구합니다.
    # 모든 클라이언트가 동일한 공통 시험 데이터를 사용하게 연결합니다.
    # 파일은 하나만 보관합니다. 원본 Client 생성 시에는 배열 사본이 만들어집니다.
    test_data = dict((client_id, common_test) for client_id in users)
    dataset = (users, [], train_data, test_data)
    print("Common test: x={}, y={}".format(common_test["x"].shape, common_test["y"].shape))
    return dataset, common_test, manifest
