"""서버와 클라이언트 실행 프로그램이 함께 쓰는 기능 (Python 3.6 호환).

- 모델 파라미터 <-> 바이트 변환 (NumPy npz)
- 표본 수 가중 평균
- 통신 로그(comm.jsonl) 기록과 시간 측정 요청
"""

import io
import json
import threading
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import requests


def utc_now():
    return datetime.utcnow().isoformat(timespec="milliseconds") + "Z"


def load_json(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


# ----- 모델 파라미터 전송 -----

def params_to_bytes(params):
    """파라미터 배열 목록을 npz 바이트로 바꿉니다. 배열 순서는 p0, p1, ... 이름으로 보존합니다."""
    buffer = io.BytesIO()
    np.savez(buffer, **dict(("p{}".format(i), np.asarray(v)) for i, v in enumerate(params)))
    return buffer.getvalue()


def bytes_to_params(raw):
    """npz 바이트를 파라미터 배열 목록으로 되돌립니다. pickle은 허용하지 않습니다."""
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        names = list(data.files)
        expected = ["p{}".format(i) for i in range(len(names))]
        if sorted(names) != sorted(expected) or not names:
            raise ValueError("weights must contain arrays named p0, p1, ...")
        params = [data[name].copy() for name in expected]
    for value in params:
        if value.dtype.kind != "f" or not np.all(np.isfinite(value)):
            raise ValueError("weights must be finite floating-point arrays")
    return params


def same_shapes(params, reference):
    return len(params) == len(reference) and all(
        np.shape(a) == np.shape(b) for a, b in zip(params, reference))


# ----- 집계 -----

def weighted_average(entries):
    """[(표본 수, 파라미터 목록), ...]를 표본 수에 비례해 평균합니다.

    공개 FedProx 저장소의 BaseFedarated.aggregate와 같은 계산입니다
    (float64로 누적한 뒤 전체 표본 수로 나눔). 엣지와 중앙이 모두 이 함수를 씁니다.
    """
    if not entries:
        raise ValueError("nothing to aggregate")
    reference = entries[0][1]
    total = 0.0
    base = [np.zeros(np.shape(v), dtype=np.float64) for v in reference]
    for num_samples, params in entries:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if not same_shapes(params, reference):
            raise ValueError("parameter shapes differ between submissions")
        total += num_samples
        for i, value in enumerate(params):
            base[i] += num_samples * np.asarray(value, dtype=np.float64)
    return [value / total for value in base]


# ----- 통신 로그 -----

class CommLogger(object):
    """comm.jsonl에 한 줄씩 추가합니다. 요청을 보낸 쪽이 응답을 받은 뒤 기록합니다."""

    def __init__(self, path, common_fields):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.common = dict(common_fields)
        self.lock = threading.Lock()

    def write(self, round_number, model_version, **fields):
        record = dict(self.common)
        record.update({
            "round": round_number,
            "model_version": model_version,
            "record_type": "request",
            "source": fields.pop("source", "measured"),
            "timestamp": utc_now(),
        })
        record.update(fields)
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        with self.lock:
            with self.path.open("a", encoding="utf-8") as destination:
                destination.write(line)
                destination.flush()


class CommError(Exception):
    """요청이 실패했을 때 발생합니다. 로그는 이미 기록된 상태입니다."""

    def __init__(self, error, status_code=None, message=""):
        super(CommError, self).__init__("{} (status={}) {}".format(error, status_code, message).strip())
        self.error = error
        self.status_code = status_code
        self.message = message


def _error_name(response):
    try:
        return str(response.json().get("error") or "http_{}".format(response.status_code))
    except ValueError:
        return "http_{}".format(response.status_code)


def _error_message(response):
    try:
        return str(response.json().get("message", ""))
    except ValueError:
        return response.text[:200]


def timed_request(session, logger, method, url, src, dst, endpoint, round_number,
                  model_version, timeout, **kwargs):
    """요청을 보내고 지연(ms)·성공 여부를 comm.jsonl에 남깁니다.

    성공 기준: 제한 시간 안에 2xx 응답. 실패하면 기록한 뒤 CommError를 발생시킵니다.
    model_version이 None이고 응답 헤더에 X-Model-Version이 있으면 그 값을 기록합니다.
    """
    start = perf_counter()
    response, status, error, message = None, None, None, ""
    try:
        response = session.request(method, url, timeout=timeout, **kwargs)
        status = response.status_code
        if not 200 <= status < 300:
            error, message = _error_name(response), _error_message(response)
    except requests.Timeout as exc:
        error, message = "timeout", str(exc)
    except requests.ConnectionError as exc:
        error, message = "connection_error", str(exc)
    latency_ms = (perf_counter() - start) * 1000.0
    if model_version is None and error is None and "X-Model-Version" in response.headers:
        model_version = int(response.headers["X-Model-Version"])
    logger.write(
        round_number, model_version,
        src=src, dst=dst, method=method, endpoint=endpoint,
        latency_ms=round(latency_ms, 3), success=error is None,
        status_code=status, error=error,
    )
    if error is not None:
        raise CommError(error, status, message)
    return response


def model_response_headers(round_number, model_version):
    return {"X-Round": str(round_number), "X-Model-Version": str(model_version)}
