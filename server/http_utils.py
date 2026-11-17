"""Flask 서버 공용: 오류 응답 형식과 제출 요청 검사."""

from flask import jsonify

from server.common import bytes_to_params


def error(status, code, message):
    """오류 응답: {"error": 오류 이름, "message": 설명}."""
    response = jsonify(error=code, message=message)
    response.status_code = status
    return response


def parse_submit_form(request, need_loss):
    """POST /submit의 multipart 입력을 검사합니다. 반환: (값 dict, 오류 응답 또는 None).

    multipart의 입력값은 모두 문자열로 도착하므로 여기서 숫자로 바꿉니다.
    """
    form = request.form
    required = ["sender_id", "round", "model_version", "num_samples"] + (["train_loss"] if need_loss else [])
    missing = [name for name in required if not form.get(name)]
    if "weights" not in request.files:
        missing.append("weights")
    if missing:
        return None, error(400, "bad_request", "누락된 항목: " + ", ".join(missing))
    try:
        values = {
            "sender_id": form["sender_id"],
            "round": int(form["round"]),
            "model_version": int(form["model_version"]),
            "num_samples": int(form["num_samples"]),
        }
        if need_loss:
            values["train_loss"] = float(form["train_loss"])
    except ValueError:
        return None, error(400, "bad_request", "round, model_version, num_samples는 정수, train_loss는 실수여야 합니다.")
    try:
        values["params"] = bytes_to_params(request.files["weights"].read())
    except Exception as exc:  # 형식이 잘못된 파일
        return None, error(400, "bad_request", "weights 파일을 읽을 수 없습니다: {}".format(exc))
    return values, None
