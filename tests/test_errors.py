import json

from errors import FileTooLargeError, InternalError, error_response
from models.response import ErrorCode


def test_error_response_uses_api_envelope():
    response = error_response(FileTooLargeError("文件过大，限制10MB"), "rid-1")

    assert response.status_code == 413
    assert json.loads(response.body) == {
        "code": 1002,
        "msg": "文件过大，限制10MB",
        "data": {"request_id": "rid-1"},
    }


def test_internal_error_uses_generic_message():
    response = error_response(InternalError())
    body = json.loads(response.body)

    assert response.status_code == 500
    assert body["code"] == int(ErrorCode.LLM_CALL_FAILED)
    assert body["msg"] == "服务内部错误，请稍后重试"
    assert body["data"] is None
