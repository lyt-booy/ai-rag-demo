import json

from errors import FileTooLargeError, InternalError, error_response
from models.response import ErrorCode


def test_error_response_has_stable_structure():
    response = error_response(FileTooLargeError("文件过大，限制10MB"), "rid-1")

    assert response.status_code == 413
    assert json.loads(response.body) == {
        "error": "文件过大，限制10MB",
        "code": 40002,
        "code_name": "FILE_TOO_LARGE",
        "request_id": "rid-1",
    }


def test_internal_error_uses_generic_message():
    response = error_response(InternalError(), "rid-2")
    body = json.loads(response.body)

    assert response.status_code == 500
    assert body["code"] == int(ErrorCode.INTERNAL_ERROR)
    assert body["code_name"] == "INTERNAL_ERROR"
    assert body["error"] == "服务内部错误，请稍后重试"
