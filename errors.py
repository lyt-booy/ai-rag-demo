"""统一错误码与异常兜底。

约定：
- 所有异常在服务端消化，对外只返回 {error, code, code_name, request_id, details?}；
- 5xx 响应绝不包含堆栈或内部实现细节；
- 新增错误码时同步补充 ErrorCode 与对应 AppError 子类，保持错误码表唯一。
"""
from enum import IntEnum

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from middleware.logging_config import log_error, log_event


class ErrorCode(IntEnum):
    INVALID_REQUEST = 40001
    FILE_TOO_LARGE = 40002
    PDF_NO_TEXT = 40003
    PDF_PARSE_FAILED = 40004
    NOT_FOUND = 40401
    METHOD_NOT_ALLOWED = 40501
    RATE_LIMITED = 42901
    INTERNAL_ERROR = 50000
    UPSTREAM_ERROR = 50201
    VECTOR_STORE_ERROR = 50301


class AppError(Exception):
    """业务异常基类：携带业务错误码与 HTTP 状态码。"""

    code: ErrorCode = ErrorCode.INTERNAL_ERROR
    status_code: int = 500
    default_message: str = "服务内部错误，请稍后重试"

    def __init__(self, message: str | None = None, *, details: dict | None = None):
        self.message = message or self.default_message
        self.details = details
        super().__init__(self.message)


class InvalidRequestError(AppError):
    code = ErrorCode.INVALID_REQUEST
    status_code = 400
    default_message = "请求参数不合法"


class FileTooLargeError(AppError):
    code = ErrorCode.FILE_TOO_LARGE
    status_code = 413
    default_message = "文件过大"


class PdfNoTextError(AppError):
    code = ErrorCode.PDF_NO_TEXT
    status_code = 422
    default_message = "PDF 中未提取到文字（可能是扫描件）"


class PdfParseError(AppError):
    code = ErrorCode.PDF_PARSE_FAILED
    status_code = 422
    default_message = "PDF 解析失败"


class RateLimitedError(AppError):
    code = ErrorCode.RATE_LIMITED
    status_code = 429
    default_message = "请求过于频繁，请稍后再试"


class UpstreamError(AppError):
    code = ErrorCode.UPSTREAM_ERROR
    status_code = 502
    default_message = "上游模型服务不可用"


class VectorStoreError(AppError):
    code = ErrorCode.VECTOR_STORE_ERROR
    status_code = 503
    default_message = "向量库服务不可用"


class InternalError(AppError):
    code = ErrorCode.INTERNAL_ERROR
    status_code = 500
    default_message = "服务内部错误，请稍后重试"


def error_response(error: AppError, request_id: str | None = None) -> JSONResponse:
    """把 AppError 渲染为统一的结构化错误响应。"""
    payload = {
        "error": error.message,
        "code": int(error.code),
        "code_name": error.code.name,
        "request_id": request_id,
    }
    if error.details:
        payload["details"] = error.details
    return JSONResponse(status_code=error.status_code, content=payload)


def _request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def _record_error(request: Request, code: ErrorCode) -> None:
    metrics = getattr(request.app.state, "metrics", None)
    if metrics is not None:
        metrics.record_error(int(code))


def _log(request: Request, error: AppError) -> None:
    fields = {
        "code": int(error.code),
        "code_name": error.code.name,
        "message": error.message,
        "request_id": _request_id(request),
        "path": request.url.path,
    }
    if error.status_code >= 500:
        log_error(exc=error, **fields)
    else:
        log_event("error", **fields)


def register_exception_handlers(app: FastAPI) -> None:
    """注册全局异常处理：业务异常、参数校验、HTTP 异常、未知异常。"""

    @app.exception_handler(AppError)
    async def _handle_app_error(request: Request, exc: AppError):
        _record_error(request, exc.code)
        _log(request, exc)
        return error_response(exc, _request_id(request))

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(request: Request, exc: RequestValidationError):
        details = {
            "fields": [
                {
                    "field": ".".join(str(part) for part in item.get("loc", [])),
                    "message": item.get("msg", ""),
                    "type": item.get("type", ""),
                }
                for item in exc.errors()
            ]
        }
        error = InvalidRequestError("请求参数校验失败", details=details)
        _record_error(request, error.code)
        _log(request, error)
        return error_response(error, _request_id(request))

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(request: Request, exc: StarletteHTTPException):
        mapping = {
            404: ErrorCode.NOT_FOUND,
            405: ErrorCode.METHOD_NOT_ALLOWED,
        }
        error = AppError(exc.detail if isinstance(exc.detail, str) else "请求失败")
        error.code = mapping.get(
            exc.status_code,
            ErrorCode.INVALID_REQUEST if exc.status_code < 500 else ErrorCode.INTERNAL_ERROR,
        )
        error.status_code = exc.status_code
        _record_error(request, error.code)
        _log(request, error)
        return error_response(error, _request_id(request))

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception):
        # 堆栈只写服务端日志，响应体保持通用描述
        _record_error(request, ErrorCode.INTERNAL_ERROR)
        log_error(exc=exc, request_id=_request_id(request), path=request.url.path)
        return error_response(InternalError(), _request_id(request))
