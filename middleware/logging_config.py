"""结构化日志配置：分级 + 控制台/轮转文件双输出。

级别约定：
- INFO    请求/响应、Agent 事件、上传/问答打点
- WARNING API 限流触发
- ERROR   异常（含堆栈）
"""
import json
import logging
import logging.handlers
import os
import time

# 课程要求格式：时间戳 | 级别 | 模块名 | 消息
LOG_FORMAT = '%(asctime)s | %(levelname)s | %(name)s | %(module)s: %(message)s'

# 事件类型 -> 日志级别
_EVENT_LEVEL = {
    "rate_limit": logging.WARNING,
    "error": logging.ERROR,
}


def setup_logging(log_dir: str, level: str = "INFO") -> logging.Logger:
    """初始化 root logger（控制台 + 轮转文件），返回名为 'rag' 的业务 logger。"""
    os.makedirs(log_dir, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT)
    handlers = [
        logging.StreamHandler(),
        logging.handlers.RotatingFileHandler(
            os.path.join(log_dir, "app.log"),
            maxBytes=10_485_760, backupCount=3, encoding="utf-8"),
    ]
    for h in handlers:
        h.setFormatter(formatter)
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    root_logger.handlers = handlers
    return logging.getLogger("rag")


def log_event(event_type: str, level: int = None, **fields):
    """输出一条 JSON 结构化事件日志。

    level 不传时按事件类型取默认级别：rate_limit->WARNING，error->ERROR，其余->INFO。
    """
    if level is None:
        level = _EVENT_LEVEL.get(event_type, logging.INFO)
    logging.getLogger("rag").log(level, json.dumps(
        {"type": event_type, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
         **{k: v for k, v in fields.items()}},
        ensure_ascii=False, default=str))


def log_timing(agent: str, seconds: float, **fields) -> None:
    """输出 Agent 入口/出口耗时，例如：Retriever 耗时 0.123s, 召回 5 条。"""
    detail = "".join(f", {key} {value}" for key, value in fields.items())
    logging.getLogger("rag").info(f"{agent} 耗时 {seconds:.3f}s{detail}")


def log_error(event_type: str = "error", exc: BaseException = None, **fields):
    """记录异常：ERROR 级别 + 堆栈。"""
    logging.getLogger("rag").error(
        json.dumps({"type": event_type,
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "error": str(exc) if exc else None,
                    **fields}, ensure_ascii=False, default=str),
        exc_info=exc is not None)
