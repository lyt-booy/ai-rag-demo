"""内存滑动窗口限流器（不依赖 Redis，单容器适用）。"""
import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    def __init__(self):
        self._requests = defaultdict(deque)  # key -> deque[timestamp]

    def is_allowed(self, key: str, limit: int, window: int = 60) -> bool:
        now = time.time()
        dq = self._requests[key]
        while dq and dq[0] <= now - window:
            dq.popleft()
        if len(dq) < limit:
            dq.append(now)
            return True
        return False

    def get_remaining(self, key: str, limit: int, window: int = 60) -> int:
        now = time.time()
        dq = self._requests[key]
        while dq and dq[0] <= now - window:
            dq.popleft()
        return max(0, limit - len(dq))


rate_limiter = SlidingWindowRateLimiter()
