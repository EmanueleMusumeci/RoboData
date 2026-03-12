import asyncio
import time
import logging

logger = logging.getLogger(__name__)

class Throttler:
    """
    Ensures a minimum delay between subsequent calls to protect rate-limited APIs.
    """
    def __init__(self, min_delay: float = 0.5, name: str = "Generic"):
        self.min_delay = min_delay
        self.last_call_time = 0
        self.lock = asyncio.Lock()
        self.name = name

    async def throttle(self):
        """
        Wait if necessary to ensure min_delay since the last call.
        """
        async with self.lock:
            current_time = time.time()
            elapsed = current_time - self.last_call_time
            if elapsed < self.min_delay:
                wait_time = self.min_delay - elapsed
                # logger.debug(f"[THROTTLE] {self.name}: Waiting {wait_time:.3f}s")
                await asyncio.sleep(wait_time)
            self.last_call_time = time.time()

class GlobalThrottler:
    """
    Registry for named throttlers.
    """
    _instances = {}

    @classmethod
    def get(cls, name: str, min_delay: float = 0.5) -> Throttler:
        if name not in cls._instances:
            cls._instances[name] = Throttler(min_delay, name)
        return cls._instances[name]
