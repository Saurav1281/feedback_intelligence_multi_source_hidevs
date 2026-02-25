import logging
import time
import functools
import sys
from typing import Callable, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("system.log")
    ]
)

def get_logger(name: str):
    return logging.getLogger(name)

def retry_on_failure(retries: int = 3, delay: int = 2, backoff: int = 2):
    """
    Decorator for retrying a function on failure.
    """
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_logger(func.__name__)
            m_retries = retries
            m_delay = delay
            while m_retries > 0:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    m_retries -= 1
                    if m_retries == 0:
                        logger.error(f"Failed after {retries} retries: {str(e)}")
                        raise e
                    logger.warning(f"Error occurred: {str(e)}. Retrying in {m_delay}s... ({m_retries} retries left)")
                    time.sleep(m_delay)
                    m_delay *= backoff
            return None
        return wrapper
    return decorator

def handle_errors(func: Callable):
    """
    Decorator for basic error handling and logging.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = get_logger(func.__name__)
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.error(f"Error in {func.__name__}: {str(e)}", exc_info=True)
            return None
    return wrapper
