import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEFAULT_STATUS_FORCELIST = (429, 500, 502, 503, 504)


def create_retry_session(
    total_retries: int = 3,
    backoff_factor: float = 1.2,
    status_forcelist: tuple[int, ...] = DEFAULT_STATUS_FORCELIST,
    user_agent: str = "quant-crypto-bot/1.0",
) -> requests.Session:
    """
    Membuat requests.Session dengan exponential backoff untuk transient HTTP errors
    dan rate limit (HTTP 429).
    """
    session = requests.Session()
    retries = Retry(
        total=total_retries,
        read=total_retries,
        connect=total_retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
        allowed_methods=("GET", "POST"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": user_agent})
    return session
