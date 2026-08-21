from .config import load_settings
from .logging_config import configure_logging
from .redis_client import RedisQueueClient
from .worker import run


def main() -> None:
    settings = load_settings()
    configure_logging(settings.log_level, settings.log_format)
    redis_client = RedisQueueClient(settings)
    run(settings, redis_client)


if __name__ == "__main__":
    main()
