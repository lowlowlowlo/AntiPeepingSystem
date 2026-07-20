import logging
import os
import sys
import threading
import traceback
from logging.handlers import RotatingFileHandler 

LOG_DIR = os.path.join(os.getcwd(), "log")
LOG_FILE = os.path.join(LOG_DIR, "monitor.log")
MAX_LOG_SIZE = 2 * 1024 * 1024 


def check_and_truncate_log():
    if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > MAX_LOG_SIZE:
        open(LOG_FILE, 'w').close()


def _build_logger() -> logging.Logger:
    os.makedirs(LOG_DIR, exist_ok=True)

    logger = logging.getLogger("antipeeping")
    if logger.handlers:
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)

    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(LOG_FILE, mode='a', encoding="utf-8")
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def log_event(event: str, **details):
    check_and_truncate_log()
    if details:
        formatted = ", ".join(f"{key}={value}" for key, value in details.items())
        logging.info("%s | %s", event, formatted)
    else:
        logging.info(event)


def log_exception(event: str, exc: BaseException, **details):
    check_and_truncate_log()
    detail_text = ", ".join(f"{key}={value}" for key, value in details.items())
    prefix = f"{event} | {detail_text}" if detail_text else event
    logging.error("%s\n%s", prefix, "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


def _handle_unhandled_exception(exc_type, exc_value, exc_traceback):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    check_and_truncate_log()
    logging.error(
        "unhandled_exception\n%s",
        "".join(traceback.format_exception(exc_type, exc_value, exc_traceback)),
    )


def _handle_thread_exception(args):
    check_and_truncate_log()
    logging.error(
        "thread_exception | thread=%s\n%s",
        getattr(args.thread, "name", "unknown"),
        "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)),
    )


def install_exception_hooks():
    sys.excepthook = _handle_unhandled_exception
    if hasattr(threading, "excepthook"):
        threading.excepthook = _handle_thread_exception


logger = _build_logger()

logging.getLogger().handlers = logger.handlers
logging.getLogger().setLevel(logger.level)