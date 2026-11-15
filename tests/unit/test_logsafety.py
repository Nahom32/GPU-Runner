import logging

from gpu_run.logsafety import RedactingFilter, protect_logs


def test_secrets_are_redacted_from_messages_arguments_and_tracebacks():
    redactor = RedactingFilter({"s3cret"})
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "token %s used", ("s3cret",), None)
    redactor.filter(record)
    assert record.getMessage() == "token [redacted] used"

    try:
        raise RuntimeError("failed with s3cret")
    except RuntimeError:
        import sys

        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "boom", (), sys.exc_info())
    redactor.filter(record)
    assert "s3cret" not in record.exc_text


def test_protect_logs_silences_request_url_logging():
    protect_logs({"s3cret"})
    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING
