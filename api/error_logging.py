"""Log unhandled errors without the clinical text their messages can quote."""

import traceback
from pathlib import Path

from starlette.middleware.errors import ServerErrorMiddleware
from starlette.types import Receive, Scope, Send


def describe_exception(exc: BaseException) -> str:
    """Exception types and code locations of ``exc`` and its causes.

    Never the messages: they can carry submitted text or an LLM answer, so
    ``logger.exception`` / ``exc_info`` must not be used in its place.
    """
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(parts) < 5:
        seen.add(id(current))
        where = " > ".join(
            f"{'/'.join(Path(frame.filename).parts[-2:])}:{frame.lineno}:{frame.name}"
            for frame in traceback.extract_tb(current.__traceback__)[-6:]
        )
        parts.append(f"{type(current).__name__} at [{where}]")
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return " caused by ".join(parts)


class LoggedServerErrorMiddleware(ServerErrorMiddleware):
    """``ServerErrorMiddleware`` whose handler is the only place that logs.

    Starlette raises the exception again after the handler has run, and uvicorn
    then logs it a second time, with a traceback that includes the messages.
    """

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        except Exception:
            if scope["type"] != "http":
                raise
