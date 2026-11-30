"""Cancellation has one meaning across platform and run lifecycle."""


class Cancelled(RuntimeError):
    pass
