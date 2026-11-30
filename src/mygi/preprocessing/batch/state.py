"""Read atomic live snapshots with bounded Windows sharing retries."""
import json
import errno
import os
from pathlib import Path
import time


def read(path):
    """Sharing violations may be transient; corrupt or inaccessible state fails.

    Use the publisher's existing eight-attempt, 50 ms exponential I/O grace.
    This never substitutes an empty record, skips a phase, or accepts a token.
    """
    for attempt in range(8):
        try:
            # Close before parsing, so a reader never holds the pathname while
            # decoding or examining the record. Writers already retry replace.
            payload=Path(path).read_bytes()
            return json.loads(payload.decode('utf-8'))
        except PermissionError as error:
            # CRT opens may expose only EACCES, without a winerror attribute.
            transient=(getattr(error,'winerror',None) in (5,32,33) or
                       (os.name=='nt' and error.errno in (errno.EACCES,errno.EPERM)))
            if not transient or attempt==7:raise
            time.sleep(.05*2**attempt)
