import os
import stat
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import requests


def _destination(path):
    # Follow a final symlink like open(path, "wb"), keeping other components
    # verbatim so paths such as "file/../shot.png" still fail at the OS boundary.
    while os.path.islink(path):
        try:
            os.stat(path)
        except FileNotFoundError:
            # A dangling link can still name a valid new artifact.
            path = os.path.join(os.path.dirname(path), os.readlink(path))
        else:
            return os.path.realpath(path)
    return path


@contextmanager
def publish(save_path):
    """Yield a temporary path that replaces save_path only if the block succeeds."""
    destination = _destination(save_path)
    parent = os.path.dirname(destination) or "."
    with TemporaryDirectory(dir=os.path.realpath(parent, strict=True)) as directory:
        # Pillow picks the format from the suffix.
        pending = Path(directory) / f"pending{os.path.splitext(destination)[1]}"
        yield pending
        try:
            mode = os.stat(destination).st_mode
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(mode):
                raise OSError(f"Expected a regular file: {destination}")
            if not os.access(destination, os.W_OK):
                raise PermissionError(f"Cannot write to {destination}")
            pending.chmod(mode & 0o777)
        os.replace(pending, destination)


def download_to_file(url, save_path, *, chunk_size):
    """Publish the streamed artifact only after the entire response has been written."""
    with publish(save_path) as pending:
        with closing(requests.get(url, stream=True, timeout=(10, 300))) as response:
            response.raise_for_status()
            with pending.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    stream.write(chunk)
