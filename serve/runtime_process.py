"""Bounded disposal of a process whose runtime never finished starting.

Normal engine close still owns QUIT and durable-cache flushing. This path is
only for failed construction, before the runtime can be handed to its caller.
"""
import contextlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def popen(*args, **kwargs):
    """Own a POSIX process group, including helpers spawned by native engines."""
    if os.name != 'nt':
        kwargs['start_new_session'] = True
    proc = subprocess.Popen(*args, **kwargs)
    proc._maya_group = proc.pid if os.name != 'nt' else None
    return proc


def _group_live(group):
    if group is None:
        return False
    if sys.platform.startswith('linux'):
        # killpg(0) also sees zombies. They have no execution/allocation left;
        # only their parent (the native lead, or init) can reap those entries.
        for entry in Path('/proc').iterdir():
            if entry.name.isdigit():
                try:
                    fields = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
                    if int(fields[2]) == group and fields[0] not in ('Z', 'X'):
                        return True
                except (FileNotFoundError, ProcessLookupError):
                    pass
                except (OSError, ValueError, IndexError):
                    # Do not mistake an unreadable process for a released group.
                    # Fall back to the conservative kernel test below.
                    break
        else:
            return False
    try:
        os.killpg(group, 0)
        return True
    except ProcessLookupError:
        return False


def kill(proc):
    """Unblock a timed-out READY read, even if a native helper inherited stdout."""
    group = getattr(proc, '_maya_group', None)
    if group is not None:
        os.killpg(group, signal.SIGKILL)
    else:
        proc.kill()


def _quit(proc):
    """Best effort only: never wait for a pipe reader or a TextIO buffer lock.

    Startup owns the pipe exclusively; no request has been submitted. Leave the
    fd nonblocking through close as flushing a leftover buffer can also block.
    On platforms/Python versions without nonblocking anonymous pipes, omit QUIT
    and use bounded process termination instead (no abandoned writer thread).
    """
    if proc.stdin is not None:
        with contextlib.suppress(OSError, ValueError, AttributeError, NotImplementedError):
            fd = proc.stdin.fileno()
            os.set_blocking(fd, False)
            return os.write(fd, b'QUIT\n') == 5
    return False


def abort(proc, grace=5.0):
    """QUIT, bounded TERM/KILL, then reap. Never signal an inherited group."""
    if proc is None:
        return
    group = getattr(proc, '_maya_group', None)

    def live():
        return proc.poll() is None or _group_live(group)

    def send(force=False):
        with contextlib.suppress(ProcessLookupError):
            if group is not None:
                os.killpg(group, signal.SIGKILL if force else signal.SIGTERM)
            elif proc.poll() is None:
                if force:
                    proc.kill()
                else:
                    proc.terminate()

    def settle(seconds):
        end = time.monotonic() + seconds
        while live() and time.monotonic() < end:
            time.sleep(0.01)

    try:
        if proc.poll() is None:
            if _quit(proc):
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=max(0.0, grace))
        if live():
            send()
            settle(1.0)
        if live():
            # Windows has no killpg/SIGKILL; Popen.kill is TerminateProcess.
            send(force=True)
            settle(5.0)
        if live():
            raise subprocess.TimeoutExpired('failed runtime process group', grace + 6.0)
        proc.wait(timeout=0)  # reap the direct child even if it ended before us
        # A second cleanup of the same handle must not signal a recycled PGID.
        proc._maya_group = None
    finally:
        errors = []
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    # A closed reader/full pipe is expected during abort. Still
                    # close every other descriptor, not just the first one.
                    pass
                except BaseException as error:
                    errors.append(error)
        if errors:
            raise errors[0]
