"""CPU-only regression tests for mixed startup's handled fallback ownership."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from serve import mixed_gpus as MG
from serve import runtime_process


# Each native-engine stand-in owns a TERM-resistant descendant. The leader can
# exit on QUIT/TERM first, so poll()/wait() alone cannot prove group disposal.
_ENGINE = r'''
import json, os, signal, sys, time
from pathlib import Path
role, marker = sys.argv[1:]
r, w = os.pipe()
child = os.fork()
if child == 0:
    os.close(r)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGQUIT, signal.SIG_IGN)
    os.write(w, b'ready')
    os.close(w)
    while True:
        time.sleep(1)
os.close(w)
os.read(r, 5)
os.close(r)
pending = Path(marker + '.tmp')
pending.write_text(json.dumps([os.getpid(), child]))
pending.replace(marker)
if role == 'front':
    if sys.stdin.readline() == 'QUIT\n':
        Path(marker + '.quit').touch()
else:
    while True:
        time.sleep(1)
'''


def _live(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] not in ('Z', 'X')
    except FileNotFoundError:
        return False


@unittest.skipUnless(sys.platform.startswith('linux'), 'real POSIX groups and /proc required')
class MixedStartupOwnership(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.script = self.root / 'engine.py'
        self.script.write_text(_ENGINE)
        self.owned = []
        self.pids = {}
        self.markers = {}
        self.original_popen = runtime_process.popen
        self.addCleanup(self._dispose_fixtures)
        # Not owned by MixedEngine. Group disposal must not reach this process.
        self.unowned = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
        self.addCleanup(self._dispose_unowned)

    def _dispose_unowned(self):
        if self.unowned.poll() is None:
            self.unowned.kill()
        self.unowned.wait(timeout=5)

    def _dispose_fixtures(self):
        for proc in self.owned:
            # Keep original PGIDs: successful abort intentionally clears its tag.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()

    def _spawn(self, role, **kwargs):
        marker = self.root / f'{role}-{len(self.owned)}.json'
        proc = self.original_popen([sys.executable, '-u', str(self.script), role, str(marker)], **kwargs)
        self.owned.append(proc)
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            if proc.poll() is not None:
                self.fail(f'{role} fixture exited: {proc.returncode}')
            time.sleep(.01)
        self.assertTrue(marker.exists(), f'{role} fixture not ready')
        self.pids[proc.pid] = json.loads(marker.read_text())
        self.markers[proc.pid] = marker
        return proc

    def _exercise(self, mode, leaders_exited=False, reenter=False, fail=True):
        owner = self
        failed = []
        fallback_observations = []
        releases = []
        armed = [False]

        class Base:
            def __init__(self, exe, args, cwd=None, log=None, env=None):
                self.spawn = (exe, args, cwd, log, env)
                self.info = {}
                is_pair = '--remote-part' in args or any(
                    key in (env or {}) for key in ('DS4_RHELPER', 'MAYA_NC_RHELPER'))
                if is_pair:
                    self.proc = owner._spawn('front', stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=subprocess.PIPE, text=True)
                    if fail:
                        failed.extend([self.proc, self.part])
                        if leaders_exited:
                            for proc in failed:
                                proc.terminate()
                                proc.wait(timeout=5)
                        armed[0] = True
                        raise RuntimeError('CPU fixture failed before READY')
                else:
                    if armed[0]:
                        # Observe BEFORE replacement launch, not merely after the
                        # outer constructor's emergency cleanup has run.
                        fallback_observations.append({
                            'live': [pid for proc in failed for pid in owner.pids[proc.pid] if _live(pid)],
                            'reaped': all(proc.returncode is not None for proc in failed),
                            'closed': all(stream is None or stream.closed for proc in failed
                                          for stream in (proc.stdin, proc.stdout, proc.stderr)),
                            'released': all(proc.pid in releases for proc in failed),
                            'unowned': owner.unowned.poll() is None,
                        })
                    self.proc = owner.original_popen(
                        [sys.executable, '-c', 'import time; time.sleep(120)'],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    owner.owned.append(self.proc)

        def part_popen(cmd, **kwargs):
            return self._spawn('part', **kwargs)

        cls = MG.engine_class(Base, releases.append)
        mixed = {'exe': sys.executable, 'gpu': 0, 'layers': 1, 'mode': mode}
        if mode == 'nemochonk':
            mixed.update(engine='maya-nemochonk', lead_backend='hip', helper_backend='cuda')
        args = ['--model', '/cpu.gguf'] if mode == 'nemochonk' else ['--pack', '/cpu.pack']
        with mock.patch.object(runtime_process, 'popen', side_effect=part_popen), \
             mock.patch.object(MG, 'plan', return_value=(1, 'CPU fixture')):
            start = time.monotonic()
            if reenter:
                engine = cls('/cpu/lead', args)
                engine.mixed_cfg = mixed
                engine.alone_for = 'CPU fixture'
                # This test concerns failed re-entry, not normal layout close.
                runtime_process.abort(engine.proc, grace=0)
                engine._end_engine = lambda: None
                engine._use(None, engine.spawn)
            else:
                engine = cls('/cpu/lead', args, mixed=mixed)
            elapsed = time.monotonic() - start

        self.assertIsNone(self.unowned.poll(), 'unowned process was signalled')
        if fail:
            self.assertEqual(len(fallback_observations), 1)
            observed = fallback_observations[0]
            self.assertEqual(observed['live'], [], 'failed owned descendants survived into fallback')
            self.assertTrue(observed['reaped'], 'failed direct child was not reaped before fallback')
            self.assertTrue(observed['closed'], 'failed pipes were not closed before fallback')
            self.assertTrue(observed['released'], 'GPU-release barrier omitted for a failed side')
            self.assertTrue(observed['unowned'])
            self.assertLess(elapsed, 10, 'mixed fallback cleanup exceeded bounded shutdown budget')
            self.assertFalse(engine.mixed_on)
            self.assertIsNone(engine.part)
            self.assertIn('stopped while loading' if leaders_exited else 'CPU fixture failed before READY',
                          engine.mixed_off)
            self.assertIsNone(engine.proc.poll(), 'replacement runtime was disposed')
            if not leaders_exited:
                self.assertTrue(Path(str(self.markers[failed[0].pid]) + '.quit').exists(),
                                'front was not offered QUIT')
        else:
            self.assertTrue(engine.mixed_on)
            self.assertIsNone(engine.proc.poll())
            self.assertIsNone(engine.part.poll())
            self.assertEqual(releases, [], 'successful construction disposed a runtime')
            self.assertTrue(all(_live(pid) for pids in self.pids.values() for pid in pids))

    def test_handled_failure_disposes_both_groups_before_fallback(self):
        for mode in ('split', 'helper', 'nemochonk'):
            for leaders_exited in (False, True):
                with self.subTest(mode=mode, leaders_exited=leaders_exited):
                    self._exercise(mode, leaders_exited=leaders_exited)

    def test_handled_reentry_failure_disposes_both_groups_before_fallback(self):
        self._exercise('split', reenter=True)

    def test_successful_mixed_start_keeps_both_groups(self):
        for mode in ('split', 'helper', 'nemochonk'):
            with self.subTest(mode=mode):
                self._exercise(mode, fail=False)


if __name__ == '__main__':
    unittest.main()
