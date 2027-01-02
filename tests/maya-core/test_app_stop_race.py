# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Single-slot controls must not cross a DONE and cancel or pause the next GEN."""

import io
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from maya_app.serve import EngineProcess, GenerationRequest, ReadyHandshake


class TestSingleSlotControls(unittest.TestCase):
    def make_engine(self, parallel=1):
        engine = EngineProcess(["unused"], parallel=parallel)

        class Pipe(io.StringIO):
            def write(pipe, text):
                self.assertFalse(engine._slot_lock.locked(), "slots must remain available during I/O")
                return super().write(text)

            def flush(pipe):
                self.assertFalse(engine._slot_lock.locked())
                super().flush()

        engine._proc = SimpleNamespace(stdin=Pipe(), poll=lambda: None)
        engine._started = True
        engine._process_generation = 1
        engine.handshake = ReadyHandshake(4096, can_stop=True, can_pause=True, parallel=parallel)
        engine._free_slots.extend(range(parallel))
        return engine

    def check_handoff(self, *, action: str):
        engine = self.make_engine()
        first = engine.generate(GenerationRequest([11]))
        writer = engine._write_lock
        main = threading.current_thread()
        validated = threading.Barrier(2, timeout=5)
        next_gen = threading.Barrier(2, timeout=5)

        class Gate:
            def __enter__(self):
                if threading.current_thread() is not main:
                    # First handle passed initial validation but has not acquired the pipe lock.
                    validated.wait()
                    next_gen.wait()
                writer.acquire()

            def __exit__(self, *exc):
                writer.release()

        engine._write_lock = Gate()
        with ThreadPoolExecutor(max_workers=1) as pool:
            if action == "stop":
                late = pool.submit(first.stop)
            elif action == "pause_keep":
                late = pool.submit(first.pause, keep=True)
            elif action == "bare_pause_keep":
                late = pool.submit(engine.pause, keep=True)
            else:
                raise AssertionError(f"unknown action {action}")
            validated.wait()
            self.assertIs(engine._slots_by_rid[first.rid], first)
            engine._dispatch_line("DONE 1 stop", generation=first.generation)
            self.assertTrue(first.finished.is_set())
            second = engine.generate(GenerationRequest([22]), slot_timeout=1)
            self.assertEqual(first.slot_id, second.slot_id)
            self.assertNotEqual(first.rid, second.rid)
            self.assertEqual(first.generation, second.generation)
            before = engine._proc.stdin.getvalue()
            self.assertEqual([line.split()[0] for line in before.splitlines()], ["GEN", "GEN"])
            next_gen.wait()
            sent = late.result(timeout=5)

        self.assertEqual(engine._proc.stdin.getvalue(), before)
        self.assertFalse(sent)
        for line in ("T 41", "T 42", "DONE 2 stop"):
            engine._dispatch_line(line, generation=second.generation)
        events = list(second.iter_events(timeout=1))
        self.assertEqual([e.kind for e in events], ["tok", "tok", "done"])
        self.assertEqual([e.token_id for e in events[:2]], [41, 42])
        self.assertEqual(events[-1].done.finish, "stop")
        self.assertTrue(second.events.empty())
        self.assertFalse(second.cancelled.is_set())
        self.assertFalse(second.paused.is_set())
        self.assertEqual(engine.active_slot_count, 0)

    def test_late_stop(self):
        self.check_handoff(action="stop")

    def test_late_pause_keep(self):
        self.check_handoff(action="pause_keep")

    def test_late_bare_pause_keep(self):
        self.check_handoff(action="bare_pause_keep")

    def test_live_handle_still_writes_controls(self):
        for parallel in (1, 2):
            with self.subTest(parallel=parallel):
                engine = self.make_engine(parallel)
                handle = engine.generate(GenerationRequest([11]))
                suffix = "" if parallel == 1 else f" {handle.rid}"
                self.assertTrue(handle.pause(keep=True))
                self.assertTrue(handle.stop())
                self.assertEqual(
                    engine._proc.stdin.getvalue().splitlines()[1:],
                    [f"PAUSE{suffix} keep", f"STOP{suffix}"],
                )


if __name__ == "__main__":
    unittest.main()
