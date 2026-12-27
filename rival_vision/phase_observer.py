"""Three joined workers for the read-only real or synthetic stereo observer."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

from .edge_shadow import EdgeShadow
from .phase_timing import analyze


class PhaseShadow(EdgeShadow):
    """Start one primary producer, one observer and one decision loop with workers()."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._wake_side = Event()

    def process(self):
        success = super().process()
        if success:
            self._wake_side.set()
        return success

    @contextmanager
    def workers(self):
        # The parent context closes while finishing its workers, so keep the
        # three lifetimes together and join all of them before calling finish().
        stop = Event()
        def run(fn, side=False):
            try:
                while not stop.is_set() and not self.closed:
                    if side:
                        if not self._wake_side.wait(.025):
                            continue
                        self._wake_side.clear()
                    if not fn() and not side:
                        stop.wait(.005)
            except BaseException:
                with self.lock:
                    self._close(self.clock())
                raise
            finally:
                stop.set()
                self._wake_side.set()
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(run,self.process),pool.submit(run,self.poll),
                     pool.submit(run,self.side_step,True)]
            try:
                yield self
            finally:
                stop.set()
                self._wake_side.set()
                try:
                    for task in tasks:
                        task.result()
                finally:
                    # A producer failure must not leave a side writer running.
                    for task in tasks:
                        if not task.done():
                            task.exception()
                    self.finish()

    def finish(self):
        result = super().finish()
        result["phase_audit"] = analyze(result)
        return result
