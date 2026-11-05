"""Invalidate static-scene validation from native USD object changes."""
import os
import threading
import time


class OwnedListener:
    """Track explicit revocation because USD listener handles expose no validity query."""

    def __init__(self, key):
        self.key, self.active = key, True

    def __bool__(self):
        return self.active

    def Revoke(self):
        self.active = False
        self.key.Revoke()


class StaticSceneValidation:
    """Retain a successful scene census and recheck every changed attribute."""

    def __init__(self, stage, *, mode=None):
        from pxr import Tf, Usd
        self.stage = stage
        self.bound_stage = stage
        self.mode = mode or os.environ.get('G2_STATIC_SCENE_VALIDATION', 'changes')
        if self.mode not in ('changes', 'full'):
            raise ValueError('Static scene validation requires changes or full mode')
        self.owner = threading.get_ident()
        self.full, self.closed, self.error = True, False, None
        self.revision, self.dirty, self.census = 0, set(), None
        self.listener = OwnedListener(Tf.Notice.Register(Usd.Notice.ObjectsChanged, self._changed, stage))

    def _changed(self, notice, sender):
        try:
            self.revision += 1
            self._record_changes(notice, sender)
        except Exception as error:
            self.error, self.full = error, True

    def _record_changes(self, notice, sender):
        paths = [*notice.GetResyncedPaths(), *notice.GetChangedInfoOnlyPaths()]
        if sender != self.bound_stage or notice.GetResolvedAssetPathsResyncedPaths() or not paths:
            self.full = True
        for path in paths:
            if path.IsPropertyPath():
                self.dirty.add(path)
            else:
                self.full = True

    def _require_live(self):
        if self.stage != self.bound_stage:
            raise ValueError('Static scene stage replaced; create a new validator')
        if self.closed or not self.listener or threading.get_ident() != self.owner:
            raise ValueError('Static scene validator is closed or used outside its scene owner')
        if self.error is not None:
            raise ValueError('Static scene change listener failed') from self.error

    def check(self):
        """Accept only a complete successful check at the current notice revision."""
        from pxr import Usd
        self._require_live()
        revision = self.revision
        started = time.monotonic()
        full = self.full or self.mode == 'full'
        prims, attributes = 0, 0
        pending = set(self.dirty)
        try:
            if full:
                for prim in self.stage.Traverse():
                    prims += 1
                    for attr in prim.GetAttributes():
                        attributes += 1
                        self._check_attribute(attr)
            else:
                for path in pending:
                    prim = self.stage.GetPrimAtPath(path.GetPrimPath())
                    if not prim or not Usd.PrimDefaultPredicate(prim) or prim.IsInPrototype() or prim.IsInstanceProxy():
                        continue
                    attr = self.stage.GetAttributeAtPath(path)
                    if attr:
                        attributes += 1
                        self._check_attribute(attr)
            self._require_live()
            if revision != self.revision:
                raise ValueError('Scene changed while static validation was running')
        except BaseException:
            self.full = True
            raise
        if full:
            self.census = {'prims': prims, 'attributes': attributes}
            self.scan_at, self.scan_s = time.monotonic(), time.monotonic()-started
        self.full = False
        self.dirty.clear()
        mode = 'full' if full else 'changed' if pending else 'reuse'
        print(f'Static scene validation mode={mode} revision={revision} checked_attributes={attributes} dirty_paths={len(pending)} full_scan_age_s={time.monotonic()-self.scan_at} full_scan_baseline_s={self.scan_s}', flush=True)
        return {'mode': mode, 'revision': revision,
                'prims': prims, 'attributes': attributes, 'dirty_paths': len(pending),
                'initial_census': self.census, 'notices_active': bool(self.listener)}

    @staticmethod
    def _check_attribute(attr):
        if attr.GetNumTimeSamples():
            raise ValueError(f'Static target acquisition refuses time-sampled scene attribute: {attr.GetPath()}')

    def close(self):
        if not self.closed:
            self.closed = True
            self.listener.Revoke()
            self.dirty.clear()
