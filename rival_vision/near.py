"""Add a chess-only D54 near view. Primary cameras alone feed opponent tracking."""
import math
from vision.detect import Calibration
from .pipeline import CameraStack


class NearStack(CameraStack):
    def __init__(self,calibrations,*,piece_views=("near",),glyph=None,**kwargs):
        self.glyph=glyph
        self.piece_views=frozenset(piece_views)
        if not self.piece_views or not self.piece_views<=set(calibrations):
            raise ValueError("missing chess-only view")
        if self.piece_views & {"front","rear","left","right"}:
            raise ValueError("use separate names for the chess-only views")
        base={k:v for k,v in calibrations.items() if k not in self.piece_views}
        if not base:raise ValueError("need an independently calibrated primary camera")
        super().__init__(base,**kwargs)
        for k in self.piece_views:
            c=calibrations[k]
            if c.get("plane_z_mm")!=17. or c.get("frame")!="robot":
                raise ValueError("use the measured chess-top plane in robot coordinates")
            self.maps[k]=Calibration(c)

    def _view(self,name,t,im,pose):
        if name in self.piece_views:
            packet=self.chess.detect(im,self.maps[name],pose)
            if self.glyph is not None:
                packet=self.glyph.refine(im,self.maps[name],packet)
            return name,t,packet,[]
        return super()._view(name,t,im,pose)

    def infer_golden(self,frames,pose_at,*,pool=None):
        """Anchor a gold group at the latest PRIMARY exposure.

        Never change an exposure timestamp. A chess-only image taken later
        must wait for a future group or be discarded. A primary observation
        is required in every gold group even if no opponent is visible.
        """
        if not set(frames)<=set(self.maps):raise ValueError("unknown view")
        if any(not math.isfinite(t) or t<0 for t,_ in frames.values()):
            raise ValueError("invalid exposure")
        primary=[t for k,(t,im) in frames.items() if k not in self.piece_views]
        if not primary:return None
        anchor=max(primary)
        usable={k:v for k,v in frames.items() if v[0]<=anchor}
        batch=self.infer(usable,pose_at,pool=pool)
        if batch is None:return None
        if not any(k not in self.piece_views and t==anchor for k,t in batch[3].items()):
            return None
        return batch
