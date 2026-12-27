"""Optional second use of the same frozen glyph network on the primary image."""
from .near import NearStack

class TwoViewGlyph(NearStack):
    """Preserve both exposure times, the main opponent observation and disagreement rules."""
    def _view(self,name,t,im,pose):
        key,ts,packet,rivals=super()._view(name,t,im,pose)
        if name=="front" and self.glyph is not None:
            packet=self.glyph.refine(im,self.maps[name],packet)
        return key,ts,packet,rivals
