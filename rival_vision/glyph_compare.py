"""Re-run the same physical crops and threshold on three fonts absent from training."""
from . import glyph_eval as base

def compare():
    root=base.ROOT.parent/"glyph2"
    base.ROOT=root
    base.SETS["unseen"]=("STXIHEI.TTF",399000,120)
    for name in ("check","fresh","hold","unseen"):base.measure(name)

if __name__=="__main__":compare()
