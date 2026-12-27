"""Five-frame context control, specialized in plate/contact diagnostics. NumPy runtime."""
import numpy as np
from strategy_v2.g8_live import predict as forest
from strategy_v2.g10_inputs import WIDTH,PAD


def windows(x):
    """t-4..t window. No future rows enter this transform."""
    x=np.asarray(x,np.float32)
    if x.ndim!=3 or x.shape[2] not in (WIDTH,WIDTH+PAD) or x.shape[1]<5 or not np.isfinite(x).all():
        raise ValueError("Expected five or more G10 observations")
    f=np.lib.stride_tricks.sliding_window_view(x,5,axis=1).swapaxes(2,3)
    a=f[:,:,-1]
    b=f[:,:,0]
    # Earlier plate colour, commanded motion and close-in camera geometry.
    fields=[a,b,f[:,:,1:4,40:44].reshape(*a.shape[:2],-1),
            f[:,:,1:4,45:53].min(2),f[:,:,:,45:53].mean(2)]
    if a.shape[-1]>WIDTH:
        h=f[:,:,:,WIDTH:]
        near=f[:,:,:,45:49]
        fields.extend([h[:,:,1:4].reshape(*a.shape[:2],-1),h.sum(2),
           np.abs(np.diff(h,axis=2)).sum(2),h[:,:,0]*h[:,:,-1],h[:,:,1:].min(2),
           (h[:,:,1:]*(near[:,:,:-1]<60.)).sum(2)])
    return np.concatenate(fields,-1)


def recent(x,model):
    return forest(windows(x)[:,-1],model)
