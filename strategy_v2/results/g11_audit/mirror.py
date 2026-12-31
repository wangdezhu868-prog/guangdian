"""Pure NumPy transform of existing G11 *reset* buffers, never an in-play transition."""
import numpy as np

def flipped_reset(q0,colors,values):
    q=np.asarray(q0)
    c=np.asarray(colors)
    v=np.asarray(values)
    n=len(q)
    if q.shape!=(n,100) or c.shape!=(n,32) or v.shape!=c.shape:
        raise ValueError("G11 reset dimensions")
    if not np.isfinite(q).all() or not np.isin(c,(1,2)).all():
        raise ValueError("Invalid reset")
    if not np.allclose(q[:,:4],[.2,1.8,2.8,.2],rtol=0.,atol=2.e-6) or np.any(q[:,6::3]):
        raise ValueError("Only initial poses supported")
    # Rotate around the field center, then swap red/white slots.
    out=q.copy()
    out[:,4::3]=3.-q[:,4::3]
    out[:,5::3]=2.-q[:,5::3]
    return out,3-c,v.copy()


if __name__=="__main__":
    q=np.zeros((2,100),np.float32)
    q[:,:4]=[.2,1.8,2.8,.2]
    q[:,4::3]=1.25+np.arange(32)%6*.08
    q[:,5::3]=.775+np.arange(32)//6*.08
    c=np.tile(1+np.arange(32)//16,(2,1))
    v=np.tile(1+np.arange(32)%8,(2,1))
    a,b,d=flipped_reset(q,c,v)
    u,w,z=flipped_reset(a,b,d)
    np.testing.assert_allclose(a[:,4::3]+q[:,4::3],3.,atol=2.e-6)
    np.testing.assert_allclose(a[:,5::3]+q[:,5::3],2.,atol=2.e-6)
    np.testing.assert_array_equal(b+c,np.full_like(c,3))
    np.testing.assert_array_equal(v,d)
    np.testing.assert_allclose(u,q,atol=2.e-6)
    np.testing.assert_array_equal(w,c)
    np.testing.assert_array_equal(z,v)
    print("Synthetic reset transform verified. No CUDA execution.")
