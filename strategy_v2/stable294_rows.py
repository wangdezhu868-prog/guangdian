"""Canonicalize MJWarp sparse contact rows for this 38-geom, contact-only, condim=3 model.
Uses the extension point in google-deepmind/mujoco_warp constraint.py v4.0.1.
Keeps original sparse J storage, permuting its offsets and remapping contact addresses.
"""
from pathlib import Path
import hashlib
import warp as wp
from mujoco_warp._src import constraint
PIN="5157e4f58c072f81db3a6c96e70c589fbb3a303922f5fc1db84451e43c45538c"
vec7=wp.types.vector(length=7,dtype=wp.float32)
@wp.func
def less(a:int,b:int,geom:wp.array[wp.vec2i],pos:wp.array[wp.vec3],dist:wp.array[float]):
    if geom[a][0]!=geom[b][0]:
        return geom[a][0]<geom[b][0]
    if geom[a][1]!=geom[b][1]:
        return geom[a][1]<geom[b][1]
    for j in range(3):
        if pos[a][j]!=pos[b][j]:
            return pos[a][j]<pos[b][j]
    if dist[a]!=dist[b]:
        return dist[a]<dist[b]
    return a<b

@wp.kernel(enable_backward=False)
def rank(n:wp.array[int],block:wp.array[int],geom:wp.array[wp.vec2i],pos:wp.array[wp.vec3],dist:wp.array[float],
         ids:wp.array2d[int],kind:wp.array2d[int],adr:wp.array2d[int],cnt:wp.array2d[int],
         margin:wp.array2d[float],p:wp.array2d[float],D:wp.array2d[float],vel:wp.array2d[float],
         aref:wp.array2d[float],loss:wp.array2d[float],jv:wp.array2d[float],ix:wp.array2d[wp.vec4i],values:wp.array2d[vec7]):
    w,j=wp.tid()
    if j>=n[w] or n[w]>ids.shape[1] or n[w]!=block[w]*4:
        return
    a=ids[w,j]
    dest=int(j%4)
    for i in range(block[w]):
        if less(ids[w,4*i],a,geom,pos,dist):
            dest+=4
    ix[w,dest]=wp.vec4i(a,kind[w,j],adr[w,j],cnt[w,j])
    values[w,dest]=vec7(margin[w,j],p[w,j],D[w,j],vel[w,j],aref[w,j],loss[w,j],jv[w,j])

@wp.kernel(enable_backward=False)
def scatter(n:wp.array[int],block:wp.array[int],address:wp.array2d[int],head:wp.array2d[int],
         ids:wp.array2d[int],kind:wp.array2d[int],adr:wp.array2d[int],cnt:wp.array2d[int],
         margin:wp.array2d[float],p:wp.array2d[float],D:wp.array2d[float],vel:wp.array2d[float],
         aref:wp.array2d[float],loss:wp.array2d[float],jv:wp.array2d[float],ix:wp.array2d[wp.vec4i],values:wp.array2d[vec7]):
    w,j=wp.tid()
    if j>=n[w] or n[w]>ids.shape[1] or n[w]!=block[w]*4:
        return
    m=ix[w,j]
    v=values[w,j]
    ids[w,j]=m[0]
    kind[w,j]=m[1]
    adr[w,j]=m[2]
    cnt[w,j]=m[3]
    margin[w,j]=v[0]
    p[w,j]=v[1]
    D[w,j]=v[2]
    vel[w,j]=v[3]
    aref[w,j]=v[4]
    loss[w,j]=v[5]
    jv[w,j]=v[6]
    address[m[0],j%4]=j
    if j%4==0:
        head[w,j/4]=j

def reorder(m,d):
    if m.ngeom!=38 or m.nv!=100 or int(m.opt.cone)!=0 or not m.is_sparse or m.nmaxcondim!=3 or d.njmax%4:
        raise ValueError("Only supported on 294 mm contact-only model")
    shape=(d.nworld,d.njmax)
    e=d.efc
    c=d.contact
    buf=[wp.empty(shape,wp.vec4i),wp.empty(shape,vec7)]
    common=[e.id,e.type,e.J_rowadr,e.J_rownnz,e.margin,e.pos,e.D,e.vel,e.aref,e.frictionloss,e.Jqvel]
    wp.launch(rank,dim=shape,inputs=[d.nefc,e.jtdaj_nblock,c.geom,c.pos,c.dist]+common+buf)
    wp.launch(scatter,dim=shape,inputs=[d.nefc,e.jtdaj_nblock,c.efc_address,e.jtdaj_adr]+common+buf)

def enable(single=True):
    if hashlib.sha256(Path(constraint.__file__).read_bytes()).hexdigest()!=PIN:
        raise RuntimeError("Unverified sparse contact implementation")
    constraint._sort_constraints=reorder
    if single:constraint._CONTACT_JAC_LANES=1
