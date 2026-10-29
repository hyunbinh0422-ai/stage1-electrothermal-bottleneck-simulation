"""Solve -div(coef grad u)=source on a rectangular node grid.

halfcell divides each face conductance by its node control-volume area.
Dirichlet source nodes are excluded from the injected power in BOTH schemes.
"""
import numpy as np
from functools import lru_cache
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve,splu
from stage1_electrothermal_simulation import harmonic_mean

def volume_weights(shape, scheme):
    w = np.ones(shape)
    if scheme == 'halfcell':
        w[[0,-1],:] *= .5
        w[:,[0,-1]] *= .5
    elif scheme != 'stage1':
        raise ValueError('Unknown boundary scheme')
    return w

def assemble(coef, source, dx, dy, bc, boundary_scheme):
    c = np.asarray(coef, dtype=float)
    if c.ndim != 2 or min(c.shape)<2 or not np.all(np.isfinite(c)) or np.any(c<=0):
        raise ValueError('coef must be a finite positive 2D node array')
    if dx<=0 or dy<=0 or set(bc) != {'left','right','bottom','top'}:
        raise ValueError('Positive spacing and all four boundaries are required')
    ny,nx = c.shape
    src = np.broadcast_to(0. if source is None else source, c.shape)
    if not np.all(np.isfinite(src)): raise ValueError('Nonfinite source')
    a = [np.zeros_like(c) for _ in range(4)]
    a[0][:,:-1] = harmonic_mean(c[:,:-1],c[:,1:])/dx**2
    a[1][:,1:] = a[0][:,:-1]
    a[2][:-1,:] = harmonic_mean(c[:-1,:],c[1:,:])/dy**2
    a[3][1:,:] = a[2][:-1,:]
    volume_weights(c.shape, boundary_scheme) # validate scheme
    if boundary_scheme == 'halfcell':
        for z in a[:2]: z[:,[0,-1]] *= 2
        for z in a[2:]: z[[0,-1],:] *= 2
    scale = a[0]+a[1]+a[2]+a[3]
    prescribed = np.zeros_like(c, dtype=bool)
    vals = np.zeros_like(c)
    indices = {'left':(slice(None),0),'right':(slice(None),-1),
               'bottom':(0,slice(None)),'top':(-1,slice(None))}
    for side, spec in bc.items():
        if spec[0] == 'neumann0': continue
        if spec[0] != 'dirichlet': raise ValueError('Unsupported BC')
        ix=indices[side]; v=np.broadcast_to(spec[1],vals[ix].shape)
        if np.any(prescribed[ix] & ~np.isclose(vals[ix],v,atol=1e-12,rtol=0)):
            raise ValueError('Conflicting corner Dirichlet values')
        prescribed[ix]=True; vals[ix]=v
    if not prescribed.any(): raise ValueError('At least one Dirichlet boundary required')
    n=c.size; ids=np.arange(n).reshape(c.shape)
    rows=[ids.ravel()]; cols=[ids.ravel()]
    data=[np.where(prescribed,1.,-1.).ravel()]
    for z,off in zip(a,[1,-1,nx,-nx]):
        mask=(z!=0)&~prescribed
        rows.append(ids[mask]); cols.append(ids[mask]+off); data.append((z/scale)[mask])
    mat=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()
    rhs=np.where(prescribed,vals,-src/scale).ravel()
    return mat,rhs

def solve_elliptic(coef, source, dx, dy, bc, boundary_scheme='stage1'):
    mat,rhs=assemble(coef,source,dx,dy,bc,boundary_scheme)
    return spsolve(mat,rhs).reshape(np.shape(coef))

def potential_bc(voltage=1.):
    return dict(left=('dirichlet',voltage),right=('dirichlet',0.),
                bottom=('neumann0',),top=('neumann0',))

def thermal_bc(value=300.):
    return dict(left=('neumann0',),right=('neumann0',),
                bottom=('dirichlet',value),top=('neumann0',))

@lru_cache(maxsize=8)
def _thermal_factor(shape,k,dx,dy):
    mat,rhs=assemble(np.full(shape,k),np.ones(shape),dx,dy,thermal_bc(0.),'halfcell')
    return splu(mat.tocsc()),rhs

def solve_thermal_rise(q,k,dx,dy):
    """Reuse only the fixed thermal operator; no field/parameter result cache."""
    lu,unit_rhs=_thermal_factor(q.shape,float(k),float(dx),float(dy))
    return lu.solve(unit_rhs*q.ravel()).reshape(q.shape)
