"""Build the affine tail certificate; running this module writes JSON to stdout."""
import argparse
import json
from decimal import Decimal
from check import D, I, J, ParameterJet, at, box, iv, polynomial, verify

class Direction(ParameterJet):
    """Value, first derivative, and half the second derivative on a line."""
    def __init__(self,x,d=0,e=0):
        self.x,self.d,self.e=map(iv,(x,d,e))
    def __add__(self,o):
        if isinstance(o,J): return NotImplemented
        if not isinstance(o,Direction): return Direction(self.x+o,self.d,self.e)
        return Direction(self.x+o.x,self.d+o.d,self.e+o.e)
    __radd__=__add__
    def __neg__(self): return Direction(-self.x,-self.d,-self.e)
    def __sub__(self,o): return self+-o
    def __rsub__(self,o): return o+-self
    def __mul__(self,o):
        if isinstance(o,J): return NotImplemented
        if not isinstance(o,Direction): return Direction(self.x*o,self.d*o,self.e*o)
        return Direction(self.x*o.x,self.x*o.d+self.d*o.x,
                         self.x*o.e+self.d*o.d+self.e*o.x)
    __rmul__=__mul__
    def inv(self):
        y=self.x.inv()
        yd=-y*self.d*y
        return Direction(y,yd,-y*(self.d*yd+self.e*y))
    def __truediv__(self,o):
        if isinstance(o,J): return NotImplemented
        return self*iv(o).inv()
    def __rtruediv__(self,o): return self.inv()*o
    def exp(self):
        y=self.x.exp()
        return Direction(y,y*self.d,y*(self.e+self.d*self.d/2))

P0=('.0080753099927','4.23911566041','-3.597325845')
H=I('.02')
N=28
def endpoint(p):
    rows,_=polynomial(*p,N)
    result=[at(c,H,0).c[0] for c in rows]
    result[0]+=p[1]
    return result

def midpoint(x):
    return (x.lo+x.hi)/2

def build(radius,small_radii=()):
    r=D(radius)
    assert 0<r and all(0<D(v)<=r for v in small_radii)
    params=[box(x,r) for x in P0]
    tails=verify(*params,H,N,verbose=False)
    y0=endpoint(list(map(I,P0)))
    # Covers every ray p+t*u, |u_i|<=1, inside the parameter box.
    curved=endpoint([Direction(p,I(-1,1)) for p in params])
    curvature=[v.e.norm() for v in curved]
    # The symmetric secant of a scalar C^2 function differs from its
    # derivative at the midpoint by at most step*sup|f''|/2.
    step=min(D('1e-18'),r)
    slopes=[[] for _ in range(3)]
    p=list(map(I,P0))
    for j in range(3):
        left=p.copy(); right=p.copy()
        left[j]-=I(step); right[j]+=I(step)
        yl=endpoint(left); yr=endpoint(right)
        for i in range(3):
            s=(yr[i]-yl[i])/(2*I(step))
            uncertainty=(I(step)*I(curvature[i])).hi
            slopes[i].append(s+I(uncertainty.copy_negate(),uncertainty))
    y=[midpoint(v) for v in y0]
    jy=[[midpoint(z) for z in row] for row in slopes]
    yerr=[(v-I(m)).norm() for v,m in zip(y0,y)]
    jerr=[[ (s-I(m)).norm() for s,m in zip(row,mid)] for row,mid in zip(slopes,jy)]
    def total(rr):
        r_i=I(rr)
        return [str((I(yerr[i])+r_i*sum(map(I,jerr[i]),I(0))
                     +r_i*r_i*I(curvature[i])+I(tails[i])).hi) for i in range(3)]
    return dict(p0=list(P0),h='.02',inputs=['theta','logA','B'],
                outputs=['log_phi','psi','w'],max_radius=str(r),
                offset=list(map(str,y)),jacobian=[[str(z) for z in row] for row in jy],
                offset_roundoff=list(map(str,yerr)),jacobian_error=[[str(z) for z in row] for row in jerr],
                quadratic_coefficient=list(map(str,curvature)),
                exact_tail_remainder=list(map(str,tails)),
                total_error_by_radius={str(D(rr)):total(rr) for rr in (radius,*small_radii)})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--radius',default='1e-5')
    parser.add_argument('--also',nargs='*',default=['1e-6','1e-7'])
    opts=parser.parse_args()
    print(json.dumps(build(opts.radius,opts.also),indent=2))
