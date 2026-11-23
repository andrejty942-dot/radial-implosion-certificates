"""Validated bounded tail, Python >=3.10, standard library only."""
import argparse
import decimal
from decimal import Decimal as D
from math import comb

decimal.getcontext().prec = 55
down = decimal.getcontext().copy()
down.rounding = decimal.ROUND_FLOOR
up = decimal.getcontext().copy()
up.rounding = decimal.ROUND_CEILING
class I:
    def __init__(self,x=0,y=None):
        self.lo=D(x); self.hi=D(x if y is None else y)
    def __neg__(self): return I(self.hi.copy_negate(),self.lo.copy_negate())
    def __add__(self,o):
        if isinstance(o,(J,ParameterJet)): return NotImplemented
        o=iv(o); return I(down.add(self.lo,o.lo),up.add(self.hi,o.hi))
    __radd__=__add__
    def __sub__(self,o): return self+-iv(o) if not isinstance(o,(J,ParameterJet)) else NotImplemented
    def __rsub__(self,o): return o+-self
    def __mul__(self,o):
        if isinstance(o,(J,ParameterJet)): return NotImplemented
        o=iv(o); ends=[(x,y) for x in (self.lo,self.hi) for y in (o.lo,o.hi)]
        return I(min(down.multiply(*e) for e in ends),max(up.multiply(*e) for e in ends))
    __rmul__=__mul__
    def inv(self):
        assert self.lo*self.hi>0
        return I(down.divide(1,self.hi),up.divide(1,self.lo))
    def __truediv__(self,o): return self*iv(o).inv() if not isinstance(o,(J,ParameterJet)) else NotImplemented
    def __rtruediv__(self,o): return o*self.inv()
    def exp(self): return I(self.lo.exp().next_minus(),self.hi.exp().next_plus())
    def norm(self): return max(self.lo.copy_abs(),self.hi.copy_abs())
    def __repr__(self): return f'[{self.lo},{self.hi}]'
class ParameterJet:
    """Marker for a scalar Taylor jet in a parameter direction."""

def iv(x): return x if isinstance(x,(I,ParameterJet)) else I(x)
class J:
    """Normalized derivatives through the requested order."""
    def __init__(self,c): self.c=list(map(iv,c))
    def lift(self,o): return o if isinstance(o,J) else J([o]+[0]*(len(self.c)-1))
    def __neg__(self): return J([-x for x in self.c])
    def __add__(self,o): return J([x+y for x,y in zip(self.c,self.lift(o).c)])
    __radd__=__add__
    def __sub__(self,o): return self+-self.lift(o)
    def __rsub__(self,o): return o+-self
    def __mul__(self,o):
        a,b=self.c,self.lift(o).c
        return J([sum(a[k]*b[n-k] for k in range(n+1)) for n in range(len(a))])
    __rmul__=__mul__
    def inv(self):
        c=self.c; t=[c[0].inv()]
        for n in range(1,len(c)): t.append(-sum(c[k]*t[n-k] for k in range(1,n+1))/c[0])
        return J(t)
    def __truediv__(self,o): return self*self.lift(o).inv()
    def __rtruediv__(self,o): return o*self.inv()
    def exp(self):
        c=self.c;t=[c[0].exp()]
        for n in range(1,len(c)): t.append(sum(k*c[k]*t[n-k] for k in range(1,n+1))/n)
        return J(t)
def box(c,r):
    return I(down.subtract(D(c),D(r)),up.add(D(c),D(r)))
def rhs(s,l,p,w,theta,gamma,b,beta,sigma,nu,power):
    d=1+s*p/b
    F=((2-sigma-beta)*p-s*w/b)/d
    L=-sigma*p-s*w/b
    U=beta+s*F/b
    visc=(1-sigma-theta*U)*L-2*p+s*(sigma+1/b)*w/b
    m=((1-theta)*l).exp()
    H=(1-m*d)*w-m*sigma*p*p-((gamma-theta)*l).exp()*power*U-nu*visc
    return F,H
def polynomial(theta,logA,B,N):
    gamma=I(5)/3; a=1/(gamma-theta); b=1-a/3
    beta=a/b; sigma=1/b-1; nu=I('1.2')*((theta-1)*logA).exp()
    kappa=b*b/nu; power=((gamma-1)*logA).exp()
    # For each parameter triple these polynomials have parameter-specific coefficients.
    # Since d=m=1 at zero, H_n is independent of w_n.
    ell=[I(0)]; psi=[B]; W=[]
    for n in range(N+1):
        s=J(([0,1]+[0]*n)[:n+1])
        F,H=rhs(s,J(ell),J(psi),J(W+[0]),theta,gamma,b,beta,sigma,nu,power)
        wn=H.c[n]-(n-1)*W[-1]/kappa if n else H.c[0]
        W.append(wn); psi.append(wn/(n+1)); ell.append(F.c[n]/(n+1))
    return (ell,psi,W),(gamma,b,beta,sigma,nu,power,kappa)
def diff(c): return [i*c[i] for i in range(1,len(c))]
def powers(x,n):
    t=[I(1)]
    for _ in range(n): t.append(t[-1]*x)
    return t
def at(c,x,n):
    t=powers(x,len(c))
    return J([sum((comb(k,i)*c[k]*t[k-i] for k in range(i,len(c))),I(0)) for i in range(n+1)])
def verify(theta,logA,B,h,N,verbose=True):
    (ell,psi,W),(gamma,b,beta,sigma,nu,power,kappa)=polynomial(theta,logA,B,N)
    assert 0<theta.lo<=theta.hi<1 and b.lo>0 and logA.lo>0
    span=I(0,h.hi)
    s=J([span,1]+[0]*N)
    l,p,w=[at(c,span,N+1) for c in (ell,psi,W)]
    F,H=rhs(s,l,p,w,theta,gamma,b,beta,sigma,nu,power)
    r_mass=(at(diff(ell),span,N+1)-F).c[-1]
    r_mom=(s*s*at(diff(W),span,N+1)/kappa+w-H).c[-1]
    factor=powers(h,N+1)[-1]
    em=(factor*r_mass).norm(); ew=(factor*r_mom).norm()
    if verbose: print('log mass derivative residual',em,'normalized momentum residual',ew)
    def absmax(x): return iv(x).norm()
    def bound(x,c): assert absmax(x)<=D(c), (x,c)
    # Tube of radius 1 around W, for bounds on the exact mass reconstruction.
    wr=at(W,span,0).c[0]+I(-1,1)
    pr=B+span*wr
    d=1+span*pr/b
    assert d.lo>D('.89')
    bound(wr,'23'); bound(pr,'4.1')
    # log(phi/A)=(3-beta) integral psi/d - log d; both summands have opposite signs.
    assert pr.hi<0 and d.hi<=1 and beta.hi<3
    lr=I(((3-beta)*span*pr/d).lo,(-d.lo.ln().next_minus()).next_plus())
    lr=I(min(lr.lo,l.c[0].lo),max(lr.hi,l.c[0].hi))
    m=((1-theta)*lr).exp()
    e=((gamma-theta)*lr).exp()*power
    F=((2-sigma-beta)*pr-span*wr/b)/d
    L=-sigma*pr-span*wr/b; U=beta+span*F/b
    Fp=((2-sigma-beta)-span*F/b)/d; Fw=-span/(b*d)
    Jp=-theta*span*Fp/b*L-(1-sigma-theta*U)*sigma-2
    Jw=-theta*span*Fw/b*L-(1-sigma-theta*U)*span/b+span*(sigma+1/b)/b
    Hl=-(1-theta)*m*(d*wr+sigma*pr*pr)-(gamma-theta)*e*U
    Hp=-m*span*wr/b-2*m*sigma*pr-e*span*Fp/b-nu*Jp
    Hw=1-m*d-e*span*Fw/b-nu*Jw
    LipL=((3-beta)/(2*d*d)+1/(b*d))*h*h
    q=I(0,Hw.norm())+I(0,Hp.norm())*h+I(0,Hl.norm())*LipL
    assert q.hi<1
    err=(I(ew)+I(0,Hl.norm())*h*I(em))/(1-q)
    assert (q+I(ew)+I(0,Hl.norm())*h*I(em)).hi<1
    if verbose: print('q <=',q.hi,'w error <=',err.hi)
    errs=[(h*I(em)+LipL*err).hi,(h*err).hi,err.hi]
    for name,c,er in zip(('log_phi','psi','w'),(ell,psi,W),errs):
        v=at(c,h,0).c[0]+I(er.copy_negate(),er)
        if name=='log_phi': v+=logA
        if verbose: print(name,v,'remainder',er)




    return errs
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--theta',default='.008075309993')
    parser.add_argument('--log-a',default='4.23911566041')
    parser.add_argument('--B',default='-3.597325845')
    parser.add_argument('--radius',default='1e-8')
    parser.add_argument('--h',default='.02')
    parser.add_argument('--order',type=int,default=28)
    args=parser.parse_args()
    assert D(args.radius)>=0 and D(args.h)>0 and args.order>=1
    theta=box(args.theta,args.radius)
    logA=box(args.log_a,args.radius)
    B=box(args.B,args.radius)
    verify(theta,logA,B,I(args.h),args.order)
