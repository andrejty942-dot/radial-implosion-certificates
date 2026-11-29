"""Short validated flows of the constant-viscosity normalized equations."""

from fractions import Fraction
from math import exp, log

import numpy as np

from interval import Dual, I, RECIP, Series, down, isum, stack, sum_up, up


S_MATCH = Fraction(467,5000)
R_START = Fraction(1,5)
STATE_SCALE = {'center': np.array([1/16,1,1/4.]), 'tail': np.array([1,1,16.])}


def log_s_match():
    # log S = -2 sum_{n>=0} x^(2n+1)/(2n+1), x=(1-S)/(1+S).
    x=(1-S_MATCH)/(1+S_MATCH)
    power=x
    total=Fraction(0)
    for i in range(160):
        total+=power/(2*i+1)
        power*=x*x
    remainder=2*power/(321*(1-x*x))
    return I(I.rational(-2*total-remainder).lo,I.rational(-2*total).hi)


LOG_MATCH = log_s_match()
GAMMA = I.rational(Fraction(5,3))
ROOT_FRACTION = I.rational(R_START)
MATCH_FRACTION = I.rational(S_MATCH)
A = I.rational('0.6')
B = I.rational('0.8')


def ex(value):
    return value.exp() if isinstance(value,(I,Dual,Series)) else exp(value)


def equation(kind,time,y,epsilon):
    rigorous=isinstance(epsilon,(I,Dual,Series))
    gamma=GAMMA if rigorous else 5/3
    eps2=2*epsilon
    a,b=(A,B) if rigorous else (.6,.8)
    beta,sigma=.75,.25
    if kind=='center':
        start=ROOT_FRACTION if rigorous else .2
        log_s=LOG_MATCH if rigorous else log(float(S_MATCH))
        stretch=ex(-b*log_s)-start
        xi=start+stretch*time
        q,w,ell=y[0]/16,y[1],y[2]/4
        X=b+q
        H=-(a+w+2*q)/X
        inertia=(1-b)*q+X*w
        momentum=xi*xi*ex(ell)*inertia+ex(gamma*ell)*H
        stretch_over_xi=stretch/xi
        return (16*(w-q)*stretch_over_xi,
                (momentum/eps2-2*(w-q))*stretch_over_xi,
                4*H*stretch_over_xi)
    s=-1/time
    ell,psi,w=y[0],y[1],16*y[2]
    d=1+s*psi/b
    F_log=((2-sigma-beta)*psi-s*w/b)/d
    L=-sigma*psi-s*w/b
    slope=beta+s*F_log/b
    J=(1-sigma)*L-2*psi+s/b*(sigma+1/b)*w
    G=-b*b*((ex(ell)*(d*w+sigma*psi*psi)+ex(gamma*ell)*slope)/eps2+J)
    return (s*s*F_log,s*s*w,G/16)


def terminal(tail):
    s=MATCH_FRACTION
    P,psi,w=tail[0],tail[1],16*tail[2]
    return (16*s*psi, s*(-.25*psi-s*w/B), 4*(P+A*LOG_MATCH))


def time_grid(kind, count):
    if kind=='center':
        first,last=Fraction(0),Fraction(1)
    else:
        first,last=Fraction(-50),-1/S_MATCH
    step=(last-first)/count
    start=stack([I.rational(first+i*step) for i in range(count)])
    return start,I.rational(step),np.linspace(float(first),float(last),count+1)


def numerical_nodes(kind, grid, epsilon, first):
    """Produce guesses. Every local flow mismatch is checked later."""
    nodes=[np.asarray(first)]

    def cycle(t,h,value,count):
        dt=h/count
        y=value.copy()
        for j in range(count):
            x=t+j*dt
            k1=np.asarray(equation(kind,x,y,epsilon))
            k2=np.asarray(equation(kind,x+dt/2,y+dt*k1/2,epsilon))
            k3=np.asarray(equation(kind,x+dt/2,y+dt*k2/2,epsilon))
            k4=np.asarray(equation(kind,x+dt,y+dt*k3,epsilon))
            y=y+(dt/6)*(k1+2*k2+2*k3+k4)
        return y

    for left,right in zip(grid[:-1],grid[1:]):
        h=right-left
        y2=cycle(left,h,nodes[-1],2)
        y4=cycle(left,h,nodes[-1],4)
        y8=cycle(left,h,nodes[-1],8)
        rich4=y4+(y4-y2)/15
        rich8=y8+(y8-y4)/15
        nodes.append(rich8+(rich8-rich4)/31)
    result=np.asarray(nodes)
    if not np.isfinite(result).all():
        raise ArithmeticError('nonfinite numerical nodes')
    return result


def local_coefficients(kind, time, step, initial, epsilon, order):
    x=Series([time,step],degree=1)
    series=[Series([component]) for component in initial]
    vector_field=equation(kind,x,series,Series.const(epsilon))
    for n in range(order):
        for component,source in zip(series,vector_field):
            component.cache.append(step*RECIP[n+1]*source[n])
    return [item.cache for item in series]


def a_priori(kind, time, step, initial, epsilon):
    inside=time+I(0,step.hi)
    box=initial+I.pm(np.full_like(initial.lo,1e-4))
    for _ in range(32):
        slope=stack(equation(kind,inside,[box[:,i] for i in range(3)],epsilon))
        flow=initial+I(0,1)*step*slope
        bad=~((box.lo<flow.lo)&(flow.hi<box.hi))
        if not np.any(bad):
            return inside,box
        lo,hi=np.minimum(flow.lo,box.lo),np.maximum(flow.hi,box.hi)
        pad=up(.08*(hi-lo)+1e-10)
        box=I(np.where(bad,down(lo-pad),box.lo),np.where(bad,up(hi+pad),box.hi))
    raise ArithmeticError(f'{kind} local flow tube did not close')


def derivative_input(values, epsilon):
    return ([Dual(values[:,i],np.eye(4)[i]) for i in range(3)],
            Dual(epsilon,np.eye(4)[3]))


def validated_flows(kind, time, step, nodes, limit, epsilon0, epsilon, order):
    # Q-frames used later have row sums at most 2.
    initial=I(nodes[:-1])+I.pm(up(2*limit))
    inside,tube=a_priori(kind,time,step,initial,epsilon)
    gap=B+tube[:,0]/16 if kind=='center' else 1-tube[:,1]/(B*inside)
    if np.any(gap.lo<=0):
        raise ArithmeticError(f'{kind} transport denominator is not positive')
    tube_dual,param=derivative_input(tube,epsilon)
    bounds=[step*x for x in equation(kind,inside,tube_dual,param)]
    L=np.max(np.stack([sum_up(q.d.mag()[:,:3]) for q in bounds]),axis=0)
    p=np.max(np.stack([q.d.mag()[:,3] for q in bounds]),axis=0)
    if np.any(L>4):
        raise ArithmeticError(f'{kind} derivative bound too large: {np.max(L):.5g}')
    U=I(L).exp().hi
    Z=up(U*p)

    coeff=local_coefficients(kind,inside,step,tube_dual,param,order+1)
    remainder=[q[-1] for q in coeff]
    rem_value=stack([q.v for q in remainder])
    rem_d=[]
    for q in remainder:
        row=q.d.mag()
        coeff_y=sum_up(row[:,:3])
        rem_d.append(np.column_stack((np.repeat(up(coeff_y*U)[:,None],3,axis=1),
                                      up(up(coeff_y*Z)+row[:,3]))))
    d_error=I.pm(np.stack(rem_d,axis=-2))

    start_dual,param=derivative_input(initial,epsilon)
    coeff=local_coefficients(kind,time,step,start_dual,param,order)
    derivative=stack([isum(q.d for q in c) for c in coeff],axis=-2)+d_error

    coeff=local_coefficients(kind,time,step,[I(nodes[:-1,i]) for i in range(3)],epsilon0,order)
    nominal=stack([isum(c) for c in coeff])+rem_value
    if not (np.isfinite(nominal.mag()).all() and np.isfinite(derivative.mag()).all()):
        raise ArithmeticError('nonfinite interval Taylor result')
    print(f'{kind} local flow bounds: steps={len(time.lo)} '
          f'min transport gap>={np.min(gap.lo):.12g} max h ||J||={np.max(L):.4g} '
          f'Taylor value tail={np.max(rem_value.mag()):.4g} '
          f'Taylor derivative tail={np.max(d_error.mag()):.4g}',flush=True)
    return nominal,derivative
