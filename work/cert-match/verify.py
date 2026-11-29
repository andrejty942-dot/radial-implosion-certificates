"""Validate the constant-viscosity multiple-shooting zero by Brouwer."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from runpy import run_path
from subprocess import run
from sys import executable

import numpy as np

from flows import STATE_SCALE, numerical_nodes, terminal, time_grid, validated_flows
from interval import Dual, I, inverse3, matmul, stack, sum_up, up


WORK=Path(__file__).resolve().parent.parent
PARAMETER_CENTER=['0.5387308100335','4.134811022358','-3.403912974102']
CANONICAL_MESH = (768, 4096, 14)
CANONICAL_RADIUS = '0.00000001'
THEOREM_BOUND = Fraction('1.2e-9')
THEOREM_EPSILON_RANGE = (Fraction('0.53873080994'), Fraction('0.53873081013'))


def rational_array(array):
    return stack([rational_array(a) if isinstance(a,list) else I.rational(a) for a in array],axis=0)


def from_exact(x):
    lo,hi=x.as_rationals()
    return I(I.rational(lo).lo,I.rational(hi).hi)


def row_bound(matrix):
    return sum_up(matrix.mag())


def add_bounds(*vectors):
    total=vectors[0]
    for later in vectors[1:]:
        total=up(total+later)
    return total


def positive_matvec(A,r):
    return sum_up(up(A*r[...,None,:]))


def first_column(col):
    zeros=np.zeros_like(col.lo)
    return stack([col,I(zeros),I(zeros)])


def read_start(radius_exact, radius_text):
    tail_script=WORK/'cert-tail'/'affine.py'
    certified=run([executable,'-B','-X','utf8',str(tail_script),'--radius',radius_text],check=True,
                  capture_output=True,text=True,encoding='utf-8')
    tail_record=json.loads(certified.stdout)
    if radius_exact>Fraction(tail_record['max_radius']) or Fraction(tail_record['h']) != Fraction(1,50):
        raise ArithmeticError('tail certificate has a different radius or initial time')
    p0=tail_record['p0']
    if (p0!=PARAMETER_CENTER or tail_record['inputs']!=['epsilon','logA','B']
            or tail_record['outputs']!=['log_phi','psi','w']):
        raise ArithmeticError('tail certificate describes a different parameter map')
    exact_epsilon=Fraction(p0[0])
    model=run_path(str(WORK/'cert-center'/'center.py'))
    model['check_constants']()
    center=model['enclose_center']
    exact=center(exact_epsilon,exact_epsilon,eta=Fraction(1,5),order=20)
    box=center(exact_epsilon-radius_exact,exact_epsilon+radius_exact,eta=Fraction(1,5),order=20)
    C=I(STATE_SCALE['center'])
    T=I(STATE_SCALE['tail'])
    left_value=stack([from_exact(x.val) for x in exact])/C
    left_slope=first_column(stack([from_exact(x.derivative) for x in box])/C)
    right_value=rational_array(tail_record['offset'])/T
    right_slope=rational_array(tail_record['jacobian'])/T[:,None]
    radius=I.rational(radius_exact)
    tail_deviation=(rational_array(tail_record['offset_roundoff'])
                    +radius*I(row_bound(rational_array(tail_record['jacobian_error'])))
                    +radius*radius*rational_array(tail_record['quadratic_coefficient'])
                    +rational_array(tail_record['exact_tail_remainder']))/T
    print('center and tail initial certificates recomputed',flush=True)
    print('tail endpoint remainder sharp bounds =',tail_record['exact_tail_remainder'],flush=True)
    return p0, (left_value,left_slope,np.zeros(3)), (right_value,right_slope,tail_deviation.hi)


class Arc:
    def __init__(self, kind, count, order, p0, initial, radius):
        value,slope,nonlinear_start=initial
        epsilon=I.rational(p0[0])
        time,step,guess_grid=time_grid(kind,count)
        self.nodes=numerical_nodes(kind,guess_grid,float(p0[0]),value.mid())
        print(f'{kind} numerical nodes ready',flush=True)
        nominal,tangent=validated_flows(kind,time,step,self.nodes,radius,
                                       epsilon,epsilon+I.pm(radius),order)
        # The Q matrices are untrusted guesses. Their inverses and all
        # transformed interval blocks are recomputed by outward arithmetic.
        Q=[np.eye(3)]
        for midpoint in tangent[:,:,:3].mid():
            Q.append(np.linalg.qr(midpoint@Q[-1])[0])
        Q=np.asarray(Q)
        self.Q=Q
        if np.any(row_bound(I(Q))>2):
            raise ArithmeticError('Q rows exceed the flow input envelope')
        inv=inverse3(I(Q[1:]))
        tangent_y=matmul(matmul(inv,tangent[:,:,:3]),I(Q[:-1]))
        tangent_p=first_column(matmul(inv,tangent[:,:,3,None])[...,0])
        self.M=tangent_y.mid()
        self.N=tangent_p.mid()
        self.start=slope.mid()  # initial frame is the exact identity
        self.first=add_bounds((value-I(self.nodes[0])).mag(),nonlinear_start,
                              up(radius*row_bound(slope-I(self.start))))
        nominal_defect=matmul(inv,(nominal-I(self.nodes[1:]))[...,None])[...,0].mag()
        derivative_error=add_bounds(row_bound(tangent_y-I(self.M)),row_bound(tangent_p-I(self.N)))
        self.dev=add_bounds(nominal_defect,up(radius*derivative_error))
        print(f'{kind} node defects: max nominal={np.max(nominal_defect):.4g} '
              f'max nonlinear={np.max(up(radius*derivative_error)):.4g}',flush=True)

    def transport(self):
        # At each node, x_i = sensitivity_i * dp + forced_i. Only the
        # absolute value of the forced term is needed for the box test.
        sensitivity=[I(self.start)]
        forced=[self.first]
        for M,N,dev in zip(self.M,self.N,self.dev):
            sensitivity.append(matmul(I(M),sensitivity[-1])+I(N))
            forced.append(add_bounds(positive_matvec(np.abs(M),forced[-1]),dev))
        return stack(sensitivity,axis=0),np.asarray(forced)


def check_root(center, tail, radius):
    final=center.nodes[-1]
    tip=tail.nodes[-1]
    nominal=stack(terminal([I(v) for v in tip]))-I(final)
    # The terminal map is affine, with no parameter dependence at theta=0.
    derivatives=stack([x.d for x in terminal([Dual(I(tip[i]),np.eye(4)[i]) for i in range(3)])],axis=0)
    Jc=-center.Q[-1]
    bound_t=matmul(derivatives[:,:3],I(tail.Q[-1]))
    Jt=bound_t.mid()
    match_dev=add_bounds(nominal.mag(),up(radius*row_bound(bound_t-I(Jt))))

    C,E=center.transport()
    T,H=tail.transport()
    matching=matmul(I(Jc),C[-1])+matmul(I(Jt),T[-1])
    inverse=inverse3(matching)
    param_bound=positive_matvec(inverse.mag(),add_bounds(
        match_dev,positive_matvec(np.abs(Jc),E[-1]),positive_matvec(np.abs(Jt),H[-1])))
    left_bound=add_bounds(E,positive_matvec(C.mag(),param_bound))
    right_bound=add_bounds(H,positive_matvec(T.mag(),param_bound))
    if not all(np.isfinite(vec).all() for vec in (param_bound,left_bound,right_bound)):
        raise ArithmeticError('nonfinite displacement bound')
    print('nominal matching residual abs upper =',nominal.mag(),flush=True)
    print('reference Schur matrix midpoint =\n',matching.mid(),flush=True)
    print('reference Schur interval max width <=',np.max(up(matching.hi-matching.lo)),flush=True)
    print('parameter displacement bounds =',param_bound,flush=True)
    print('max center and tail node displacement bounds =',np.max(left_bound),np.max(right_bound),flush=True)
    return max(np.max(param_bound),np.max(left_bound),np.max(right_bound)),param_bound


def parameter_enclosure(center, radius):
    center = Fraction(center)
    radius = Fraction.from_float(float(radius))
    return center - radius, center + radius


def print_parameter_ranges(p0,bounds):
    digits=16
    scale=10**digits
    for name,middle,r in zip(('epsilon','logA','B'),p0,bounds):
        ends=[end*scale for end in parameter_enclosure(middle,r)]
        low=ends[0].numerator//ends[0].denominator
        high=-(-ends[1].numerator//ends[1].denominator)

        def stringify(k):
            whole,tail=divmod(abs(k),scale)
            return f"{'-' if k<0 else ''}{whole}.{tail:0{digits}d}"

        print(f'{name} in [{stringify(low)}, {stringify(high)}]',flush=True)


def main():
    if not __debug__:
        raise ArithmeticError('run without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    center_steps, tail_steps, order = CANONICAL_MESH
    parser.add_argument('--center',type=int,default=center_steps)
    parser.add_argument('--tail',type=int,default=tail_steps)
    parser.add_argument('--order',type=int,default=order)
    parser.add_argument('--radius',default=CANONICAL_RADIUS)
    args=parser.parse_args()
    radius_exact=Fraction(args.radius)
    if not (0<radius_exact<=Fraction('0.000004') and 1<=args.order<=60 and
            args.center>0 and args.tail>0):
        parser.error('radius or discretization outside this checker\'s range')
    print(f'NumPy {np.__version__}; outward binary64 and exact rational input',flush=True)
    print(f'theta=0 (exact), mesh={args.center}+{args.tail}, Taylor order={args.order}',flush=True)
    p0,left,right=read_start(radius_exact,args.radius)
    radius=I.rational(radius_exact)
    # An outward-widened radius is used in all upper estimates. Only the
    # final comparison uses the lower enclosure of the exact radius.
    with np.errstate(invalid='raise',over='raise',divide='raise',under='ignore'):
        center=Arc('center',args.center,args.order,p0,left,radius.hi)
        tail=Arc('tail',args.tail,args.order,p0,right,radius.hi)
        bound,parameters=check_root(center,tail,radius.hi)
    print(f'Brouwer bound={bound:.12g}, exact radius={args.radius}',flush=True)
    if not np.isfinite(bound) or bound>=radius.lo:
        raise ArithmeticError('strict self-map was not verified')
    if (args.center, args.tail, args.order) == CANONICAL_MESH and radius_exact == Fraction(CANONICAL_RADIUS):
        lo,hi=parameter_enclosure(p0[0],parameters[0])
        if Fraction.from_float(float(bound))>=THEOREM_BOUND:
            raise ArithmeticError('the theorem self-map bound was not verified')
        if lo<THEOREM_EPSILON_RANGE[0] or hi>THEOREM_EPSILON_RANGE[1]:
            raise ArithmeticError('the theorem epsilon interval was not verified')
        print('Theorem bound and exact rational epsilon enclosure verified',flush=True)
    print('VERIFIED: an exact radial profile at theta=0 exists in the parameter box',flush=True)
    print_parameter_ranges(p0,parameters)


if __name__=='__main__':
    main()
