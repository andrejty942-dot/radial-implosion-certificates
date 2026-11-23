"""Directed binary64 intervals and coefficient-wise Taylor arithmetic.

Only the nearest-rounded IEEE-754 elementary operations are assumed. No
transcendental function from libm is used to certify an interval.
"""

from fractions import Fraction

import numpy as np


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


class I:
    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = self.lo if hi is None else np.asarray(hi, dtype=np.float64)

    @staticmethod
    def rational(exact):
        exact = Fraction(exact)
        near = float(exact)
        converted = Fraction.from_float(near)
        return I(down(near) if converted > exact else near,
                 up(near) if converted < exact else near)

    @staticmethod
    def pm(radius):
        return I(-radius, radius)

    def __getitem__(self, index):
        return I(self.lo[index], self.hi[index])

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __add__(self, other):
        if isinstance(other, (Dual, Series)):
            return NotImplemented
        other = as_i(other)
        return I(down(self.lo+other.lo), up(self.hi+other.hi))

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, (Dual, Series)):
            return NotImplemented
        return self + (-as_i(other))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, (Dual, Series)):
            return NotImplemented
        other = as_i(other)
        a, b = self.lo*other.lo, self.lo*other.hi
        c, d = self.hi*other.lo, self.hi*other.hi
        return I(down(np.minimum(np.minimum(a,b),np.minimum(c,d))),
                 up(np.maximum(np.maximum(a,b),np.maximum(c,d))))

    __rmul__ = __mul__

    def reciprocal(self):
        if np.any((self.lo <= 0) & (self.hi >= 0)):
            raise ArithmeticError('interval denominator contains zero')
        return I(down(1./self.hi), up(1./self.lo))

    def __truediv__(self, other):
        if isinstance(other, (Dual, Series)):
            return NotImplemented
        return self * as_i(other).reciprocal()

    def __rtruediv__(self, other):
        return self.reciprocal()*other

    def mag(self):
        return np.maximum(np.abs(self.lo),np.abs(self.hi))

    def mid(self):
        return .5*self.lo+.5*self.hi

    def exp(self):
        if np.any(self.mag() > 16):
            raise ArithmeticError('exponential input exceeds the certified range')
        ends = np.stack((self.lo,self.hi))
        x = I(ends/64)  # exact scaling for normal values; widen for subnormals
        x = I(down(x.lo), up(x.hi))
        poly = I(1)
        for k in range(16,0,-1):
            poly = 1 + (x*poly)*RECIP[k]
        # For |x| <= 1/4, tail <= 2 (1/4)^17 / 17! < 1e-23.
        value = poly + I.pm(1e-23)
        for _ in range(6):
            value = value*value
        return I(value.lo[0],value.hi[1])


def as_i(v):
    return v if isinstance(v,I) else I(v)


RECIP = [None]+[I.rational(Fraction(1,k)) for k in range(1,129)]


def stack(values, axis=-1):
    return I(np.stack([a.lo for a in values],axis=axis),
             np.stack([a.hi for a in values],axis=axis))


def isum(values):
    values = iter(values)
    total = next(values)
    for item in values:
        total = total+item
    return total


def matmul(a, b):
    a,b = as_i(a),as_i(b)
    return isum(a[...,i,None]*b[...,i,None,:] for i in range(a.lo.shape[-1]))


def inverse3(a):
    a=as_i(a)
    rows=[]
    for j in range(3):
        row=[]
        for i in range(3):
            l,m=(i+1)%3,(i+2)%3
            v,w=(j+1)%3,(j+2)%3
            row.append(a[...,l,v]*a[...,m,w]-a[...,l,w]*a[...,m,v])
        rows.append(stack(row))
    adj=stack(rows,axis=-2)
    det=isum(a[...,0,j]*adj[...,j,0] for j in range(3))
    return adj/det[...,None,None]


def sum_up(a, axis=-1):
    """Outward sum of nonnegative floating-point numbers."""
    a = np.moveaxis(a,axis,0)
    total = a[0]
    for j in range(1,len(a)):
        total = up(total+a[j])
    return total


class Dual:
    def __init__(self, value, derivative=None):
        self.v = as_i(value)
        self.d = I(np.zeros(4)) if derivative is None else as_i(derivative)

    def __neg__(self):
        return Dual(-self.v,-self.d)

    def __add__(self, other):
        if isinstance(other,Series):
            return NotImplemented
        other=as_dual(other)
        return Dual(self.v+other.v,self.d+other.d)

    __radd__=__add__

    def __sub__(self, other):
        if isinstance(other,Series):
            return NotImplemented
        return self+(-as_dual(other))

    def __rsub__(self, other):
        return (-self)+other

    def __mul__(self, other):
        if isinstance(other,Series):
            return NotImplemented
        other=as_dual(other)
        return Dual(self.v*other.v,
                    self.d*other.v[...,None]+self.v[...,None]*other.d)

    __rmul__=__mul__

    def reciprocal(self):
        inv=self.v.reciprocal()
        return Dual(inv,-self.d*(inv*inv)[...,None])

    def __truediv__(self, other):
        if isinstance(other,Series):
            return NotImplemented
        return self*as_dual(other).reciprocal()

    def __rtruediv__(self, other):
        return self.reciprocal()*other

    def exp(self):
        value=self.v.exp()
        return Dual(value,self.d*value[...,None])


def as_dual(v):
    return v if isinstance(v,Dual) else Dual(v)


class Series:
    """Lazy Taylor coefficients. Variables receive new coefficients from the ODE."""
    def __init__(self, values=None, operation=None, degree=None):
        self.cache=[] if values is None else values
        self.operation=operation
        self.degree=degree

    @classmethod
    def const(cls,value):
        if not isinstance(value,(I,Dual)):
            value=I(value)
        return cls([value],degree=0)

    def __getitem__(self,n):
        if self.degree is not None and n>self.degree:
            return I(0)
        while n>=len(self.cache):
            self.cache.append(self.operation(len(self.cache)))
        return self.cache[n]

    def __add__(self, other):
        other=as_series(other)
        degree=(None if self.degree is None or other.degree is None
                else max(self.degree,other.degree))
        return Series(operation=lambda n:self[n]+other[n],degree=degree)

    __radd__=__add__

    def __neg__(self):
        return Series(operation=lambda n:-self[n],degree=self.degree)

    def __sub__(self, other):
        return self+(-as_series(other))

    def __rsub__(self, other):
        return (-self)+other

    def __mul__(self, other):
        other=as_series(other)
        degree=(None if self.degree is None or other.degree is None
                else self.degree+other.degree)

        def coefficient(n):
            lo=0 if other.degree is None else max(0,n-other.degree)
            hi=n if self.degree is None else min(n,self.degree)
            return isum(self[j]*other[n-j] for j in range(lo,hi+1))

        return Series(operation=coefficient,degree=degree)

    __rmul__=__mul__

    def reciprocal(self):
        if self.degree==0:
            return Series.const(self[0].reciprocal())
        result=Series([self[0].reciprocal()])

        def higher(n):
            hi=n if self.degree is None else min(n,self.degree)
            return -result[0]*isum(self[j]*result[n-j] for j in range(1,hi+1))

        result.operation=higher
        return result

    def __truediv__(self, other):
        return self*as_series(other).reciprocal()

    def __rtruediv__(self, other):
        return self.reciprocal()*other

    def exp(self):
        if self.degree==0:
            return Series.const(self[0].exp())
        result=Series([self[0].exp()])

        def higher(n):
            hi=n if self.degree is None else min(n,self.degree)
            return isum(j*self[j]*result[n-j] for j in range(1,hi+1))*RECIP[n]

        result.operation=higher
        return result


def as_series(v):
    return v if isinstance(v,Series) else Series.const(v)
