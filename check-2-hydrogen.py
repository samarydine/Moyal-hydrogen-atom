# Article 2: Lemma 3.1, Lemma 4.2, H*f=Ef for four bound states (Theorem 7.1), change of coordinates (5.3) and density (5.8).
import sympy as sp, numpy as np
from math import comb, factorial
from scipy.integrate import quad
u,v,s,r,th,Z,c=sp.symbols('u v s r theta Z c',real=True)
# 1. operateur de u^4 v^2/2 + u^2 v : u multiplication, v=-i theta d/du, ordre de Weyl, psi = r phi(r)
phi=sp.Function('phi')
def weyl(a,k,psi):  # symbole a(u) v^k
    return sum(sp.Rational(comb(k,j),2**k)*(-sp.I*th)**k*sp.diff(a*sp.diff(psi,u,k-j),u,j) for j in range(k+1))
t=sp.exp(-c*r)*r**3+sp.sin(r)*r**2       # fonctions test
psi=(r*t).subs(r,-1/u)
d=weyl(u**4,2,psi)/2-(r*(-th**2/2*sp.diff(t,r,2)-th**2*t/(2*r**2))).subs(r,-1/u)
print('1. u^4v^2/2 -> -th^2/2 d^2/dr^2 - th^2/(2r^2) :',sp.simplify(d),'| u^2v -> -i th d/dr :',sp.simplify(weyl(u**2,1,psi)-(r*(-sp.I*th)*sp.diff(t,r)).subs(r,-1/u)))
# 2. valeurs propres de g : <N|g|N>, modes 2 et 3
from numpy.polynomial.laguerre import laggauss
from scipy.special import eval_genlaguerre as L
x,w=laggauss(60)     # x=2j, poids e^{-2j}
j=x/2
g=lambda j:j**2/4+5/8-(1-2*j)*np.exp(-2*j)/4
# trace de g P_N /(N+1) : mesure d^4y/(2pi)^2 = j dj
ev=[(w/2*j*g(j)*4*(-1)**N*L(N,1,4*j)).sum()/(N+1) for N in range(8)]
print('2. g :',np.round(ev,10)); print('   attendu :',[(N+1)**2/4+.75+(1/32 if N==1 else 0) for N in range(8)])
# 3. H*f = E f, point par point, theta=Z=1 : produit de Moyal en (u,v) calcule a partir de la serie (finie)
def test(l,nr,nr2,pt):
    N=nr+l+1; N2=nr2+l+1
    R=lambda n,M,q:q**(l+1)*sp.exp(-q/M)*sp.assoc_laguerre(n,2*l+1,2*q/M)
    ps=lambda n,M,q:(r*R(n,M,r)).subs(r,-1/q)
    G=ps(nr,N,u+s/2)*ps(nr2,N2,u-s/2)*sp.exp(-sp.I*v*s)
    a=sp.Rational((2*l+1)**2,4)+sp.Rational(3,4)
    P=u**4*v**2/2+a*u**2/2+u
    tot=0
    for n in range(0,7):
        for k in range(n+1):
            p=sp.diff(P,u,n-k,v,k)
            if p!=0: tot+=(sp.I/2)**n/factorial(n)*comb(n,k)*(-1)**k*p*sp.diff(G,v,n-k,u,k)
    F=sp.lambdify(s,tot.subs({u:pt[0],v:pt[1]}),'numpy'); G0=sp.lambdify(s,G.subs({u:pt[0],v:pt[1]}),'numpy')
    b=2*abs(pt[0])*(1-1e-3)
    I=lambda f,h:quad(lambda z:h(f(z)),-b,b,limit=400)[0]
    A=I(F,np.real)+1j*I(F,np.imag); B=I(G0,np.real)+1j*I(G0,np.imag)
    print('  l,nr,nr2',l,nr,nr2,' (H*f)/f =',np.round(A/B,8),' attendu',-1/(2*N*N))
print('3.'); test(0,0,0,(-.8,.3)); test(1,0,1,(-.7,.5)); test(1,1,0,(-.9,-.4)); test(2,0,0,(-.5,.2))
# 4. changement de coordonnees
Zn=1.; C=4/3
def X(y):
    U,V=y[:2]; J=(y[2:]**2).sum()/2; q=np.sqrt(g(J)); return np.concatenate([[Zn/q+q*U,U*U*V],np.sqrt((2*C-Zn**2/g(J))/(2*J))*y[2:]])
R=np.random.default_rng(2); m=9; e=0; bad=0
for _ in range(400):
    y=np.concatenate([[-np.exp(R.normal())],[R.normal()*2],R.normal(size=4)*R.uniform(.1,3)]); h=1e-6*np.maximum(1e-1,abs(y))
    M=np.array([(X(y+h*k)-X(y-h*k))/(2*(h*k).sum()) for k in np.eye(6)]); D=np.linalg.det(M); J=(y[2:]**2).sum()/2; G=g(J); gp=J/2+(1-J)*np.exp(-2*J); Q=C-1/(2*G)
    rho=np.sqrt(G)*y[0]**2*(gp/(2*G*G))*Q/J; m=min(m,D); e=max(e,abs(D/rho-1)); x_=X(y)
    bad+=abs((x_**2).sum()/2-(y[0]**4*y[1]**2/2+G*y[0]**2/2+y[0]+C))>1e-9 or x_[0]>=np.sqrt(2*C-(x_[2:]**2).sum())
print('4. jacobien min',m,' ecart relatif a la formule',e,' echecs',bad)
jj=np.linspace(0,50,100001); print('   min de g\' :',(jj/2+(1-jj)*np.exp(-2*jj)).min())
