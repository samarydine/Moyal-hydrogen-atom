# Article 2: Lemma 3.1, Remark 3.2, Prop. 4.1(b), fields (7.5), Prop. 6.1 (circle, angle between two passages at minimal distance).
import sympy as sp, numpy as np
from math import comb
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
th,r,w,c=sp.symbols('theta r w c',positive=True); u=sp.symbols('u',negative=True)
def weyl(a,k,psi,z): return sum(sp.Rational(comb(k,j),2**k)*(-sp.I*th)**k*sp.diff(a*sp.diff(psi,z,k-j),z,j) for j in range(k+1))
t=sp.exp(-c*r)*r**3+sp.sin(r)*r**2
d=weyl(sp.exp(-2*w),2,(sp.sqrt(r)*t).subs(r,sp.exp(w)),w)/2-(sp.sqrt(r)*(-th**2/2*sp.diff(t,r,2)-th**2*t/(8*r**2))).subs(r,sp.exp(w))
print('1. variable ln r : v^2/(2r^2) -> -th^2/2 d^2 - th^2/(8r^2) :',sp.simplify(d))
q1,p1,q2,p2=Y=sp.symbols('q1 p1 q2 p2',real=True)
def star(f,g):
    out=0; T=[(f,g,sp.Integer(1))]
    for n in range(5):
        out+=sum(a*b*k for a,b,k in T)/sp.factorial(n); N=[]
        for a,b,k in T:
            for x,y in ((q1,p1),(q2,p2)):
                N+=[(sp.diff(a,x),sp.diff(b,y),k*sp.I*th/2),(sp.diff(a,y),sp.diff(b,x),-k*sp.I*th/2)]
        T=[z for z in N if z[0]!=0 and z[1]!=0]
    return sp.expand(out)
L=[(q1*q2+p1*p2)/2,(q1*p2-q2*p1)/2,(q1**2+p1**2-q2**2-p2**2)/4]; J=(q1**2+p1**2+q2**2+p2**2)/2
print('2. J*J-J^2 =',sp.simplify(star(J,J)-J**2),' L*L-(J*J-th^2)/4 =',sp.simplify(sum(star(a,a) for a in L)-(star(J,J)-th**2)/4))
# 3. champs explicites de l'hydrogene, Z=theta=1
g=lambda j:j*j/4+5/8-(1-2*j)*np.exp(-2*j)/4
gp=lambda j:j/2+(1-j)*np.exp(-2*j); C=4/3
lam=lambda j:np.sqrt((2*C-1/g(j))/(2*j))
lamp=lambda j:(gp(j)/(2*g(j)**2)-lam(j)**2)/(2*j*lam(j))
def X(y): G=g((y[2:]@y[2:])/2); return np.concatenate([[1/np.sqrt(G)+np.sqrt(G)*y[0],y[0]**2*y[1]],lam((y[2:]@y[2:])/2)*y[2:]])
def E(y):
    u,v=y[:2]; z=y[2:]; j=z@z/2; G=g(j); M=np.zeros((6,6)); M[0,0]=np.sqrt(G); M[0,1]=2*u*v; M[1,1]=u*u
    for a in range(4): M[2+a,0]=z[a]*gp(j)/(2*np.sqrt(G))*(u-1/G); M[2+a,2:]=lamp(j)*z[a]*z; M[2+a,2+a]+=lam(j)
    return M
R=np.random.default_rng(3); e=0
for _ in range(100):
    y=np.concatenate([[-R.uniform(.2,2)],R.normal(size=5)]); h=1e-6; e=max(e,max(abs((X(y+h*k)-X(y-h*k))/(2*h)-E(y)[i]).max() for i,k in enumerate(np.eye(6))))
print('3. champs explicites, ecart max',e)
# 4. mouvement classique radial : cercle et d(angle)/dt = dx1/dr ; angle entre deux pericentres
P={'coulomb':(lambda r:-1/r,lambda r:1/r**2,1.),'oscillateur':(lambda r:r*r/2,lambda r:r,1.),'cornell':(lambda r:-1/r+r,lambda r:1/r**2+1,1.)}
for n,(V,dV,_) in P.items():
    G=1.7; a=brentq(lambda s:s**3*dV(s)-G,1e-3,50); Uf=lambda r:G/(2*r*r)+V(r); x1=lambda r:np.sign(r-a)*np.sqrt(max(0,2*(Uf(r)-Uf(a))))
    rad=.45; E0=Uf(a)+rad**2/2
    s=solve_ivp(lambda t,z:[z[1],G/z[0]**3-dV(z[0]),np.sqrt(G)/z[0]**2],(0,40),[a,rad,0],rtol=1e-11,atol=1e-12,dense_output=True)
    T=np.linspace(0,12,400); z=s.sol(T); X1=np.array([x1(q) for q in z[0]]); dev=abs(np.hypot(X1,z[1])-rad).max()
    inv=lambda X:brentq(lambda q:x1(q)-X,1e-2,60,xtol=1e-14)
    dx=lambda q:(dV(q)-G/q**3)/x1(q) if abs(q-a)>1e-6 else np.sqrt(3*G/a**4+(dV(a+1e-5)-dV(a-1e-5))/2e-5)
    f=lambda ph:(lambda q:np.sqrt(G)/q**2/dx(q))(inv(rad*np.cos(ph))); ps=quad(f,0,2*np.pi,limit=200,points=[np.pi/2,3*np.pi/2])[0]
    Tr=quad(lambda ph:1/dx(inv(rad*np.cos(ph))),0,2*np.pi,limit=200,points=[np.pi/2,3*np.pi/2])[0]
    w0=s.sol(1.)  ; w1=s.sol(1.+Tr)
    print('4.',n,' rayon constant a',dev,' angle/pi',ps/np.pi,' direct',(w1[2]-w0[2])/np.pi,' retour',abs(w1[:2]-w0[:2]).max())
