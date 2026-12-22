# Article 2, Section 10: Theorems 10.2, 10.4, 10.5 and Proposition 10.3.
import numpy as np, sympy as sp
from mpmath import mp, quad, sech, tanh, exp, laguerre, log, catalan, ei, e1, euler, inf, mpf
mp.dps=20
def F(Js,ws):   # fonction H sur le plan, a partir des J_i
    def g(t):
        p=mpf(1); e=mpf(0)
        for J,w in zip(Js,ws): p*=sech(w*t/2); e+=2*J*tanh(w*t/2)
        return t/2*p*(1-exp(-e))
    return quad(g,[0,1,4,12,40,120])
def C(ws):
    def g(t):
        p=mpf(1)
        for w in ws: p*=sech(w*t/2)
        return t/2*p
    return quad(g,[0,1,4,12,40,120])
P=[mpf(1)/2]*2; T=[mpf(1),mpf(1)/2,mpf(1)/2]
print('1. constantes : plan',C(P)-8*log(2),' espace',C(T)-8*(catalan-log(2)))
def Fplan(J):
    a=2*J; I=(exp(-a)*(ei(a)-log(2*a)-euler)+exp(a)*(e1(a)-e1(2*a)))/(2*a); return 8*(log(2)-I)
print('2. forme fermee dans le plan :',[float(F([J,0.7],P)-Fplan(J+0.7)) for J in (mpf('0.2'),mpf(1),mpf(3))])
# energies sans utiliser la formule : E=<H>, integrale de H f_nn ; f_nn=2(-1)^n L_n(4J)e^{-2J} pour dJ
def nodes(n):
    x,w=np.polynomial.laguerre.laggauss(n); return x/2,w/2
def energie(ns,ws,q=40):
    # l'integrale sur t est faite avec Gauss-Legendre, celles sur J avec Gauss-Laguerre
    tx,tw=np.polynomial.legendre.leggauss(400); t=60*(tx+1)/2; tw=tw*30
    J,wJ=nodes(q); tot=t/2; tot0=t/2
    for n,w in zip(ns,ws):
        w=float(w); f=2*(-1)**n*np.array([float(laguerre(n,0,4*j)) for j in J])
        # poids e^{-2J} inclus ; e^{-2J tanh} evalue exactement aux noeuds
        tot=tot*np.array([ (wJ*f*np.exp(-2*J*np.tanh(w*s/2))).sum()/np.cosh(w*s/2) for s in t]); tot0=tot0/np.cosh(w*t/2)
    return (tw*(tot0-tot)).sum()
print('3. energies : calcul, formule')
for ns in [(0,0),(1,0),(1,1),(2,0),(3,1)]:
    s=(sum(ns)+1)/2; print('  plan',ns,round(energie(ns,P),8),round(float(8*log(2))-1/(2*s*s),8))
for ns in [(0,0,0),(1,0,0),(0,1,1),(1,2,0),(0,2,2)]:
    s=ns[0]+(ns[1]+ns[2])/2+1; print('  espace',ns,round(energie(ns,T),8),round(float(8*(catalan-log(2)))-1/(2*s*s),8))
# multiplicites
from collections import Counter
c=Counter((a+b)//2 for a in range(12) for b in range(12) if (a+b)%2==0 and a+b<12); print('4. plan, 2n+1 :',[c[n] for n in range(6)])
c=Counter(a+(b+d)//2+1 for a in range(7) for b in range(13) for d in range(13) if (b+d)%2==0 and a+(b+d)/2<6); print('   espace, n^2 :',[c[n] for n in range(1,7)])
c=Counter((a+b+d+e)//2+1 for a in range(11) for b in range(11) for d in range(11) for e in range(11) if a+b==d+e and a+b<6); print('   dimension 8, n^2 :',[c[n] for n in range(1,7)])
# algebre : crochets de Moyal des quadratiques (exacts a l'ordre 1) et commutation avec J
y1,y2,p1,p2,th=sp.symbols('y1 y2 p1 p2 theta')
def pb(f,g): return sum(sp.diff(f,a)*sp.diff(g,b)-sp.diff(f,b)*sp.diff(g,a) for a,b in((y1,p1),(y2,p2)))
J1=(y1**2+p1**2)/2;J2=(y2**2+p2**2)/2
S=[(y1*y2+p1*p2)/2,(y1*p2-y2*p1)/2,(J1-J2)/2]
print('5. su(2) :',[sp.expand(pb(S[i],S[(i+1)%3])-S[(i+2)%3]) for i in range(3)],[sp.expand(pb(s,J1+J2)) for s in S])
def star2(f,g): # ordre 2 du produit
    v=[y1,y2,p1,p2]; W=sp.Matrix([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]])
    return -th**2/8*sum(W[a,b]*W[c,d]*sp.diff(f,v[a],v[c])*sp.diff(g,v[b],v[d]) for a in range(4) for b in range(4) for c in range(4) for d in range(4) if W[a,b]*W[c,d]!=0)
Jt=J1+J2
print('   Casimir :',sp.expand(sum(s*s+star2(s,s) for s in S)-(Jt**2+star2(Jt,Jt)-th**2)/4))
# changement de coordonnees en dimension 6 : jacobien par differences finies
tx,tw=np.polynomial.legendre.leggauss(300); t=60*(tx+1)/2; tw=tw*30
pre=t/2/np.cosh(t/2)/np.cosh(t/4)**2
def Fn(a,b): return (tw*pre*(-np.expm1(-2*a*np.tanh(t/2)-2*b*np.tanh(t/4)))).sum()
def X(y):
    a=(y[0]**2+y[1]**2)/2; b=(y[2:]**2).sum()/2; u=Fn(a,0); v=Fn(a,b)-u
    return np.concatenate([np.sqrt(u/a)*y[:2],np.sqrt(v/b)*y[2:]])
r=np.random.default_rng(1); m=9; e=0
for _ in range(200):
    y=r.normal(size=6)*r.uniform(.2,3); h=1e-5
    M=np.array([(X(y+h*k)-X(y-h*k))/(2*h) for k in np.eye(6)]); m=min(m,np.linalg.det(M)); x=X(y)
    e=max(e,abs((x**2).sum()/2-Fn((y[0]**2+y[1]**2)/2,(y[2:]**2).sum()/2)))
print('6. jacobien minimal',m,' |x|^2/2-H',e)
# dimension 8 : constante et niveaux avec monopole ; etats elliptiques
Q=[mpf(1)/2]*4
print('7. dimension 8 :',C(Q)-4*(4*log(2)-1)/3)
for g2 in (0,1,2,3):
    c=Counter()
    for a in range(0,14):
        b=a-g2
        if b>=0: c[sp.Rational(a+b,2)+1]+=(a+1)*(b+1)
    print('   g =',sp.Rational(g2,2),[(str(N),k,k==N**2-sp.Rational(g2,2)**2) for N,k in sorted(c.items())[:4]])
# W elliptique, n=1 : normalisation, <S>, purete, par integration Gauss-Hermite exacte (theta=1)
gx,gw=np.polynomial.hermite.hermgauss(14)
Y=np.array(np.meshgrid(gx,gx,gx,gx,indexing='ij')).reshape(4,-1); W4=np.array(np.meshgrid(gw,gw,gw,gw,indexing='ij')).reshape(4,-1).prod(0)
a1,a2,b1,b2=Y; j1=(a1*a1+b1*b1)/2; j2=(a2*a2+b2*b2)/2; s=np.array([(a1*a2+b1*b2)/2,(a1*b2-a2*b1)/2,(j1-j2)/2]); be=.7; nn=np.array([np.sin(be),0,np.cos(be)])
X=2*(j1+j2)+4*nn@s; L2=1-2*X+X*X/2; w=4*L2*W4/(2*np.pi)**2   # e^{-2J}=e^{-|y|^2}
print('8. etat elliptique n=1 : norme',w.sum(),' <S>',(w*s).sum(1),' attendu',nn)
