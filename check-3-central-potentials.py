# Article 2: Theorem 5.1 for other central potentials, levels of Table 4, charmonium levels of Table 3.
import numpy as np
from scipy.optimize import brentq
from scipy.special import ai_zeros
from scipy.linalg import eigh_tridiagonal
from scipy.interpolate import CubicSpline
g=lambda j:j*j/4+5/8-(1-2*j)*np.exp(-2*j)/4
gp=lambda j:j/2+(1-j)*np.exp(-2*j)
P={'coulomb':(lambda r:-1/r,lambda r:1/r**2),'oscillateur':(lambda r:r*r/2,lambda r:r),'kratzer B=1':(lambda r:-1/r+1/r**2,lambda r:1/r**2-2/r**3),
   'lineaire':(lambda r:r,lambda r:1+0*r),'cornell':(lambda r:-1/r+r,lambda r:1/r**2+1),'log':(np.log,lambda r:1/r),'r^-1.5':(lambda r:-r**-1.5,lambda r:1.5*r**-2.5)}
R0=np.random.default_rng(1)
print('1. changement de coordonnees : jacobien min, ecart a la formule, | |x|^2/2-H |')
for name,(V,dV) in P.items():
    rj=lambda G:brentq(lambda z:np.exp(3*z)*dV(np.exp(z))-G,-30,30,xtol=1e-15)
    U=lambda r,G:G/(2*r*r)+V(r)
    r0=np.exp(rj(g(0))); C=-U(r0,g(0))
    def X(y):
        u,v=y[:2]; J=(y[2:]**2).sum()/2; r=-1/u; G=g(J); a=np.exp(rj(G)); W=U(a,G)+C
        return np.concatenate([[np.sign(r-a)*np.sqrt(max(0,2*(U(r,G)-U(a,G)))),u*u*v],np.sqrt(W/J)*y[2:]])
    m=9e9;e=0;h=0
    for _ in range(150):
        J=R0.uniform(.05,8); d=R0.normal(size=4); d*=np.sqrt(2*J)/np.linalg.norm(d); G=g(J); a=np.exp(rj(G))
        r=a*np.exp(R0.choice([-1,1])*R0.uniform(.15,1.2)); y=np.concatenate([[-1/r,R0.normal()],d])
        st=1e-5*np.array([1/r,1,1,1,1,1]); M=np.array([(X(y+s)-X(y-s))/(2*s.sum()) for s in np.diag(st)]); D=np.linalg.det(M)
        x=X(y); W=U(a,G)+C; rho=(dV(r)-G/r**3)/x[0]*W*gp(J)/(2*a*a)/J
        m=min(m,D); e=max(e,abs(D/rho-1)); h=max(h,abs((x**2).sum()/2-(y[0]**4*y[1]**2/2+U(r,G)+C)))
    print('  %-12s min %.2e  ecart %.1e  H %.1e  C=%.6f'%(name,m,e,h,C))
def niveaux(V,l,k,Rm=60.,n=60000,m=1.):
    # operateur de u^4v^2/2 + g u^2/2 + V sur N=2l ; differences finies, deux pas, extrapolation
    out=[]
    for q in (n,2*n):
        h=Rm/q; r=h*np.arange(1,q); G=(2*l+1)**2/4+3/4
        out.append(eigh_tridiagonal(1/(m*h*h)+(G-1)/(2*m*r*r)+V(r),-np.ones(q-2)/(2*m*h*h),select='i',select_range=(0,k-1))[0])
    return (4*out[1]-out[0])/3
print('2. niveaux'); z=-ai_zeros(3)[0]
print('  lineaire l=0 ',niveaux(P['lineaire'][0],0,3),' Airy',z/2**(1/3))
for l in (0,1,2): print('  oscillateur',l,niveaux(P['oscillateur'][0],l,3),2*np.arange(3)+l+1.5)
for l in (1,2): print('  kratzer',l,niveaux(P['kratzer B=1'][0],l,2,200.),-1/(2*(np.arange(2)+.5+np.sqrt((l+.5)**2+2))**2))
print('3. charmonium, V=-k/r+r/a^2, k=0.52, a=2.34 GeV^-1, m_c=1.84 GeV (masse reduite 0.92)')
Vc=lambda r:-.52/r+r/2.34**2
E=[niveaux(Vc,l,3,40.,40000,.92) for l in range(4)]
print('  ecarts a 1S en MeV :',{f'{n+1}{"SPDF"[l]}':round(1000*(E[l][n]-E[0][0]),1) for l in range(3) for n in range(2)})
print('  mesures (moyennes de spin) : 2S-1S',((3*3686.1+3637.7)-(3*3096.9+2984.1))/4,' 1P-1S',(3414.7+3*3510.7+5*3556.2)/9-(3*3096.9+2984.1)/4)
