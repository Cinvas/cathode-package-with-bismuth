"""Fig. 3 manual digitization (Blagoev et al. 1984, L650), only eps <=1.13 eV. Inverse detailed balance gives ground->1s5 excitation. Above 9.445 eV retain existing Bhardwaj contribution."""
import numpy as np
from scipy.constants import elementary_charge as e,electron_mass as me,Boltzmann as kb,physical_constants,c
from scipy.integrate import trapezoid
from functools import lru_cache
from . import xe_excited_v98l as xm
D=np.array([(0,8.0),(.008,6.1),(.014,4.9),(.021,5.1),(.028,7.0),(.034,11.0),(.043,14.3),(.05,11.8),(.06,10.7),(.075,10.4),(.09,10.8),(.105,10.9),(.12,10.1),(.14,9.3),(.15,7.8),(.16,5.2),(.17,4.0),(.18,3.7),(.20,3.1),(.23,2.7),(.25,2.5),(.28,2.5),(.30,2.4),(.35,2.4),(.40,2.6),(.45,2.7),(.50,3.1),(.55,3.4),(.60,3.7),(.65,4.0),(.70,4.1),(.75,4.2),(.80,3.9),(.85,3.4),(.90,2.8),(.95,2.4),(1.0,2.3),(1.05,2.4),(1.10,2.2),(1.13,2.1)])
U=8.315; G=5.; conv=np.sqrt(8*e/(np.pi*me)); x=np.unique(np.r_[np.linspace(0,1.13,2261),D[:,0]])
sd=np.interp(x,D[:,0],D[:,1])*1e-21; E=x+U; sx=G*x/E*sd

def integrate(E,S,T):return conv/T**1.5*trapezoid(E*S*np.exp(-E/T),E)
def beta(T):return integrate(x,sd,T)
def old_sigma(E):
 a0=physical_constants['Bohr radius'][0];R=physical_constants['Rydberg constant times hc in eV'][0];rest=me*c*c/e;Er=rest*(1-(1+E/rest)**-2)
 return 8*np.pi*a0*a0*R/Er*53.7*np.maximum(1-2*U/Er,0)/Er**2
@lru_cache(None)
def tab(scale=1.):
 T=np.linspace(.41,4.99,459); _,old=xm.table(); new=np.array([integrate(E,sx,t) for t in T]); prev=np.array([integrate(E,old_sigma(E),t) for t in T]); return T,old[0],new,prev,old[0]-prev+scale*new

def rate(T,scale=1.):
 ts,_,_,_,v=tab(scale);return float(np.interp(T,ts,v))
