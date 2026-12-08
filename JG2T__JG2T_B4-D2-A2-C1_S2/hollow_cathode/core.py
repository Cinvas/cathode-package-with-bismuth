"""Xe-only Gurciullo ablation; all variants retain same two-region current, sheath and wall loss equations."""
from math import pi,sqrt,exp,log
from .transition import speed
from . import shared_balance as sb
from scipy.special import j0,j1
from scipy.optimize import brentq

def radial_speed(R,n,T,Tw,cs,Dscale=1.,cex_blend=0.):
    # Goebel & Katz 6.4-2..7, sigma_CEX=1e-18 m2.
    from .cex import rate
    nu=n*((1-cex_blend)*rate(Tw,M,"base")+cex_blend*rate(Tw,M,"sigma"))
    D=Dscale*(e*T+kb*Tw)/(M*nu)
    vr,x=sb.radial_eigenmode(R,D,cs)
    return vr,D,sqrt(kb*Tw/M)/(nu*R)

import numpy as np
from scipy.constants import elementary_charge as e,electron_mass as me,Boltzmann as kb,epsilon_0 as eps0,Avogadro
from .xe_data import reaction_coefficients,M_XE_ATOM as M,viscosity_xe_Pa_s
from . import xe_excited_v98l as xm
from .excited_balance_v98l import closure
# mass balance, metastable kinetics, updated volumetric insert energy
OPTIONS={'A':(False,False,False),'B':(True,False,False),'C':(False,True,True),'D':(True,True,True),'E':(False,False,True),'F':(True,False,True)}
def system(a,variant,change="baseline",factor=1.0,emission_blend=0.0,active_region=False,sheath_blend=0.,sheath_mode="boltzmann",energy_blend=0.,energy_mode="ion",radial_blend=0.,radial_mode="ions", edge_blend=0.,plate_blend=0., sensitivity=None, radiation_mode=None, radiation_blend=1., stepwise_mode=None, stepwise_blend=1., cross_mode=None, cross_blend=1., loss_mode="J0", loss_blend=1.,cex_blend=0.,axial_blend=0.,axial_mode="back",ds_blend=0.,ds_mode="langmuir",orifice_cr_blend=1.):
    sensitivity=sensitivity or {}
    def S(key): return sensitivity.get(key,1.)
    mass,meta,vol=OPTIONS[variant]
    ri=a['insert_diameter_m']/2;ro=a['orifice_diameter_m']/2; L=a['insert_length_m'];Lo=a['orifice_length_m']; Ai=pi*ri**2;Ao=pi*ro**2;Al=2*pi*ri*L;Ap=Ai-Ao;Aol=2*pi*ro*Lo;Vi=Ai*L;Vo=Ao*Lo
    Id=a['discharge_A'];mdot=a['mass_flow_mg_s']*1e-6;Twi=a['emitter_wall_temperature_K'];Two=a['orifice_wall_temperature_K'];Ti=a.get('emitter_neutral_temperature_K',Twi);To=a.get('orifice_neutral_temperature_K',Two);wf0=a['work_function_eV'];RD=a['richardson_A_m2_K2']; F=mdot/M; u0=sqrt(5/3*kb*To/M); u=u0*(factor if change=='neutral_exit_speed' else 1.);
    if change=='exit_choked': u=u0*((1-factor)+factor*0.5625)
    if change=='exit_effusion': u=u0*((1-factor)+factor*sqrt(kb*To/(2*pi*M))/u0)
    if change=='exit_molecular_tube': u=u0*((1-factor)+factor*sqrt(kb*To/(2*pi*M))/u0/(1+3*Lo/(8*ro)))
    pref=F*kb*To/(Ao*u); torr=133.32236842105263; mu=viscosity_xe_Pa_s(Ti);ti=kb*Ti/e;to=kb*To/e;tw=kb*Twi/e
    def local(ne,nn,T,Tw,V,adv,incoming,region):
        K=reaction_coefficients(T);ve=K['v_e_m_s'];vb=sqrt(e*T/M);vi=sqrt(8*kb*Tw/(pi*M));k=K['K_ion_m3_s'];
        if change==region+'_rate': k*=factor
        k*=S(region+"_ionization")
        iw=12.13*k;exw=10*K['K_exc_m3_s'];f=np.zeros(2);step=0.
        if meta:
            k,iw,exw,f,err,audit=closure(T,ne,nn,V,k,xm.prompt_loss(T),adv,0.,incoming,xm.state_rates,levels=xm.U,ionization_eV=xm.IE,radiative_ground=xm.A_GROUND,radiative_between=xm.A_META)
            step=audit['step_fraction']
        lnL=23-.5*log(1e-6*ne/T**3)
        if lnL<=0:raise ValueError('Coulomb log')
        eta=me*(2.9e-12*ne*lnL/T**1.5+S(region+"_electron_neutral_momentum")*nn*K['sigma_en_m2']*ve)/(e*e*ne)
        return ve,vb,vi,eta,V*ne*nn*k,e*V*ne*nn*iw,e*V*ne*nn*exw,f,step
    def terms(z,out=False):
        fi,fo,Tei,Teo,phi=z[:5];lp,lf=z[5:] if mass else (0.,0.)
        po=pref*exp(lp);p_res=po; profile_ratio=1.;delta=float("nan"); Wflow=float("nan");
        u_local=u
        if change in ("exit_transition","exit_transition_sink","exit_split_viscous","exit_split_molecular"):
            ut,delta,Wflow=speed(po,To,ro,Lo,viscosity_xe_Pa_s(To),M)
            u_local=(1-factor)*u0+factor*ut
        Fio=F*exp(lf); Q=Fio/Avogadro*22413.96954*60
        p_i=sb.insert_pressure(po,Fio,mu,Ti,L,ri)
        p_up=p_i
        if change=="exit_upstream_proxy":
            # p_i represents upstream insert pressure, not a measured inlet pressure.
            # Replace only the outlet throughput function; po is bulk orifice pressure.
            ut,delta,Wflow=speed(p_i,Ti,ro,Lo,viscosity_xe_Pa_s(Ti),M)
            # Fout = Ao * n_res * ut; express in the original density normalization.
            u_local=(1-factor)*u0+factor*ut*(p_i/po)*(To/Ti)
        if change=='poiseuille_SI':
            p_up=sqrt(po**2+(1-factor)*(p_i**2-po**2)+factor*16*mu*kb*Ti*L*Fio/(pi*ri**4));p_i=p_up
        if change=='insert_slip':
            B=factor*8*mu*sqrt(pi*kb*Ti/(2*M))/ri
            p_up=2*(p_i**2+B*po)/(sqrt(B*B+4*(p_i**2+B*po))+B);p_i=p_up
        if change=='insert_mean':
            p_i=(1-factor)*p_up+factor*(2/3)*(p_up*p_up+p_up*po+po*po)/(p_up+po)
        if change in ("exit_split_viscous","exit_split_molecular"):
            # lp is reservoir pressure; insert Poiseuille boundary remains p_res.
            if change=="exit_split_viscous":
                r=sb.pressure_profile(Wflow,5/3,"B4")
            else:
                r=sb.pressure_profile(Wflow,5/3,"B5")
            profile_ratio=1-factor+factor*r
            po=p_res*profile_ratio
            u_local=((1-factor)*u0+factor*ut)/profile_ratio
        ni0=p_i/(kb*Ti);no0=po/(kb*To)
        if mass: ni,no=ni0,no0;ne_i=fi/(1-fi)*ni;ne_o=fo/(1-fo)*no;Fin_meta=Fio
        else: ni,no=ni0*(1-fi),no0*(1-fo);ne_i=fi*ni0;ne_o=fo*no0;Fin_meta=Fio*(1-fi)
        pd_torr_cm=p_i/133.32236842105263*(2*ri*100); Leff=min(L,ri*(0.72389+0.17565/pd_torr_cm**1.22140)); Lactive=L*(1-emission_blend)+emission_blend*Leff; Aem=2*pi*ri*Lactive
        Al_plasma=Aem if active_region else Al; Vi_plasma=Ai*Lactive if active_region else Vi; L_plasma=Lactive if active_region else L
        vei,vbi,vii,etai,bi,ioni,exi,fmi,si=local(ne_i,ni,Tei,Ti,Vi_plasma,Fin_meta/(ni*Vi_plasma),np.zeros(2),'insert')
        veo,vbo,vio,etao,bo,iono,exo,fmo,so=local(ne_o,no,Teo,To,Vo,u_local/Lo,Fin_meta*fmi/Vo,'orifice')
        il=e*.606*ne_i*vbi*Al_plasma;ip=e*.606*ne_i*vbi*Ap;iu=e/4*ne_i*vii*Ai;ol=e*.606*ne_o*vbo*Aol;oi=e*.606*ne_o*vbo*Ao;oe=e/4*ne_o*vio*Ao
        # Axial constant-D closure in the orifice: uniform net volumetric source,
        # upstream and downstream Robin sinks; preserve original speeds.
        Dax=(e*Teo+kb*To)/(M*(1e-18*no*sqrt(kb*To/M)))
        aax=.606*vbo*Lo/Dax; bax=vio/4*Lo/Dax
        hback,hexit=sb.axial_factors(aax,bax,axial_mode)
        oi*=1-axial_blend+axial_blend*hback
        oe*=1-axial_blend+axial_blend*hexit
        vr,Da,lambda_R=radial_speed(ri,ni,Tei,Ti,vbi,S("insert_radial_diffusion"),cex_blend)
        radial_ratio=1-radial_blend+radial_blend*vr/(.606*vbi)
        il*=radial_ratio
        # Area-averaged radial profile on the annular plate, assuming axial invariance.
        xrad=sqrt(2*ri*vr/Da); q=ro/ri
        plate_ratio=(1-q*j1(xrad*q)/j1(xrad))/(1-q*q)
        center_ratio=xrad/(2*j1(xrad))
        plate_factor=1-plate_blend+plate_blend*plate_ratio
        ip*=plate_factor*S("insert_plate_ion")
        iu*=S("insert_upstream_ion"); ol*=S("orifice_wall_ion"); oi*=S("orifice_back_ion"); oe*=S("orifice_exit_ion")
        if change=='insert_wall_ion': il*=factor;ip*=factor
        if change=='orifice_wall_ion': ol*=factor
        eli=e/4*ne_i*vei*exp(-phi/Tei)*Al_plasma;epi=e/4*ne_i*vei*exp(-phi/Tei)*Ap;elo=e/4*ne_o*veo*exp(-phi/Teo)*Aol
        if radial_mode=='coupled': eli*=radial_ratio
        epi*=plate_factor
        eli*=S("insert_wall_electron"); epi*=S("insert_wall_electron"); elo*=S("orifice_wall_electron")
        if ds_mode=="langmuir":
            alpha=sqrt(me/M)
            oi=(1-ds_blend)*oi+ds_blend*alpha/(1+alpha)*(Id-ol+elo)
        ein=Id-ol+elo-oi;eout=Id+oe; E2=2*sqrt(1+2*phi/Tei)-4
        E2=sb.sheath_factor(phi,Tei,sheath_mode,sheath_blend)
        if E2<=0 or ein<=0:raise ValueError('sheath')
        edge_density=ne_i*(1-edge_blend+edge_blend*radial_ratio)
        field=sqrt(edge_density*e*Tei/eps0*E2);wf=wf0-sqrt(e*field/(4*pi*eps0))
        if wf<=0:raise ValueError('wf')
        Iem=S("emission")*RD*Twi**2*exp(-wf/tw)*Aem*(factor if change=='emission_RD' else 1.);Icross=oi+ein
        h_ap=j1(xrad*q)/(q*j1(xrad))
        ds_ref_i=ne_i;ds_ref_T=Tei
        if ds_mode=="aperture": ds_ref_i=ne_i*(1-ds_blend+ds_blend*h_ap)
        elif ds_mode=="orifice":
            ds_ref_i=ne_i*(1-ds_blend)+ne_o*ds_blend;ds_ref_T=Tei*(1-ds_blend)+Teo*ds_blend
        Vds=sb.double_sheath(Icross,ds_ref_T,ds_ref_i,Ao)*S("double_sheath_voltage")
        PiJ=sb.joule_insert(etai,ri,L_plasma,Icross);PoJ=etao*Lo/Ao*Id**2
        Ei=(ioni if vol else (il+ip+iu)*12.13); Xi=exi if vol else 0.; Eo=iono; Xo=exo
        Ei*=S("insert_ion_energy"); Eo*=S("orifice_ion_energy"); Xo*=S("orifice_exc_energy"); Xi+=sensitivity.get("insert_exc_add_fraction",0.)*exi
        if change=="insert_ion": Ei*=factor
        elif change=="orifice_ion": Eo*=factor
        elif change=="orifice_exc": Xo*=factor
        elif change=="insert_exc_add": Xi=factor*exi
        elif change=="insert_ion_vol": Ei=(1-factor)*Ei+factor*ioni
        elif change not in ("baseline","insert_rate","orifice_rate","insert_wall_ion","orifice_wall_ion","neutral_exit_speed","emission_RD","poiseuille_SI","insert_slip","insert_mean","exit_choked","exit_effusion","exit_molecular_tube","exit_transition","exit_upstream_proxy","exit_transition_sink","exit_split_viscous","exit_split_molecular"): raise ValueError(change)
        if energy_mode=='ion': Ei=(1-energy_blend)*Ei+energy_blend*ioni
        elif energy_mode=='exc': Xi=(1-energy_blend)*Xi+energy_blend*exi
        elif energy_mode!='cond': raise ValueError(energy_mode)
        radiation_audit={}
        if radiation_mode is not None:
            from .radiation import loss
            radiation_audit=loss(ne_i,ni,Tei,Ti,ri,L_plasma,Vi_plasma,Fio,radiation_mode)
            Xi=(1-radiation_blend)*Xi+radiation_blend*radiation_audit["net_W"]
        if stepwise_mode is not None:
            from .stepwise import balance
            if stepwise_mode.startswith('Z'):
                from .cr_extension import coupled
                zi=(ne_i,ni,Tei,Ti,ri,L_plasma,Vi_plasma,Fio); zo=(ne_o,no,Teo,To,ro,Lo,Vo,Ao*u_local*no)
                if stepwise_mode.startswith('ZJG'):
                    from .jung_kinetics import coupled as jung_coupled
                    if stepwise_mode in ('ZJG2TO','ZJG2TOT'):
                        f_exit=F-(iu+oe)/e
                        if f_exit<=0:raise ValueError('negative neutral exit')
                        zo=(*zo[:-1],f_exit)
                    step_audit,oa=jung_coupled(zi,zo,stepwise_mode)
                    base_audit,_=coupled(zi,zo,'Z3')
                else:
                    step_audit,oa=coupled(zi,zo,stepwise_mode)
                    base_audit=balance(ne_i,ni,Tei,Ti,ri,L_plasma,Vi_plasma,Fio,reaction_coefficients(Tei)['K_ion_m3_s'],'Y2')
                b=stepwise_blend
                step_audit={k:(1-b)*base_audit[k]+b*v if k in base_audit else v for k,v in step_audit.items() if k not in ('population','flux')}
                if oa is not None:
                    ob=b*orifice_cr_blend; bo=(1-ob)*bo+ob*oa['gen_s']; Eo=(1-ob)*Eo+ob*oa['ion_W']; Xo=(1-ob)*Xo+ob*oa['net_W']; so=oa['step_fraction']
                    step_audit.update({'orifice_'+k:v for k,v in oa.items() if k not in ('population','flux')})
            else:
                step_audit=balance(ne_i,ni,Tei,Ti,ri,L_plasma,Vi_plasma,Fio,reaction_coefficients(Tei)['K_ion_m3_s'],stepwise_mode)
            b=1. if stepwise_mode.startswith('Z') else stepwise_blend
            bi=(1-b)*bi+b*step_audit['gen_s']
            Ei=(1-b)*Ei+b*step_audit['ion_W']
            Xi=(1-b)*Xi+b*step_audit['net_W']
            si=step_audit['step_fraction']
            radiation_audit=step_audit
        # Constant-relaxation-time conductivity, W/(m eV), from existing momentum resistivity.
        ki=2.5*Tei/etai; ko=2.5*Teo/etao
        Qcond=Ao*(Teo-Tei)/(L_plasma/(2*ki)+Lo/(2*ko))
        Quse=energy_blend*Qcond if energy_mode=='cond' else 0.
        H0=ein*2.5*Tei*S("cross_electron_enthalpy")
        H=H0; cross_audit={}
        if cross_mode is not None:
            from .cross_energy import flux
            H1,cross_audit=flux(cross_mode,ein,Tei,Teo,ne_i,ne_o,ni,no,etai,etao,Ao,L_plasma,Lo)
            H=(1-cross_blend)*H0+cross_blend*H1
        in_i,out_i,in_o,out_o=sb.energy_terms(PiJ,PoJ,oi,Teo,Vds,Iem,tw,phi,Ei,Xi,il,ip,Tei,eli,epi,iu,ti,H,Eo,Xo,eout,oe,to,ol,elo,ein,Quse,S("insert_ion_wall_energy"),S("insert_electron_wall_energy"),S("exit_electron_enthalpy"))
        from .energy_losses import additions
        loss_i=additions(loss_mode,loss_blend,(ne_i,ni,Tei,Ti,Vi_plasma),bi,eli+epi,phi)
        loss_o=additions(loss_mode,loss_blend,(ne_o,no,Teo,To,Vo),bo,elo,phi)
        out_i+=loss_i['added_W'];out_o+=loss_o['added_W']
        li,lo=sb.ion_requirements(il,ip,iu,ol,oi,oe)
        residual=[sb.current_residual(Id,Iem,il,ip,iu,ol,eli,epi,elo),(bi-li)/max(abs(li)+bi,1),(bo-lo)/max(lo+bo,1),(in_i-out_i)/max(out_i,1),(in_o-out_o)/max(out_o,1)]
        Fout=Ao*u_local*no*S("neutral_exit_throughput")
        if change in ("exit_transition_sink","exit_split_viscous","exit_split_molecular"):
            # Uniform net neutral sink, local resistance approximation:
            # source-free throughput approximates mean axial flux.
            Fout=sb.neutral_outlet(Fout,ol/e-bo,factor)
            if Fout<=0 and stepwise_mode not in ("ZJG2TO","ZJG2TOT"): raise ValueError("nonpositive neutral outflow")
        if mass:residual += [(F-Fio+(il+ip)/e-bi)/F,(Fio-Fout+ol/e-bo)/F]
        if not out:return np.array(residual)
        return dict(ion_exit_A=oe,double_sheath_V=Vds,ion_bomb_insert_W=il*(Tei/2+phi),electron_bomb_insert_W=eli*2*Tei,ion_bomb_plate_W=ip*(Tei/2+phi),electron_bomb_plate_W=epi*2*Tei,ion_bomb_orifice_W=ol*(Teo/2+phi),electron_bomb_orifice_W=elo*2*Teo,**{"loss_i_"+k:v for k,v in loss_i.items()},**{"loss_o_"+k:v for k,v in loss_o.items()},effective_inelastic_eV=(Ei+Xi)/(e*bi),effective_loss_eV=(Ei+Xi+loss_i["added_W"])/(e*bi),ion_generation_s=bi,wall_electron_A=eli+epi,**{"cross_"+k:v for k,v in cross_audit.items()},cross_H_W=H,cross_H0_W=H0,**{"rad_"+k:v for k,v in radiation_audit.items()},plate_profile_ratio=plate_ratio,center_profile_ratio=center_ratio,radial_eigenvalue=xrad,edge_density_m3=edge_density,radial_ratio=radial_ratio,radial_D_m2_s=Da,ion_lambda_R=lambda_R,ion_side_A=il,ion_plate_A=ip,ion_upstream_A=iu,thermal_conduction_W=Quse,thermal_conduction_proxy_W=Qcond,Kn_e_i=vei*me/(etai*e*e*ne_i)/(L_plasma/2),Kn_e_o=veo*me/(etao*e*e*ne_o)/(Lo/2),ion_vol_W=ioni,exc_full_W=exi,ion_back_A=oi,electron_cross_A=ein,insert_energy_in_W=in_i,insert_energy_out_W=out_i,field_V_m=field,schottky_eV=wf0-wf,emitted_edge_density_fraction=(Iem/Aem/e)/sqrt(2*e*(phi+tw)/me)/(exp(-.5)*edge_density),Leff_m=Leff,emission_area_fraction=Aem/Al,pd_torr_cm=pd_torr_cm,p_res_neutral=p_res,profile_ratio=profile_ratio,p_up_neutral=p_up,p_o_neutral=po,exit_speed=u_local,delta_flow=delta,W_flow=Wflow,Kn_i=mu*sqrt(pi*kb*Ti/(2*M))/(p_i*2*ri),Kn_o=viscosity_xe_Pa_s(To)*sqrt(pi*kb*To/(2*M))/(po*2*ro),Iem=Iem,ionization_insert_A=e*bi,ionization_orifice_A=e*bo,ion_wall_insert_A=il+ip,ion_wall_orifice_A=ol,neutral_exit_fraction=Fout/F,Te=Tei,Te_orifice=Teo,ne=ne_i,ne_orifice=ne_o,phi=phi,p=ni*kb*Ti+ne_i*(e*Tei+kb*Ti),p_neutral=ni*kb*Ti,nn_i=ni,nn_o=no,step_i=si,step_o=so,P_internal=Iem*phi+PiJ+Icross*Vds+PoJ,mass_error=(Fout+(iu+oe)/e)/F-1,density_ok=ne_o>ne_i,insert_collision_W=Ei+Xi,insert_ion_W=Ei,insert_exc_W=Xi,orifice_ion_W=Eo,orifice_exc_W=Xo,insert_Joule_W=PiJ,orifice_Joule_W=PoJ,insert_bombardment_W=il*(Tei/2+phi)+eli*2*Tei,plate_bombardment_W=ip*(Tei/2+phi)+epi*2*Tei,orifice_bombardment_W=ol*(Teo/2+phi)+elo*2*Teo,insert_energy_residual_W=in_i-out_i,orifice_energy_residual_W=in_o-out_o,norm=float(np.linalg.norm(residual)),state=list(z))
    lo=np.array([1e-8,1e-8,.41,.41,.7]+([-14,-14] if mass else []));hi=np.array([.999,.999,4.99,4.99,200]+([4,4] if mass else []));seeds=[[.03,.03,2,3.4,8],[.08,.04,1.8,3.4,5],[.15,.1,2.5,2.5,6],[.002,.08,1.1,2.5,9]]
    return terms,lo,hi,[g+([-.1,0] if mass else []) for g in seeds]
