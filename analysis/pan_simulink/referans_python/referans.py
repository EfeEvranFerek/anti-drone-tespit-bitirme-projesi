import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pan_ref_sim import *
import os; os.makedirs('referans_sekiller',exist_ok=True)
px=70/1280; JLs=[2.2e-3,3e-4]; ad=['Ön tasarım $J_L$=2,2e-3','Yeni yerleşim $J_L$=3e-4']
SPEC=dict(alpha=0.4); ONERI=dict(alpha=0.4,interp=1,tau_pred=0.0402,tau_f=0.05,gate=2*DEG)
def P_(JL,*ds):
    P=default_params(JL)
    for d in ds: P.update(d)
    P['ctheta']=2*P['zeta_b']*np.sqrt(P['ktheta']*P['JL_ref']); return P
# 1 rezonans
f=np.logspace(0,3,2000); plt.figure(figsize=(7,4))
for JL,a in zip(JLs,ad):
    P=P_(JL); km=P['Tpk']*P['Nr']; k=P['ktheta']; c=P['ctheta']; N=P['N']
    M=np.diag([P['Jm'],JL]); K=np.array([[km+k/N**2,-k/N],[-k/N,k]]); C=np.array([[P['bm']+c/N**2,-c/N],[-c/N,P['bL']+c]])
    G=[np.linalg.solve(M*(1j*2*np.pi*fi)**2+C*(1j*2*np.pi*fi)+K,[km,0])[1]*N for fi in f]
    G=np.abs(G); print(a,"modes",modes(P),"peak %.1f dB @ %.1f Hz"%(20*np.log10(G.max()),f[G.argmax()]), "inertia ratio %.1f"%(JL/(P['Jm']*9)))
    plt.semilogx(f,20*np.log10(G),label=a)
plt.grid(True,which='both',alpha=.3); plt.xlabel('Frekans [Hz]'); plt.ylabel('|θ_L/θ_komut| [dB]'); plt.legend(); plt.title('Referans: doğrusal frekans yanıtı'); plt.tight_layout(); plt.savefig('referans_sekiller/ref_rezonans.png',dpi=130)
# 2 rampa
plt.figure(figsize=(8,4.5))
for JL,a in zip(JLs,ad):
    for cfg,cn in [(SPEC,'spesifikasyon'),(ONERI,'öneri')]:
        P=P_(JL,cfg,dict(Tend=3.0)); r=simulate(P); m=metrics(r,P,1.0)
        print("Rampa %-28s %-13s RMS %.3f° (%.2f px) ort %.3f° tepe %.2f° yük açısı %.2f"%(a,cn,m['rms_deg'],m['rms_px'],m['mean_deg'],m['peak_deg'],m['max_load_angle_e']))
        plt.plot(r['t'][:-1],((r['tgt']-r['thL'])/DEG)[:-1],label=f'{a}, {cn}',lw=1)
plt.ylim(-2,8); plt.grid(alpha=.3); plt.legend(fontsize=8); plt.xlabel('t [s]'); plt.ylabel('takip hatası [°]'); plt.title('Referans: 72 °/s rampa'); plt.tight_layout(); plt.savefig('referans_sekiller/ref_rampa.png',dpi=130)
# 3 basamak
plt.figure(figsize=(8,4.5))
for JL,a in zip(JLs,ad):
    for g,gn in [(np.inf,'kapı yok'),(2*DEG,'kapı 2°')]:
        P=P_(JL,ONERI,dict(ramp_rate=0,step_amp=5*DEG,gate=g,Tend=2.0)); r=simulate(P)
        e=np.abs(r['tgt']-r['thL'])/DEG; i=np.where(e[:-1]>0.1)[0][-1]
        print("Basamak %-28s %-9s aşım %.2f° yerleşme(0,1°) %.3f s"%(a,gn,np.max(r['thL'][r['t']>0.2])/DEG-5,r['t'][i]-0.2))
        plt.plot(r['t'][:-1],(r['thL']/DEG)[:-1],label=f'{a}, {gn}',lw=1)
plt.plot(r['t'][:-1],(r['tgt']/DEG)[:-1],'k--',label='hedef'); plt.grid(alpha=.3); plt.legend(fontsize=8); plt.xlabel('t [s]'); plt.ylabel('θ_L [°]'); plt.title('Referans: 5° basamak'); plt.tight_layout(); plt.savefig('referans_sekiller/ref_basamak.png',dpi=130)
# 4 alfa
al=[0.2,0.25,0.3,0.4,0.5,0.6]; R=np.zeros((2,len(al))); T=np.zeros((2,len(al)))
for i,JL in enumerate(JLs):
    for j,a in enumerate(al):
        v=[]
        for s in [1,2]:
            P=P_(JL,ONERI,dict(alpha=a,seed=s,Tend=3.0)); m=metrics(simulate(P),P,1.0); v.append((m['rms_deg'],m['peak_deg']))
        R[i,j],T[i,j]=np.mean(v,0)
print("alfa beta RMS px (JL0/JL1) tepe°")
for j,a in enumerate(al): print("%.2f %.4f  %.2f / %.2f   %.2f / %.2f"%(a,a*a/(2-a),R[0,j]/px,R[1,j]/px,T[0,j],T[1,j]))
# 5 hizli dongu
plt.figure(figsize=(8,4))
for JL,a in zip(JLs,ad):
    P=P_(JL,ONERI,dict(tau_c=0.02,tau_f=0.0,Tend=3.0)); r=simulate(P)
    la=(r['thc']-r['thm'])*P['Nr']/(2*np.pi); print("Hızlı döngü",a,"maks yük açısı %.2f el.tur"%np.max(np.abs(la)))
    plt.plot(r['t'][:-1],la[:-1],label=a)
plt.axhline(.5,ls=':',c='k'); plt.axhline(-.5,ls=':',c='k'); plt.grid(alpha=.3); plt.legend(); plt.xlabel('t [s]'); plt.ylabel('yük açısı [el. tur]'); plt.title('Referans: τ_c=20 ms, süzgeçsiz'); plt.tight_layout(); plt.savefig('referans_sekiller/ref_hizli_dongu.png',dpi=130)
