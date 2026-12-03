import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
sr=44100
def make_music(T,bpm=94,root=196.0,prog=(0,5,3,4),seed=1,pluck=True,drums=True,scale='maj',pat=(0,1,2,1,2,1,2,0),arp_oct=1,swing=0.0,claps=True,bright=1.0,bassp=(0,2,2.5)):
    rng=np.random.default_rng(seed);n=int(sr*T);t=np.arange(n)/sr
    beat=60/bpm;bar=beat*4
    maj=[0,2,4,5,7,9,11] if scale=='maj' else [0,2,3,5,7,8,10]
    def deg(d,octv=0):return root*2**((maj[d%7]+12*(d//7)+12*octv)/12)
    out=np.zeros(n)
    def put(buf,tm,sig,g=1.0):
        s=int(tm*sr)
        if s>=n:return
        e=min(n,s+len(sig));buf[s:e]+=g*sig[:e-s]
    pad=np.zeros(n);arp=np.zeros(n);bass=np.zeros(n);kick=np.zeros(n);hat=np.zeros(n);clap=np.zeros(n)
    nb=int(T/bar)+2
    for b in range(nb):
        d=prog[b%len(prog)];t0=b*bar
        tri=[deg(d),deg(d+2),deg(d+4)]
        L=int(bar*sr*1.15);x=np.arange(L)/sr
        env=np.minimum(x/.5,1)*np.clip((bar*1.15-x)/.7,0,1)
        for f in tri:
            sig=(np.sin(2*np.pi*f*x)+.35*np.sin(2*np.pi*2*f*x)+.15*np.sin(2*np.pi*3*f*x))*env*(1+.12*np.sin(2*np.pi*.4*x))
            put(pad,t0,sig,.05)
            put(pad,t0,np.sin(2*np.pi*f*1.004*x)*env,.03)
        # bass
        for k,off in enumerate(bassp):
            xb=np.arange(int(beat*1.6*sr))/sr
            f=deg(d,-1)
            put(bass,t0+off*beat,(np.sin(2*np.pi*f*xb)+.4*np.sin(2*np.pi*2*f*xb))*np.exp(-xb*3.2),.16 if k<2 else .09)
        # pluck arpeggio (kalimba-like), 8th notes
        if pluck:
            for k in range(8):
                f=tri[pat[k%len(pat)]]*arp_oct*2*(2 if k%4==3 else 1)
                xa=np.arange(int(.5*sr))/sr
                sig=(np.sin(2*np.pi*f*xa)+.25*np.sin(2*np.pi*3.01*f*xa))*np.exp(-xa*9)
                vel=.55+.45*rng.random()
                put(arp,t0+k*beat/2+(swing*beat/2 if k%2 else 0),sig*(bright if k%2 else 1),.11*vel)
        if drums:
            for k in range(4):
                tb=t0+k*beat
                if k in (0,2):
                    xk=np.arange(int(.28*sr))/sr
                    put(kick,tb,np.sin(2*np.pi*(48+80*np.exp(-xk*28))*xk)*np.exp(-xk*11),.5)
                if k in (1,3) and claps:
                    xc=np.arange(int(.12*sr))/sr
                    put(clap,tb,rng.standard_normal(len(xc))*np.exp(-xc*38),.10)
            for k in range(8):
                xh=np.arange(int(.04*sr))/sr
                h=rng.standard_normal(len(xh))*np.exp(-xh*140)
                put(hat,t0+k*beat/2+(beat/2 if False else 0),h,.05 if k%2 else .028)
    # shape
    hp=butter(2,6000,'hp',fs=sr,output='sos');hat=sosfilt(hp,hat)
    lp=butter(2,5500,'lp',fs=sr,output='sos')
    ir=np.exp(-np.arange(int(.9*sr))/sr*5)*rng.standard_normal(int(.9*sr))*.05
    wet=fftconvolve(arp+pad,ir)[:n]
    mix=pad+arp*1.0+bass+kick+hat+clap+wet*.6
    mix=sosfilt(lp,mix)
    # sidechain duck pad/arp on kick
    duck=np.ones(n)
    for b in range(nb):
        for k in (0,2):
            s=int((b*bar+k*beat)*sr)
            if s<n:
                e=min(n,s+int(.22*sr));duck[s:e]*=np.linspace(.65,1,e-s)
    mix*=duck
    mix*=np.clip(t/1.2,0,1)*np.clip((T-t)/1.8,0,1)
    return mix/np.abs(mix).max()
