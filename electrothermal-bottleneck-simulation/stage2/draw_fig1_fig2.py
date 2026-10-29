import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8})
EDGE='#333333'; FB='#c0392b'; FE='#d9730d'; GREY='#4a4a4a'

def box(ax,x,y,w,h,title,sub=None,fc='white',ec=EDGE,lw=1.0,tfs=8.5,sfs=7.2):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=0.08',fc=fc,ec=ec,lw=lw))
    if sub:
        ax.text(x,y+0.17*h,title,ha='center',va='center',fontweight='bold',fontsize=tfs)
        ax.text(x,y-0.2*h,sub,ha='center',va='center',fontsize=sfs,color=GREY,linespacing=1.25)
    else:
        ax.text(x,y,title,ha='center',va='center',fontweight='bold',fontsize=tfs)

def arrow(ax,p,q,color=EDGE,rad=0.,lw=1.1,style='arc3'):
    cs=f'arc3,rad={rad}' if style=='arc3' else style
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=10,color=color,lw=lw,connectionstyle=cs,shrinkA=0,shrinkB=0))

def save(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=0.05)
    plt.close(fig)

# ---------- Fig. 1 ----------
fig,ax=plt.subplots(figsize=(7.4,3.1)); ax.set_xlim(0,10.6); ax.set_ylim(0,4.4); ax.axis('off'); ax.set_aspect('equal')
W,H,Y=2.45,1.15,3.05
xs=[1.3,3.98,6.66,9.34]
box(ax,xs[0],Y,W,H,'Nonuniform doping','N(x, y): bottleneck,\nrandom, mixed',tfs=7.8)
box(ax,xs[1],Y,W,H,'Current crowding','J = σE\nmetric C$_J$')
box(ax,xs[2],Y,W,H,'Joule heating','q = |J|$^2$/σ\nmetrics F$_1$, C$_q$')
box(ax,xs[3],Y,W,H,'Temperature rise','∇·(k∇T) + q = 0\nmetric ΔT$_{max}$/P')
for a,b in zip(xs[:-1],xs[1:]): arrow(ax,(a+W/2,Y),(b-W/2,Y))
FY=0.85; FW,FH=2.7,0.95
box(ax,7.95,FY,FW,FH,'Thermal feedback','mobility decreases with T',fc='#fbeaea',ec=FB)
box(ax,2.7,FY,FW,FH,'Velocity saturation','mobility decreases with |E|',fc='#fdf0e3',ec=FE)
# thermal loop: temperature -> thermal feedback -> current crowding
arrow(ax,(xs[3],Y-H/2),(7.95+0.9,FY+FH/2),color=FB)
arrow(ax,(7.95-FW/2,FY+0.15),(xs[1]+0.7,Y-H/2),color=FB,rad=-0.18)
ax.text(5.35,0.85,'σ changes,\ncurrent redistributes',ha='center',va='center',fontsize=7.2,color=FB,linespacing=1.3)
# field loop: current crowding (field) <-> velocity saturation
arrow(ax,(xs[1]-0.75,Y-H/2),(2.7+0.15,FY+FH/2),color=FE)
arrow(ax,(2.7+0.75,FY+FH/2),(xs[1]-0.15,Y-H/2),color=FE)
ax.text(5.3,4.25,'Electrothermal chain studied in this work',ha='center',va='center',fontsize=9.5,fontweight='bold')
save(fig,'fig1_concept')

# ---------- Fig. 2 ----------
fig,ax=plt.subplots(figsize=(7.4,6.0)); ax.set_xlim(0,11.2); ax.set_ylim(0.85,9.6); ax.axis('off'); ax.set_aspect('equal')
cx,W,H=3.3,4.6,0.95; gap=1.25
steps=[('1. Synthetic doping map','uniform, bottleneck (27), random, mixed'),
       ('2. Conductivity σ','Eqs. (1)–(2); Eq. (6) with field'),
       ('3. Potential, field, current','∇·(σ∇V) = 0, half-cell finite volume'),
       ('4. Joule heat q','per control volume, total = I·V'),
       ('5. Temperature T','∇·(k∇T) + q = 0, bottom 300 K'),
       ('6. Converged?','update of T and E < 10$^{-6}$'),
       ('7. Metrics','F$_1$, C$_J$, C$_q$, C$_T$, ΔT$_{max}$/P, d$_E$, d$_{th}$, K')]
ys=[9.0-i*gap for i in range(len(steps))]
for (t,s),y in zip(steps,ys):
    box(ax,cx,y,W,H,t,s,fc='#eaf2fb' if t.startswith('6') else 'white')
for y1,y2 in zip(ys[:-1],ys[1:]): arrow(ax,(cx,y1-H/2),(cx,y2+H/2))
ax.text(cx+0.15,(ys[5]+ys[6])/2,'yes',fontsize=7.2,va='center',color=GREY)
# loop back from 6 to 2
lx=cx-W/2-0.35
ax.plot([cx-W/2,lx,lx],[ys[5],ys[5],ys[1]],color=FB,lw=1.1)
arrow(ax,(lx,ys[1]),(cx-W/2,ys[1]),color=FB)
ax.text(lx-0.15,(ys[1]+ys[5])/2,'no: update σ(N, T, E)  (Picard, ω = 0.5)',rotation=90,ha='center',va='center',fontsize=7.2,color=FB)
# right column
rx,RW,RH=8.6,4.3,0.95
ax.text(rx,9.0,'Three states at the same voltage V',ha='center',va='center',fontweight='bold',fontsize=8.5)
r=[(7.95,'LF: low field','σ(N), 300 K (Stage 1)','white',EDGE),
   (6.55,'E: field only','σ(N, E), 300 K','#fdf0e3',FE),
   (5.15,'E+T: field and temperature','σ(N, T, E)','#fbeaea',FB)]
for y,t,s,fc,ec in r: box(ax,rx,y,RW,RH,t,s,fc=fc,ec=ec)
arrow(ax,(rx,r[0][0]-RH/2),(rx,r[1][0]+RH/2),color=FE); arrow(ax,(rx,r[1][0]-RH/2),(rx,r[2][0]+RH/2),color=FB)
ax.text(rx+0.15,(r[0][0]+r[1][0])/2,'field effect d$_E$',fontsize=7.2,color=FE,va='center')
ax.text(rx+0.15,(r[1][0]+r[2][0])/2,'thermal feedback d$_{th}$',fontsize=7.2,color=FB,va='center')
box(ax,rx,3.35,RW,1.35,'Applied voltage','chosen so that uncoupled ΔT$_{max}$\n= 1, 3, 10, 30, 100 K (β = 0.008–0.83)')
box(ax,rx,1.5,RW,0.95,'Verification','MMS, energy balance, regression tests')
save(fig,'fig2_procedure')
print('ok')
