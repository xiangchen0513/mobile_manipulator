"""Self-contained world-space comparison. No interpolation of recorded states."""
import csv,sys
from pathlib import Path
import numpy as np
import plotly.graph_objects as go

def draw(out):
    rows=list(csv.DictReader((out/'held.csv').open(encoding='utf-8-sig')))
    fig=go.Figure()
    opts=[]
    def wire(pts,label,color,dash='solid'):
        a=[]
        for cube in np.split(pts,len(pts)//8):
            for i in range(8):
                for b in (1,2,4):
                    if not i&b:a.extend((cube[i],cube[i|b],[None]*3))
        x,y,z=zip(*a)
        fig.add_scatter3d(x=x,y=y,z=z,name=label,mode='lines',line=dict(color=color,width=5,dash=dash),
            hovertemplate=label+'<br>(%{x:.1f}, %{y:.1f}, %{z:.1f}) mm<extra></extra>')
    for key,title in [('self_F1_34','自研 34'),('cu_F1_34','cuRobo 34'),('B5_F1','自研 48 指定')]:
        d=np.load(out/(key+'_held.npz'))
        r=[v for v in rows if v['key']==key]
        assert [int(v['step']) for v in r]==list(d['steps'])
        for phase,name in [('micro_lift','微抬末'),('extract','抽出最近'),('hold','保持末')]:
            idx=[i for i,x in enumerate(r) if x['phase']==phase]
            i=min(idx,key=lambda j:float(r[j]['actual_gap'])) if phase=='extract' else idx[-1]
            a=r[i]
            first=len(fig.data)
            wire(d['proxy'][i],'观测代理','#828692','dot')
            wire(d['rigid'][i],'闭合末刚性预测','#1168b5','dash')
            wire(d['actual'][i],'实测复合件','#c74412')
            fig.add_mesh3d(x=[900,900,1260,1260],y=[-160,260,260,-160],z=[500]*4,i=[0,0],j=[1,2],k=[2,3],
                   opacity=.22,color='#70818a',name='底板局部',showlegend=True,hoverinfo='skip')
            v=d['actual'][i];w=d['rigid'][i]
            j=np.linalg.norm(v[:8]-w[:8],axis=1).argmax()
            u=np.vstack([v[:8].mean(0),v[8:16].mean(0),v[j]])
            fig.add_scatter3d(x=u[:,0],y=u[:,1],z=u[:,2],mode='markers',marker=dict(color='#70296e',size=5),
                name='实测特征点',text=['主体中心','把杆中点','偏移最大主体角点'],hovertemplate='%{text}<extra></extra>')
            label=title+' · '+name
            caption=f"{label}　步 {a['step']}<br>最小间隔 mm　实测 {float(a['actual_gap']):.2f}　刚性 {float(a['rigid_gap']):.2f}　观测 {float(a['proxy_gap']):.2f}"
            opts.append((first,len(fig.data),label,caption))
    buttons=[]
    for lo,hi,label,caption in opts:
        mask=[lo<=j<hi for j in range(len(fig.data))]
        buttons.append(dict(label=label,method='update',args=[dict(visible=mask),{'title.text':caption}]))
    for i,v in enumerate(fig.data):v.visible=i<opts[0][1]
    fig.update_layout(template='plotly_white',title=dict(text=opts[0][3],font=dict(size=17)),
        updatemenus=[dict(x=.01,y=1.04,xanchor='left',buttons=buttons)],legend=dict(y=.93,x=.01),
        margin=dict(l=0,r=0,b=0,t=108),scene=dict(aspectmode='data',xaxis_title='X (mm)',yaxis_title='Y (mm)',zaxis_title='Z (mm)',
        camera=dict(eye=dict(x=-1.45,y=-.95,z=.62),projection=dict(type='orthographic'))))
    fig.write_html(out/'F1_compare.html',include_plotlyjs=True,config=dict(displaylogo=False))
if __name__=='__main__':draw(Path(sys.argv[1]))
