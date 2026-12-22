"""Self-contained 3D inspection of measured F1 finger convex hulls and contact impulses."""
import sys,json,csv
from pathlib import Path
from itertools import product
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import plotly.graph_objects as go
def pose(b):
    T=np.eye(4)
    T[:3,:3]=Rotation.from_quat(np.roll(b[3:7],-1)).as_matrix()
    T[:3,3]=b[:3]
    return T
def run(out):
    fig=go.Figure()
    def mesh(v,name,color,opacity=1.):
        h=ConvexHull(v)
        v=v[h.vertices]
        h=ConvexHull(v)
        i,j,k=h.simplices.T
        x,y,z=v.T
        fig.add_trace(go.Mesh3d(x=x,y=y,z=z,i=i,j=j,k=k,name=name,flatshading=True,color=color,opacity=opacity,
            showlegend=True,hovertemplate=name+'<br>(%{x:.2f}, %{y:.2f}, %{z:.2f}) mm<extra></extra>'))
    box=np.array(list(product([-1,1],repeat=3)))
    for c,h,n in [([0,0,0],[56,56,72],'主体 112 mm'),([0,135,0],[14,10,72],'把杆'),([0,90.5,-63],[14,34.5,9],'下连接'),([0,90.5,63],[14,34.5,9],'上连接')]:
        mesh(box*h+c,n,'#526B7C' if n!='把杆' else '#58AC99',.52)
    fig.add_trace(go.Scatter3d(x=[0]*5,y=[56,125,125,56,56],z=[-54,-54,54,54,-54],mode='lines',name='孔中面 x=0',
                               line=dict(width=5,dash='dash',color='#3c4567')))
    base=len(fig.data)
    hull=[]
    for k in ['left','right']:
        v=np.load(out/(k+'.npy'))
        hull.append(v[ConvexHull(v).vertices])
    options=[]
    states=list(csv.DictReader((out/'finger.csv').open(encoding='utf-8-sig')))
    old=Path('generated/experiments/exp08_batch5/20261221_184550_fixed/pair/F1.trace.json')
    for key,label in [('cu_F1_34','cuRobo 同姿'),('self_F1_34','自研共同首解'),('b5_F1_48','第五批指定探针')]:
        data=json.loads((old if key.startswith('b5') else out/(key+'.trace.json')).read_text())['rows']
        for phase,text in [('hold','保持末'),('approach','进近末'),('close','闭合末'),('micro_lift','微抬末')]:
            r=next(x for x in reversed(data) if x['phase']==phase)
            row=next(x for x in states if x['key']==key and int(x['step'])==r['step'])
            T=np.linalg.inv(pose(r['pos']+r['quat']))
            start=len(fig.data)
            for v,b,name,color in zip(hull,r['bodies'][1:],['左指','右指'],['#DE8B2C','#3077BD']):
                A=T@pose(b)
                mesh(1000*(v@A[:3,:3].T+A[:3,3]),name,color,.92)
            hits=[(T@np.r_[x['position'],1])[:3]*1000 for x in r['imp'] if np.linalg.norm(x['impulse'])>0]
            x,y,z=np.array(hits).reshape(-1,3).T
            fig.add_trace(go.Scatter3d(x=x,y=y,z=z,mode='markers',marker=dict(color='#E52759',size=5),name='非零冲量'))
            desc=f"{label} · {text}　左指凸包最远 x {float(row['max_x']):+.2f} mm　中心线最远 x {float(row['axis_max_x']):+.2f} mm"
            options.append((label+' / '+text,start,desc))
    buttons=[]
    for label,start,desc in options:
        visible=[i<base or start<=i<start+3 for i in range(len(fig.data))]
        buttons.append(dict(label=label,method='update',args=[dict(visible=visible),{'title.text':desc}]))
    for i,t in enumerate(fig.data):
        t.visible=i<base+3
    fig.update_layout(title=dict(text=options[0][2],font=dict(size=17)),template='plotly_white',
        font=dict(family='Noto Sans CJK SC, sans-serif'),margin=dict(l=15,r=15,b=15,t=110),
        scene=dict(aspectmode='data',uirevision='same',camera=dict(eye=dict(x=-1.35,y=1.2,z=.7)),
                   xaxis_title='孔深 x (mm)',yaxis_title='横向 y (mm)',zaxis_title='高度 z (mm)'),
        updatemenus=[dict(buttons=buttons,x=0,y=1.08,xanchor='left',yanchor='top')],
        annotations=[dict(text='实测刚体位姿 · 手指为 USD 凸包 · 拖动旋转，点击图例隐藏部件',showarrow=False,
                     x=1,y=1.06,xanchor='right',xref='paper',yref='paper')])
    fig.write_html(out/'F1.html',include_plotlyjs=True,config=dict(displaylogo=False))
if __name__=='__main__':
    run(Path(sys.argv[1]))
