"""Recompute reported means and regenerate the vector plots with Python 3.9+.
The recorded-window scores and manual labels are inputs, not predictions generated here.
"""
import csv
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean, median
import sys

BASE = Path(__file__).resolve().parent
def read(name):
    with (BASE / 'data' / name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))

scores = read('window_scores.csv')
demo = read('demonstrations.csv')
endpoints = read('outcomes.csv')
grip = read('grippers.csv')
assert len({(r["dataset"],r["episode"],r["frame"],r["step"]) for r in scores}) == len(scores) == 242
assert sum(int(r['frames']) for r in demo if r['dataset']=='sheep_v1') == 16515
def rowkey(r):
    return r['dataset'],int(r['episode']),int(r['frame'])
def trainset(r):
    return r['dataset'] == 'sheep_v1'
subset = {rowkey(r) for r in scores if r['step']=='15000'}
assert len(subset)==42 and subset == {rowkey(r) for r in scores if r['step']=='35000'}
assert subset.issubset({rowkey(r) for r in scores if r['step']=='50000'})

def getgroup(train, step=50000, matched=False, omit_start=False):
    rows=defaultdict(list)
    for r in scores:
        key=rowkey(r)
        if trainset(r)!=train or int(r['step'])!=step:
            continue
        if (omit_start and key[2]==0) or (matched and key not in subset):
            continue
        rows[key[:2]].append(r)
    return rows

def pairs(group, component, h):
    out=[]
    for key in sorted(group):
        def avg(field):
            return mean(float(r[field+'_'+str(h)]) for r in group[key])
        out.append((avg('hold_'+component),avg('joint_mae_deg' if component=='arm' else 'gripper_mae')))
    return out

def show(rows,component,h):
    xy=pairs(rows,component,h)
    print(f'{component:4} {h:3}   hold {mean(x for x,y in xy):6.2f}   ACT {mean(y for x,y in xy):6.2f}'
          f'   ACT lower in {sum(y<x for x,y in xy)}/{len(xy)} episodes')

for train in [True,False]:
    rows=getgroup(train)
    print('\n' + ('Training' if train else 'Earlier'),len(rows),'episodes,',sum(map(len,rows.values())),'windows')
    lengths = [int(r['frames']) for r in demo if trainset(r)==train]
    wrist = [float(r['wrist_flex_deg_at_frame_15']) for r in demo if trainset(r)==train]
    print('frames min median max',min(lengths),median(lengths),max(lengths))
    print('wrist flexion, frame 15 > 80 deg:',sum(x>80 for x in wrist))
    for h in (10,100):
        for part in ('arm','grip'):
            show(rows,part,h)
    print('Excluding the first window')
    show(getgroup(train,omit_start=True),'arm',100)
    print('Matched checkpoint panel')
    for step in (15000,35000,50000):
        group=getgroup(train,step,matched=True)
        print(step,'steps,',sum(map(len,group.values())),'windows')
        show(group,'arm',100)
        show(group,'grip',100)

print('\nEndpoint labels',dict(Counter(x['verdict'] for x in endpoints)))
traces={}
for row in endpoints:
    name = row['recording'].lower()
    trace = [float(r[name]) for r in grip if r[name]]
    assert len(trace)==int(row['frames'])
    traces[name]=trace
    def cross(predicate,idx):
        return next((i for i in range(idx,len(trace)) if predicate(trace[i])),len(trace))
    for level in [15,20,25]:
        a = cross(lambda q:q>=level,50)
        b = cross(lambda q:q<=5,a)
        c = cross(lambda q:q>=level,b)
        print(name,level,'open, close, reopen',a,b,c if c<len(trace) else '-')

# Static TikZ includes keep LaTeX independent of a Python installation.
def save(name, lines):
    if '--figures' in sys.argv:
        (BASE/'figures'/name).write_text('\n'.join(lines)+'\n',encoding='ascii')
for part in ('arm','grip'):
    lines=[r'\begin{tikzpicture}[x=0.164cm,y=0.083cm,font=\sffamily\scriptsize]',
           r'\path[use as bounding box] (-6,-9) rectangle (34,35);']
    for x in (0,10,20,30):
        lines.append(fr'\draw[gridline] ({x},0) -- ({x},32) (0,{x}) -- (32,{x});')
        lines.append(fr'\node[below] at ({x},0) {{{x}}};\node[left] at (0,{x}) {{{x}}};')
    lines += [r'\draw[slate] (0,32)--(0,0)--(32,0);',
              r'\draw[slate,densely dashed] (0,0)--(32,32);',
              r'\node[anchor=north] at (16,-3.8) {Persistence error};',
              r'\node[rotate=90] at (-4.6,16) {ACT error};']
    for train in (True,False):
        for x,y in pairs(getgroup(train),part,100):
            if train:
                lines.append(fr'\fill[teal,opacity=.72] ({x:.4f},{y:.4f}) circle[radius=1.55pt];')
            else:
                lines.append(fr'\node[fill=rust,inner sep=1.9pt,rotate=45] at ({x:.4f},{y:.4f}) {{}};')
    save(part+'.tex',lines+[r'\end{tikzpicture}'])

lines=[r'\begin{tikzpicture}[x=0.050cm,y=0.038cm,font=\sffamily\scriptsize]']
for y in (0,20,40):
    lines.append(fr'\draw[gridline] (0,{y})--(300,{y});\node[left] at (0,{y}) {{{y}}};')
for x in (0,50,100,150,200,250,300):
    lines.append(fr'\node[below] at ({x},0) {{{x}}};')
lines.append(r'\draw[slate] (0,52)--(0,0)--(300,0);')
for x in (100,200):
    lines.append(fr'\draw[slate,densely dotted] ({x},0)--({x},52);')
lines.append(r'\node[rotate=90] at (-14,26) {Opening};')
lines.append(r'\node[below] at (150,-9) {Recorded frame index};')
for key,color in [('r0','teal'),('r1','rust')]:
    xy=' '.join(f'({i},{v:.3f})' for i,v in enumerate(traces[key]))
    style=',dashed' if key=='r1' else ''
    lines.append(fr'\draw[{color},line width=1.05pt{style}] plot coordinates {{{xy}}};')
lines.append(r'\node[teal,anchor=west] at (246,46) {R0\enspace placed};')
lines.append(r'\node[rust,anchor=west] at (246,12) {R1\enspace outside};')
save('trace.tex',lines+[r'\end{tikzpicture}'])
