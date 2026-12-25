#!/usr/bin/env python3
"""Aggregate the pre-defined benchmark metrics from per-sentence CSV runs (review helper)."""
import csv, glob, json, math, os, re

def percentile(vals, p):
    if not vals: return None
    s = sorted(vals); return s[max(0, min(len(s)-1, math.ceil(p*len(s))-1))]

def f(s):
    try: return float(s)
    except: return None

def load(path):
    return list(csv.DictReader(open(path, newline='', encoding='utf-8')))

def stats_for(rows, phase, group=None, lang=None):
    rr=[r for r in rows if r['phase']==phase and r['status']=='ok']
    if group: rr=[r for r in rr if r['group']==group]
    if lang: rr=[r for r in rr if r['lang']==lang]
    tot=[f(r['total_ms']) for r in rr]; tot=[v for v in tot if v is not None]
    rtf=[f(r['rtf']) for r in rr]; rtf=[v for v in rtf if v is not None]
    fsb=[f(r['first_speech_block_ms']) for r in rr]; fsb=[v for v in fsb if v is not None]
    br=[f(r['buffer_ready_ms']) for r in rr]; br=[v for v in br if v is not None]
    rss=[f(r['rss_mb']) for r in rr]; rss=[v for v in rss if v is not None]
    ur=[int(r['underruns']) for r in rr if r['underruns'].strip()]
    return {'n':len(rr),'p50TotalMs':percentile(tot,.5),'p95TotalMs':percentile(tot,.95),'maxTotalMs':max(tot) if tot else None,
            'rtfP50':percentile(rtf,.5),'rtfP95':percentile(rtf,.95),'rtfMax':max(rtf) if rtf else None,
            'firstSpeechP95Ms':percentile(fsb,.95),'firstSpeechMaxMs':max(fsb) if fsb else None,
            'bufferReadyP95Ms':percentile(br,.95),'underrunTotal':sum(ur) if ur else None,
            'rssMedianMB':percentile(rss,.5),'rssMaxMB':max(rss) if rss else None}

out={}
runs = {
 'mlx-swift-06b-vivian-whole': ('results/runs/mlx-swift-06b-vivian-formal/sentences.csv','formal'),
 'mlx-swift-06b-vivian-stream': ('results/runs/mlx-swift-06b-vivian-stream20/sentences.csv','formal-stream'),
 'coreml-06b-vivian-whole': ('results/runs/coreml-06b-vivian-formal/sentences.csv','formal'),
 'coreml-06b-vivian-stream': ('results/runs/coreml-06b-vivian-stream20/sentences.csv','formal-stream'),
}
for name,(csvp,phase) in runs.items():
    rows=load(csvp)
    ok=sum(1 for r in rows if r['phase']==phase and r['status']=='ok')
    total=sum(1 for r in rows if r['phase']==phase)
    d={'ok':ok,'total':total,'phase':phase,
       'shortZh':stats_for(rows,phase,lang='zh-CN'),
       'shortEn':stats_for(rows,phase,lang='en-US'),
       'all':stats_for(rows,phase)}
    # restrict short metrics to Z/E only
    d['shortZh']=stats_for([r for r in rows if r['sample_id'][:1]=='Z'],phase)
    d['shortEn']=stats_for([r for r in rows if r['sample_id'][:1]=='E'],phase)
    out[name]=d

for name,csvp in [('mlx-swift-06b-vivian-alternating','results/runs/mlx-swift-06b-vivian-alternating/sentences.csv'),
                  ('coreml-06b-vivian-alternating','results/runs/coreml-06b-vivian-alternating/sentences.csv')]:
    rows=load(csvp); phase='alternating'
    out[name]={'ok':sum(1 for r in rows if r['phase']==phase and r['status']=='ok'),
               'total':sum(1 for r in rows if r['phase']==phase),'stats':stats_for(rows,phase)}

# compute unit comparison
comp={}
for unit in ['cpuOnly','cpuAndGPU','cpuAndNeuralEngine','all']:
    rows=load(f'results/runs/coreml-06b-vivian-compute/{unit}/sentences.csv')
    comp[unit]=[{'id':r['sample_id'],'status':r['status'],'totalMs':f(r['total_ms']),'rtf':f(r['rtf']),'rssMB':f(r['rss_mb'])} for r in rows if r['phase']==f'compute-{unit}']
out['coreml-compute-units']=comp

# cold starts: external wall + derived (ready/load before generate + generate total)
cold={}
for label in ['mlx-swift-06b-vivian-formal','coreml-06b-vivian-formal']:
    items=[]
    for i in (1,2,3):
        base=f'results/runs/{label}/cold'
        ext=json.load(open(f'{base}/cold-{i}.json'))
        d=f'{base}/run-{i}'
        row=load(d+'/sentences.csv')[0]
        gen=float(row['total_ms'])
        rec={'i':i,'wallMs':ext['wall_ms'],'generateMs':gen}
        if os.path.exists(d+'/startup.json'):
            st=json.load(open(d+'/startup.json'))
            rec['readyMs']=st.get('process_age_at_backend_ready_seconds',0)*1000
            rec['derivedStartToZ1Ms']=rec['readyMs']+gen
        if os.path.exists(d+'/pipeline-manifest.json'):
            m=json.load(open(d+'/pipeline-manifest.json'))
            rec['firstLoadMs']=m.get('firstLoadMs')
            rec['derivedStartToZ1Ms']=(m.get('firstLoadMs') or 0)+gen
        items.append(rec)
    cold[label]={'trials':items,
      'wallMedianMs':percentile([x['wallMs'] for x in items],.5),
      'derivedMedianMs':percentile([x['derivedStartToZ1Ms'] for x in items if 'derivedStartToZ1Ms' in x],.5)}
out['coldStarts']=cold

os.makedirs('results/review',exist_ok=True)
json.dump(out,open('results/review/metrics.json','w'),ensure_ascii=False,indent=2)
print(json.dumps(out,ensure_ascii=False,indent=2))
