#!/usr/bin/env python3
"""Convert the Python mlx-audio prescreen results.json to the benchmark CSV shape
so the same blind-listening kit builder can index them. This is an adapter only."""
import argparse, csv, json, os

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--results',required=True); ap.add_argument('--out',required=True)
    a=ap.parse_args()
    d=json.load(open(a.results,encoding='utf-8'))
    run_dir=os.path.dirname(os.path.abspath(a.results))
    rows=[]
    for s in d['sentences']:
        wav=os.path.relpath(s['wav_path'], os.path.dirname(os.path.abspath(a.out)))
        rows.append({'run_id':d.get('run_id',''), 'config_id':f"mlx-python-{d.get('voice','').lower()}-customvoice-8bit",
          'backend':'mlx-python', 'model_id':d.get('model',{}).get('repo_id') or d.get('model',{}).get('repo') or 'mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit',
          'model_revision':d.get('model',{}).get('revision') or d.get('model',{}).get('snapshot_revision') or '',
          'voice':d.get('voice',''), 'lang':'zh-CN' if s['language']=='Chinese' else 'en-US', 'group':'', 'phase':'prescreen',
          'load_condition':'none','round':'0','attempt':'1','seed_group':'prescreen','seed':s.get('seed',''),
          'sample_id':s['id'],'status':s['status'],'streaming':'false','total_ms':s.get('wall_time_seconds',0)*1000,
          'samples':s.get('samples',''),'sample_rate':s.get('sample_rate',''),'channels':s.get('channels',1),
          'rtf':'','chunk_count':1,'error':s.get('error') or '','audio_path':wav,'chunks_path':'','first_chunk_ms':'',
          'first_speech_block_ms':'','speech_onset_ms':'','leading_silence_ms':'','buffer_ready_ms':'','underruns':'','rss_mb':'','peak_rss_mb':''})
    cols=['run_id','config_id','backend','model_id','model_revision','voice','lang','group','phase','load_condition','round','attempt','seed_group','seed','sample_id','status','streaming','first_chunk_ms','first_speech_block_ms','speech_onset_ms','leading_silence_ms','buffer_ready_ms','total_ms','samples','sample_rate','channels','rtf','underruns','chunk_count','rss_mb','peak_rss_mb','error','audio_path','chunks_path']
    with open(a.out,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(json.dumps({'out':a.out,'rows':len(rows)}))
if __name__=='__main__': main()
