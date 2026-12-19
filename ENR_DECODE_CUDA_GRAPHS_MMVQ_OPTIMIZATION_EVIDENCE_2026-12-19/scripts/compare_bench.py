import json,sys,statistics
base=json.load(open(sys.argv[1])); fin=json.load(open(sys.argv[2]))
def med(d,phase,t,e,key): return d[phase]['summary'][t][e][key]['median']
out={'decode':{},'prefill':{}}
print('DECODE ENR/Ollama')
for t in ['32','128','256','512','1024']:
 b=med(base,'decode',t,'enr','decode_tps_stats_complete'); o=med(base,'decode',t,'ollama','decode_tps_stats_complete')
 f=med(fin,'decode',t,'enr','decode_tps_stats_complete'); fo=med(fin,'decode',t,'ollama','decode_tps_stats_complete')
 print(f"{t:>4} ENR {b:8.2f} -> {f:8.2f} ({(f/b-1)*100:+6.2f}%) | Ollama {o:8.2f} -> {fo:8.2f} | ratio {f/fo:.4f} (base {b/o:.4f})")
 out['decode'][t]={'baseline_enr':b,'final_enr':f,'change_pct':round((f/b-1)*100,2),'baseline_ollama':o,'final_ollama':fo,'ratio':round(f/fo,4),'baseline_ratio':round(b/o,4)}
print('PREFILL ENR/Ollama')
for t in ['128','512','1024','2048','4096','8192']:
 b=med(base,'prefill',t,'enr','prompt_processing_tps_stats'); o=med(base,'prefill',t,'ollama','prompt_processing_tps_stats')
 f=med(fin,'prefill',t,'enr','prompt_processing_tps_stats'); fo=med(fin,'prefill',t,'ollama','prompt_processing_tps_stats')
 print(f"{t:>4} ENR {b:9.2f} -> {f:9.2f} ({(f/b-1)*100:+6.2f}%) | Ollama {o:9.2f} -> {fo:9.2f} | ratio {f/fo:.4f} (base {b/o:.4f})")
 out['prefill'][t]={'baseline_enr':b,'final_enr':f,'change_pct':round((f/b-1)*100,2),'baseline_ollama':o,'final_ollama':fo,'ratio':round(f/fo,4),'baseline_ratio':round(b/o,4)}
json.dump(out,open(sys.argv[3],'w'),indent=2)
