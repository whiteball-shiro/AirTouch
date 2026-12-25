from compare_timing import *
for name in ['rec_20261220_170238','rec_20261220_165737','rec_20261220_164941','noclick_20261220_025907']:
 a=list(csv.DictReader(open('reports/airtouch_'+name+'.csv',encoding='utf8')))
 if name.startswith('noclick'):
  for r in a:
   r.update(live_level='live_full',capture_ms=round(float(r['t_sec'])*1000),has_depth=r['has_3d'])
 starts=[i for i,r in enumerate(a) if r['arm_c_state']=='pre_pinch' and a[i-1]['arm_c_state']!='pre_pinch']
 print(name)
 for mode in range(4):
  cfg=replace(load_config().airtouch,pinch_confirm_ms=30,dclick_confirm_ms=30,dclick_pair_limit=.33,quick_rebound=bool(mode&1),pinch_enter_ratio=.35 if mode&2 else .34,dclick_reopen_3d_ratio=.40 if mode&2 else .42)
  out=[]
  for lag in [30,50,70]:
   hits=[k for i,j in zip(starts,starts[1:]+[len(a)]) for k,_ in replay(a,i,j,cfg,lag)]
   out.append((hits.count(1),hits.count(2)))
  print(mode,out)
