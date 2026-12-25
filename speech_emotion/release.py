from pathlib import Path
import os,time,threading,json,torch,numpy as np
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from scipy.special import softmax
from transformers import AutoModel,AutoTokenizer,WhisperProcessor,WhisperForConditionalGeneration
from speech_emotion.inference import SpeechEmotionEngine
from speech_emotion.ssl_ser import SSLSpeechPredictor
from speech_emotion.audio_loader import load_audio,resample_signal
from speech_emotion.assets import ASSET_ROOT as ROOT, require_assets
R=ROOT/'speech_final/full'
CK=ROOT/'models/speech_emotion/v3_2_hybrid_best/hybrid_v3_2.pt'
d=ROOT/'cycle'
name=str(ROOT/'distilbert-base-uncased')
def guard():
 if 'SER_END' in os.environ and time.time()>=float(os.environ['SER_END'])-5:raise TimeoutError('execution deadline')
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  def block(d,k):return nn.Sequential(nn.Dropout(.32),nn.Linear(d,k),nn.LayerNorm(k),nn.GELU())
  self.vp=block(256,128);self.cov=block(74,128)
  self.text=block(2304,192)
  self.shared=block(320,128)
  self.heads=nn.ModuleList([nn.ModuleList([nn.Sequential(nn.Dropout(.32),nn.Linear(d,7)) for d in [128,192,128]]) for _ in range(2)])
 def forward(self,a,t,dom):
  u=(self.cov if dom else self.vp)(a)
  b=self.text(t)
  return torch.stack([h(x) for h,x in zip(self.heads[dom],[u,b,self.shared(torch.cat([u,b],1))])])
class Top(nn.Module):
 def __init__(self):
  super().__init__()
  self.top=AutoModel.from_pretrained(name,local_files_only=True,attn_implementation='eager').transformer.layer[-2:]
  self.project=nn.Sequential(nn.Linear(768,256),nn.GELU(),nn.Dropout(.25))
  self.head=nn.ModuleList([nn.Linear(256,7),nn.Linear(256,7)])
 def forward(self,h,mask,domain):
  attn=(~mask[:,None,None,:]).float()*-10000
  for layer in self.top:h=layer(h,attention_mask=attn)
  x=.5*(h[:,0]+(h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True))
  return self.head[domain](self.project(x))
class Specialist(nn.Module):
 def __init__(self):
  super().__init__()
  def branch(d,k):return nn.Sequential(nn.Dropout(.4),nn.Linear(d,k),nn.LayerNorm(k),nn.GELU())
  self.w=branch(1536,160);self.v=branch(256,128);self.t=branch(2304,192)
  self.out=nn.Sequential(nn.Dropout(.4),nn.Linear(480,7))
  self.rare=nn.Sequential(nn.Dropout(.25),nn.Linear(480,2))
 def forward(self,w,v,t):
  h=torch.cat((self.w(w),self.v(v),self.t(t)),1)
  return self.out(h),self.rare(h)
def vox(device):
 from safetensors.torch import load_file
 from transformers import WavLMConfig,WavLMModel
 s=load_file(str(d/'vp.bin'))
 with torch.device('meta'):m=WavLMModel(WavLMConfig.from_json_file(str(d/'vp_config.json')))
 m.load_state_dict({k[15:]:v for k,v in s.items() if k.startswith('backbone_model.')},assign=True)
 m.eval().to(device)
 h={k:v.to(device) for k,v in s.items() if not k.startswith('backbone_model.')}
 def run(xs):
  xs=[x[:240000] for x in xs]
  lens=torch.tensor(list(map(len,xs)),device=device)
  x=pad_sequence([(x-x.mean())/(x.var(unbiased=False)+1e-7).sqrt() for x in xs],batch_first=True).to(device)
  mask=torch.arange(x.size(1),device=device)[None,:]<lens[:,None]
  states=m(x,attention_mask=mask.long(),output_hidden_states=True).hidden_states
  a=sum(w*v for w,v in zip(h['weights'].softmax(0),states)).transpose(1,2)
  for i in [0,3,6]:
   a=F.conv1d(a,h[f'model_seq.{i}.weight'],h[f'model_seq.{i}.bias'])
   if i!=6:a=a.relu()
  q=torch.stack([v[:,:k].mean(1) for v,k in zip(a,m._get_feat_extract_output_lengths(lens).tolist())])
  v=q
  for i in [0,2]:
   v=F.linear(v,h[f'emotion_layer.{i}.weight'],h[f'emotion_layer.{i}.bias'])
   if i==0:v=v.relu()
  return list(zip(v.cpu().numpy(),q.cpu().numpy(),q.cpu().numpy(),['']*len(xs)))
 return run
def load(path):
 return torch.load(path,map_location='cpu',weights_only=True)
class Staged(SSLSpeechPredictor):
 def __init__(self,device,combined):
  key='E_plus_gate' if combined else 'D_audio'
  super().__init__(CK,device=device,local_files_only=True)
  self.key=key
  recipes=json.loads((R/'fusion.json').read_text())
  self.gate=recipes[key]['threshold'] if key.endswith('_gate') else None
  base=key.removesuffix('_gate')
  self.recipe=recipes.get(base,dict(weights={base:1},bias=[0]*7))
  if key.endswith('_rare'):
   cfg=json.loads((R/'fusion.json').read_text())[key[:-5]]
   w={k:.75*a for k,a in cfg['weights'].items()};w['F']=w.get('F',0)+.25
   self.recipe=dict(weights=w,bias=np.array(cfg['bias'])*.75)
  self.models={}
  self.text_required=any(not k.endswith('_audio') for k in self.recipe['weights'])
  if self.text_required:
   from transformers import AutoTokenizer,AutoModel
   self.processor=WhisperProcessor.from_pretrained(str(ROOT/'openai--whisper-base'),local_files_only=True)
   self.asr=WhisperForConditionalGeneration.from_pretrained(str(ROOT/'openai--whisper-base'),local_files_only=True).to(device).eval()
   self.tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
   self.bert=AutoModel.from_pretrained(name,local_files_only=True).eval().to(device)
  if 'top' in self.recipe['weights']:
   ck=load(R/'semantic.pt')
   self.top=Top();self.top.load_state_dict(ck['net']);self.top.eval().to(device)
   self.temp=ck['temp']
  self.special=[]
  if self.gate is not None or 'specialist' in self.recipe['weights']:

   def capture(m,args):
    self.wfeat=args[0][:,3:12].half().float().mean(1).cpu()
   self.hybrid_heads['b13'].register_forward_pre_hook(capture)
   for seed in [73,623,1207]:
    ck=load(R/f'rare{seed}.pt')
    net=Specialist();net.load_state_dict(ck['net']);net.eval()
    self.special.append((net,ck['stats'],ck['prior'],ck['temp']))
  for mode in sorted(set(k[0] for k in self.recipe['weights'] if k not in ('top','specialist'))):
   self.models[mode]=[]
   for seed in [73,623,1207]:
    ck=load(R/f'{mode}{seed}.pt')
    model=Net();model.load_state_dict(ck['net']);model.eval()
    self.models[mode].append((model,ck['stats'][0],np.array(ck['temps'])))

  self.vox=vox(device)
 @torch.inference_mode()
 def prepare(self,items):
  guard()
  result=[{} for _ in items]
  parts=[(i,a) for i,(x,_) in enumerate(items) for a in np.array_split(x,int(np.ceil(len(x)/240000)))]
  parts.sort(key=lambda q:len(q[1]))
  q=[[] for _ in items]
  while parts:
   guard()
   b=1
   while b>1 and b*len(parts[b-1][1])>390000:b-=1
   batch=parts[:b];parts=parts[b:]
   vals=self.vox([torch.from_numpy(x) for _,x in batch])
   for (i,x),r in zip(batch,vals):q[i].append((len(x),r[1]))
  for i,rows in enumerate(q):result[i]['q']=np.average([r[1] for r in rows],axis=0,weights=[r[0] for r in rows])
  if self.text_required:
   texts=[[] for _ in items]
   chunks=[(i,a) for i,(x,_) in enumerate(items) for a in np.array_split(x,int(np.ceil(len(x)/448000)))]
   for j in range(0,len(chunks),1):
    guard()
    batch=chunks[j:j+1]
    f=self.processor(batch[0][1],sampling_rate=16000,return_tensors='pt')
    z=self.asr.generate(f.input_features.to(self.device),language='en',task='transcribe',max_new_tokens=128)
    for (i,x),t in zip(batch,self.processor.batch_decode(z,skip_special_tokens=True)):texts[i].append(t.strip())
   for i,ts in enumerate(texts):result[i]['text']=' '.join(ts)
  return result
 def score(self,features):
  q=features['q']
  audio=torch.tensor(q,dtype=torch.float32)[None]
  scores={}
  text=torch.zeros(1,2304)
  if self.text_required:
   transcript=features["text"]
   b=self.tok([transcript],return_tensors='pt',truncation=True,max_length=512).to(self.device)
   h=self.bert(**b,output_hidden_states=True).hidden_states
   text=torch.cat([h[-1][:,0],h[-1].mean(1),h[-3].mean(1)],1).half().float().cpu()
   if hasattr(self,'top'):
    scores['top']=self.top(h[-3].half().float(),b.attention_mask.bool(),0)[0].cpu().numpy()/self.temp
  for mode,heads in self.models.items():
   results=[]
   for model,stats,temp in heads:
    a,b=[((x-m)/s).clamp(-6,6) for x,(m,s) in zip([audio,text],stats)]
    if not self.text_required:
     results.append(model.heads[0][0](model.vp(a))[0].numpy()/temp[0])
    else:results.append(model(a,b,0)[:,0].numpy()/temp[:,None])
   if not self.text_required:
    z=np.mean(results,0);return z,z,None
   scores[mode+'_audio'],scores[mode+'_text'],scores[mode]=np.mean(results,axis=0)
  if self.special:
   zs=[];rs=[]
   for model,stats,prior,temp in self.special:
    z,r=model(*[((arr-m)/s).clamp(-6,6) for arr,(m,s) in zip([self.wfeat,audio,text],stats)])
    zs.append(((z[0]+.25*prior.log())/temp).numpy());rs.append(r[0].numpy())
   scores['specialist']=np.mean(zs,0)
  value=sum(w*scores[k] for k,w in self.recipe['weights'].items())+self.recipe['bias']
  if self.gate is not None:value[[1,2]]+=np.maximum(0,np.mean(rs,0)-self.gate)*.9

  return value,scores['D_audio'],scores['top']
 @torch.inference_mode()
 def one(self,item,features):
  guard()
  x,ac=item
  r=super().predict_waveform(x,precomputed_ac=ac)
  z,a,t=self.score(features)
  p=softmax(z)
  def mapping(z):return dict(zip(self.classes,softmax(z).tolist()))
  r.update(predicted_label=self.classes[p.argmax()],probabilities=mapping(z),confidence=float(p.max()),prediction_entropy=float(-p@np.log(p.clip(1e-12))),raw_logits=z.tolist(),calibration_method='dev_temperature_and_mix',model_identifier='E_plus_gate' if t is not None else 'D_audio',audio_only=mapping(a),semantic=mapping(t) if t is not None else None,sem_rel=float(softmax(t).max()) if features.get('text','').strip() else 0.,transcript=features.get('text'))
  return r
class EnglishSpeech(SpeechEmotionEngine):
 def __init__(self,asr=True,device='auto',return_text=False):
  require_assets('combined' if asr else 'acoustic')
  device='cuda' if device!='cpu' and torch.cuda.is_available() else 'cpu'
  super().__init__(checkpoint_path=CK,device=device,local_files_only=True,enable_lrbe=asr,lrbe_path=ROOT/'models/speech_emotion/lrbe_v3/lrbe_estimator.joblib')
  self.combined=asr;self.return_text=return_text;self.lock=threading.RLock()
 def _ensure_loaded(self):
  if self._predictor is None:self._predictor=Staged(self.device,self.combined)
  super()._ensure_loaded()
  if self.combined and self._lrbe is None:raise RuntimeError('missing L-RBE')
 def missing(self,reason):
  d=self._unavailable_response(reason,time.perf_counter())
  d.update(acoustic_probabilities=None,combined_probabilities=None,semantic_probabilities=None,acoustic_reliability=0.,semantic_reliability=0.,acoustic_embedding=None,english_transcript=None,preservation={})
  return d
 def predict_file(self,audio_path,**kw):
  try:
   x,m=load_audio(audio_path,min_duration=.01,max_duration=120,silence_threshold_db=-120)
   if not m.is_valid:return self.missing(str(m.status))
  except Exception as e:return self.missing(type(e).__name__)
  return self.predict_waveform(x,**kw)
 def predict_waveform(self,waveform,sample_rate=16000,**kw):
  if np.ndim(waveform)!=1:return self.missing('expected mono waveform')
  x=np.asarray(waveform,dtype='f4').ravel()
  if sample_rate<=0 or len(x)>120*sample_rate:return self.missing('invalid rate or longer than 120 seconds')
  return self.batch([resample_signal(x,sample_rate,16000) if sample_rate!=16000 else x],**kw)[0]
 def batch(self,waves,**kw):
  if kw.get('enhance_backend','auto') not in ('auto','wiener_dereverb'):raise ValueError('frozen enhancement policy')
  kw['enhance_backend']='wiener_dereverb'
  with self.lock:
   try:return [self._batch([w],**kw)[0] for w in waves]
   except torch.cuda.OutOfMemoryError:
    if str(self.device)=='cpu':raise
    self._predictor=None;self.device='cpu'
   import gc
   gc.collect();torch.cuda.empty_cache()
   return [self._batch([w],**kw)[0] for w in waves]
 @torch.inference_mode()
 def _batch(self,waves,**kw):
  if len(waves)>12:raise ValueError('maximum batch is 12')
  out=[None]*len(waves);jobs=[]
  def advance(i,g,val):
   try:jobs.append((i,g,g.send(val)))
   except StopIteration as e:out[i]=e.value
  for i,x in enumerate(waves):
   if len(x)<160 or len(x)>1920000 or not np.isfinite(x).all() or np.std(x)<1e-7:
    out[i]=self.missing('empty, silent, nonfinite or overlong input');continue
   advance(i,self.steps(x,**kw),None)
  while jobs:
   work,jobs=jobs,[]
   prepared=self._predictor.prepare([a for i,g,a in work])
   for (i,g,a),features in zip(work,prepared):
    advance(i,g,self._predictor.one(a,features))
  return out
