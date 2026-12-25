import sys,os,json,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parent
from speech_emotion.speech import acoustic_evidence
from speech_emotion.release import EnglishSpeech,torch,np,SpeechEmotionEngine
torch.set_num_threads(2)
labels='anger disgust fear joy neutral sadness surprise'.split()
def validate(r,asr=True):
 assert r['speech_available'] and r['contract_version']=='speech_acer_contract_v1.0',str(r)[:260]
 assert r['emotion_labels']==labels
 assert len(r['speech_embedding'])==len(r['acoustic_embedding'])==1536
 assert len(r['acoustic_features'])==36
 for k in ['probabilities','acoustic_probabilities','combined_probabilities','semantic_probabilities']:
  p=r[k]
  if not asr and k in ('combined_probabilities','semantic_probabilities'):
   assert p is None;continue
  assert list(p)==labels and abs(sum(p.values())-1)<1e-5 and min(p.values())>=0
 assert r['probabilities']==r['combined_probabilities' if asr else 'acoustic_probabilities']
 assert max(r['probabilities'],key=r['probabilities'].get)==r['predicted_emotion']
 json.dumps(r,allow_nan=False)
if __name__=='__main__':
 device=sys.argv[1]
 if device=='cuda':assert torch.cuda.is_available()
 files=sys.argv[2:];assert files
 answers=[]
 for asr in [True,False]:
  e=EnglishSpeech(asr=asr,device=device)
  assert not e.predict_waveform(np.zeros(16000))['speech_available']
  assert not e.predict_waveform([np.nan]*500)['speech_available']
  for i,path in enumerate(files):
   r=e.predict_file(path)
   validate(r,asr)
   assert acoustic_evidence(r)['probabilities']==r['acoustic_probabilities']
   if asr: assert e._lrbe is not None
   if asr:answers.append(r)
   else:assert np.allclose(list(answers[i]['acoustic_probabilities'].values()),list(r['probabilities'].values()),atol=1e-6)
   print(path,device,e.device,asr,r['predicted_emotion'],r['repair_decision'],r['acoustic_probabilities'],flush=True)
  assert str(e.device)==device
  del e;gc.collect();torch.cuda.empty_cache()
 e=SpeechEmotionEngine(device=device,local_files_only=True)
 r=e.predict_file(files[0]);assert r['speech_available'] and len(r['probabilities'])==7
 print('rollback',r['predicted_emotion'])
 print('PASS',device,torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0)
