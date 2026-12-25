"""Offline English speech handover. The fusion path never enables ASR."""
import argparse,json,os,sys
from pathlib import Path
from speech_emotion.assets import require_assets
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
from speech_emotion.release import EnglishSpeech,SpeechEmotionEngine,torch

def acoustic_evidence(result):
    """Allow-list only unenhanced acoustic evidence. No text-conditioned gate or confidence."""
    if not result.get('speech_available') or not result.get('acoustic_probabilities'):
        return {'speech_available':False,'probabilities':None,'reliability_score':0.0}
    p=result['acoustic_probabilities']
    return dict(speech_available=True,model_identifier='D_audio',
                emotion_labels=list(p),probabilities=dict(p),predicted_emotion=max(p,key=p.get),
                calibrated_confidence=max(p.values()),speech_embedding=result['acoustic_embedding'],
                acoustic_features=result['acoustic_features'],audio_quality_score=result['audio_quality_score'],
                reliability_score=result['acoustic_reliability'])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file',type=Path)
    parser.add_argument('--mode',choices=['combined','acoustic','rollback'],default='combined')
    parser.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    parser.add_argument('--text',action='store_true',help='Return English ASR text in combined mode only')
    parser.add_argument('--embedding',action='store_true')
    a=parser.parse_args()
    torch.set_num_threads(2)
    if a.device=='cuda' and not torch.cuda.is_available():parser.error('CUDA unavailable')
    if a.mode=='rollback':
        require_assets('rollback')
        e=SpeechEmotionEngine(device=None if a.device=='auto' else a.device,local_files_only=True)
    else:e=EnglishSpeech(asr=a.mode=='combined',device=a.device,return_text=a.text)
    r=e.predict_file(a.file,include_embedding=a.embedding)
    if a.mode=='acoustic':r=acoustic_evidence(r)
    print(json.dumps(r,allow_nan=False,indent=2))
    return 0 if r['speech_available'] else 2
if __name__=='__main__':raise SystemExit(main())
