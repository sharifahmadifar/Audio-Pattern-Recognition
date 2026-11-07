"""Prepare six real audio cases for listening and visual inspection. No inference from unheard audio."""
from pathlib import Path
import argparse,hashlib,math,shutil,zipfile,json
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly,stft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_audio(path):
 sr,y=wavfile.read(path)
 if np.issubdtype(y.dtype,np.signedinteger):y=y.astype(float)/float(2**(np.iinfo(y.dtype).bits-1))
 elif y.dtype==np.uint8:y=(y.astype(float)-128)/128
 elif np.issubdtype(y.dtype,np.floating):y=y.astype(float)
 else:raise ValueError('Unsupported WAV dtype: '+str(y.dtype))
 if y.ndim==2:y=y.mean(axis=1)
 if not len(y) or not np.isfinite(y).all():raise ValueError('Empty or invalid waveform')
 if sr!=22050:
  gcd=math.gcd(int(sr),22050);y=resample_poly(y,22050//gcd,int(sr)//gcd)
 return y,22050


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--dataset',type=Path)
 args=ap.parse_args();root=args.root.resolve();dataset=args.dataset or root/'data/ESC-50-master'
 cases=pd.read_csv(root/'outputs/stage19/selected_audio_cases.csv');hashes=pd.read_csv(root/'outputs/stage17/audio_hashes.csv').set_index('filename')
 assert len(cases)==6 and cases.filename.nunique()==6
 for name in cases.filename:
  if Path(name).name!=name:raise ValueError('Invalid filename')
  path=dataset/'audio'/name
  if not path.is_file():raise FileNotFoundError(f'Audio not found: {path}. Set --dataset to the ESC-50 folder.')
  if hashlib.sha256(path.read_bytes()).hexdigest()!=hashes.loc[name,'sha256']:
   raise ValueError('Input WAV hash differs from stage17: '+name)
 # Check all inputs before changing outputs.
 out=root/'outputs/stage20';out.mkdir(parents=True,exist_ok=True)
 audio=out/'audio';figures=out/'figures';audio.mkdir(exist_ok=True);figures.mkdir(exist_ok=True)
 entries=[];artifacts=[]
 for i,row in cases.iterrows():
  path=dataset/'audio'/row.filename;y,sr=load_audio(path)
  target=audio/row.filename;shutil.copy2(path,target);artifacts.append(target)
  fig,axes=plt.subplots(2,1,figsize=(10,6))
  axes[0].plot(np.arange(len(y))/sr,y,lw=.5,color='#245c78');axes[0].set_ylabel('Amplitude');axes[0].set_xlabel('Time (s)')
  freq,t,z=stft(y,fs=sr,nperseg=2048,noverlap=1536,boundary='zeros')
  power=np.abs(z)**2;db=10*np.log10(np.maximum(power,1e-12)/max(float(power.max()),1e-12))
  axes[1].pcolormesh(t,freq/1000,db,shading='auto',cmap='magma',vmin=-80,vmax=0)
  axes[1].set_xlabel('Time (s)');axes[1].set_ylabel('Frequency (kHz)')
  fig.suptitle(f'{row.filename} | {row.transition}\nTrue: {row.true_class} | MFCC: {row.mfcc_prediction} | Combined: {row.combined_prediction}',fontsize=10)
  fig.tight_layout();fp=figures/(Path(row.filename).stem+'.png');fig.savefig(fp,dpi=160);plt.close(fig);artifacts.append(fp)
  entries.append(dict(filename=row.filename,transition=row.transition,true_class=row.true_class,mfcc_prediction=row.mfcc_prediction,combined_prediction=row.combined_prediction,duration_seconds=len(y)/sr,rms=float(np.sqrt(np.mean(y*y))),peak_amplitude=float(np.max(np.abs(y))),listening_notes='',background_noise='',possible_acoustic_similarity=''))
  print('Prepared',row.filename,flush=True)
 notes=out/'audio_case_notes.csv';pd.DataFrame(entries).to_csv(notes,index=False);artifacts.append(notes)
 readme=out/'README.md';readme.write_text('# Audio case review\n\nSix original WAVs (unaltered copies), waveform/spectrogram figures and a blank listening worksheet.\n\nWaveform display is mono, resampled to 22050 Hz with scipy resample_poly. STFT: Hann, 2048 samples, hop 512. Spectrogram dB is relative to each clip peak, floor -80 dB; colors cannot be used to compare absolute loudness across clips.\n\nDisplay preprocessing is for review only, not regeneration of librosa classifier features. All input audio hashes matched the stage17 manifest.\n\nNo listening judgments have been generated automatically. Cases are illustrative, selected by a deterministic rule, not an unbiased representative sample.\n',encoding='utf-8');artifacts.append(readme)
 archive=out/'Stage20_Audio_Cases_For_Review.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for f in artifacts:z.write(f,f.relative_to(out))
 print('SUCCESS. Upload this ZIP for review:',archive)
if __name__=='__main__':main()
