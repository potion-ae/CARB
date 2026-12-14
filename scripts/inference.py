import nemo.collections.asr as nemo_asr
import torch
from transformers import (
    AutoModelForSpeechSeq2Seq, 
    AutoProcessor, 
    pipeline,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

import argparse
import librosa
import soundfile as sf
import pandas as pd
import os
from pathlib import Path
import whisper
import json
from tqdm import tqdm

class NemoASRModel:
    def __init__(self, model_id):
        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_id)
        self.sr = 16000
        
    def transcribe(self, audio_path):
        audio, sr = librosa.load(audio_path, sr=16000)
        if sr != self.sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sr)
        hypotheses = self.model.transcribe([audio])
        return hypotheses[0].text

class WhisperModel:
    def __init__(self, model_id):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = whisper.load_model(model_id, device=self.device)

    def transcribe(self, audio_path):
        result = self.model.transcribe(audio_path, language="en")
        return result["text"].strip()

class Wav2Vec2Model:
    def __init__(self, model_id):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id)
        self.processor = Wav2Vec2Processor.from_pretrained(model_id)
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            torch_dtype=torch.float16,
            device=self.device,
        )
        self.model.to(self.device)
        self.sr = 16000

    def transcribe(self, audio_path):
        audio, sr = librosa.load(audio_path, sr=16000)
        if sr != self.sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sr)
        
        audio = torch.from_numpy(audio).unsqueeze(0)
        return self.pipe(audio, sampling_rate=self.sr)["text"]


model_map = {
    "nvidia_parakeet_rnnt_1.1b": NemoASRModel,
    "nvidia_parakeet_ctc_1.1b": NemoASRModel,
    "nvidia_parakeet_tdt_1.1b": NemoASRModel,
    "nvidia_parakeet_tdt_0.6b": NemoASRModel,
    "nvidia_canary": NemoASRModel,
    "wav2vec2": Wav2Vec2Model,
    "wav2vec2_self": Wav2Vec2Model,
    "whisper": WhisperModel,
}

MODEL_IDS = {
    #"nemo": "nvidia/stt_en_fastconformer_transducer_large",
    "nvidia_parakeet_rnnt_1.1b": "nvidia/parakeet-rnnt-1.1b",
    "nvidia_parakeet_ctc_1.1b": "nvidia/parakeet-ctc-1.1b",
    "nvidia_parakeet_tdt_1.1b": "nvidia/parakeet-tdt-1.1b",
    "nvidia_parakeet_tdt_0.6b": "nvidia/parakeet-tdt-0.6b-v2",
    "nvidia_canary": "nvidia/canary-qwen-2.5b",
    "wav2vec2": "facebook/wav2vec2-large-960h",
    "wav2vec2_self": "facebook/wav2vec2-large-960h-lv60-self",
    "whisper": "large-v3",
}

def recording_id_in_results(results, recording_id):
    for result in results:
        if result["recording_id"] == recording_id:
            return True
    return False

def run_inference_new_data(data_dir,model_name, prev_results=None):
    directory_path = Path(data_dir)
    results=[]
    errors = []
    count = 0

    if prev_results is not None:
        with open(prev_results, "r") as f: 
            data = json.load(f)
        results.extend(data)

    #models = {name: cls(MODEL_IDS[name]) for name, cls in model_map.items()}
    cls = model_map[model_name]
    model = cls(MODEL_IDS[model_name])
    
    audio_files=sorted(directory_path.rglob("*.wav"))
    for audio_path in tqdm(audio_files, desc="Transcribing audio files", total=len(audio_files)):
        recording_id=audio_path.stem
        result={}

        if recording_id_in_results(results, recording_id):
            continue

        result["recording_id"]= recording_id
        #for model_name,model in models.items():
        try:
            hyp = model.transcribe(str(audio_path))
            result["hyp"]= hyp
        except Exception as e:
            print(f"Error transcribing audio {audio_path}: {e}")
            errors.append({"audio_path": audio_path, "error": str(e)})
            continue
        count+=1
        print("Inference Progress: "+str(count)+"/"+str(len(audio_files)))
        print("-------------------------------")
        results.append(result)
    return results

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prev-results", type=str, default=None, help="Input file with current results.")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output-results", type=str, required=True)
    return parser.parse_args()
    
def main():
    
    args = parse_args()

    # Run inference on audios in new data directory
    results=run_inference_new_data(args.data_dir,args.model, args.prev_results)

    with open(args.output_results, "w") as f: 
        json.dump(results, f, indent=4)
    
    print("Successfully added "+str(len(results))+" entries to the results")
    print("Current number of samples in results: "+str(len(results))+" entries")

if __name__ == "__main__":
    main()
